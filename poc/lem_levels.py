"""Coexisting levels. Every level is its own uniform mesh with its own tile
tree. A refined patch sits over part of its parent, with cells half the size.

Each timestep:
  down  the parent steps first. The patch's boundary ring then moves by the
        parent's CHANGE at that spot (never its height), rivers the parent
        sends in are injected as drainage area, and the patch steps.
  up    rebuild: "none" (parent never hears back), "overlap" (parent takes
        the values of the overlap cells, which are its own cells solved
        next to the fine ones), "floor" / "mean" (also rebuild parent cells
        under fine cells from the lowest / the mean of their four). What the parent got wrong there is turned into a source
        term on those cells, so that next step the parent's own solve lands
        on the fine answer. Parent cells upstream of the patch then see the
        right base level, and the bias of the coarse physics cancels.
Single-receiver routing (lem_graph.step)."""
import numpy as np
from scipy import ndimage
from lem_graph import Mesh, make_leaves, step


class Level:
    def __init__(self, N, L, box, parent=None):
        """box = (x0, y0, x1, y1) in world fractions. L: tile level for a
        uniform mesh (N * 2^L cells per side), or a list of leaves for a
        mixed one: fine tiles in the middle and a surround of tiles at the
        parent's cell size (the overlap). The surround is solved here as well
        as in the parent, so every fine cell is an interior cell of this
        solve; only the outermost row, which is parent-sized, is held."""
        self.box, self.parent = box, parent
        self.M = M = Mesh(make_leaves(L) if np.isscalar(L) else L, N, (box[2] - box[0]) * WORLD)
        self.wx = box[0] + (M.bx + 0.5 * M.sz) / M.F * (box[2] - box[0])
        self.wy = box[1] + (M.by + 0.5 * M.sz) / M.F * (box[3] - box[1])
        self.src = np.zeros(M.n)                   # the carried disagreement, metres per step
        if parent is not None:
            PM, pb = parent.M, parent.box
            assert abs(PM.dxf / M.dxf - 2.0) < 1e-9, "fine cells must be half the parent's cell size"
            x0 = int(round((box[0] - pb[0]) / (pb[2] - pb[0]) * PM.F))
            y0 = int(round((box[1] - pb[1]) / (pb[3] - pb[1]) * PM.F))
            self.off = (x0, y0)
            self.par = PM.raster[y0 + M.by // 2, x0 + M.bx // 2]            # parent cell of each cell
            assert (PM.sz[self.par] == 1).all(), "the patch must lie inside its parent's finest cells"
            nfix = np.bincount(self.par, weights=M.fixed, minlength=PM.n)
            cnt = np.bincount(self.par, minlength=PM.n)
            self.cov = (cnt > 0) & (nfix == 0)     # parent cells this level solves
            self.cov4 = (cnt == 4) & (nfix == 0)   # ... with four fine cells
            self.same = (M.sz == 2) & ~M.fixed     # overlap cells: the same cell as their parent
            self.free_frac = 1.0 - nfix / np.maximum(cnt, 1)
            ring = np.nonzero(M.fixed)[0]
            _, first = np.unique(self.par[ring], return_index=True)
            self.carrier = ring[first]             # one ring cell per parent cell brings its river in


WORLD = 1.0


def new_patch(N, L, box, parent, pst, noise=0.02, seed=1):
    """A patch over part of `parent`, started from a smooth interpolation of
    the parent's surface. Ring cells start at their parent's value."""
    lv = Level(N, L, box, parent)
    M, PM = lv.M, parent.M
    R = PM.to_raster(pst["h"])
    cy = lv.off[1] + (M.by + 0.5) / 2 - 0.5
    cx = lv.off[0] + (M.bx + 0.5) / 2 - 0.5
    h = ndimage.map_coordinates(R, [cy, cx], order=3, mode="nearest")
    h += noise * np.random.default_rng(seed).random(M.n)
    h[M.fixed] = pst["h"][lv.par][M.fixed]
    return lv, dict(h=h, w=None, dh=np.zeros(M.n))


def step_levels(levels, states, P, carry=False, gain=1.0, rebuild="overlap"):
    """One timestep of the whole stack, coarsest first. P: K, m, dt, D, hl;
    each level has its own uplift in lv.U."""
    costs = []
    for i, lv in enumerate(levels):
        M, st = lv.M, dict(states[i])
        p = dict(P, U=lv.U + (lv.src / P["dt"] if carry else 0.0))
        if lv.parent is not None:
            pst, PM = states[i - 1], lv.parent.M
            # the step is erosion, then smoothing. The held ring gets the
            # parent's change up to the same stage: its after-erosion value
            # while this level erodes, its end-of-step value while it smooths
            d = pst["dh"][lv.par]
            dmid = (pst["hmid"] - (pst["h"] - pst["dh"]))[lv.par]
            p["ring_final"] = st["h"] + d
            st["dh"] = np.where(M.fixed, dmid, st["dh"])
            st["h"] = np.where(M.fixed, st["h"] + dmid, st["h"])
            ra = np.zeros(M.n)
            pc = lv.par[lv.carrier]
            ra[lv.carrier] = np.where(lv.cov[pst["rcv"][pc]], np.maximum(pst["A"][pc] - lv.free_frac[pc] * PM.area[pc], 0.0), 0.0)
            p["ring_area"] = ra
        states[i], c = step(M, st, p)
        if lv.parent is not None:
            states[i]["dh"] = np.where(M.fixed, d, states[i]["dh"])
        costs.append(c)
    for i in range(len(levels) - 1, 0, -1):
        if rebuild == "none":                      # one-way: the parent never hears back
            break
        lv, st, pst = levels[i], states[i], states[i - 1]
        new = pst["h"].copy()
        new[lv.par[lv.same]] = st["h"][lv.same]    # overlap cells are the parent's own cells: copy
        if rebuild in ("floor", "mean"):           # parent cells under fine cells
            if rebuild == "floor":                 # a coarse cell stands for the valley floor of its block
                hR = np.full(lv.parent.M.n, np.inf)
                np.minimum.at(hR, lv.par, st["h"])
            else:
                hR = np.bincount(lv.par, weights=st["h"], minlength=lv.parent.M.n) / 4.0
            new[lv.cov4] = hR[lv.cov4]
        e = new - pst["h"]
        pst["h"] = new
        pst["dh"] = pst["dh"] + e
    return costs
