"""Coexisting levels against the exact mixed-resolution solve.

The world at 1.6 km (range turned 25 degrees, hillslope rule on) is run 400
steps, then the 205 km patch is refined to 800 m two ways from the same
start: (a) one mixed mesh solved exactly (the reference), (b) two coexisting
levels coupled as in lem_levels, with and without the carried disagreement.
A second reference run with different sub-millimetre... (2 cm) seeding noise
shows how far apart two equally valid runs drift on their own."""
import os, sys, time
import numpy as np
import lem_levels
from lem_levels import Level, step_levels
from lem_graph import Mesh, make_leaves, step, refine_warped
from run_big import N, S, B6

lem_levels.WORLD = S
P = dict(K=2e-5, m=0.5, D=0.01, dt=2e4, hl=1.5)
TH = np.radians(25.0)
BOX = B6[1:]
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SCEN = sys.argv[2] if len(sys.argv) > 2 else "range"       # range: patch cuts across a mountain range
                                                           # island: all uplift well inside the patch, flat ground at its edge


def uplift(x, y):
    if SCEN == "island":                           # a 160 x 100 km island turned 25 degrees; zero uplift beyond it,
        x, y = x - 0.625, y - 0.375                # so the patch edge is 20 km or more of flat ground at base level
        u, v = x * np.cos(TH) + y * np.sin(TH), -x * np.sin(TH) + y * np.cos(TH)
        return 1.4e-3 * np.clip(1.0 - (u / 0.1) ** 2 - (v / 0.06) ** 2, 0.0, None) ** 2
    x, y = x - 0.5, y - 0.42
    u, v = x * np.cos(TH) + y * np.sin(TH), -x * np.sin(TH) + y * np.cos(TH)
    return 1e-4 + 1.4e-3 * np.exp(-(v / 0.12) ** 2 - (u / 0.3) ** 2)


def mesh_uplift(M):
    return uplift((M.bx + 0.5 * M.sz) / M.F, (M.by + 0.5 * M.sz) / M.F)


BASEF = "lev_base.npz" if SCEN == "range" else f"lev_base_{SCEN}.npz"

if __name__ == "__main__":
    L0 = Level(N, 4, (0, 0, 1, 1)); L0.U = uplift(L0.wx, L0.wy)
    if not os.path.exists(BASEF):
        st = dict(h=np.where(L0.M.fixed, 0, np.random.default_rng(0).random(L0.M.n)), w=None, dh=np.zeros(L0.M.n))
        for k in range(400):
            st, _ = step(L0.M, st, dict(P, U=L0.U))
        np.savez_compressed(BASEF, **{k: st[k] for k in ("h", "w", "dh", "A", "rcv", "rd")})
    base = dict(np.load(BASEF))
    print(f"base: 1.6 km world after 400 steps, max h {base['h'].max():.0f} m", flush=True)

    Mc = Mesh(make_leaves(4, [(5,) + BOX]), N, S)
    Uc = mesh_uplift(Mc)
    x0, y0 = int(BOX[0] * Mc.F), int(BOX[1] * Mc.F)
    L1 = Level(N, 3, BOX, L0); L1.U = uplift(L1.wx, L1.wy)
    to_c = Mc.raster[y0 + L1.M.by, x0 + L1.M.bx]              # patch cell -> mixed-mesh cell
    inner = ~L1.M.fixed
    edge = np.minimum(np.minimum(L1.M.bx, L1.M.by), L1.M.F - 1 - np.maximum(L1.M.bx, L1.M.by))
    deep_in = edge >= 24                        # more than 24 cells (19 km) from the patch edge
    out0 = ~L1.cov & (np.bincount(L1.par, minlength=L0.M.n) == 0) & ~L0.M.fixed   # world cells away from the patch
    out_c = Mc.raster[2 * L0.M.by, 2 * L0.M.bx]

    def start(seed):
        return refine_warped(L0.M, base["h"], Mc, warp=0.0, noise=0.02, seed=seed)

    KS = [k for k in (10, 30, 60, STEPS) if k <= STEPS]
    runs = {}
    cache = f"lev_exact_{STEPS}.npz" if SCEN == "range" else f"lev_exact_{SCEN}_{STEPS}.npz"
    if os.path.exists(cache):
        c = np.load(cache)
        for name in ("exact mixed mesh", "exact, other noise"):
            runs[name] = {k: (c[f"{name}|p{k}"], c[f"{name}|o{k}"]) for k in KS}
    else:
        out = {}
        for name, seed in (("exact mixed mesh", 1), ("exact, other noise", 2)):
            st = dict(h=start(seed), w=None, dh=np.zeros(Mc.n)); snaps = {}
            for k in range(STEPS):
                st, _ = step(Mc, st, dict(P, U=Uc))
                if k + 1 in KS:
                    snaps[k + 1] = (st["h"][to_c].copy(), st["h"][out_c].copy())
                    out[f"{name}|p{k + 1}"], out[f"{name}|o{k + 1}"] = snaps[k + 1]
            runs[name] = snaps
        np.savez_compressed(cache, **out)
    # the same fine area with an overlap: two tiles of parent-sized cells all round
    DOM = (BOX[0] - 0.125, BOX[1] - 0.125, BOX[2] + 0.125, BOX[3] + 0.125)
    LH = Level(N, make_leaves(3, [(4, 0.25, 0.25, 0.75, 0.75)]), DOM, L0); LH.U = uplift(LH.wx, LH.wy)
    hx0, hy0 = int(DOM[0] * Mc.F), int(DOM[1] * Mc.F)
    h_to_c = Mc.raster[hy0 + LH.M.by, hx0 + LH.M.bx]
    hfine = LH.M.sz == 1
    h_to_old = L1.M.raster[LH.M.by[hfine] - 128, LH.M.bx[hfine] - 128]
    print(f"overlap level: {LH.M.n} cells ({hfine.sum()} fine, {LH.same.sum()} overlap, {LH.M.fixed.sum()} held)", flush=True)
    VAR = dict(oneway=("no overlap, parent not rebuilt", L1, "none"), floor=("no overlap, rebuilt from floors", L1, "floor"),
               mean=("no overlap, rebuilt from means", L1, "mean"),
               ov_none=("overlap, parent not rebuilt", LH, "none"), ov=("overlap, parent takes overlap", LH, "overlap"),
               ov_floor=("overlap + floors under fine", LH, "floor"), ov_mean=("overlap + means under fine", LH, "mean"))
    for key in (sys.argv[3:] or ["oneway", "ov_none", "ov", "ov_floor"]):
        name, lv, rb = VAR[key]
        h1 = start(1)[to_c] if lv is L1 else start(1)[h_to_c]
        states = [{k: v.copy() for k, v in base.items()}, dict(h=h1, w=None, dh=np.zeros(lv.M.n))]
        t0 = time.time(); snaps = {}
        for k in range(STEPS):
            step_levels([L0, lv], states, P, rebuild=rb)
            if k + 1 in KS:
                hp = states[1]["h"].copy()
                if lv is LH:
                    hp = np.zeros(L1.M.n); hp[h_to_old] = states[1]["h"][hfine]
                snaps[k + 1] = (hp, states[0]["h"].copy())
        runs[name] = snaps
        print(f"{name:32s} {(time.time() - t0) / STEPS:.2f} s/step", flush=True)

    land = L1.U > 0
    print(f"patch: {inner.sum()} cells, {land.sum()} with uplift; start mean h {start(1)[to_c][inner].mean():.2f} m")
    ref = runs["exact mixed mesh"]
    print(f"\n{'':32s} " + "".join(f"{'step ' + str(k):>52s}" for k in KS))
    print(f"{'':32s} " + "".join(f"{'mean, rms: whole patch | away from edge | outside':>52s}" for k in KS))
    for name, snaps in runs.items():
        row = ""
        for k in KS:
            hp, ho = snaps[k]; rp, ro = ref[k]
            row += f"{hp[inner].mean():12.2f} {np.sqrt(((hp - rp)[inner] ** 2).mean()):6.2f} | {hp[deep_in].mean():7.2f} {np.sqrt(((hp - rp)[deep_in] ** 2).mean()):6.2f} | {np.sqrt(((ho - ro)[out0] ** 2).mean()):6.3f}  "
        print(f"{name:32s} {row}")
