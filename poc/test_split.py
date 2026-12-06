"""Split flow through the tile tree against the same step on one region,
and against the independent single-pass code in lem_mfd."""
import time
import numpy as np
from lem_graph import Mesh, make_leaves
from lem_split import step
from lem_mfd import step_mfd

S = 512 * 200.0
BASE = dict(K=2e-5, m=0.5, D=0.01, dt=2e4)


def check(tag, leaves, N, steps=20, ridge=False, pe=1.0):
    t0 = time.time()
    M, R = Mesh(leaves, N, S), Mesh(leaves, N, S, single=True)
    U = np.full(M.n, 1e-3)
    if ridge:
        U[(M.by + 0.5 * M.sz) / M.F > 0.55] = 5e-3
    p = dict(BASE, U=U, p=pe)
    h = np.random.default_rng(0).random(M.n); h[M.fixed] = 0.0
    st = dict(h=h, w=None, dh=np.zeros(M.n))
    eh = ea = ew = em = 0.0
    tt = {}
    for k in range(steps):
        ref, _ = step(R, st, p)
        ind = step_mfd(R, st, p)
        st1, cost = step(M, st, p)
        eh = max(eh, np.abs(st1["h"] - ref["h"]).max())
        em = max(em, np.abs(st1["h"] - ind["h"]).max())
        ew = max(ew, np.abs(st1["w"] - ref["w"]).max())
        ea = max(ea, (np.abs(st1["A"] - ref["A"]) / ref["A"]).max())
        for a, b in cost["time"].items():
            tt[a] = tt.get(a, 0) + b / steps
        st = st1
    out = 0.0
    wt = cost  # area leaving through fixed cells = all land area if nothing is lost
    lv = sorted({L for L, _, _ in leaves})
    print(f"{tag:26s} p={pe:g} levels {lv}, {len(M.tiles)} tiles, {M.n} cells: max |h diff| vs one region {eh:.1e} m, "
          f"vs independent code {em:.1e} m, |w diff| {ew:.1e} m, rel area diff {ea:.1e}; edge cells {100 * cost['ports'] / M.n:.1f}%, "
          f"largest seam {cost['max_seam']}; s/step " + ", ".join(f"{a} {b:.2f}" for a, b in tt.items()) + f"  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    check("uniform", make_leaves(3), 32)
    check("one refined patch", make_leaves(1, [(3, 0.3, 0.3, 0.6, 0.6)]), 32)
    check("two patches, three levels", make_leaves(1, [(3, 0.1, 0.1, 0.3, 0.3), (2, 0.5, 0.5, 0.9, 0.9), (3, 0.6, 0.6, 0.7, 0.7)]), 32)
    check("patch + uneven uplift", make_leaves(1, [(3, 0.3, 0.3, 0.6, 0.6)]), 32, ridge=True, pe=2.0)
