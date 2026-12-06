"""Nested quadtree solve against a single-region solve on the same mesh."""
import time
import numpy as np
from lem_graph import Mesh, make_leaves, step

S = 512 * 200.0
BASE = dict(K=2e-5, m=0.5, D=0.01, dt=2e4)


def check(tag, leaves, N, steps=20, ridge=False):
    t0 = time.time()
    M, R = Mesh(leaves, N, S), Mesh(leaves, N, S, single=True)
    U = np.full(M.n, 1e-3)
    if ridge:
        U[(M.by + 0.5 * M.sz) / M.F > 0.55] = 5e-3
    p = dict(BASE, U=U)
    rng = np.random.default_rng(0)
    h = rng.random(M.n); h[M.fixed] = 0.0
    st = dict(h=h, w=None, dh=np.zeros(M.n))
    eh = ea = ew = 0.0
    fills, ports, pw = [], [], []
    for k in range(steps):
        ref, _ = step(R, st, p)
        st1, cost = step(M, st, p)
        eh = max(eh, np.abs(st1["h"] - ref["h"]).max())
        ew = max(ew, np.abs(st1["w"] - ref["w"]).max())
        ea = max(ea, (np.abs(st1["A"] - ref["A"]) / ref["A"].clip(1)).max())
        fills.append(cost["fills"]); ports.append(cost["ports"]); pw.append(cost["port_work"])
        st = st1
    A_out = st["A"][~M.fixed][M.fixed[st["rcv"][~M.fixed]]].sum()
    lv = sorted({L for L, _, _ in leaves})
    print(f"{tag:26s} levels {lv}, {len(M.tiles)} tiles, {M.n} cells: max |h diff| {eh:.1e} m, |w diff| {ew:.1e} m, "
          f"rel area diff {ea:.1e}; area reaching the sea / land area {A_out / M.area[~M.fixed].sum():.12f}; "
          f"edge cells {100 * np.mean(ports) / M.n:.1f}% of cells, touched per tree depth (top down) "
          f"{np.mean(pw, 0).astype(int).tolist()}; fills/tile {np.mean(fills[1:]):.2f}  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    check("uniform", make_leaves(3), 32)
    check("one refined patch", make_leaves(1, [(3, 0.3, 0.3, 0.6, 0.6)]), 32)
    check("two patches, three levels", make_leaves(1, [(3, 0.1, 0.1, 0.3, 0.3), (2, 0.5, 0.5, 0.9, 0.9), (3, 0.6, 0.6, 0.7, 0.7)]), 32)
    check("patch + uneven uplift", make_leaves(1, [(3, 0.3, 0.3, 0.6, 0.6)]), 32, ridge=True)
