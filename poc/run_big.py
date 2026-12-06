"""A larger world with 100 m as the finest cell. World 819.2 km across.
Level 4 tiles have 1.6 km cells, level 6 400 m, level 8 100 m.
Uplift is a mountain range, so the refined patches sit on real relief."""
import time
import numpy as np
from lem_graph import Mesh, make_leaves, step, refine_state

N, LMAX = 32, 8
S = 100.0 * N * 2 ** LMAX                        # 819.2 km
BASE = dict(K=2e-5, m=0.5, D=0.01, dt=2e4)
B6 = (6, 0.5, 0.25, 0.75, 0.5)                   # 205 km patch at 400 m
B8 = (8, 0.59375, 0.3125, 0.65625, 0.375)        # 51 km core at 100 m
STAGES = [("1.6 km everywhere", [], 400),
          ("+ 205 km patch at 400 m", [B6], 100),
          ("+ 51 km core at 100 m", [B6, B8], 100)]


def uplift(M):
    """A range along the map, fading toward both ends; low background elsewhere."""
    x = (M.bx + 0.5 * M.sz) / M.F
    y = (M.by + 0.5 * M.sz) / M.F
    return 1e-4 + 1.4e-3 * np.exp(-((y - 0.42) / 0.12) ** 2) * np.sin(np.pi * x) ** 2


if __name__ == "__main__":
    M = st = None
    for q, (label, boxes, steps) in enumerate(STAGES):
        t0 = time.time()
        M1 = Mesh(make_leaves(4, boxes), N, S)
        if M is None:
            h = np.random.default_rng(0).random(M1.n); h[M1.fixed] = 0.0
        else:
            h = refine_state(M, st["h"], M1, noise=0.05, seed=q)
        tb = time.time() - t0
        M, st, h_in = M1, dict(h=h, w=None, dh=np.zeros(M1.n)), h.copy()
        p = dict(BASE, U=uplift(M))
        t0 = time.time(); fills = []; ports = []; dmean = []
        for k in range(steps):
            st, cost = step(M, st, p)
            fills.append(cost["fills"]); ports.append(cost["ports"])
            dmean.append(np.abs(st["dh"][~M.fixed]).mean())
        t = time.time() - t0
        lv = {int(L): sum(1 for l in M.leaves if l[0] == L) for L in sorted({l[0] for l in M.leaves})}
        print(f"{label:26s} cells {M.n:8d}  tiles by level {lv}  mesh+transfer {tb:5.1f}s  {t / steps:5.2f} s/step  "
              f"fills/tile {np.mean(fills[1:]):.2f}  edge cells {100 * np.mean(ports) / M.n:.1f}%  "
              f"mean |dh| per step: first 5 {np.mean(dmean[:5]):.2f} m, last 5 {np.mean(dmean[-5:]):.3f} m  "
              f"max h {st['h'].max():.0f} m", flush=True)
        np.savez_compressed(f"big_{q}.npz", leaves=np.array(M.leaves), h_in=h_in,
                            **{k: st[k] for k in ("h", "w", "A", "rcv", "rd")})
    R = Mesh(M.leaves, N, S, single=True)
    eh = ea = 0.0
    for k in range(2):
        ref, _ = step(R, st, p)
        st, _ = step(M, st, p)
        eh = max(eh, np.abs(st["h"] - ref["h"]).max())
        ea = max(ea, (np.abs(st["A"] - ref["A"]) / ref["A"].clip(1)).max())
    sea = st["A"][~M.fixed][M.fixed[st["rcv"][~M.fixed]]].sum() / M.area[~M.fixed].sum()
    print(f"final mesh, nested tree vs single region, 2 steps: max |h diff| {eh:.1e} m, rel area diff {ea:.1e}, "
          f"area reaching the sea / land area {sea:.12f}")
