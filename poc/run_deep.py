"""Progressive subdivision: 800 m everywhere, then nested patches at 200 m,
50 m and 25 m. Each stage starts from the previous stage's result."""
import time
import numpy as np
from lem_graph import Mesh, make_leaves, step, refine_state

S, N = 512 * 200.0, 32
BASE = dict(K=2e-5, m=0.5, D=0.01, dt=2e4)
B4 = (4, 0.5, 0.375, 1.0, 0.625)                 # 200 m
B6 = (6, 0.625, 0.4375, 0.75, 0.5625)            # 50 m
B7 = (7, 0.6875, 0.46875, 0.71875, 0.53125)      # 25 m
STAGES = [("800 m everywhere", [], 300),
          ("+ patch at 200 m", [B4], 100),
          ("+ patch at 50 m", [B4, B6], 100),
          ("+ core at 25 m", [B4, B6, B7], 100)]

if __name__ == "__main__":
    M = st = None
    for q, (label, boxes, steps) in enumerate(STAGES):
        t0 = time.time()
        M1 = Mesh(make_leaves(2, boxes), N, S)
        tb = time.time() - t0
        if M is None:
            h = np.random.default_rng(0).random(M1.n); h[M1.fixed] = 0.0
        else:
            h = refine_state(M, st["h"], M1, noise=0.02, seed=q)
        M, st, h_in = M1, dict(h=h, w=None, dh=np.zeros(M1.n)), h.copy()
        p = dict(BASE, U=np.full(M.n, 1e-3))
        t0 = time.time(); fills = []; ports = []; pw = []; dmean = []
        for k in range(steps):
            st, cost = step(M, st, p)
            fills.append(cost["fills"]); ports.append(cost["ports"]); pw.append(cost["port_work"])
            dmean.append(np.abs(st["dh"][~M.fixed]).mean())
        t = time.time() - t0
        lv = {L: sum(1 for l in M.leaves if l[0] == L) for L in sorted({l[0] for l in M.leaves})}
        print(f"{label:18s} cells {M.n:7d}  tiles by level {lv}  mesh build {tb:4.1f}s  {t / steps:5.2f} s/step  "
              f"fills/tile {np.mean(fills[1:]):.2f}  edge cells {100 * np.mean(ports) / M.n:.1f}%  "
              f"edge cells touched per tree depth {np.mean(pw, 0).astype(int).tolist()}  "
              f"mean |dh| per step: first 5 {np.mean(dmean[:5]):.2f} m, last 5 {np.mean(dmean[-5:]):.2f} m", flush=True)
        np.savez_compressed(f"deep_{q}.npz", leaves=np.array(M.leaves), h_in=h_in,
                            **{k: st[k] for k in ("h", "w", "A", "rcv", "rd")})
    # exactness on the deepest mesh: nested tree against one single region
    R = Mesh(M.leaves, N, S, single=True)
    eh = ea = 0.0
    for k in range(3):
        ref, _ = step(R, st, p)
        st, _ = step(M, st, p)
        eh = max(eh, np.abs(st["h"] - ref["h"]).max())
        ea = max(ea, (np.abs(st["A"] - ref["A"]) / ref["A"].clip(1)).max())
    sea = st["A"][~M.fixed][M.fixed[st["rcv"][~M.fixed]]].sum() / M.area[~M.fixed].sum()
    print(f"deepest mesh, nested tree vs single region, 3 steps: max |h diff| {eh:.1e} m, rel area diff {ea:.1e}, "
          f"area reaching the sea / land area {sea:.12f}")
