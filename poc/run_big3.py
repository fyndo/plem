"""The 819 km / 100 m world with split-flow routing and nothing else to hide the grid:
uniform erodibility, white-noise start, plain smooth interpolation at each refinement.
Single-region solve. usage: run_big3.py P"""
import sys, time
import numpy as np
from lem_graph import Mesh, make_leaves, refine_warped
from lem_mfd import step_mfd, orientation
from run_big import N, S, BASE, B6, B8, uplift
from run_big2 import STAGES

PEXP = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
TAG = f"mfd{PEXP:g}"
M = st = None
for q, (label, boxes, steps) in enumerate(STAGES):
    M1 = Mesh(make_leaves(4, boxes), N, S, single=True)
    if M is None:
        h = np.random.default_rng(0).random(M1.n); h[M1.fixed] = 0.0
    else:
        h = refine_warped(M, st["h"], M1, seed=q, warp=0.0)
    M, st, h_in = M1, dict(h=h, w=None, dh=np.zeros(M1.n)), h.copy()
    p = dict(BASE, U=uplift(M), p=PEXP)
    t0 = time.time(); dmean = []
    for k in range(steps):
        st = step_mfd(M, st, p); dmean.append(np.abs(st["dh"][~M.fixed]).mean())
    fine = M.sz == M.sz.min()
    o = [orientation(M, st, fine, nstep=n)[0] for n in (16, 32)]
    print(f"{TAG:6s} {label:18s} cells {M.n:7d} {(time.time() - t0) / steps:5.2f} s/step |dh| last5 {np.mean(dmean[-5:]):.3f} m  max h {st['h'].max():.0f} m  "
          f"finest cells, reaches within 5 deg of a grid direction (22.2% = none preferred): 16 cells {100 * o[0]:.1f}%, 32 cells {100 * o[1]:.1f}%", flush=True)
    np.savez_compressed(f"big2_{TAG}_{q}.npz", leaves=np.array(M.leaves), h_in=h_in, **{k: st[k] for k in ("h", "w", "A", "rcv", "rd")})
