"""Does the grid impose a direction? Two tests, no jitter, uniform erodibility.
1. Cone: drainage area at a fixed distance from the apex should not depend on direction.
2. Evolved landscape under uniform uplift: channel reaches should point every way equally."""
import sys, time
import numpy as np
from lem_graph import Mesh, make_leaves, step
from lem_mfd import step_mfd, route, orientation

N = 32
S = 400.0 * N * 8                                  # 256 x 256 cells of 400 m
M = Mesh(make_leaves(3), N, S, single=True)
x, y = (M.bx + 0.5 * M.sz) * M.dxf - S / 2, (M.by + 0.5 * M.sz) * M.dxf - S / 2
r, az = np.hypot(x, y), np.degrees(np.arctan2(y, x))
cone = S - r; cone[M.fixed] = 0.0
print("cone, cells 60 to 110 cells from the apex: drainage area / exact (exact = r/2 per unit width)")
ring = (r > 60 * 400) & (r < 110 * 400)
for label, p in (("single receiver (steepest)", 60.0), ("split, p = 1", 1.0), ("split, p = 2", 2.0)):
    A = route(cone, M.ptr, M.idx, M.dist, M.face, M.size, M.area, M.fixed, p)[0]
    q = A[ring] / (0.5 * r[ring] * 400.0 + 0.5 * 400.0 ** 2)
    off = np.abs((az[ring] + 22.5) % 45 - 22.5)
    print(f"  {label:28s} median {np.median(q):5.2f}  10th-90th percentile {np.percentile(q, 10):5.2f} to {np.percentile(q, 90):5.2f}"
          f"  max {q.max():6.1f}   mean on grid directions (within 3 deg) {q[off < 3].mean():5.2f}, between them {q[off > 19].mean():5.2f}")

P = dict(K=2e-5, m=0.5, D=0.01, dt=2e4, U=np.full(M.n, 1e-3))
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 400
print(f"\nuniform uplift from white noise, {steps} steps: channel reaches 16 cells long")
out = {}
for label, fn, extra in (("single receiver", step, {}), ("split, p = 1", step_mfd, dict(p=1.0)), ("split, p = 2", step_mfd, dict(p=2.0))):
    h = np.random.default_rng(0).random(M.n); h[M.fixed] = 0
    st = dict(h=h, w=None, dh=np.zeros(M.n)); t0 = time.time()
    for k in range(steps):
        st = fn(M, st, dict(P, **extra))
        st = st[0] if isinstance(st, tuple) else st
    share, ang = orientation(M, st, ~M.fixed)
    hist = np.histogram(np.abs((ang + 22.5) % 45 - 22.5), bins=[0, 2.5, 7.5, 12.5, 17.5, 22.5])[0] / ang.size
    hist = hist / np.array([2.5, 5, 5, 5, 5]) * 22.5
    print(f"  {label:16s} {(time.time() - t0) / steps:5.2f} s/step  mean h {st['h'].mean():6.1f} max {st['h'].max():6.1f}  "
          f"reaches within 5 deg of a grid direction {100 * share:4.1f}% (no preference: 22.2%)  "
          f"density by angle from nearest grid direction 0..22.5 deg: {np.round(hist, 2)}  n={ang.size}", flush=True)
    out[label] = st["h"]
np.savez_compressed("direction.npz", **{k.replace(" ", "_").replace(",", "").replace("=", ""): v for k, v in out.items()})
