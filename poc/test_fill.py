"""Does the windowed fill reach the same water surface as one global fill?"""
import time
import numpy as np
from lem import fill, global_fill, windows

n = 514
rng = np.random.default_rng(1)
ii, jj = np.indices((n, n))


def bumpy(scale):
    """Smooth random terrain with many closed basins of mixed size."""
    h = np.zeros((n, n))
    for L, a in ((128, 300), (48, 120), (16, 40), (4, 8)):
        c = rng.random((n // L + 3, n // L + 3))
        x, y = ii / L, jj / L
        x0, y0 = x.astype(int), y.astype(int)
        fx, fy = x - x0, y - y0
        h += a * ((1 - fx) * (1 - fy) * c[x0, y0] + fx * (1 - fy) * c[x0 + 1, y0]
                  + (1 - fx) * fy * c[x0, y0 + 1] + fx * fy * c[x0 + 1, y0 + 1])
    h *= scale
    h[0, :] = h[-1, :] = h[:, 0] = h[:, -1] = 0.0
    return h


h = bumpy(1.0)
t = time.time(); wg = global_fill(h); tg = time.time() - t
depth = wg - h
print(f"terrain: {int((depth > 1).sum())} lake cells ({100 * (depth > 1).mean():.0f}% of grid), "
      f"deepest {depth.max():.0f} m; global fill {tg:.2f}s")
inner = np.zeros((n, n), bool); inner[1:-1, 1:-1] = True
print(f"{'case':46s} {'sweeps':>6s} {'fills/window':>12s} {'max error (m)':>13s}")
for N in (64, 32, 16):
    regs = windows(n, N, 0)
    for label, guess, cap in (("start exact", wg, 5000),
                              ("start: everything 2 m too high", np.where(inner, wg + 2, wg), 5000),
                              ("start: everything 20 m too high", np.where(inner, wg + 20, wg), 5000),
                              ("start: above the highest ground", np.where(inner, h.max() + 1, wg), 5000),
                              ("start: lakes 20 m too low (capped at 300)", np.maximum(h, wg - 20), 300)):
        w, s, work = fill(h, guess, regs, 1e-3, max_sweeps=cap)
        print(f"N={N:<3d} {label:41s} {s:6d} {work / len(regs):12.1f} {np.abs(w - wg).max():13.2e}")
