"""Is the edge-summary solve identical to the single-domain step?"""
import numpy as np
from lem import step_lakes, exact_area, global_fill
from run_lakes import BASE, n, noise

def check(tag, h, U, steps, N):
    p = dict(BASE, U=U, tol=0.2)
    A = exact_area(h, p["dx"]); dh = np.zeros_like(h); w = None
    worst_h = worst_A = 0.0
    for k in range(steps):
        href, Aref, _, _, _ = step_lakes(h, A, dh, w, p)                 # single domain, same input
        h1, A1, dh1, w1, cost = step_lakes(h, A, dh, w, p, N=N, phase=k, summaries=True)
        worst_h = max(worst_h, np.abs(h1 - href).max())
        worst_A = max(worst_A, (np.abs(A1 - Aref) / Aref.clip(1)).max())
        h, A, dh, w = h1, A1, dh1, w1
    print(f"{tag:34s} N={N:<3d} {steps} steps: max |h - single domain| {worst_h:.1e} m, "
          f"max relative area error {worst_A:.1e}, edge cells in linking solve {100 * (cost[5] - 1):.1f}% of grid")

U0 = np.full((n, n), 1e-3)
for N in (64, 16):
    check("from noise (flats, many lakes)", noise(), U0, 30, N)
h = np.load("lk_A_ref.npz")["h"]
Ub = U0.copy(); Ub[150:190, :] = 2e-2
for N in (64, 16):
    check("evolved landscape + rising ridge", h, Ub, 30, N)
