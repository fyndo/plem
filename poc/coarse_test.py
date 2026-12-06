"""Does a geometric coarse-grid correction speed up the window sweeps?

One timestep's erosion update, flow directions frozen, is a linear system.
Window sweeps are block-Jacobi on it. Between sweeps we optionally add a
coarse-grid correction: restrict the residual to blocks of c x c cells, solve
the coarse (Galerkin) system exactly, interpolate the correction back.
Error is measured against the exact answer from the edge-summary solve.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from lem import (step_lakes, exact_area, global_fill, receivers, windows,
                 erode_lake_region, solve_by_summaries)
from run_lakes import BASE, n, noise

TOL = 0.2


def system(h, w, A, ri, rj, rd, p):
    """Sparse M and rhs with M h1 = rhs for the frozen-graph erosion step."""
    ii, jj = np.indices(h.shape)
    idx = ii * n + jj
    inner = np.zeros(h.shape, bool); inner[1:-1, 1:-1] = True
    f = p["K"] * A ** p["m"] * p["dt"] / rd
    up = h + p["U"] * p["dt"]
    wet = w > h
    rwet = (w > h)[ri, rj]
    pit = (ri == ii) & (rj == jj)
    const = ~inner | wet | pit
    rhs = np.where(const, np.where(inner, up, h), up / (1 + f))
    rhs = np.where(inner & ~const & rwet, (up + f * w[ri, rj]) / (1 + f), rhs)
    link = inner & ~const & ~rwet
    beta = (f / (1 + f))[link]
    M = sp.eye(n * n, format="csr") - sp.csr_matrix(
        (beta, (idx[link], (ri * n + rj)[link])), shape=(n * n, n * n))
    return M.tocsr(), rhs.ravel()


def prolong(c, kind):
    """Interpolation from c x c blocks to cells: piecewise constant or bilinear."""
    nc = -(-n // c)
    i = np.arange(n)
    if kind == "const":
        P1 = sp.csr_matrix((np.ones(n), (i, i // c)), shape=(n, nc))
    else:
        u = np.clip((i + 0.5) / c - 0.5, 0, nc - 1)
        lo = np.minimum(u.astype(int), nc - 2)
        t = u - lo
        P1 = sp.csr_matrix((np.r_[1 - t, t], (np.r_[i, i], np.r_[lo, lo + 1])), shape=(n, nc))
    return sp.kron(P1, P1, format="csr")


def experiment(tag, h, U):
    p = dict(BASE, U=U, tol=TOL)
    w = global_fill(h)
    ri, rj, rd = receivers(w, p["dx"])
    whole = [(1, n - 1, 1, n - 1)]
    exact, A, _ = solve_by_summaries(h, w, p, whole)
    M, rhs = system(h, w, A, ri, rj, rd, p)
    assert np.abs(M @ exact.ravel() - rhs).max() < 1e-6
    print(f"\n{tag}: error (m) against the exact step after each window sweep, 64-cell windows; "
          f"largest change this step {np.abs(exact - h).max():.0f} m")
    variants = [("window sweeps only", None, None)]
    for c in (4, 8, 16, 32):
        variants.append((f"+ coarse {c}x{c}, constant", c, "const"))
    for c in (8, 16):
        variants.append((f"+ coarse {c}x{c}, bilinear", c, "bilin"))
    print(f"{'variant':30s} " + " ".join(f"{k:>7d}" for k in (1, 2, 3, 4, 6, 8, 12, 16)) + "   sweeps to 0.2 m")
    regs = windows(n, 64, 0)
    for label, c, kind in variants:
        if c:
            P = prolong(c, kind)
            lu = spl.splu((P.T @ M @ P).tocsc())
        hg, errs = h.copy(), []
        for s in range(40):
            h1, chg = hg.copy(), np.zeros((n, n), bool)
            for r in regs:
                erode_lake_region(h, hg, w, A, ri, rj, rd, h1, chg, *r,
                                  p["U"], p["K"], p["m"], p["dt"], 0.0)
            hg = h1
            errs.append(np.abs(hg - exact).max())
            if c:
                res = rhs - M @ hg.ravel()
                hg = hg + (P @ lu.solve(P.T @ res)).reshape(n, n)
        done = next((k + 1 for k, e in enumerate(errs) if e < TOL), None)
        print(f"{label:30s} " + " ".join(f"{errs[k - 1]:7.2f}" for k in (1, 2, 3, 4, 6, 8, 12, 16))
              + f"   {done if done else '>40'}")


if __name__ == "__main__":
    U0 = np.full((n, n), 1e-3)
    # a landscape still growing: 60 steps from noise
    h, A, dh, w = noise(), None, None, None
    A = exact_area(h, BASE["dx"]); dh = np.zeros_like(h)
    for k in range(60):
        h, A, dh, w, _ = step_lakes(h, A, dh, w, dict(BASE, U=U0))
    experiment("growing landscape (step 60 from noise)", h, U0)
    experiment("near steady state (step 500)", np.load("lk_A_ref.npz")["h"], U0)
    Ub = U0.copy(); Ub[150:190, :] = 2e-2
    experiment("ridge switched on over the steady landscape", np.load("lk_B_ref.npz")["h10"], Ub)
