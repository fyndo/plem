"""Explicit erosion with a time interval per cell, run tile by tile with no exchange during the step.

Each cell fires every dt/n (n a power of two, large enough for its own stability limit) and reads only its
downstream neighbour.  A tile also steps a copy of the river below each of its exits (a tail).  Where a tail
stops short, the cell below it follows a fraction of the coarser level's predicted change, ramped over the step.
Incision only: a cell lower than its downstream neighbour is not raised.
"""
import numpy as np
import numba as nb
from lem_iter import DD, DY, DX


def prep(S, P):
    """Flat receiver, interval count and erosion coefficient per cell, from the level's settled flow."""
    Wt = S.Wt
    ny, nx = S.h.shape
    k = Wt.argmax(0)
    has = (Wt.sum(0) > 0) & S.land
    ii, jj = np.mgrid[0:ny, 0:nx]
    rcv = np.where(has, (ii + DY[k]) * nx + jj + DX[k], -1).ravel()
    co = np.where(has, P["K"] * S.A ** P["m"] / (S.dx * DD[k]), 0.0).ravel()
    n = (2 ** np.ceil(np.log2(np.maximum(co * P["dt"], 1.0)))).astype(np.int64)
    return rcv, n, co


@nb.njit(cache=True)
def tick(lh, lrcv, ln, lU, lco, hb0, hbd, lfl, dt):
    m, nmax = lh.size, ln.max()
    tmp = np.empty(m)
    for t in range(nmax):
        for i in range(m):
            if t % (nmax // ln[i]) == 0:
                r = lrcv[i]
                hd = lh[r] if r >= 0 else hb0[i] + hbd[i] * (t / nmax)
                e = lco[i] * (lh[i] - hd)
                if e < 0.0:
                    e = 0.0
                up = lh[i] + lU[i] * (dt / ln[i])
                tmp[i] = max(up - e * (dt / ln[i]), min(lfl[i], up))     # erosion may not take a cell below its floor
            else:
                tmp[i] = lh[i]
        for i in range(m):
            lh[i] = tmp[i]


@nb.njit(cache=True)
def erode(h, land, rcv, n, U, co, dC, fl, Ny, Nx, N, cap, frac, dt, out):
    """N <= 0: whole world as one piece.  Tails run as far as the signal can travel in one step, or cap cells if that is shorter (cap < 0: no cap).
    Returns (cells stepped including tails, longest tail)."""
    loc = np.full(h.size, -1, np.int64)
    buf = np.empty(max(N, 1) ** 2 * 400 if N > 0 else h.size, np.int64)
    total, longest = 0, 0
    big = n.max()
    path = np.empty(100000, np.int64)
    ty_step = N if N > 0 else Ny
    tx_step = N if N > 0 else Nx
    for ty in range(1, Ny - 1, ty_step):
        for tx in range(1, Nx - 1, tx_step):
            m = 0
            for i in range(ty, min(ty + ty_step, Ny - 1)):
                for j in range(tx, min(tx + tx_step, Nx - 1)):
                    c = i * Nx + j
                    if land[c]:
                        buf[m] = c; loc[c] = m; m += 1
            nt = m
            if nt == 0:                                # ocean-only tile
                continue
            for q in range(nt):
                cur, steps = buf[q], 0
                Ix = big // n[cur]
                while True:
                    r = rcv[cur]
                    if r < 0 or not land[r] or m >= buf.size or steps >= path.size:
                        break
                    if 0 <= loc[r] < nt:               # the river came back into this tile
                        break
                    if cap >= 0 and steps >= cap:
                        break
                    if steps > 0:
                        # when would a wrong value at the far end first reach this exit?  (in ticks of dt/big)
                        T = path[steps - 1]
                        for j in range(steps - 2, -1, -1):
                            T = (T // path[j] + 1) * path[j]
                        if (T // Ix + 1) * Ix >= big:   # not before the step ends: tail is long enough
                            break
                    if loc[r] < 0:                     # not already part of another exit's tail
                        buf[m] = r; loc[r] = m; m += 1
                    path[steps] = big // n[r]
                    steps += 1; cur = r
                longest = max(longest, steps)
            lh, lrcv, ln = np.empty(m), np.empty(m, np.int64), np.empty(m, np.int64)
            lU, lco, hb0, hbd, lfl = np.empty(m), np.empty(m), np.zeros(m), np.zeros(m), np.empty(m)
            for q in range(m):
                c = buf[q]; r = rcv[c]
                lh[q], ln[q], lU[q], lco[q], lfl[q] = h[c], n[c], U[c], co[c], fl[c]
                if r >= 0 and loc[r] >= 0:
                    lrcv[q] = loc[r]
                else:
                    lrcv[q] = -1
                    hb0[q] = h[r] if r >= 0 else h[c]
                    hbd[q] = frac * dC[r] if (r >= 0 and land[r]) else 0.0
            tick(lh, lrcv, ln, lU, lco, hb0, hbd, lfl, dt)
            for q in range(nt):
                out[buf[q]] = lh[q]
            for q in range(m):
                loc[buf[q]] = -1
            total += m
    return total, longest


def run(S, P, N=0, cap=-1, frac=0.0, dC=None, floor=None):
    rcv, n, co = prep(S, P)
    out = S.h.ravel().copy()
    z = np.zeros(S.h.size) if dC is None else dC.ravel()
    ny, nx = S.h.shape
    fl = np.full(S.h.size, -1e30) if floor is None else floor.ravel()
    info = erode(S.h.ravel(), S.land.ravel(), rcv, n, S.U.ravel(), co, z, fl, ny, nx, N, cap, frac, P["dt"], out)
    return out.reshape(S.h.shape), info, n
