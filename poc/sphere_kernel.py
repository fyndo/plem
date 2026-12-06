"""Tile kernel for the cubed sphere: lem_iter.solve with per-cell area (ar) and spacing (dl).  Generated."""
import heapq
import numpy as np
import numba as nb
from lem_iter import DY, DX, DD, CL, INF


@nb.njit(cache=True)
def solve(h, U, kind, w0, Wt0, A0, hn0, w, Wt, A, hn, y0, y1, x0, x1, K, m, dt, eps, mfd, pexp, Qin, ar, dl):
    """Solve interior rows y0..y1-1, cols x0..x1-1 given ring values (the *0 arrays)."""
    ny, nx = y1 - y0, x1 - x0
    Hh, Ww = ny + 2, nx + 2
    n = Hh * Ww
    lw = np.full(n, INF)
    lh = np.zeros(n)
    ldl = np.ones(n)
    lar = np.ones(n)
    lk = np.full(n, 2, np.int64)
    fixed = np.ones(n, np.bool_)
    heap = [(INF * 10, -1)]
    for i in range(Hh):
        for j in range(Ww):
            Y, X, c = y0 - 1 + i, x0 - 1 + j, i * Ww + j
            lk[c] = kind[Y, X]
            lh[c] = h[Y, X]
            ldl[c] = dl[Y, X]
            lar[c] = ar[Y, X]
            ring = i == 0 or i == Hh - 1 or j == 0 or j == Ww - 1
            if lk[c] == 2:
                continue
            if lk[c] == 1:
                lw[c] = h[Y, X]
            elif ring:
                lw[c] = w0[Y, X]
            else:
                fixed[c] = False
                continue
            if lw[c] < INF:
                heapq.heappush(heap, (lw[c], c))
    # water surface: w = max(h, lowest neighbour + tilt)
    while True:
        v, c = heapq.heappop(heap)
        if c < 0:
            break
        if v > lw[c]:
            continue
        i, j = c // Ww, c % Ww
        for k in range(8):
            a, b = i + DY[k], j + DX[k]
            if a < 1 or a > Hh - 2 or b < 1 or b > Ww - 2:
                continue
            d = a * Ww + b
            if fixed[d]:
                continue
            cand = max(lh[d], v + eps * ldl[d] * DD[k])
            if cand < lw[d]:
                lw[d] = cand
                heapq.heappush(heap, (cand, d))
    cells = np.empty(ny * nx, np.int64)
    nc = 0
    for i in range(1, Hh - 1):
        for j in range(1, Ww - 1):
            c = i * Ww + j
            if not fixed[c]:
                if lw[c] < INF:
                    cells[nc] = c
                    nc += 1
                else:                      # not reached yet: leave untouched this pass
                    Y, X = y0 - 1 + i, x0 - 1 + j
                    w[Y, X] = INF
                    A[Y, X] = ar[Y, X]
                    hn[Y, X] = h[Y, X]
                    for k in range(8):
                        Wt[k, Y, X] = 0.0
    cells = cells[:nc]
    order = cells[np.argsort(lw[cells])]
    # flow shares
    lwt = np.zeros((n, 8))
    for q in range(nc):
        c = order[q]
        i, j = c // Ww, c % Ww
        tot, best, bk = 0.0, 0.0, -1
        for k in range(8):
            d = (i + DY[k]) * Ww + j + DX[k]
            if lk[d] == 2 or lw[d] >= lw[c]:
                continue
            s = (lw[c] - lw[d]) / (ldl[c] * DD[k])
            if mfd:
                lwt[c, k] = CL[k] * s ** pexp
                tot += lwt[c, k]
            elif s > best:
                best, bk = s, k
        if mfd:
            if tot > 0:
                for k in range(8):
                    lwt[c, k] /= tot
        elif bk >= 0:
            lwt[c, bk] = 1.0
    # drainage area: own cells plus what the ring cells send in
    la = np.zeros(n)
    for q in range(nc):
        c = order[q]
        la[c] = lar[c] + Qin[y0 - 1 + c // Ww, x0 - 1 + c % Ww]       # inflow handed down from the coarser level
    for i in range(Hh):
        for j in range(Ww):
            if not (i == 0 or i == Hh - 1 or j == 0 or j == Ww - 1):
                continue
            c = i * Ww + j
            if lk[c] != 0:
                continue
            Y, X = y0 - 1 + i, x0 - 1 + j
            for k in range(8):
                a, b = i + DY[k], j + DX[k]
                if a < 1 or a > Hh - 2 or b < 1 or b > Ww - 2:
                    continue
                d = a * Ww + b
                if not fixed[d] and lw[d] < INF and Wt0[k, Y, X] > 0:
                    la[d] += A0[Y, X] * Wt0[k, Y, X]
    for q in range(nc - 1, -1, -1):
        c = order[q]
        i, j = c // Ww, c % Ww
        for k in range(8):
            if lwt[c, k] > 0:
                d = (i + DY[k]) * Ww + j + DX[k]
                if not fixed[d]:
                    la[d] += la[c] * lwt[c, k]
    # erosion, lowest first; ring cells use their latest estimate
    lhn = lh.copy()
    for i in range(Hh):
        for j in range(Ww):
            c = i * Ww + j
            if lk[c] == 0 and fixed[c]:
                lhn[c] = hn0[y0 - 1 + i, x0 - 1 + j]
    for q in range(nc):
        c = order[q]
        i, j = c // Ww, c % Ww
        Y, X = y0 - 1 + i, x0 - 1 + j
        num, den = lh[c] + U[Y, X] * dt, 1.0
        g = K * la[c] ** m * dt / ldl[c]
        for k in range(8):
            if lwt[c, k] > 0:
                f = g * lwt[c, k] / DD[k]
                num += f * lhn[(i + DY[k]) * Ww + j + DX[k]]
                den += f
        lhn[c] = num / den
        w[Y, X] = lw[c]
        A[Y, X] = la[c]
        hn[Y, X] = lhn[c]
        for k in range(8):
            Wt[k, Y, X] = lwt[c, k]


