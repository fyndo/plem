"""Flow handed down through levels; erosion on the finest level only.

Each step: the coarsest level (whole domain, one grid) routes flow.  Each finer
level takes its tiles' first inflows from where the coarser flow crosses tile
edges, then its tiles trade outflows with their neighbours until the inflows
stop changing.  The finest level erodes.  Coarser terrains are then rebuilt from
the finer ones (2x2 blocks: lowest point or average).
"""
import numpy as np
import numba as nb
from lem_iter import State, solve, exact, finish, windows, _args, DY, DX, INF


def coarsen2(S, mode):
    ny, nx = S.h.shape[0] - 2, S.h.shape[1] - 2
    blk = lambda a: a[1:-1, 1:-1].reshape(ny // 2, 2, nx // 2, 2)
    land = blk(S.land).any(axis=(1, 3))
    sea = blk(S.kind == 1).any(axis=(1, 3)) & ~land
    if mode == "min":
        hc = blk(np.where(S.land, S.h, INF)).min(axis=(1, 3))
    else:
        hc = blk(np.where(S.land, S.h, 0.0)).sum(axis=(1, 3)) / blk(S.land).sum(axis=(1, 3)).clip(1)
    kind = np.pad(np.where(land, 0, np.where(sea, 1, 2)), 1, constant_values=2)
    fk = S.kind
    kind[0, 1:-1] = fk[0, 1:-1].reshape(-1, 2).min(1); kind[-1, 1:-1] = fk[-1, 1:-1].reshape(-1, 2).min(1)
    kind[1:-1, 0] = fk[1:-1, 0].reshape(-1, 2).min(1); kind[1:-1, -1] = fk[1:-1, -1].reshape(-1, 2).min(1)
    return np.pad(np.where(land, hc, 0.0), 1), kind


def build(S, nlev, mode):
    lv = [S]
    for _ in range(nlev):
        h, kind = coarsen2(lv[-1], mode)
        lv.append(State(h, np.zeros_like(h), kind, lv[-1].dx * 2))
    return lv


def rebuild(lv, mode):
    for a in range(1, len(lv)):
        h, _ = coarsen2(lv[a - 1], mode)
        lv[a].rise = max(float((h - lv[a].h)[lv[a].land].max()), 0.0)
        lv[a].h = h


@nb.njit(cache=True)
def handdown(pA, pWt, pk, pw, fh, fk, half, split, Q):
    """Coarse flow crossing a fine tile edge becomes inflow on the fine cells just inside."""
    lost = 0.0
    for I in range(1, pA.shape[0] - 1):
        for J in range(1, pA.shape[1] - 1):
            if pk[I, J] != 0 or pw[I, J] >= INF:
                continue
            for k in range(8):
                wt = pWt[k, I, J]
                if wt <= 0:
                    continue
                I2, J2 = I + DY[k], J + DX[k]
                if pk[I2, J2] != 0:
                    continue
                if (I - 1) // half == (I2 - 1) // half and (J - 1) // half == (J2 - 1) // half:
                    continue
                F = pA[I, J] * wt
                r0, c0 = 2 * (I2 - 1) + 1, 2 * (J2 - 1) + 1
                ra, rb = (r0, r0) if DY[k] == 1 else ((r0 + 1, r0 + 1) if DY[k] == -1 else (r0, r0 + 1))
                ca, cb = (c0, c0) if DX[k] == 1 else ((c0 + 1, c0 + 1) if DX[k] == -1 else (c0, c0 + 1))
                n, by, bx, bh = 0, -1, -1, INF
                for r in range(ra, rb + 1):
                    for c in range(ca, cb + 1):
                        if fk[r, c] == 0:
                            n += 1
                            if fh[r, c] < bh:
                                by, bx, bh = r, c, fh[r, c]
                if n == 0:
                    lost += F
                elif split:
                    for r in range(ra, rb + 1):
                        for c in range(ca, cb + 1):
                            if fk[r, c] == 0:
                                Q[r, c] += F / n
                else:
                    Q[by, bx] += F
    return lost


def settle(S, P, N, Q, flow_passes=4, fill_cap=60, wtol=1e-6, hring=None):
    """One level.  First the water surface alone: every tile fills to its outlets, edge levels go to the
    neighbours, repeat until no level changes.  Then flow: first pass takes inflows from the coarser level,
    later passes take them from the neighbours' outflows.  (A real fill pass would skip the flow arithmetic.)"""
    S.w = np.where(S.land, INF if S.rise is None else np.maximum(S.h, S.w + S.rise), S.h)      # start from above
    Z, ZW, wins = np.zeros(S.h.shape), np.zeros_like(S.Wt), windows(S.h.shape, N, 0)
    fills = fill_cap
    for k in range(fill_cap):
        w0 = S.w.copy()
        for (y0, y1, x0, x1) in wins:
            solve(S.h, S.U, S.kind, w0, ZW, Z, S.h, S.w, S.Wt, S.A, S.hn, y0, y1, x0, x1, S.dx, *_args(P), Z)
        d = np.abs(np.where(S.w >= INF, 0.0, S.w) - np.where(w0 >= INF, 0.0, w0))
        if ((S.w < INF) == (w0 < INF)).all() and d.max() <= wtol:
            fills = k + 1
            break
    hring = S.h if hring is None else hring            # what a tile assumes for its neighbours' new edge heights
    for k in range(flow_passes):
        w0, A0 = S.w.copy(), S.A.copy()
        Wt0 = S.Wt.copy() if k else ZW
        for (y0, y1, x0, x1) in wins:
            solve(S.h, S.U, S.kind, w0, Wt0, A0, hring, S.w, S.Wt, S.A, S.hn, y0, y1, x0, x1, S.dx, *_args(P), Q if k == 0 else Z)
    return fills


def erode_more(S, P, N, extra, shift=False):
    """Extra erosion passes: tiles see their neighbours' new edge heights.
    shift: alternate passes use tiles offset by half a tile."""
    Z = np.zeros(S.h.shape)
    for k in range(extra):
        wins = windows(S.h.shape, N, N // 2 if (shift and k % 2 == 0) else 0)
        w0, Wt0, A0, hn0 = S.w.copy(), S.Wt.copy(), S.A.copy(), S.hn.copy()
        for (y0, y1, x0, x1) in wins:
            solve(S.h, S.U, S.kind, w0, Wt0, A0, hn0, S.w, S.Wt, S.A, S.hn, y0, y1, x0, x1, S.dx, *_args(P), Z)


def flow(lv, P, N, split=False, flow_passes=4, hand=True, carry=False):
    top = lv[-1]
    top.w, top.Wt, top.A, _ = exact(top, P)
    fills = []
    for a in range(len(lv) - 2, -1, -1):
        S, C = lv[a], lv[a + 1]
        Q = np.zeros(S.h.shape)
        if hand:
            handdown(C.A, C.Wt, C.kind, C.w, S.h, S.kind, N // 2, split, Q)
        fills.append(settle(S, P, N, Q, flow_passes, hring=(S.h + S.dh) if (carry and a == 0) else None))
    return fills


def step(lv, P, N, mode="min", extra=0, split=False, flow_passes=4, shift=False, carry=False):
    fills = flow(lv, P, N, split, flow_passes, True, carry)
    erode_more(lv[0], P, N, extra, shift)
    finish(lv[0], P)
    rebuild(lv, mode)
    return fills
