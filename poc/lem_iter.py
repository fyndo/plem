"""Tiles solved locally and iterated against their neighbours.

No tile summaries, no master, no global ordering.  A tile reads a one-cell
ring of its neighbours' latest values (water surface, flow shares, drainage
area, new height), solves its own cells with any routing it likes, and writes
its interior back.  Passes alternate between two tile layouts offset by half a
tile.  A coarse copy of the whole domain can supply the first guess of dh.

Arrays are padded by one cell.  kind: 0 land, 1 sea (fixed), 2 void (no cell).
"""
import heapq
import numpy as np
import numba as nb

DY = np.array([-1, -1, -1, 0, 0, 1, 1, 1])
DX = np.array([-1, 0, 1, -1, 1, -1, 0, 1])
DD = np.sqrt(DY ** 2 + DX ** 2).astype(np.float64)
CL = np.where(DD > 1, 0.354, 0.5)
INF = 1e30


@nb.njit(cache=True)
def solve(h, U, kind, w0, Wt0, A0, hn0, w, Wt, A, hn, y0, y1, x0, x1, dx, K, m, dt, eps, mfd, pexp, Qin):
    """Solve interior rows y0..y1-1, cols x0..x1-1 given ring values (the *0 arrays)."""
    ny, nx = y1 - y0, x1 - x0
    Hh, Ww = ny + 2, nx + 2
    n = Hh * Ww
    lw = np.full(n, INF)
    lh = np.zeros(n)
    lk = np.full(n, 2, np.int64)
    fixed = np.ones(n, np.bool_)
    heap = [(INF * 10, -1)]
    for i in range(Hh):
        for j in range(Ww):
            Y, X, c = y0 - 1 + i, x0 - 1 + j, i * Ww + j
            lk[c] = kind[Y, X]
            lh[c] = h[Y, X]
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
            cand = max(lh[d], v + eps * dx * DD[k])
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
                    A[Y, X] = dx * dx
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
            s = (lw[c] - lw[d]) / (dx * DD[k])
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
        la[c] = dx * dx + Qin[y0 - 1 + c // Ww, x0 - 1 + c % Ww]       # inflow handed down from the coarser level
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
        g = K * la[c] ** m * dt / dx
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


@nb.njit(cache=True)
def diffuse(h, kind, Dc, dx, dt, nsub):
    ny, nx = h.shape
    for _ in range(nsub):
        o = h.copy()
        for i in range(1, ny - 1):
            for j in range(1, nx - 1):
                if kind[i, j] != 0:
                    continue
                s = 0.0
                for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if kind[a, b] != 2:
                        s += o[a, b] - o[i, j]
                h[i, j] = o[i, j] + Dc * dt / nsub / (dx * dx) * s


class State:
    def __init__(self, h, U, kind, dx):
        self.h, self.U, self.kind, self.dx = h.copy(), U, kind, dx
        self.land = kind == 0
        self.h[kind == 1] = np.minimum(self.h[kind == 1], 0.0)
        s = h.shape
        self.w = np.where(self.land, INF, self.h)
        self.Wt = np.zeros((8,) + s)
        self.A = np.where(self.land, dx * dx, 0.0)
        self.hn = self.h.copy()
        self.dh = np.zeros(s)             # last step's change from erosion
        self.rise = None                  # terrain rise since the water surface was last solved
        self.dhc = None                   # last step's coarse change, spread onto this grid

    def copy(self):
        c = State(self.h, self.U, self.kind, self.dx)
        for k in ("w", "Wt", "A", "hn", "dh"):
            setattr(c, k, getattr(self, k).copy())
        c.rise, c.dhc = self.rise, None if self.dhc is None else self.dhc.copy()
        return c


def windows(shape, N, off):
    ny, nx = shape[0] - 2, shape[1] - 2
    ys = sorted(set([1] + list(range(1 + off, ny + 1, N)) + [ny + 1])) if off else list(range(1, ny + 1, N)) + [ny + 1]
    xs = sorted(set([1] + list(range(1 + off, nx + 1, N)) + [nx + 1])) if off else list(range(1, nx + 1, N)) + [nx + 1]
    return [(ys[a], ys[a + 1], xs[b], xs[b + 1]) for a in range(len(ys) - 1) for b in range(len(xs) - 1)]


def _args(P):
    return P["K"], P["m"], P["dt"], P["eps"], P.get("mfd", False), P.get("p", 1.0)


def exact(S, P):
    """The whole domain as one window: the conventional global solve, for comparison only."""
    s = S.h.shape
    w, Wt, A, hn = S.w.copy(), np.zeros_like(S.Wt), S.A.copy(), S.h.copy()
    solve(S.h, S.U, S.kind, S.w, S.Wt, S.A, S.hn, w, Wt, A, hn, 1, s[0] - 1, 1, s[1] - 1, S.dx, *_args(P), np.zeros(s))
    return w, Wt, A, hn


def coarsen(S, c):
    ny, nx = S.h.shape[0] - 2, S.h.shape[1] - 2
    blk = lambda a: a[1:-1, 1:-1].reshape(ny // c, c, nx // c, c)
    land = blk(S.land).any(axis=(1, 3))
    sea = blk(S.kind == 1).any(axis=(1, 3)) & ~land
    hmin = blk(np.where(S.land, S.h, INF)).min(axis=(1, 3))          # valley floors
    n = blk(S.land).sum(axis=(1, 3)).clip(1)
    Um = blk(np.where(S.land, S.U, 0.0)).sum(axis=(1, 3)) / n
    pad = lambda a, v: np.pad(a, 1, constant_values=v)
    kind = pad(np.where(land, 0, np.where(sea, 1, 2)), 2)
    # coarse sea/void border copies the fine one
    fk = S.kind
    kind[0, 1:-1] = fk[0, 1:-1].reshape(-1, c).min(1); kind[-1, 1:-1] = fk[-1, 1:-1].reshape(-1, c).min(1)
    kind[1:-1, 0] = fk[1:-1, 0].reshape(-1, c).min(1); kind[1:-1, -1] = fk[1:-1, -1].reshape(-1, c).min(1)
    return State(pad(np.where(land, hmin, 0.0), 0.0), pad(Um, 0.0), kind, S.dx * c)


def coarse_dh(S, P, c):
    C = coarsen(S, c)
    _, _, _, hn = exact(C, P)
    d = np.where(C.land, hn - C.h, 0.0)[1:-1, 1:-1]
    return np.pad(np.kron(d, np.ones((c, c))), 1) * S.land


def begin(S, P, guess="warm", coarse=8):
    """First guesses for this step.  guess: cold | warm | coarse | both"""
    if guess == "cold" or S.rise is None:
        S.w = np.where(S.land, INF, S.h)
        S.Wt[:] = 0
        S.A = np.where(S.land, S.dx ** 2, 0.0)
        S.hn = S.h.copy()
        if guess in ("coarse", "both"):
            S.dhc = coarse_dh(S, P, coarse)
            S.hn = S.h + S.dhc
        return
    S.w = np.where(S.land, np.maximum(S.h, S.w + S.rise), S.h)          # from above
    if guess == "warm":
        S.hn = S.h + S.dh
    else:
        d = coarse_dh(S, P, coarse)
        S.hn = S.h + (d if guess == "coarse" or S.dhc is None else S.dh + d - S.dhc)
        S.dhc = d


def one_pass(S, P, N, off):
    w0, Wt0, A0, hn0 = S.w.copy(), S.Wt.copy(), S.A.copy(), S.hn.copy()     # every tile reads the same snapshot
    Z = np.zeros(S.h.shape)
    for (y0, y1, x0, x1) in windows(S.h.shape, N, off):
        solve(S.h, S.U, S.kind, w0, Wt0, A0, hn0, S.w, S.Wt, S.A, S.hn, y0, y1, x0, x1, S.dx, *_args(P), Z)


def finish(S, P):
    """Accept the current dh, then smooth."""
    old = S.h.copy()
    S.dh = np.where(S.land, S.hn - S.h, 0.0)
    S.h = np.where(S.land, S.hn, S.h)
    Dc = max(P["D"], P["K"] * (P["hl"] * S.dx) ** (2 * P["m"] + 1)) if P.get("hl") else P["D"]
    nsub = int(np.ceil(4 * Dc * P["dt"] / S.dx ** 2 / 0.5))
    diffuse(S.h, S.kind, Dc, S.dx, P["dt"], max(nsub, 1))
    S.rise = max(float((S.h - old)[S.land].max()), 0.0)


def step_exact(S, P):
    S.w, S.Wt, S.A, S.hn = exact(S, P)
    finish(S, P)


def step_tiles(S, P, N, passes, guess="warm", shift=True, coarse=8):
    begin(S, P, guess, coarse)
    for k in range(passes):
        one_pass(S, P, N, (N // 2) if (shift and k % 2) else 0)
    finish(S, P)
