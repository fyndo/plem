"""Whole planet on a cubed sphere: flow handed down through levels, explicit erosion in independent tiles.

Six faces of n x n cells, each face stored with a one-cell border that mirrors the neighbouring faces.
Per timestep:
  flow     coarsest level (6 x 32 x 32) settles alone; each finer level takes its tiles' first inflows from
           the coarser level, after a fill-only stage, then trades outflows between neighbouring tiles
  erosion  explicit, each cell at its own interval; the coarsest level runs as one piece; each finer level
           runs tile by tile, the cell below each tile exit following the coarser level's predicted change
  smooth   hillslope diffusion on the finest level
  rebuild  each coarser terrain = lowest point of every 2 x 2 block of the finer one
In memory, one process: this tests the method on a real world, not the out-of-core plumbing.
Cell geometry is simplified: each cell has its true area and one spacing (sqrt of area) for all directions.
"""
import heapq
import numpy as np
import numba as nb
from scipy.spatial import cKDTree
from scipy import ndimage
from lem_iter import DY, DX, DD, INF
from sphere_kernel import solve
import lem_explicit as ex

R = 6.371e6
FACES = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, -1, 0), (0, 0, 1)), ((0, 1, 0), (-1, 0, 0), (0, 0, 1)),
         ((0, -1, 0), (1, 0, 0), (0, 0, 1)), ((0, 0, 1), (0, 1, 0), (-1, 0, 0)), ((0, 0, -1), (0, 1, 0), (1, 0, 0))]


def face_xyz(f, s, t):
    c, u, v = [np.array(a, float) for a in FACES[f]]
    p = c + np.tan(s)[..., None] * u + np.tan(t)[..., None] * v
    return p / np.linalg.norm(p, axis=-1, keepdims=True)


class Geo:
    """Cell centres, areas, spacing, and the table that fills each face's border from its neighbours."""

    def __init__(self, n):
        self.n = n
        d = (np.pi / 2) / n
        ang = -np.pi / 4 + (np.arange(n) + 0.5) * d
        t, s = np.meshgrid(ang, ang, indexing="ij")              # row i -> t (along v), column j -> s (along u)
        self.xyz = np.stack([face_xyz(f, s, t) for f in range(6)])
        a, b = np.tan(s), np.tan(t)
        area = R * R * d * d * (1 + a * a) * (1 + b * b) / (1 + a * a + b * b) ** 1.5
        self.ar = np.ones((6, n + 2, n + 2)) * area.mean()
        self.ar[:, 1:-1, 1:-1] = area
        # match the cells along every cube edge by the midpoint of their outer side
        pts, who = [], []
        lo, hi = np.full(n, -np.pi / 4), np.full(n, np.pi / 4)
        for f in range(6):
            for side, (ss, tt) in enumerate(((ang, lo), (ang, hi), (lo, ang), (hi, ang))):     # top row, bottom row, left col, right col
                pts.append(face_xyz(f, ss, tt))
                who += [(f, side, m) for m in range(n)]
        pts, who = np.concatenate(pts), np.array(who)
        dist, nb_ = cKDTree(pts).query(pts, k=2)
        assert dist[:, 1].max() < 1e-9
        me = np.arange(len(pts))
        other = np.where(nb_[:, 0] == me, nb_[:, 1], nb_[:, 0])      # both are at distance 0: take the one that is not this cell
        assert (other != me).all() and (other[other] == me).all()
        mate = who[other]
        assert (mate[:, 0] != who[:, 0]).all()
        inner = lambda side, m: ((1, m + 1), (n, m + 1), (m + 1, 1), (m + 1, n))[side]          # padded position of the edge cell
        outer = lambda side, m: ((0, m + 1), (n + 1, m + 1), (m + 1, 0), (m + 1, n + 1))[side]  # padded position just outside it
        pf, pi, pj, sf, si, sj = [], [], [], [], [], []
        for (f, side, m), (g, gs, gm) in zip(who, mate):
            a_, b_ = outer(side, m)
            c_, d_ = inner(gs, gm)
            pf.append(f); pi.append(a_); pj.append(b_); sf.append(g); si.append(c_); sj.append(d_)
        self.pf, self.pi, self.pj, self.sf, self.si, self.sj = [np.array(v) for v in (pf, pi, pj, sf, si, sj)]
        gid = np.full((6, n + 2, n + 2), -1, np.int64)
        gid[:, 1:-1, 1:-1] = np.arange(6 * n * n).reshape(6, n, n)
        gid[self.pf, self.pi, self.pj] = gid[self.sf, self.si, self.sj]
        self.gid = gid
        # a border cell stores its flow shares in its own face's directions: translate them into ours
        rot = np.full((self.pf.size, 8), -1, np.int64)
        for k in range(8):
            ti, tj = self.pi + DY[k], self.pj + DX[k]
            ok = (ti >= 1) & (ti <= n) & (tj >= 1) & (tj <= n)
            tgt = np.where(ok, gid[self.pf, ti.clip(0, n + 1), tj.clip(0, n + 1)], -2)
            for k2 in range(8):
                hit = ok & (gid[self.sf, self.si + DY[k2], self.sj + DX[k2]] == tgt)
                rot[hit, k] = k2
        self.rot = rot
        self.fill(self.ar)
        self.dl = np.sqrt(self.ar)

    def fill(self, a):
        a[self.pf, self.pi, self.pj] = a[self.sf, self.si, self.sj]

    def fill_shares(self, Wt):
        for k in range(8):
            r = self.rot[:, k]
            Wt[self.pf, k, self.pi, self.pj] = np.where(r >= 0, Wt[self.sf, r.clip(0), self.si, self.sj], 0.0)

    def latlon(self):
        return np.rad2deg(np.arcsin(self.xyz[..., 2])), np.rad2deg(np.arctan2(self.xyz[..., 1], self.xyz[..., 0]))


class Level:
    def __init__(self, n):
        self.n, self.g = n, Geo(n)
        s = (6, n + 2, n + 2)
        self.h, self.U, self.w, self.A, self.hn = [np.zeros(s) for _ in range(5)]
        self.kind = np.full(s, 2, np.int64)
        self.Wt = np.zeros((6, 8, n + 2, n + 2), np.float32)
        self.rise = None

    def set_terrain(self, h, land):
        """h, land: (6, n, n).  Sea is held at 0."""
        self.kind[:, 1:-1, 1:-1] = np.where(land, 0, 1)
        self.g.fill(self.kind)
        self.h[:, 1:-1, 1:-1] = np.where(land, h, 0.0)
        self.g.fill(self.h)
        self.land = self.kind == 0
        self.own = np.zeros_like(self.land); self.own[:, 1:-1, 1:-1] = self.land[:, 1:-1, 1:-1]

    def inner(self, a):
        return a[..., 1:-1, 1:-1]


def blocks(a):
    f, n, _ = a.shape
    return a.reshape(f, n // 2, 2, n // 2, 2)


def build(n, h, land, U, ntop=32):
    """Levels from finest (n) to coarsest (ntop); coarser terrain = lowest land point of each 2x2 block."""
    lv = [Level(n)]
    lv[0].set_terrain(h, land)
    lv[0].U[:, 1:-1, 1:-1] = np.where(land, U, 0.0)
    while lv[-1].n > ntop:
        F = lv[-1]
        C = Level(F.n // 2)
        fl = F.inner(F.land)
        cl = blocks(fl).any(axis=(2, 4))
        C.set_terrain(blocks(np.where(fl, F.inner(F.h), INF)).min(axis=(2, 4)), cl)
        C.U[:, 1:-1, 1:-1] = blocks(np.where(fl, F.inner(F.U), 0.0)).sum(axis=(2, 4)) / blocks(fl).sum(axis=(2, 4)).clip(1)
        lv.append(C)
    for L in lv:
        L.g.fill(L.U)
    return lv


def rebuild(lv):
    for a in range(1, len(lv)):
        F, C = lv[a - 1], lv[a]
        fl = F.inner(F.land)
        hc = np.where(C.inner(C.land), blocks(np.where(fl, F.inner(F.h), INF)).min(axis=(2, 4)), 0.0)
        C.rise = max(float((hc - C.inner(C.h))[C.inner(C.land)].max()), 0.0)
        C.h[:, 1:-1, 1:-1] = hc
        C.g.fill(C.h)


@nb.njit(cache=True)
def pass_face(h, U, kind, w0, Wt0, A0, hn0, w, Wt, A, hn, N, K, m, dt, eps, Q, ar, dl):
    """One pass over the tiles of one face (tiles with no land are skipped)."""
    n = h.shape[0] - 2
    for y0 in range(1, n + 1, N):
        for x0 in range(1, n + 1, N):
            any_land = False
            for i in range(y0, y0 + N):
                for j in range(x0, x0 + N):
                    if kind[i, j] == 0:
                        any_land = True
                        break
                if any_land:
                    break
            if any_land:
                solve(h, U, kind, w0, Wt0, A0, hn0, w, Wt, A, hn, y0, y0 + N, x0, x0 + N, K, m, dt, eps, False, 1.0, Q, ar, dl)


@nb.njit(cache=True)
def fill_face(h, kind, w0, w, N, eps, dl, act, ch):
    """Fill-only pass over the active tiles of one face: each cell's water level = max(ground, lowest
    neighbour + tilt), given the levels on the tile's ring.  Marks the cells whose level changed."""
    n = h.shape[0] - 2
    Hh = N + 2
    m = Hh * Hh
    lw, lh, ld = np.empty(m), np.empty(m), np.empty(m)
    fixed = np.empty(m, np.bool_)
    done = 0
    for ty in range(n // N):
        for tx in range(n // N):
            if not act[ty, tx]:
                continue
            done += 1
            y0, x0 = 1 + ty * N, 1 + tx * N
            heap = [(INF * 10, -1)]
            for i in range(Hh):
                for j in range(Hh):
                    Y, X, c = y0 - 1 + i, x0 - 1 + j, i * Hh + j
                    lh[c], ld[c] = h[Y, X], dl[Y, X]
                    ring = i == 0 or i == Hh - 1 or j == 0 or j == Hh - 1
                    fixed[c] = True
                    lw[c] = INF
                    if kind[Y, X] == 2:
                        continue
                    if kind[Y, X] == 1:
                        lw[c] = h[Y, X]
                    elif ring:
                        lw[c] = w0[Y, X]
                    else:
                        fixed[c] = False
                        continue
                    if lw[c] < INF:
                        heapq.heappush(heap, (lw[c], c))
            while True:
                v, c = heapq.heappop(heap)
                if c < 0:
                    break
                if v > lw[c]:
                    continue
                i, j = c // Hh, c % Hh
                for k in range(8):
                    a, b = i + DY[k], j + DX[k]
                    if a < 1 or a > Hh - 2 or b < 1 or b > Hh - 2:
                        continue
                    d = a * Hh + b
                    if fixed[d]:
                        continue
                    cand = max(lh[d], v + eps * ld[d] * DD[k])
                    if cand < lw[d]:
                        lw[d] = cand
                        heapq.heappush(heap, (cand, d))
            for i in range(1, Hh - 1):
                for j in range(1, Hh - 1):
                    c = i * Hh + j
                    if not fixed[c]:
                        Y, X = y0 - 1 + i, x0 - 1 + j
                        if lw[c] != w0[Y, X]:
                            ch[Y, X] = True
                        w[Y, X] = lw[c]
    return done


@nb.njit(cache=True)
def next_active(ch, kind, N, act):
    """A tile runs again if a cell in it or on its ring changed."""
    n = ch.shape[0] - 2
    for ty in range(n // N):
        for tx in range(n // N):
            y0, x0 = 1 + ty * N, 1 + tx * N
            a, land = False, False
            for i in range(y0 - 1, y0 + N + 1):
                for j in range(x0 - 1, x0 + N + 1):
                    if ch[i, j]:
                        a = True
                    if kind[i, j] == 0 and y0 <= i < y0 + N and x0 <= j < x0 + N:
                        land = True
            act[ty, tx] = a and land


def fill_level(L, P, N, cap=200):
    """Fill-only passes with an active set.  Returns (passes, tile-fills per land tile)."""
    g, n = L.g, L.n
    if getattr(L, "land_tiles", None) is None:
        L.land_tiles = L.kind[:, 1:-1, 1:-1].reshape(6, n // N, N, n // N, N).min(axis=(2, 4)) == 0
    act = L.land_tiles.copy()
    work, passes = 0, 0
    while act.any() and passes < cap:
        g.fill(L.w)
        w0 = L.w.copy()
        ch = np.zeros(L.h.shape, np.bool_)
        for f in range(6):
            work += fill_face(L.h[f], L.kind[f], w0[f], L.w[f], N, P["eps"], g.dl[f], act[f], ch[f])
        passes += 1
        g.fill(ch)
        for f in range(6):
            next_active(ch[f], L.kind[f], N, act[f])
    g.fill(L.w)
    return passes, work / max(L.land_tiles.sum(), 1)


@nb.njit(cache=True)
def shares_face(kind, w, dl, N, Wt, kd, order, cnt):
    """Receivers from a finished water surface (steepest descent on w), and each tile's cells sorted by w.
    These do not change between flow passes, so they are worked out once per level."""
    n = w.shape[0] - 2
    key = np.empty(N * N)
    idx = np.empty(N * N, np.int32)
    for ty in range(n // N):
        for tx in range(n // N):
            y0, x0 = 1 + ty * N, 1 + tx * N
            nc = 0
            for Y in range(y0, y0 + N):
                for X in range(x0, x0 + N):
                    kd[Y, X] = -1
                    if kind[Y, X] != 0:
                        continue
                    for k in range(8):
                        Wt[k, Y, X] = 0.0
                    if w[Y, X] >= INF:
                        continue
                    best, bk = 0.0, -1
                    for k in range(8):
                        a, b = Y + DY[k], X + DX[k]
                        if kind[a, b] == 2 or w[a, b] >= w[Y, X]:
                            continue
                        sl = (w[Y, X] - w[a, b]) / (dl[Y, X] * DD[k])
                        if sl > best:
                            best, bk = sl, k
                    kd[Y, X] = bk
                    if bk >= 0:
                        Wt[bk, Y, X] = 1.0
                    key[nc] = w[Y, X]
                    idx[nc] = (Y - y0) * N + (X - x0)
                    nc += 1
            o = np.argsort(key[:nc])
            for q in range(nc):
                order[ty, tx, q] = idx[o[q]]
            cnt[ty, tx] = nc


@nb.njit(cache=True)
def area_face(kind, kd, order, cnt, A0, Wt0, A, Q, ar, N):
    """Flow-only pass: each tile sums drainage area down its receivers, taking what the ring cells sent
    in (their area A0 times their shares Wt0)."""
    n = kind.shape[0] - 2
    for ty in range(n // N):
        for tx in range(n // N):
            nc = cnt[ty, tx]
            if nc == 0:
                continue
            y0, x0 = 1 + ty * N, 1 + tx * N
            y1, x1 = y0 + N, x0 + N
            for Y in range(y0, y1):
                for X in range(x0, x1):
                    if kind[Y, X] == 0:
                        A[Y, X] = ar[Y, X] + Q[Y, X]
            for s in range(4):                                   # the ring: top, bottom, left, right
                for t in range(N + 2):
                    if s == 0:
                        Y, X = y0 - 1, x0 - 1 + t
                    elif s == 1:
                        Y, X = y1, x0 - 1 + t
                    elif s == 2:
                        Y, X = y0 - 1 + t, x0 - 1
                    else:
                        Y, X = y0 - 1 + t, x1
                    if s >= 2 and (t == 0 or t == N + 1):
                        continue                                 # corners already done
                    if kind[Y, X] != 0:
                        continue
                    for k in range(8):
                        if Wt0[k, Y, X] > 0:
                            a, b = Y + DY[k], X + DX[k]
                            if y0 <= a < y1 and x0 <= b < x1 and kind[a, b] == 0:
                                A[a, b] += A0[Y, X] * Wt0[k, Y, X]
            for q in range(nc - 1, -1, -1):
                c = order[ty, tx, q]
                Y, X = y0 + c // N, x0 + c % N
                k = kd[Y, X]
                if k >= 0:
                    a, b = Y + DY[k], X + DX[k]
                    if y0 <= a < y1 and x0 <= b < x1 and kind[a, b] == 0:
                        A[a, b] += A[Y, X]


OLD_KERNEL = False


def set_shares(L, N):
    """Receivers and per-tile order for the current water surface (call after the fill)."""
    g, n = L.g, L.n
    g.fill(L.w)
    if getattr(L, "kd", None) is None:
        L.kd = np.full(L.h.shape, -1, np.int8)
        L.order = np.zeros((6, n // N, n // N, N * N), np.int32)
        L.cnt = np.zeros((6, n // N, n // N), np.int64)
    for f in range(6):
        shares_face(L.kind[f], L.w[f], g.dl[f], N, L.Wt[f], L.kd[f], L.order[f], L.cnt[f])


def one_pass(L, P, N, Q=None, use_shares=True, prev=None, reuse=False):
    """prev: (area, shares) from the previous timestep, used as the neighbours' outflows for this pass.
    reuse: the receivers from set_shares are still valid (the water surface has not changed since)."""
    g = L.g
    if not OLD_KERNEL:
        if not reuse:
            set_shares(L, N)
        g.fill(L.w); g.fill(L.A)
        if prev is not None:
            A0, Wt0 = prev
        else:
            A0 = L.A.copy()
            if use_shares:
                g.fill_shares(L.Wt)
                Wt0 = L.Wt.copy()
            else:
                Wt0 = np.zeros_like(L.Wt)
        Z = np.zeros(L.h.shape[1:])
        for f in range(6):
            area_face(L.kind[f], L.kd[f], L.order[f], L.cnt[f], A0[f], Wt0[f], L.A[f], Z if Q is None else Q[f], g.ar[f], N)
        return L.w, A0
    g.fill(L.w); g.fill(L.A)
    if use_shares and prev is None:
        g.fill_shares(L.Wt)
    w0, A0 = L.w.copy(), L.A.copy()
    Wt0 = L.Wt.copy() if use_shares else np.zeros_like(L.Wt)
    if prev is not None:
        A0, Wt0 = prev
    Z = np.zeros(L.h.shape[1:])
    for f in range(6):
        pass_face(L.h[f], L.U[f], L.kind[f], w0[f], Wt0[f], A0[f], L.h[f], L.w[f], L.Wt[f], L.A[f], L.hn[f], N,
                  P["K"], P["m"], P["dt"], P["eps"], Z if Q is None else Q[f], g.ar[f], g.dl[f])
    return w0, A0


def settle(L, P, N, Q, flow_passes=4, fill_cap=80, wtol=1e-6, until_unchanged=False, warm=False):
    """Fill-only passes until no water level changes, then flow passes (see lem_cascade.settle)."""
    prev = (L.A.copy(), L.Wt.copy()) if (warm and L.rise is not None) else None      # last step's flow, borders included
    L.w = np.where(L.land, INF if L.rise is None else np.maximum(L.h, L.w + L.rise), L.h)
    fills, L.fill_work = fill_level(L, P, N)
    flows = 0
    if not OLD_KERNEL:
        set_shares(L, N)
    for k in range(200 if until_unchanged else flow_passes):
        if k == 0 and prev is not None:          # first pass: neighbours' outflows as they were last timestep
            _, A0 = one_pass(L, P, N, None, True, prev, reuse=True)
        else:
            _, A0 = one_pass(L, P, N, Q if k == 0 else None, k > 0, reuse=True)
        flows += 1
        if until_unchanged and k and (np.abs(L.A - A0)[L.own] <= 1e-6 * A0[L.own]).all():
            break
    L.g.fill(L.w); L.g.fill(L.A); L.g.fill_shares(L.Wt)
    return fills, flows


@nb.njit(cache=True)
def handdown(pA, pWt, pk, pw, fh, fk, half, Q):
    """Coarse flow crossing a fine tile edge becomes inflow on the lower of the fine cells just inside.
    Sources include the coarse border cells, so flow arriving from another face is handed down too."""
    n = pA.shape[0] - 2
    for I in range(0, n + 2):
        for J in range(0, n + 2):
            if pk[I, J] != 0 or pw[I, J] >= INF:
                continue
            for k in range(8):
                wt = pWt[k, I, J]
                if wt <= 0:
                    continue
                I2, J2 = I + DY[k], J + DX[k]
                if I2 < 1 or I2 > n or J2 < 1 or J2 > n or pk[I2, J2] != 0:
                    continue
                if (I - 1) // half == (I2 - 1) // half and (J - 1) // half == (J2 - 1) // half and 1 <= I <= n and 1 <= J <= n:
                    continue
                F = pA[I, J] * wt
                r0, c0 = 2 * (I2 - 1) + 1, 2 * (J2 - 1) + 1
                ra, rb = (r0, r0) if DY[k] == 1 else ((r0 + 1, r0 + 1) if DY[k] == -1 else (r0, r0 + 1))
                ca, cb = (c0, c0) if DX[k] == 1 else ((c0 + 1, c0 + 1) if DX[k] == -1 else (c0, c0 + 1))
                by, bx, bh = -1, -1, INF
                for r in range(ra, rb + 1):
                    for c in range(ca, cb + 1):
                        if fk[r, c] == 0 and fh[r, c] < bh:
                            by, bx, bh = r, c, fh[r, c]
                if by >= 0:
                    Q[by, bx] += F


def flow(lv, P, N, flow_passes=4, warm=False, first_passes=48):
    stats = [settle(lv[-1], P, N, None, until_unchanged=True)]
    for a in range(len(lv) - 2, -1, -1):
        F, C = lv[a], lv[a + 1]
        Q = np.zeros(F.h.shape)
        cold = F.rise is None
        if not warm or cold:
            for f in range(6):
                handdown(C.A[f], C.Wt[f], C.kind[f], C.w[f], F.h[f], F.kind[f], N // 2, Q[f])
        stats.append(settle(F, P, N, Q, first_passes if (warm and cold) else flow_passes, warm=warm))
    return stats


def prep(L, P):
    """Per-cell receiver (position in the face's padded array), firing count and erosion coefficient."""
    n2 = L.n + 2
    k = L.Wt.argmax(1)
    has = (L.Wt.sum(1) > 0) & L.own
    ii, jj = np.mgrid[0:n2, 0:n2]
    rcv = np.where(has, (ii + DY[k]) * n2 + jj + DX[k], -1)
    co = np.where(has, P["K"] * L.A ** P["m"] / (L.g.dl * DD[k]), 0.0)
    cnt = (2 ** np.ceil(np.log2(np.maximum(co * P["dt"], 1.0)))).astype(np.int64)
    return rcv, cnt, co


def erode_whole(L, P):
    """Every cell of the level in one piece (used for the coarsest level, and as the reference at any level)."""
    rcv, cnt, co = prep(L, P)
    n, n2 = L.n, L.n + 2
    f_ = np.arange(6)[:, None, None] * np.ones((1, n2, n2), np.int64)
    rg = np.where(rcv >= 0, L.g.gid[f_, (rcv // n2).clip(0), (rcv % n2).clip(0)], -1)        # receiver as a global cell id
    inn = lambda a: a[:, 1:-1, 1:-1].ravel()
    land = inn(L.land)
    h = inn(L.h).copy()
    r = inn(rg).copy()
    to_sea = (r >= 0) & ~land[r.clip(0)]
    hb0 = np.where(r >= 0, h[r.clip(0)], h)
    r[to_sea | ~land] = -1
    ex.tick(h, r, np.where(land, inn(cnt), 1), np.where(land, inn(L.U), 0.0), np.where(land, inn(co), 0.0), hb0,
            np.zeros(h.size), np.full(h.size, -1e30), P["dt"])
    out = L.h.copy()
    out[:, 1:-1, 1:-1] = np.where(L.inner(L.land), h.reshape(6, n, n), L.inner(L.h))
    return out, cnt


def erode_tiles(L, P, N, pred, base, frac=1.0, floor=False):
    """Independent tiles.  pred/base: the coarser level's predicted and starting heights (padded faces)."""
    rcv, cnt, co = prep(L, P)
    n2 = L.n + 2
    up = lambda a: np.kron(a[:, 1:-1, 1:-1], np.ones((1, 2, 2)))
    dC = np.zeros(L.h.shape); dC[:, 1:-1, 1:-1] = up(pred - base); L.g.fill(dC)
    fl = np.full(L.h.shape, -1e30)
    if floor:
        fl[:, 1:-1, 1:-1] = up(pred)
    out = L.h.copy()
    for f in range(6):
        o = L.h[f].ravel().copy()
        ex.erode(L.h[f].ravel(), L.land[f].ravel(), rcv[f].ravel(), cnt[f].ravel(), L.U[f].ravel(), co[f].ravel(), dC[f].ravel(),
                 fl[f].ravel(), n2, n2, N, 0, frac, P["dt"], o)
        out[f] = o.reshape(n2, n2)
    out = np.where(L.own, out, L.h)
    return out, cnt


@nb.njit(cache=True)
def _diffuse(h, o, kind, c):
    n = h.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            if kind[i, j] != 0:
                continue
            s = 0.0
            for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if kind[a, b] != 2:
                    s += o[a, b] - o[i, j]
            h[i, j] = o[i, j] + c[i, j] * s


def smooth(L, P):
    Dc = np.maximum(P["D"], P["K"] * (P["hl"] * L.g.dl) ** (2 * P["m"] + 1)) if P.get("hl") else np.full(L.h.shape, P["D"])
    c = Dc * P["dt"] / L.g.ar
    nsub = max(int(np.ceil(4 * c.max() / 0.5)), 1)
    for _ in range(nsub):
        L.g.fill(L.h)
        o = L.h.copy()
        for f in range(6):
            _diffuse(L.h[f], o[f], L.kind[f], c[f] / nsub)
    L.g.fill(L.h)
    return nsub


def step(lv, P, N, mode="tiles", floor=False, flow_passes=4, warm=False):
    """mode 'tiles': independent tiles with the coarse border at every level below the coarsest.
    mode 'whole': the finest level eroded in one piece (reference)."""
    fstats = flow(lv, P, N, flow_passes, warm)
    F = lv[0]
    old = F.h.copy()
    if mode == "whole":
        new, cnt = erode_whole(F, P)
    else:
        pred, _ = erode_whole(lv[-1], P)
        for a in range(len(lv) - 2, -1, -1):
            lv[a + 1].g.fill(pred)
            pred, cnt = erode_tiles(lv[a], P, N, pred, lv[a + 1].h, 1.0, floor)
        new = pred
    F.h = np.where(F.own, new, F.h)
    nsub = smooth(F, P)
    F.rise = max(float((F.h - old)[F.own].max()), 0.0)
    rebuild(lv)
    return dict(fill=[s[0] for s in fstats], flow_top=fstats[0][1], fires_max=int(cnt[F.own].max()), fires_mean=float(cnt[F.own].mean()), nsub=nsub)


# ---- lat/lon rasters <-> cube faces ---------------------------------------------------------------------------------

def from_latlon(g, a, order=1, step=0.125):
    lat, lon = g.latlon()
    row = (90 - lat) / step
    col = ((lon + 180) % 360) / step
    ap = np.concatenate([a, a[:, :2]], 1)
    return ndimage.map_coordinates(ap, [row, col], order=order, mode="nearest")


def to_latlon(g, a, step=0.25):
    """Nearest cube cell for every lat/lon pixel.  a: (6, n, n)."""
    lat = np.deg2rad(90 - step / 2 - step * np.arange(int(180 / step)))
    lon = np.deg2rad(-180 + step / 2 + step * np.arange(int(360 / step)))
    lo, la = np.meshgrid(lon, lat)
    p = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    out = np.zeros(la.shape)
    best = np.full(la.shape, -2.0)
    n = g.n
    for f in range(6):
        c, u, v = [np.array(x, float) for x in FACES[f]]
        d = p @ c
        ok = d > 1e-9
        s = np.arctan2(p @ u, np.where(ok, d, 1.0)); t = np.arctan2(p @ v, np.where(ok, d, 1.0))
        j = np.floor((s + np.pi / 4) / (np.pi / 2) * n).astype(int); i = np.floor((t + np.pi / 4) / (np.pi / 2) * n).astype(int)
        take = ok & (d > best) & (i >= 0) & (i < n) & (j >= 0) & (j < n)
        out[take] = a[f][i[take], j[take]]
        best[take] = d[take]
    return out
