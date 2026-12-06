"""Sediment on the cubed sphere (test).  Law: dh/dt = U - K A^m S + G Qs / A, where Qs is the sediment flux
(volume per year) = sum over everything upstream of (U - dh/dt) * cell area.

whole: one level eroded in one piece; Qs summed exactly over the whole level; repeated until heights stop changing.
tiles: every level below the coarsest: independent tiles with the coarse border; each pass = erode the tiles with
       the current Qs, then each tile sums its own net erosion plus the Qs its ring cells sent last pass."""
import numpy as np
import numba as nb
import sphere as sp
from sphere import DY, DX, INF


@nb.njit(cache=True)
def _accum(src, den, rg, order, out):
    for i in range(src.size):
        out[i] = src[i]
    for q in range(order.size):
        c = order[q]
        out[c] /= den[c]
        if rg[c] >= 0:
            out[rg[c]] += out[c]


@nb.njit(cache=True)
def sed_face(kind, kd, order, cnt, A0, Wt0, Qs, Q, src, den, N):
    """sphere.area_face for sediment: a cell's flux = (what arrives + its own incision) / den, where den = 1 + G * area / A
    takes out what the cell deposits (deposition = G Qs / A), so the sum is self-consistent inside the tile in one sweep."""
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
                        Qs[Y, X] = src[Y, X] + Q[Y, X]
            for s in range(4):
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
                        continue
                    if kind[Y, X] != 0:
                        continue
                    for k in range(8):
                        if Wt0[k, Y, X] > 0:
                            a, b = Y + DY[k], X + DX[k]
                            if y0 <= a < y1 and x0 <= b < x1 and kind[a, b] == 0:
                                Qs[a, b] += A0[Y, X] * Wt0[k, Y, X]
            for q in range(nc - 1, -1, -1):
                c = order[ty, tx, q]
                Y, X = y0 + c // N, x0 + c % N
                Qs[Y, X] /= den[Y, X]
                k = kd[Y, X]
                if k >= 0:
                    a, b = Y + DY[k], X + DX[k]
                    if y0 <= a < y1 and x0 <= b < x1 and kind[a, b] == 0:
                        Qs[a, b] += Qs[Y, X]


@nb.njit(cache=True)
def sum_face(kind, kd, order, cnt, B0, Wt0, B, src, N, act, ch):
    """Sum-only pass over the active tiles: B = each cell's own fixed amount (src) plus everything upstream,
    taking the ring cells' values from the last pass (B0).  Marks cells whose value changed."""
    n = kind.shape[0] - 2
    done = 0
    for ty in range(n // N):
        for tx in range(n // N):
            nc = cnt[ty, tx]
            if nc == 0 or not act[ty, tx]:
                continue
            done += 1
            y0, x0 = 1 + ty * N, 1 + tx * N
            y1, x1 = y0 + N, x0 + N
            for Y in range(y0, y1):
                for X in range(x0, x1):
                    if kind[Y, X] == 0:
                        B[Y, X] = src[Y, X]
            for s in range(4):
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
                        continue
                    if kind[Y, X] != 0:
                        continue
                    for k in range(8):
                        if Wt0[k, Y, X] > 0:
                            a, b = Y + DY[k], X + DX[k]
                            if y0 <= a < y1 and x0 <= b < x1 and kind[a, b] == 0:
                                B[a, b] += B0[Y, X] * Wt0[k, Y, X]
            for q in range(nc - 1, -1, -1):
                c = order[ty, tx, q]
                Y, X = y0 + c // N, x0 + c % N
                k = kd[Y, X]
                if k >= 0:
                    a, b = Y + DY[k], X + DX[k]
                    if y0 <= a < y1 and x0 <= b < x1 and kind[a, b] == 0:
                        B[a, b] += B[Y, X]
            for Y in range(y0, y1):
                for X in range(x0, x1):
                    if kind[Y, X] == 0 and B[Y, X] != B0[Y, X]:
                        ch[Y, X] = True
    return done


@nb.njit(cache=True)
def ring_active(ch, cnt, N, act):
    """A tile sums again only if a cell on its ring changed."""
    n = ch.shape[0] - 2
    for ty in range(n // N):
        for tx in range(n // N):
            y0, x0 = 1 + ty * N, 1 + tx * N
            a = False
            if cnt[ty, tx] > 0:
                for t in range(N + 2):
                    if ch[y0 - 1, x0 - 1 + t] or ch[y0 + N, x0 - 1 + t] or ch[y0 - 1 + t, x0 - 1] or ch[y0 - 1 + t, x0 + N]:
                        a = True
                        break
            act[ty, tx] = a


def books(L, E, N, start, cap=2000):
    """The sediment flux that actually happened this step: the net removal E of every cell (fixed, from the final
    heights) summed downstream, tile by tile, until nothing changes.  Returns (flux, passes, tile-sums per land tile)."""
    g = L.g
    B = np.where(L.own, start, 0.0)
    act = L.cnt > 0
    ntile, work, passes = max(int(act.sum()), 1), 0, 0
    while act.any() and passes < cap:
        g.fill(B)
        B0 = B.copy()
        ch = np.zeros(L.h.shape, np.bool_)
        for f in range(6):
            work += sum_face(L.kind[f], L.kd[f], L.order[f], L.cnt[f], B0[f], L.Wt[f], B[f], E[f], N, act[f], ch[f])
        passes += 1
        g.fill(ch)
        for f in range(6):
            ring_active(ch[f], L.cnt[f], N, act[f])
    g.fill(B)
    return B, passes, work / ntile


def outlets(L):
    """Land cells that drain straight into the sea."""
    n2 = L.n + 2
    k = L.Wt.argmax(1); ii, jj = np.mgrid[0:n2, 0:n2]
    rk = np.stack([L.kind[f][(ii + DY[k[f]]).clip(0, n2 - 1), (jj + DX[k[f]]).clip(0, n2 - 1)] for f in range(6)])
    return L.own & (L.Wt.sum(1) > 0) & (rk == 1)


def net(L, P, new):
    """Volume per year from each own land cell: with L.U the true uplift this is the net removal; with L.U = uplift +
    deposition rate it is the incision alone."""
    return np.where(L.own, (L.U - (new - L.h) / P["dt"]) * L.g.ar, 0.0)


def den_of(L, G):
    return 1.0 + G * L.g.ar / L.A.clip(1.0)


def with_dep(L, Qs, G):
    return L.U + np.where(L.own, G * np.maximum(Qs, 0.0) / L.A.clip(1.0), 0.0)


DIAG = 0


def land_receivers(L, P):
    """For each own cell (flattened, no borders): the global id of the land cell it drains to, or -1."""
    n, n2 = L.n, L.n + 2
    rcv, _, _ = sp.prep(L, P)
    f_ = np.arange(6)[:, None, None] * np.ones((1, n2, n2), np.int64)
    rg = np.where(rcv >= 0, L.g.gid[f_, (rcv // n2).clip(0), (rcv % n2).clip(0)], -1)[:, 1:-1, 1:-1].ravel()
    land = L.land[:, 1:-1, 1:-1].ravel()
    return np.where((rg >= 0) & land[rg.clip(0)] & land, rg, -1), land


def sed_whole(L, P, G, tol=1e-4, maxit=200, Qs=None):
    n, n2 = L.n, L.n + 2
    rg, land = land_receivers(L, P)
    w = L.w[:, 1:-1, 1:-1].ravel()
    cells = np.flatnonzero(land)
    order = cells[np.argsort(-w[cells])]
    Qs = np.zeros(L.h.shape) if Qs is None else Qs
    U0, prev = L.U, None
    for it in range(maxit):
        L.U = with_dep(L, Qs, G)
        new, cnt = sp.erode_whole(L, P)
        inc = net(L, P, new)
        L.U = U0
        E = net(L, P, new)
        q = np.zeros(6 * n * n)
        _accum(inc[:, 1:-1, 1:-1].ravel(), den_of(L, G)[:, 1:-1, 1:-1].ravel(), rg, order, q)
        Qs = np.zeros(L.h.shape); Qs[:, 1:-1, 1:-1] = q.reshape(6, n, n); L.g.fill(Qs)
        if prev is not None and np.abs(new - prev)[L.own].max() < tol:
            break
        prev = new
    return new, Qs, E, it + 1, cnt


def sed_tiles(L, C, P, N, G, pred, passes, start, conserve=False):
    """One level below the coarsest.  C: the coarser level (its Qs is used when start == 'coarse')."""
    g = L.g
    have = getattr(L, "Qs", None) is not None
    if start == "conc" and have:                            # last step's concentration (Qs / A) times this step's A
        Qs = L.conc * L.A
        g.fill(Qs)
    elif start == "prev" and have:
        Qs = L.Qs.copy()
    else:
        Qs = np.zeros(L.h.shape)
    U0 = L.U
    Z = np.zeros(L.h.shape[1:])
    for k in range(passes):
        L.U = with_dep(L, Qs, G)
        used = np.maximum(Qs, 0.0)
        new, cnt = sp.erode_tiles(L, P, N, pred, C.h)
        inc = net(L, P, new)
        L.U = U0
        E = net(L, P, new)
        den = den_of(L, G)
        if conserve in ("c", "f") and getattr(L, "carry", None) is not None:
            inc = inc + L.carry                             # sediment the last step's books still owe each cell
        g.fill(Qs)
        A0, Wt0, Q = Qs.copy(), L.Wt, None
        if k == 0 and (start in ("zero", "coarse") or not have):
            Wt0 = np.zeros_like(L.Wt)                       # nothing known from the neighbours yet
            if start == "coarse":
                Q = np.zeros(L.h.shape)
                cq = np.maximum(C.Qs, 0.0)
                for f in range(6):
                    sp.handdown(cq[f], C.Wt[f], C.kind[f], C.w[f], L.h[f], L.kind[f], N // 2, Q[f])
        for f in range(6):
            sed_face(L.kind[f], L.kd[f], L.order[f], L.cnt[f], A0[f], Wt0[f], Qs[f], Z if Q is None else Q[f], inc[f], den[f], N)
        Qs = np.where(L.own, Qs, 0.0); g.fill(Qs)
    if conserve in ("f", "h", "b", "B"):
        # deposit according to the final flux, not the one the erosion ran with: heights and books then agree inside every cell
        new = new + np.where(L.own, G * (np.maximum(Qs, 0.0) - used) / L.A.clip(1.0) * P["dt"], 0.0)
        E = net(L, P, new)
    if conserve in ("c", "f", "h"):
        # what each cell's books fail to account for: (true inflow + net removal + owed) - the outflow it reported
        n = L.n
        rg, land = land_receivers(L, P)
        q = Qs[:, 1:-1, 1:-1].ravel()
        inflow = np.zeros(q.size)
        ok = rg >= 0
        np.add.at(inflow, rg[ok], q[ok])
        owed = L.carry[:, 1:-1, 1:-1].ravel() if getattr(L, "carry", None) is not None else 0.0
        r = np.where(land, inflow + E[:, 1:-1, 1:-1].ravel() + owed - q, 0.0)
        L.carry = np.zeros(L.h.shape); L.carry[:, 1:-1, 1:-1] = r.reshape(6, n, n)
        if DIAG and L.n == DIAG:
            d = np.where(L.own, np.abs(new - L.h), 0.0); i = np.unravel_index(d.argmax(), d.shape)
            tot = np.abs(E[L.own]).sum()
            print(f"      diag: sum|ledger| / sum|net removal| = {np.abs(r).sum()/tot:.3f}; cells with negative flux {int((q[land] < 0).sum())}, most negative flux / total removal {q.min()/tot:+.2e};"
                  f" biggest height change {d[i]:.1f} m at a cell with A = {L.A[i]/L.g.ar[i]:.0f} cells, ledger there {L.carry[i]/tot:+.2e}, flux {Qs[i]/tot:+.2e}, on a tile edge: {bool((i[1]-1) % N in (0, N-1) or (i[2]-1) % N in (0, N-1))}", flush=True)
        if conserve == "h":
            L.carry = None
    L.books_stats = None
    if conserve in ("b", "B"):
        import time
        t = time.time()
        Bk, bp, bw = books(L, E, N, Qs)
        o = outlets(L)
        L.books_stats = (bp, bw, time.time() - t, float(np.abs(Bk - Qs)[o].sum() / max(E[L.own].sum(), 1e-30)))
        L.Qs_phys = Qs
        if conserve == "b":
            Qs = Bk                                         # next step starts from the settled flux
        else:
            L.Qs_books = Bk
    return new, Qs, E, cnt


def step(lv, P, N, G, mode="tiles", passes=4, start="prev", flow_passes=4, conserve=False):
    sp.flow(lv, P, N, flow_passes, True)
    F = lv[0]
    old = F.h.copy()
    if mode == "whole":
        new, Qs, E, its, cnt = sed_whole(F, P, G)
        F.Qs = Qs
    else:
        T = lv[-1]
        pred, T.Qs, _, its, _ = sed_whole(T, P, G)
        for a in range(len(lv) - 2, -1, -1):
            lv[a + 1].g.fill(pred)
            pred, Qs, E, cnt = sed_tiles(lv[a], lv[a + 1], P, N, G, pred, passes, start, conserve)
            lv[a].Qs = Qs if conserve != "B" else lv[a].Qs_phys
            lv[a].conc = np.where(lv[a].land, Qs / lv[a].A.clip(1.0), 0.0)
        new = pred
    o = outlets(F)
    removed, tosea = E[F.own].sum(), (F.Qs_books if conserve == "B" else F.Qs)[o].sum()
    dep = np.where(F.own & (E < 0), -E, 0.0).sum()
    F.h = np.where(F.own, new, F.h)
    sp.smooth(F, P)
    F.rise = max(float((F.h - old)[F.own].max()), 0.0)
    sp.rebuild(lv)
    owed = float(F.carry.sum()) if getattr(F, 'carry', None) is not None else 0.0
    return dict(books=getattr(F, 'books_stats', None), its=its, removed=removed, tosea=tosea, dep=dep, owed=owed, owed_abs=float(np.abs(F.carry).sum()) if owed or getattr(F, 'carry', None) is not None else 0.0, gross=np.where(F.own & (E > 0), E, 0.0).sum())
