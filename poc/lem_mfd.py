"""Routing that splits flow among all lower neighbours, so the grid does not
pick the direction. Single-region for now (one ordered pass over all cells)."""
import numpy as np
from numba import njit
from lem_graph import Mesh, fill, hillslope


@njit(cache=True)
def _weights(x, w, ptr, idx, dist, face, size, p, wt):
    """Share of cell x's flow sent to each neighbour: proportional to
    (contour length) * slope^p over the lower neighbours. Contour lengths
    are the standard ones for 8 neighbours: half the shared face for edge
    neighbours, 0.354 of the smaller cell for corner neighbours.
    p = 1 spreads flow; large p tends to steepest descent."""
    tot = 0.0
    for k in range(ptr[x], ptr[x + 1]):
        y = idx[k]
        s = (w[x] - w[y]) / dist[k]
        if s > 0.0:
            c = 0.5 * face[k] if face[k] > 0 else 0.354 * min(size[x], size[y])
            wt[k] = c * s ** p
            tot += wt[k]
        else:
            wt[k] = 0.0
    return tot


@njit(cache=True)
def route(w, ptr, idx, dist, face, size, area, fixed, p, nc=1e30, phi=10.0):
    """Drainage area with split flow; also the steepest receiver, for diagnostics."""
    n = w.size
    A = area.copy()
    wt = np.zeros(idx.size)
    rcv = np.arange(n)
    order = np.argsort(w)
    for q in range(n - 1, -1, -1):
        x = order[q]
        if fixed[x]:
            continue
        # flow gathered from more than nc cells is a channel: keep it together
        tot = _weights(x, w, ptr, idx, dist, face, size, p if A[x] < nc * area[x] else phi, wt)
        best = 0.0
        for k in range(ptr[x], ptr[x + 1]):
            if wt[k] > 0.0:
                wt[k] /= tot
                A[idx[k]] += A[x] * wt[k]
                s = (w[x] - w[idx[k]]) / dist[k]
                if s > best:
                    best = s; rcv[x] = idx[k]
    return A, wt, rcv, order


@njit(cache=True)
def erode(h0, w, A, wt, order, ptr, idx, dist, fixed, U, K, m, dt, deep):
    """Implicit stream power with split flow: each cell is pulled toward every
    receiver in proportion to the flow it sends there. Same deep-water rule
    as the single-receiver code."""
    h1 = h0.copy()
    for q in range(order.size):
        x = order[q]
        if fixed[x]:
            continue
        num = h0[x] + U[x] * dt
        den = 1.0
        if w[x] - h0[x] <= deep:
            g = K[x] * A[x] ** m * dt
            for k in range(ptr[x], ptr[x + 1]):
                if wt[k] > 0.0:
                    y = idx[k]
                    f = g * wt[k] / dist[k]
                    num += f * (w[y] if w[y] - h0[y] > deep else h1[y])
                    den += f
        h1[x] = num / den
    return h1


def step_mfd(M, st, p, eps=5e-6):
    """One timestep on a single-region mesh. p["p"] is the split exponent."""
    h = st["h"]
    start = np.full(M.n, h.max() + 1.0); start[M.fixed] = h[M.fixed]
    w, _, _ = fill(M, h, start, eps)
    Kc = p["K"] if np.ndim(p["K"]) else np.full(M.n, float(p["K"]))
    A, wt, rcv, order = route(w, M.ptr, M.idx, M.dist, M.face, M.size, M.area, M.fixed, p.get("p", 1.0), p.get("nc", 1e30), p.get("phi", 10.0))
    h1 = erode(h, w, A, wt, order, M.ptr, M.idx, M.dist, M.fixed, p["U"], Kc, p["m"], p["dt"], p.get("deep", 10.0))
    h1 = hillslope(M, h1, p)
    rd = np.hypot((M.bx + .5 * M.sz)[rcv] - (M.bx + .5 * M.sz), (M.by + .5 * M.sz)[rcv] - (M.by + .5 * M.sz)) * M.dxf
    return dict(h=h1, w=w, dh=h1 - h, A=A, rcv=rcv, rd=np.where(rd > 0, rd, 1.0))


def orientation(M, st, mask, nstep=16, amin_cells=30):
    """Directions of channel reaches: the chord from each channel cell to the
    cell nstep steps down its steepest path. Returns the share of chords
    within 5 degrees of a grid axis or diagonal (22% if no direction is
    preferred) and the chord angles in degrees."""
    rcv, A = st["rcv"], st["A"]
    start = np.nonzero(mask & (A > amin_cells * M.area) & ~M.fixed)[0]
    cx, cy = M.bx + 0.5 * M.sz, M.by + 0.5 * M.sz
    cur, ok = start.copy(), np.ones(start.size, bool)
    for _ in range(nstep):
        nxt = rcv[cur]
        ok &= (nxt != cur) & (M.sz[nxt] == M.sz[start])
        cur = nxt
    ang = np.degrees(np.arctan2(cy[cur] - cy[start], cx[cur] - cx[start]))[ok]
    off = np.abs((ang + 22.5) % 45 - 22.5)
    return float((off < 5).mean()), ang
