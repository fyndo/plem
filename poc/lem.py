"""Disposable POC: stream-power LEM solved either globally or by shifted windows.

One kernel (solve_region) does both. The reference run calls it once on the
whole interior; the windowed run calls it per window, with everything outside
the window read from a snapshot taken at the start of the phase.

State (all n x n, outer ring is fixed base level at h = 0):
  h    elevation
  A    drainage area (lagged across window edges)
"""
import numpy as np
from numba import njit

DI = np.array([-1, -1, -1, 0, 0, 1, 1, 1])
DJ = np.array([-1, 0, 1, -1, 1, -1, 0, 1])


@njit(cache=True)
def receivers(h, dx):
    """D8 steepest-descent receiver for every cell. A purely local stencil,
    so computing it for the whole grid at once is the same as each window
    computing it for itself plus a one-cell halo."""
    n0, n1 = h.shape
    ri = np.empty((n0, n1), np.int32)
    rj = np.empty((n0, n1), np.int32)
    rd = np.ones((n0, n1))
    for i in range(n0):
        for j in range(n1):
            ri[i, j] = i
            rj[i, j] = j
            if i == 0 or j == 0 or i == n0 - 1 or j == n1 - 1:
                continue
            best = 0.0
            for k in range(8):
                ii = i + DI[k]
                jj = j + DJ[k]
                d = dx * (1.41421356 if DI[k] != 0 and DJ[k] != 0 else 1.0)
                s = (h[i, j] - h[ii, jj]) / d
                if s > best:
                    best = s
                    ri[i, j] = ii
                    rj[i, j] = jj
                    rd[i, j] = d
    return ri, rj, rd


@njit(cache=True)
def accumulate_region(h0, Ain, ri, rj, Aout, chg, i0, i1, j0, j1, dx):
    """Drainage area on cells [i0:i1, j0:j1], with inflow across the edge
    read from Ain. Writes Aout and flags cells whose value changed."""
    ni = i1 - i0
    nj = j1 - j0
    a = np.full((ni, nj), dx * dx)
    for i in range(i0 - 1, i1 + 1):          # one-cell ring outside the region
        for j in range(j0 - 1, j1 + 1):
            if i0 <= i < i1 and j0 <= j < j1:
                continue
            ii = ri[i, j]
            jj = rj[i, j]
            if i0 <= ii < i1 and j0 <= jj < j1:
                a[ii - i0, jj - j0] += Ain[i, j]
    order = np.argsort(h0[i0:i1, j0:j1].ravel())
    for q in range(order.size - 1, -1, -1):  # highest first
        p = order[q]
        i = p // nj
        j = p % nj
        ii = ri[i + i0, j + j0]
        jj = rj[i + i0, j + j0]
        if i0 <= ii < i1 and j0 <= jj < j1 and not (ii == i + i0 and jj == j + j0):
            a[ii - i0, jj - j0] += a[i, j]
    for i in range(ni):
        for j in range(nj):
            old = Ain[i + i0, j + j0]
            chg[i + i0, j + j0] = abs(a[i, j] - old) > 1e-9 * old
            Aout[i + i0, j + j0] = a[i, j]


@njit(cache=True)
def erode_region(h0, hg, A, ri, rj, rd, h1, chg, i0, i1, j0, j1, U, K, m, dt, tol):
    """One implicit stream-power step on cells [i0:i1, j0:j1].
    h0 is the state at the start of the step; hg is the current guess for the
    end-of-step state and supplies the elevation of receivers outside the
    region. Writes h1 and flags cells that moved more than tol from hg."""
    nj = j1 - j0
    order = np.argsort(h0[i0:i1, j0:j1].ravel())
    for q in range(order.size):              # lowest first
        p = order[q]
        gi = p // nj + i0
        gj = p % nj + j0
        ii = ri[gi, gj]
        jj = rj[gi, gj]
        if ii == gi and jj == gj:            # pit: uplift only
            new = h0[gi, gj] + U[gi, gj] * dt
        else:
            if i0 <= ii < i1 and j0 <= jj < j1:
                hr = h1[ii, jj]
            else:
                hr = hg[ii, jj]
            f = K * A[gi, gj] ** m * dt / rd[gi, gj]
            new = (h0[gi, gj] + U[gi, gj] * dt + f * hr) / (1.0 + f)
        chg[gi, gj] = abs(new - hg[gi, gj]) > tol
        h1[gi, gj] = new


@njit(cache=True)
def diffuse(h, D, dt, dx):
    """Explicit linear hillslope diffusion (local stencil)."""
    out = h.copy()
    c = D * dt / (dx * dx)
    for i in range(1, h.shape[0] - 1):
        for j in range(1, h.shape[1] - 1):
            out[i, j] = h[i, j] + c * (h[i - 1, j] + h[i + 1, j] + h[i, j - 1]
                                       + h[i, j + 1] - 4.0 * h[i, j])
    return out


def windows(n, N, phase, shifted=True):
    """Disjoint windows of size N covering the interior [1, n-1).
    Four phases: no offset, i only, j only, both (each by N/2)."""
    s = N // 2
    oi, oj = ((0, 0), (s, 0), (0, s), (s, s))[phase % 4] if shifted else (0, 0)
    out = []
    for a in range(1 + oi - N, n - 1, N):
        for b in range(1 + oj - N, n - 1, N):
            i0, i1 = max(a, 1), min(a + N, n - 1)
            j0, j1 = max(b, 1), min(b + N, n - 1)
            if i1 > i0 and j1 > j0:
                out.append((i0, i1, j0, j1))
    return out


def ring_dirty(chg, r):
    i0, i1, j0, j1 = r
    return (chg[i0 - 1, j0 - 1:j1 + 1].any() or chg[i1, j0 - 1:j1 + 1].any()
            or chg[i0:i1, j0 - 1].any() or chg[i0:i1, j1].any())


def step(h, A, dh_prev, p, N=None, phase=0, shifted=True,
         rtol=0.01, max_sweeps=10**6, predictor=True):
    """Advance one timestep. N=None is the single-domain reference.

    Flow directions are frozen for the step. Then two things are swept to
    self-consistency across windows, each window re-solving only when
    something on its one-cell ring changed in the previous sweep:
      1. drainage area (exact on the frozen graph);
      2. the elevation increment: a window's downstream neighbours across
         its edge are taken from the previous sweep's end-of-step guess.
    The first guess is h + last step's increment. max_sweeps=1 is the loose
    mode (one solve per window per step).
    Returns h, A, dh and (area sweeps, area solves/window, erosion sweeps,
    erosion solves/window).
    """
    n = h.shape[0]
    dx = p["dx"]
    ri, rj, rd = receivers(h, dx)
    regs = [(1, n - 1, 1, n - 1)] if N is None else windows(n, N, phase, shifted)
    inner = np.zeros((n, n), np.bool_)
    inner[1:-1, 1:-1] = True

    chg, sa, wa = inner.copy(), 0, 0
    while chg.any():
        A1, chg1 = A.copy(), np.zeros((n, n), np.bool_)
        for r in regs:
            if sa == 0 or ring_dirty(chg, r):
                accumulate_region(h, A, ri, rj, A1, chg1, *r, dx)
                wa += 1
        A, chg = A1, chg1
        sa += 1

    tol = rtol * float(p["U"].max()) * p["dt"]
    lim = float(p["U"].max()) * p["dt"]           # keep the guess within one step of uplift
    hg = h + np.clip(dh_prev, -lim, lim) if predictor else h.copy()
    chg, se, we = inner.copy(), 0, 0
    while chg.any() and se < max_sweeps:
        h1, chg1 = hg.copy(), np.zeros((n, n), np.bool_)
        for r in regs:
            if se == 0 or ring_dirty(chg, r):
                erode_region(h, hg, A, ri, rj, rd, h1, chg1, *r,
                             p["U"], p["K"], p["m"], p["dt"], tol)
                we += 1
        hg, chg = h1, chg1
        se += 1
    h1 = hg
    if p["D"] > 0:
        h1 = diffuse(h1, p["D"], p["dt"], dx)
    k = len(regs)
    return h1, A, h1 - h, (sa, wa / k, se, we / k)


def exact_area(h, dx):
    """Drainage area from a single global accumulation on h."""
    n = h.shape[0]
    ri, rj, rd = receivers(h, dx)
    A = np.zeros_like(h)
    accumulate_region(h, A.copy(), ri, rj, A, np.zeros((n, n), np.bool_),
                      1, n - 1, 1, n - 1, dx)
    return A


# ---------------------------------------------------------------- lakes ----
# State gains w, the water surface (w >= h, w == h on dry land). It carries a
# tiny tilt (eps per cell of path) so that every cell has a strictly lower
# neighbour: flow is routed on w, lakes pass water through, nothing is a pit.


@njit(cache=True)
def _push(key, idx, size, v, c):
    k = size
    while k > 0:
        par = (k - 1) >> 1
        if key[par] <= v:
            break
        key[k] = key[par]
        idx[k] = idx[par]
        k = par
    key[k] = v
    idx[k] = c
    return size + 1


@njit(cache=True)
def _pop(key, idx, size):
    v0 = key[0]
    c0 = idx[0]
    size -= 1
    v = key[size]
    c = idx[size]
    k = 0
    while True:
        ch = 2 * k + 1
        if ch >= size:
            break
        if ch + 1 < size and key[ch + 1] < key[ch]:
            ch += 1
        if key[ch] >= v:
            break
        key[k] = key[ch]
        idx[k] = idx[ch]
        k = ch
    key[k] = v
    idx[k] = c
    return v0, c0, size


@njit(cache=True)
def fill_region(h, g, out, chg, i0, i1, j0, j1, eps):
    """Fill cells [i0:i1, j0:j1] from above, given the water surface g on the
    one-cell ring outside. Each cell gets the lowest level at which it can
    drain to the ring: w = max(h, lowest neighbour + eps). A lake wholly
    inside the region lands exactly on its spill level."""
    ni = i1 - i0
    nj = j1 - j0
    W = nj + 2                                   # padded width, ring included
    tent = np.full((ni + 2, W), np.inf)
    done = np.zeros((ni + 2, W), np.bool_)
    cap = 8 * ni * nj + 2 * (ni + nj) + 8
    key = np.empty(cap)
    idx = np.empty(cap, np.int64)
    size = 0
    for a in range(ni + 2):
        for b in range(nj + 2):
            if a == 0 or b == 0 or a == ni + 1 or b == nj + 1:
                done[a, b] = True
                tent[a, b] = g[a + i0 - 1, b + j0 - 1]
                size = _push(key, idx, size, tent[a, b], a * W + b)
    while size > 0:
        v, c, size = _pop(key, idx, size)
        a = c // W
        b = c % W
        ring = a == 0 or b == 0 or a == ni + 1 or b == nj + 1
        if not ring:
            if done[a, b] or v > tent[a, b]:
                continue
            done[a, b] = True
        for k in range(8):
            aa = a + DI[k]
            bb = b + DJ[k]
            if aa < 1 or bb < 1 or aa > ni or bb > nj or done[aa, bb]:
                continue
            d = 1.41421356 if DI[k] != 0 and DJ[k] != 0 else 1.0
            cnd = max(h[aa + i0 - 1, bb + j0 - 1], v + eps * d)
            if cnd < tent[aa, bb]:
                tent[aa, bb] = cnd
                size = _push(key, idx, size, cnd, aa * W + bb)
    for i in range(ni):
        for j in range(nj):
            chg[i + i0, j + j0] = abs(tent[i + 1, j + 1] - g[i + i0, j + j0]) > 1e-9
            out[i + i0, j + j0] = tent[i + 1, j + 1]


@njit(cache=True)
def erode_lake_region(h0, hg, w, A, ri, rj, rd, h1, chg, i0, i1, j0, j1,
                      U, K, m, dt, tol):
    """As erode_region, but routed on the water surface w. Wet cells do not
    erode (bed uplift only); a dry cell draining into water erodes toward
    that water surface."""
    nj = j1 - j0
    order = np.argsort(w[i0:i1, j0:j1].ravel())
    for q in range(order.size):
        p = order[q]
        gi = p // nj + i0
        gj = p % nj + j0
        ii = ri[gi, gj]
        jj = rj[gi, gj]
        if w[gi, gj] > h0[gi, gj] or (ii == gi and jj == gj):
            new = h0[gi, gj] + U[gi, gj] * dt
        else:
            if w[ii, jj] > h0[ii, jj]:
                hr = w[ii, jj]
            elif i0 <= ii < i1 and j0 <= jj < j1:
                hr = h1[ii, jj]
            else:
                hr = hg[ii, jj]
            f = K * A[gi, gj] ** m * dt / rd[gi, gj]
            new = (h0[gi, gj] + U[gi, gj] * dt + f * hr) / (1.0 + f)
        chg[gi, gj] = abs(new - hg[gi, gj]) > tol
        h1[gi, gj] = new


def fill(h, w_start, regs, eps, max_sweeps=5000):
    """Sweep the water surface to self-consistency across windows.

    Water that starts too high is corrected exactly and quickly: a window
    containing a real outlet drops to it, and the drop spreads one window per
    sweep. Water that starts too low is not: across a window edge each side
    takes the other for a drain and the level only creeps up eps per sweep.
    So the caller must start from above (see step_lakes).
    Returns w, sweeps, window fills.
    """
    n = h.shape[0]
    g = np.maximum(w_start, h)
    chg = np.zeros((n, n), np.bool_)
    chg[1:-1, 1:-1] = True
    sweeps = work = 0
    while chg.any() and sweeps < max_sweeps:
        g1, chg1 = g.copy(), np.zeros((n, n), np.bool_)
        for r in regs:
            if sweeps == 0 or ring_dirty(chg, r):
                fill_region(h, g, g1, chg1, *r, eps)
                work += 1
        g, chg = g1, chg1
        sweeps += 1
    return g, sweeps, work


@njit(cache=True)
def downstream_max(w, ri, rj, d):
    """For every cell, the largest d on its flow path to the sea (itself
    included). Same along-the-flow form as the erosion update, so in a real
    build it would use the same edge summaries; here it is one ordered pass."""
    n0, n1 = w.shape
    out = d.copy()
    order = np.argsort(w.ravel())
    for q in range(order.size):
        i = order[q] // n1
        j = order[q] % n1
        ii = ri[i, j]
        jj = rj[i, j]
        if (ii != i or jj != j) and out[ii, jj] > out[i, j]:
            out[i, j] = out[ii, jj]
    return out


def step_lakes(h, A, dh_prev, w, p, N=None, phase=0, shifted=True,
               rtol=0.01, max_sweeps=10**6, eps=1e-3, summaries=False, path_bound=False):
    """One timestep with lakes. Per step: sweep the water surface, freeze
    flow directions on it, sweep drainage area, sweep the elevation
    increment. Returns h, A, dh, w and per-step costs
    (fill sweeps, fills/window, area sweeps, area solves/window,
     erosion sweeps, erosion solves/window).

    Starting the water surface from above: no water level can rise by more
    than the largest rise of the terrain since the last fill, so last step's
    surface plus that one number is everywhere at or above the answer. With
    no previous surface (w is None) start above the highest ground."""
    n = h.shape[0]
    dx = p["dx"]
    regs = [(1, n - 1, 1, n - 1)] if N is None else windows(n, N, phase, shifted)
    k = len(regs)
    inner = np.zeros((n, n), np.bool_)
    inner[1:-1, 1:-1] = True

    if w is None:
        start = np.full((n, n), h.max() + 1.0)
    elif path_bound:
        # tighter: a cell's water can rise by at most the largest terrain rise
        # anywhere along its old flow path to the sea
        ri0, rj0, _ = receivers(w, dx)
        start = w + downstream_max(w, ri0, rj0, np.maximum(dh_prev, 0.0))
    else:
        start = w + max(float(dh_prev.max()), 0.0)
    start[~inner] = h[~inner]
    w, sf, wf = fill(h, start, regs, eps)
    if summaries:
        h1, A, ne = solve_by_summaries(h, w, p, regs)
        if p["D"] > 0:
            h1 = diffuse(h1, p["D"], p["dt"], dx)
        return h1, A, h1 - h, w, (sf, wf / k, 1, 2.0, 1, 1.0 + ne / inner.sum())
    ri, rj, rd = receivers(w, dx)

    chg, sa, wa = inner.copy(), 0, 0
    while chg.any():
        A1, chg1 = A.copy(), np.zeros((n, n), np.bool_)
        for r in regs:
            if sa == 0 or ring_dirty(chg, r):
                accumulate_region(w, A, ri, rj, A1, chg1, *r, dx)
                wa += 1
        A, chg = A1, chg1
        sa += 1

    lim = float(p["U"].max()) * p["dt"]
    tol = p.get("tol", rtol * lim)
    hg = h + np.clip(dh_prev, -lim, lim)
    chg, se, we = inner.copy(), 0, 0
    while chg.any() and se < max_sweeps:
        h1, chg1 = hg.copy(), np.zeros((n, n), np.bool_)
        for r in regs:
            if se == 0 or ring_dirty(chg, r):
                erode_lake_region(h, hg, w, A, ri, rj, rd, h1, chg1, *r,
                                  p["U"], p["K"], p["m"], p["dt"], tol)
                we += 1
        hg, chg = h1, chg1
        se += 1
    h1 = hg
    if p["D"] > 0:
        h1 = diffuse(h1, p["D"], p["dt"], dx)
    return h1, A, h1 - h, w, (sf, wf / k, sa, wa / k, se, we / k)


# ------------------------------------------------------- edge summaries ----
# With flow directions frozen for the step, drainage area and the implicit
# erosion update are both linear along flow paths. So a window can summarise
# itself exactly at its edge without knowing anything outside:
#   area:    how much area each exit cell collects inside the window, and
#            which exit each entry cell's water leaves by;
#   erosion: for each cell, new h = a + b * (new h of the first cell its
#            flow path reaches outside the window).
# A small solve over edge cells only then links the windows, and each window
# finishes locally. No sweeps, no tolerance.

@njit(cache=True)
def summarize_region(h0, w, A, ri, rj, rd, wid, last, a, b, e, i0, i1, j0, j1,
                     U, K, m, dt, do_erosion):
    """Per-window pass. Fills last (the cell where each cell's flow path
    leaves the window) and, if do_erosion, the affine summary a, b, e."""
    nj = j1 - j0
    n1 = h0.shape[1]
    me = wid[i0, j0]
    order = np.argsort(w[i0:i1, j0:j1].ravel())
    for q in range(order.size):                  # lowest first
        p = order[q]
        gi = p // nj + i0
        gj = p % nj + j0
        ii = ri[gi, gj]
        jj = rj[gi, gj]
        inside = wid[ii, jj] == me
        if not do_erosion:
            last[gi, gj] = last[ii, jj] if inside else gi * n1 + gj
            continue
        if w[gi, gj] > h0[gi, gj] or (ii == gi and jj == gj):
            a[gi, gj] = h0[gi, gj] + U[gi, gj] * dt
            b[gi, gj] = 0.0
            e[gi, gj] = -1
            continue
        f = K * A[gi, gj] ** m * dt / rd[gi, gj]
        al = (h0[gi, gj] + U[gi, gj] * dt) / (1.0 + f)
        be = f / (1.0 + f)
        if w[ii, jj] > h0[ii, jj]:               # drains into water: fixed level
            a[gi, gj] = al + be * w[ii, jj]
            b[gi, gj] = 0.0
            e[gi, gj] = -1
        elif inside:
            a[gi, gj] = al + be * a[ii, jj]
            b[gi, gj] = be * b[ii, jj]
            e[gi, gj] = e[ii, jj]
        else:
            a[gi, gj] = al
            b[gi, gj] = be
            e[gi, gj] = ii * n1 + jj


@njit(cache=True)
def edge_cells(w, ri, rj, wid):
    """Cells on cross-window flow links, highest water surface first.
    kind bit 1: exit (its receiver is in another window); bit 2: entry."""
    n0, n1 = w.shape
    kind = np.zeros((n0, n1), np.int8)
    for i in range(1, n0 - 1):
        for j in range(1, n1 - 1):
            ii = ri[i, j]
            jj = rj[i, j]
            if wid[ii, jj] != wid[i, j]:
                kind[i, j] |= 1
                if wid[ii, jj] >= 0:
                    kind[ii, jj] |= 2
    cells = np.nonzero(kind.ravel())[0]
    order = np.argsort(-w.ravel()[cells])
    return cells[order], kind


@njit(cache=True)
def link_area(cells, kind, ri, rj, wid, a_int, last, Aex):
    """Edge-only solve for drainage area: total area leaving each exit cell."""
    n1 = a_int.shape[1]
    T = np.zeros(a_int.size)                     # inflow arriving at an entry cell
    X = np.zeros(a_int.size)                     # through-flow collected at an exit cell
    for c in cells:
        i = c // n1
        j = c % n1
        if kind[i, j] & 2:
            X[last[i, j]] += T[c]
        if kind[i, j] & 1:
            tot = a_int[i, j] + X[c]
            Aex[i, j] = tot
            ii = ri[i, j]
            jj = rj[i, j]
            if wid[ii, jj] >= 0:
                T[ii * n1 + jj] += tot


@njit(cache=True)
def link_erosion(cells, kind, a, b, e, h1):
    """Edge-only solve for elevation: entry cells, lowest first."""
    n1 = a.shape[1]
    for q in range(cells.size - 1, -1, -1):
        c = cells[q]
        i = c // n1
        j = c % n1
        if kind[i, j] & 2:
            ee = e[i, j]
            h1[i, j] = a[i, j] + (b[i, j] * h1.ravel()[ee] if ee >= 0 else 0.0)


def solve_by_summaries(h, w, p, regs):
    """Exact area and erosion for one step. Returns h1 (before diffusion), A
    and the number of edge cells the linking solve touched."""
    n = h.shape[0]
    dx = p["dx"]
    ri, rj, rd = receivers(w, dx)
    wid = np.full((n, n), -1, np.int32)
    for q, (i0, i1, j0, j1) in enumerate(regs):
        wid[i0:i1, j0:j1] = q
    cells, kind = edge_cells(w, ri, rj, wid)
    nochg = np.zeros((n, n), np.bool_)
    z = np.zeros((n, n))
    last = np.zeros((n, n), np.int64)
    a, b, e = z.copy(), z.copy(), np.full((n, n), -1, np.int64)

    a_int = z.copy()
    for r in regs:                               # pass 1: interior area, exit pointers
        accumulate_region(w, z, ri, rj, a_int, nochg, *r, dx)
        summarize_region(h, w, a_int, ri, rj, rd, wid, last, a, b, e, *r,
                         p["U"], p["K"], p["m"], p["dt"], False)
    Aex = z.copy()
    link_area(cells, kind, ri, rj, wid, a_int, last, Aex)
    A = z.copy()
    for r in regs:                               # pass 2: area with exact inflow, then summaries
        accumulate_region(w, Aex, ri, rj, A, nochg, *r, dx)
        summarize_region(h, w, A, ri, rj, rd, wid, last, a, b, e, *r,
                         p["U"], p["K"], p["m"], p["dt"], True)
    h1 = h.copy()
    link_erosion(cells, kind, a, b, e, h1)
    ext = np.where(e >= 0, h1.ravel()[np.maximum(e, 0)], 0.0)
    h1[1:-1, 1:-1] = (a + b * ext)[1:-1, 1:-1]   # finish: purely local
    return h1, A, cells.size


def global_fill(h, eps=1e-3):
    """Reference water surface: one fill over the whole grid."""
    n = h.shape[0]
    g = h.copy()
    out = h.copy()
    fill_region(h, g, out, np.zeros((n, n), np.bool_), 1, n - 1, 1, n - 1, eps)
    return out
