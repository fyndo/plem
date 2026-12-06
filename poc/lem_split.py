"""Split-flow routing through the tile tree.

Each cell divides its flow among all lower neighbours, so a cell no longer
has one exit from its tile. A tile's summary is therefore a small matrix:
  area:    A at its exit cells   = aint + G . (inflow at its entry cells)
  erosion: new h at entry cells  = a    + H . (pull on its exit cells from outside)
Four children combine into their parent by eliminating the cells on the
seams between them (a dense solve the size of the seam); the root has
nothing outside it, so values come back down the tree and each tile
finishes with one local pass. With flow directions frozen for the step the
whole thing is linear and exact, like the single-receiver version."""
import time
import numpy as np
from numba import njit
from scipy.linalg import solve_triangular
import scipy.sparse as sp
from lem_graph import fill, hillslope, downstream_max

BIG = 1 << 20


# ---------------------------------------------------------------- kernels ----
@njit(cache=True)
def link_weights(w, ptr, idx, dist, face, size, fixed, p):
    """Share of each cell's flow on each link: (contour length) * slope^p over
    the lower neighbours, normalised. Also the steepest receiver."""
    n = w.size
    wt = np.zeros(idx.size)
    rcv = np.arange(n)
    for x in range(n):
        if fixed[x]:
            continue
        tot = best = 0.0
        for k in range(ptr[x], ptr[x + 1]):
            y = idx[k]
            s = (w[x] - w[y]) / dist[k]
            if s > 0.0:
                c = 0.5 * face[k] if face[k] > 0 else 0.354 * min(size[x], size[y])
                wt[k] = c * s ** p
                tot += wt[k]
                if s > best:
                    best = s; rcv[x] = y
        for k in range(ptr[x], ptr[x + 1]):
            if wt[k] > 0.0:
                wt[k] /= tot
    return wt, rcv


@njit(cache=True)
def tile_area(ordn, loc, ptr, idx, tid, me, wt, area, Qin, A):
    """Area inside one tile given the inflow Qin at its cells. ordn: the
    tile's cells from highest to lowest water surface."""
    m = ordn.size
    a = np.empty(m)
    for q in range(m):
        loc[ordn[q]] = q
        a[q] = area[ordn[q]] + Qin[ordn[q]]
    for q in range(m):
        x = ordn[q]
        for k in range(ptr[x], ptr[x + 1]):
            if wt[k] > 0.0 and tid[idx[k]] == me:
                a[loc[idx[k]]] += a[q] * wt[k]
    for q in range(m):
        A[ordn[q]] = a[q]


@njit(cache=True)
def tile_matrix(ordn, loc, ptr, idx, tid, me, wl, alpha, Y, X):
    """P[i, j]: how much of a unit put in at entry cell Y[j] arrives at exit
    cell X[i], following link weights wl inside the tile. a[j]: the sum of
    alpha over everything that unit passes through."""
    m = ordn.size
    P = np.zeros((X.size, Y.size))
    a = np.zeros(Y.size)
    for q in range(m):
        loc[ordn[q]] = q
    v = np.zeros(m)
    for j in range(Y.size):
        v[:] = 0.0
        q0 = loc[Y[j]]
        v[q0] = 1.0
        for q in range(q0, m):
            vq = v[q]
            if vq == 0.0:
                continue
            x = ordn[q]
            a[j] += vq * alpha[x]
            for k in range(ptr[x], ptr[x + 1]):
                if wl[k] != 0.0 and tid[idx[k]] == me:
                    v[loc[idx[k]]] += vq * wl[k]
        for i in range(X.size):
            P[i, j] = v[loc[X[i]]]
    return P, a


@njit(cache=True)
def erosion_coeffs(h0, w, A, wt, ptr, idx, dist, fixed, U, K, m, dt, deep):
    """Implicit stream power with split flow, written per cell as
    new h = alpha + sum over links of bl * (new h of that receiver).
    Receivers that are fixed or under deep water are known levels and go
    into alpha. Cells under deep water only get uplift."""
    alpha = h0.copy()
    bl = np.zeros(idx.size)
    for x in range(h0.size):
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
                    den += f
                    if fixed[y]:
                        num += f * h0[y]
                    elif w[y] - h0[y] > deep:
                        num += f * w[y]
                    else:
                        bl[k] = f
            for k in range(ptr[x], ptr[x + 1]):
                bl[k] /= den
        alpha[x] = num / den
    return alpha, bl


@njit(cache=True)
def tile_erode(ordn, ptr, idx, bl, alpha, h1):
    for q in range(ordn.size - 1, -1, -1):
        x = ordn[q]
        s = alpha[x]
        for k in range(ptr[x], ptr[x + 1]):
            if bl[k] != 0.0:
                s += bl[k] * h1[idx[k]]
        h1[x] = s


# ------------------------------------------------------------------- tree ----
class Node:
    pass


def build_tree(M):
    """The region tree of a mesh: internal nodes have 2 to 4 children,
    leaves are tiles."""
    rep = np.array([nodes[0] for _, nodes, _ in M.tiles])
    treg = M.reg[:, rep]                                   # region id of each tile at each depth

    def make(tiles, d):
        nd = Node()
        nd.depth = d
        nd.id = int(treg[d, tiles[0]])
        if tiles.size == 1:
            nd.tile, nd.children = int(tiles[0]), []
            return nd
        nd.tile = -1
        sub = treg[d + 1, tiles]
        nd.children = [make(tiles[sub == s], d + 1) for s in np.unique(sub)]
        return nd
    M.tree = make(np.arange(len(M.tiles)), 0)
    M.src = np.repeat(np.arange(M.n), np.diff(M.ptr))
    M.pos = np.zeros(M.n, np.int64)
    return M.tree


def _combine(nd, kids, rkey, ckey, lr, lc, lw, pos, want_matrix, wkey):
    """Join the children's summaries (matrix M over rows R, columns C, and a
    constant c over R) across the links between them. Links (lr, lc, lw)
    feed weight * value[row cell lr] into column cell lc.
        value_R = c + M (links . value_R + outside_C)
    Only the row cells that have links (the seam) need a solve."""
    R = np.concatenate([k.R for k in kids]); C = np.concatenate([k.C for k in kids])
    c = np.concatenate([k.c for k in kids])
    Mc = np.zeros((R.size, C.size))
    r0 = c0 = 0
    for k in kids:
        Mc[r0:r0 + k.R.size, c0:c0 + k.C.size] = k.M
        r0 += k.R.size; c0 += k.C.size
    pos[R] = np.arange(R.size); ri = pos[lr]
    pos[C] = np.arange(C.size); ci = pos[lc]
    # seam rows in dependency order (wkey: upstream first for area, downstream
    # first for erosion), which makes the seam system triangular: no factorising
    Rj = np.unique(ri)
    Rj = Rj[np.argsort(wkey[R[Rj]], kind="stable")]
    pos[R[Rj]] = np.arange(Rj.size); rinv = pos[lr]
    Ci, cinv = np.unique(ci, return_inverse=True)
    Lk = sp.csr_matrix((lw, (cinv, rinv)), shape=(Ci.size, Rj.size))
    ML = (Lk.T @ Mc[:, Ci].T).T
    nd.lu = (np.eye(Rj.size) - ML[Rj]) if Rj.size else None
    Rp = np.nonzero(rkey[R] < nd.depth)[0]
    Cp = np.nonzero(ckey[C] < nd.depth)[0]
    nd.seam, nd.cseam, nd.Mseam = R[Rj], c[Rj], Mc[np.ix_(Rj, Cp)]
    nd.R, nd.C = R[Rp], C[Cp]
    nd.lr, nd.lc, nd.lw = lr, lc, lw
    if want_matrix:
        if Rj.size:
            nd.c = c[Rp] + ML[Rp] @ solve_triangular(nd.lu, nd.cseam, lower=True, unit_diagonal=True, check_finite=False)
            nd.M = Mc[np.ix_(Rp, Cp)] + ML[Rp] @ solve_triangular(nd.lu, nd.Mseam, lower=True, unit_diagonal=True, check_finite=False)
        else:
            nd.c, nd.M = c[Rp], Mc[np.ix_(Rp, Cp)]


def _solve(M, wl, alpha, ordn, links, rkey, ckey, row_is_exit, stats, wkey):
    """Up the tree building summaries, then down it. Returns val (the solved
    value at every seam cell) and acc (what arrives from outside at every
    tile's column cells... i.e. inflow for area, outside pull for erosion)."""
    lkey, lx, ly, lwt = links
    val = np.full(M.n, np.nan)
    acc = np.zeros(M.n)

    def up(nd, top):
        if not nd.children:
            t, nodes, _ = M.tiles[nd.tile]
            o = ordn[nd.tile]
            X = o[rkey[o] < BIG] if row_is_exit else o[ckey[o] < BIG]     # exit cells
            Y = o[ckey[o] < BIG] if row_is_exit else o[rkey[o] < BIG]     # entry cells
            P, a = tile_matrix(o, M.loc, M.ptr, M.idx, M.tid, t, wl, alpha, Y, X)
            if row_is_exit:                        # area: rows are exits, constant = area with no inflow
                tile_area(o, M.loc, M.ptr, M.idx, M.tid, t, wl, M.area, acc, val)
                nd.R, nd.C, nd.M, nd.c = X, Y, P, val[X].copy()
            else:                                  # erosion: rows are entries
                nd.R, nd.C, nd.M, nd.c = Y, X, P.T.copy(), a
            stats[0] += X.size * Y.size
            return
        for k in nd.children:
            up(k, False)
        a, b = np.searchsorted(lkey, nd.id), np.searchsorted(lkey, nd.id, "right")
        lr, lc = (lx[a:b], ly[a:b]) if row_is_exit else (ly[a:b], lx[a:b])
        _combine(nd, nd.children, rkey, ckey, lr, lc, lwt[a:b], M.pos, not top, wkey)
        stats[1] += nd.seam.size ** 2
        stats[2] = max(stats[2], nd.seam.size)
        for k in nd.children:
            k.M = None

    def down(nd):
        if not nd.children:
            return
        if nd.seam.size:
            v = solve_triangular(nd.lu, nd.cseam + nd.Mseam @ acc[nd.C], lower=True, unit_diagonal=True, check_finite=False)
            val[nd.seam] = v
            np.add.at(acc, nd.lc, nd.lw * val[nd.lr])
        for k in nd.children:
            down(k)
        nd.lu = nd.Mseam = None

    up(M.tree, True)
    val[:] = np.nan
    down(M.tree)
    return val, acc


def step(M, st, p, eps=5e-6):
    """One timestep with split flow. p["p"]: split exponent (default 1)."""
    if not hasattr(M, "tree"):
        build_tree(M)
    T = {}
    t0 = time.time()
    h = st["h"]
    pe = p.get("p", 1.0)
    Kc = p["K"] if np.ndim(p["K"]) else np.full(M.n, float(p["K"]))
    if st.get("w") is None:
        start = np.full(M.n, h.max() + 1.0)
    else:
        _, rcv0 = link_weights(st["w"], M.ptr, M.idx, M.dist, M.face, M.size, M.fixed, pe)
        start = st["w"] + downstream_max(st["w"], rcv0, np.maximum(st["dh"], 0.0))
    start[M.fixed] = h[M.fixed]
    w, sf, wf = fill(M, h, start, eps)
    T["fill"] = time.time() - t0; t0 = time.time()
    wt, rcv = link_weights(w, M.ptr, M.idx, M.dist, M.face, M.size, M.fixed, pe)
    ordn = [nodes[np.argsort(-w[nodes], kind="stable")] for _, nodes, _ in M.tiles]

    # links between tiles, and the tree depth each one belongs to
    cross = np.nonzero((wt > 0) & (M.tid[M.src] != M.tid[M.idx]) & ~M.fixed[M.idx])[0]
    kx, ky = M.src[cross], M.idx[cross]
    lam = (M.reg[:, kx] == M.reg[:, ky]).sum(0) - 1
    lout = np.full(M.n, BIG); np.minimum.at(lout, kx, lam)
    lin = np.full(M.n, BIG); np.minimum.at(lin, ky, lam)
    key = M.reg[lam, kx]
    o = np.argsort(key, kind="stable")
    cross, kx, ky, key = cross[o], kx[o], ky[o], key[o]
    stats = np.zeros(3, np.int64)

    # drainage area: rows = exit cells, columns = entry cells
    val, Qin = _solve(M, wt, np.zeros(M.n), ordn, (key, kx, ky, wt[cross]), lout, lin, True, stats, -w)
    A = np.zeros(M.n)
    for (t, nodes, _), o in zip(M.tiles, ordn):
        tile_area(o, M.loc, M.ptr, M.idx, M.tid, t, wt, M.area, Qin, A)
    A[M.fixed] = M.area[M.fixed]
    T["area"] = time.time() - t0; t0 = time.time()

    # erosion: rows = entry cells, columns = exit cells
    alpha, bl = erosion_coeffs(h, w, A, wt, M.ptr, M.idx, M.dist, M.fixed, p["U"], Kc, p["m"], p["dt"], p.get("deep", 10.0))
    h1, _ = _solve(M, bl, alpha, ordn, (key, kx, ky, bl[cross]), lin, lout, False, stats, w)
    h1[M.fixed] = h[M.fixed]
    for (t, nodes, _), o in zip(M.tiles, ordn):
        tile_erode(o, M.ptr, M.idx, bl, alpha, h1)
    assert np.isfinite(h1).all()
    T["erosion"] = time.time() - t0; t0 = time.time()
    h1 = hillslope(M, h1, p)
    T["diffusion"] = time.time() - t0
    cx, cy = M.bx + 0.5 * M.sz, M.by + 0.5 * M.sz
    rd = np.hypot(cx[rcv] - cx, cy[rcv] - cy) * M.dxf
    cost = dict(fills=wf, fill_sweeps=sf, ports=int(((lout < BIG) | (lin < BIG)).sum()),
                tile_matrix=int(stats[0]), seam_matrix=int(stats[1]), max_seam=int(stats[2]), time=T)
    return dict(h=h1, w=w, dh=h1 - h, A=A, rcv=rcv, rd=np.where(rd > 0, rd, 1.0)), cost
