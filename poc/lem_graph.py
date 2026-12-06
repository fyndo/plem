"""Disposable POC, part 2: the same model on a quadtree of tiles.

Every leaf tile is an N x N grid; a tile at level L covers 1/2^L of the world
side, so deeper tiles have finer cells. Cells are nodes of a graph (each knows
its touching neighbours, distances and shared face lengths), so one set of
kernels serves any mix of resolutions.

Per step:
  1. water surface: leaf tiles fill from above, swept until consistent;
  2. drainage area and erosion: each leaf summarises itself at its edge, the
     summaries are combined up the quadtree and resolved back down, and each
     leaf finishes locally. Exact for the frozen flow graph.
"""
import numpy as np
from numba import njit


# ----------------------------------------------------------------- noise ----
def _hash01(a, b, c=0, d=0):
    """Deterministic pseudo-random numbers in [0, 1) from integer arrays."""
    with np.errstate(over="ignore"):
        x = (np.asarray(a, np.uint64) * np.uint64(0x9E3779B97F4A7C15)
             ^ np.asarray(b, np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
             ^ np.asarray(c, np.uint64) * np.uint64(0x165667B19E3779F9)
             ^ np.asarray(d, np.uint64) * np.uint64(0x27D4EB2F165667C5))
        x ^= x >> np.uint64(33); x *= np.uint64(0xFF51AFD7ED558CCD)
        x ^= x >> np.uint64(33); x *= np.uint64(0xC4CEB9FE1A85EC53)
        x ^= x >> np.uint64(33)
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def fbm(x, y, seed, lam_max, lam_min, size=None, H=0.8):
    """Fractal noise in roughly [-1, 1] as a function of position (metres),
    so every mesh sees the same field. Octaves run from wavelength lam_max
    down to lam_min; a cell of the given size only receives octaves it can
    resolve (wavelength >= 2 cells), so refining a cell adds detail to the
    field without changing what the coarse cell already saw."""
    out = np.zeros(np.shape(x))
    tot, lam, o = 0.0, float(lam_max), 0
    while lam >= lam_min:
        gx, gy = x / lam + 1000.0, y / lam + 1000.0
        ix, iy = np.floor(gx).astype(np.int64), np.floor(gy).astype(np.int64)
        fx, fy = gx - ix, gy - iy
        fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        v = ((1 - fx) * (1 - fy) * _hash01(ix, iy, seed, o) + fx * (1 - fy) * _hash01(ix + 1, iy, seed, o)
             + (1 - fx) * fy * _hash01(ix, iy + 1, seed, o) + fx * fy * _hash01(ix + 1, iy + 1, seed, o))
        amp = (lam / lam_max) ** H
        keep = 1.0 if size is None else (lam >= 2.0 * size)
        out += amp * (2 * v - 1) * keep
        tot += amp
        lam /= 2.0; o += 1
    return out / tot * 2.0


# ------------------------------------------------------------------ mesh ----
@njit(cache=True)
def _neighbours(raster, bx, by, sz, dxf):
    n = bx.size
    F = raster.shape[0]
    cap = 16
    nb = np.full((n, cap), -1, np.int64)
    cnt = np.zeros(n, np.int64)
    for x in range(n):
        s = sz[x]
        for t in range(-1, s + 1):
            for side in range(4):
                if side == 0:
                    yy, xx = by[x] - 1, bx[x] + t
                elif side == 1:
                    yy, xx = by[x] + s, bx[x] + t
                elif side == 2:
                    yy, xx = by[x] + t, bx[x] - 1
                else:
                    yy, xx = by[x] + t, bx[x] + s
                if yy < 0 or xx < 0 or yy >= F or xx >= F:
                    continue
                o = raster[yy, xx]
                seen = False
                for q in range(cnt[x]):
                    if nb[x, q] == o:
                        seen = True
                        break
                if not seen:
                    nb[x, cnt[x]] = o
                    cnt[x] += 1
    ptr = np.zeros(n + 1, np.int64)
    ptr[1:] = np.cumsum(cnt)
    idx = np.empty(ptr[-1], np.int64)
    dist = np.empty(ptr[-1])
    face = np.empty(ptr[-1])
    for x in range(n):
        cx = bx[x] + 0.5 * sz[x]
        cy = by[x] + 0.5 * sz[x]
        for q in range(cnt[x]):
            o = nb[x, q]
            k = ptr[x] + q
            idx[k] = o
            dist[k] = dxf * np.hypot(bx[o] + 0.5 * sz[o] - cx, by[o] + 0.5 * sz[o] - cy)
            ox = min(bx[x] + sz[x], bx[o] + sz[o]) - max(bx[x], bx[o])
            oy = min(by[x] + sz[x], by[o] + sz[o]) - max(by[x], by[o])
            face[k] = dxf * max(ox, oy, 0)       # corner contact: both <= 0
    return ptr, idx, dist, face


class Mesh:
    """leaves: list of (level, tx, ty). N cells per tile side, S world side (m).
    single=True puts every cell in one region (the single-domain reference)."""

    def __init__(self, leaves, N, S, single=False):
        self.leaves, self.N, self.S = list(leaves), N, S
        Lmax = max(L for L, _, _ in leaves)
        F = N << Lmax
        self.F, self.Lmax, self.dxf = F, Lmax, S / F
        bx, by, sz, lf = [], [], [], []
        jj, ii = np.meshgrid(np.arange(N), np.arange(N))
        for q, (L, tx, ty) in enumerate(leaves):
            s = 1 << (Lmax - L)
            bx.append((tx * N * s + jj * s).ravel()); by.append((ty * N * s + ii * s).ravel())
            sz.append(np.full(N * N, s)); lf.append(np.full(N * N, q))
        self.bx, self.by, self.sz, leaf = map(np.concatenate, (bx, by, sz, lf))
        self.n = n = self.bx.size
        raster = np.full((F, F), -1, np.int64)
        for s in np.unique(self.sz):
            m = np.nonzero(self.sz == s)[0]
            for a in range(s):
                for b in range(s):
                    raster[self.by[m] + a, self.bx[m] + b] = m
        assert (raster >= 0).all(), "leaves do not tile the world"
        self.raster = raster
        self.ptr, self.idx, self.dist, self.face = _neighbours(raster, self.bx, self.by, self.sz, self.dxf)
        # a fixed random number per directed link, hashed from absolute cell
        # positions so it is the same in every mesh that contains the link
        u = np.uint64((1 << 30) // F)
        src = np.repeat(np.arange(n), np.diff(self.ptr))
        self.jit = 2.0 * _hash01(self.bx[src].astype(np.uint64) * u, self.by[src].astype(np.uint64) * u,
                                 self.bx[self.idx].astype(np.uint64) * u + self.sz[self.idx].astype(np.uint64),
                                 self.by[self.idx].astype(np.uint64) * u + self.sz[src].astype(np.uint64)) - 1.0
        self.size = self.sz * self.dxf
        self.area = self.size ** 2
        self.fixed = (self.bx == 0) | (self.by == 0) | (self.bx + self.sz == F) | (self.by + self.sz == F)
        self.leaf = leaf
        # region id of every cell at every tree depth (-1 for fixed cells)
        base = np.cumsum([0] + [4 ** d for d in range(Lmax + 1)])
        depth = 0 if single else Lmax
        self.depth = depth
        self.reg = np.full((depth + 1, n), -1, np.int64)
        for d in range(depth + 1):
            ids = np.empty(len(leaves), np.int64)
            for q, (L, tx, ty) in enumerate(leaves):
                if single:
                    ids[q] = 0
                elif L >= d:
                    ids[q] = base[d] + (tx >> (L - d)) + (ty >> (L - d)) * (1 << d)
                else:
                    ids[q] = base[L] + tx + ty * (1 << L)
            self.reg[d] = np.where(self.fixed, -1, ids[leaf])
        self.tid = self.reg[depth]               # finest regions = the solve units
        self.tiles = []
        for t in np.unique(self.tid[self.tid >= 0]):
            nodes = np.nonzero(self.tid == t)[0]
            nb = np.unique(np.concatenate([self.idx[self.ptr[x]:self.ptr[x + 1]] for x in nodes]))
            self.tiles.append((int(t), nodes, nb[self.tid[nb] != t]))
        self.loc = np.zeros(n, np.int64)

    def to_raster(self, f):
        return f[self.raster]


# ---------------------------------------------------------------- kernels ----
@njit(cache=True)
def _push(key, idx, size, v, c):
    k = size
    while k > 0:
        par = (k - 1) >> 1
        if key[par] <= v:
            break
        key[k] = key[par]; idx[k] = idx[par]
        k = par
    key[k] = v; idx[k] = c
    return size + 1


@njit(cache=True)
def _pop(key, idx, size):
    v0 = key[0]; c0 = idx[0]
    size -= 1
    v = key[size]; c = idx[size]
    k = 0
    while True:
        ch = 2 * k + 1
        if ch >= size:
            break
        if ch + 1 < size and key[ch + 1] < key[ch]:
            ch += 1
        if key[ch] >= v:
            break
        key[k] = key[ch]; idx[k] = idx[ch]
        k = ch
    key[k] = v; idx[k] = c
    return v0, c0, size


@njit(cache=True)
def receivers(w, ptr, idx, dist, fixed, jit, strength):
    """Receiver of each cell: the lower neighbour with the steepest slope,
    where each link's slope is scaled by (1 + strength * its fixed random
    number). With strength 0 this is plain steepest descent, which locks
    flow to grid directions; the jitter lets paths sidestep."""
    n = w.size
    rcv = np.arange(n)
    rd = np.ones(n)
    for x in range(n):
        if fixed[x]:
            continue
        best = 0.0
        for k in range(ptr[x], ptr[x + 1]):
            s = (w[x] - w[idx[k]]) / dist[k]
            if s > 0.0:
                s *= 1.0 + strength * jit[k]
                if s > best:
                    best = s; rcv[x] = idx[k]; rd[x] = dist[k]
    return rcv, rd


@njit(cache=True)
def fill_tile(h, g, out, chg, nodes, ring, loc, ptr, idx, dist, tid, me, eps):
    """Fill one tile from above given the water surface g on its ring."""
    m = nodes.size
    cap = ring.size + 8
    for q in range(m):
        loc[nodes[q]] = q
        cap += ptr[nodes[q] + 1] - ptr[nodes[q]]
    tent = np.full(m, np.inf)
    done = np.zeros(m, np.bool_)
    key = np.empty(cap); hid = np.empty(cap, np.int64)
    size = 0
    for s in ring:
        size = _push(key, hid, size, g[s], -(s + 1))
    while size > 0:
        v, c, size = _pop(key, hid, size)
        if c < 0:
            x = -c - 1
        else:
            if done[c] or v > tent[c]:
                continue
            done[c] = True
            x = nodes[c]
        for k in range(ptr[x], ptr[x + 1]):
            y = idx[k]
            if tid[y] != me:
                continue
            q = loc[y]
            if done[q]:
                continue
            cnd = max(h[y], v + eps * dist[k])
            if cnd < tent[q]:
                tent[q] = cnd
                size = _push(key, hid, size, cnd, q)
    for q in range(m):
        x = nodes[q]
        chg[x] = abs(tent[q] - g[x]) > 1e-9
        out[x] = tent[q]


@njit(cache=True)
def accumulate_tile(w, Ain, rcv, area, nodes, ring, loc, tid, me, Aout):
    m = nodes.size
    a = np.empty(m)
    for q in range(m):
        loc[nodes[q]] = q
        a[q] = area[nodes[q]]
    for s in ring:
        r = rcv[s]
        if r != s and tid[r] == me:
            a[loc[r]] += Ain[s]
    order = np.argsort(w[nodes])
    for k in range(m - 1, -1, -1):
        q = order[k]
        r = rcv[nodes[q]]
        if r != nodes[q] and tid[r] == me:
            a[loc[r]] += a[q]
    for q in range(m):
        Aout[nodes[q]] = a[q]


@njit(cache=True)
def summarize_tile(h0, w, A, rcv, rd, nodes, tid, me, last, a, b, e, U, K, m, dt, deep, do_erosion):
    """Exit pointer of every cell; if do_erosion also new h = a + b * new h[e]."""
    order = np.argsort(w[nodes])
    for k in range(order.size):
        x = nodes[order[k]]
        r = rcv[x]
        inside = tid[r] == me
        if not do_erosion:
            last[x] = last[r] if (inside and r != x) else x
            continue
        if w[x] - h0[x] > deep or r == x:        # under deep water: bed uplift only
            a[x] = h0[x] + U[x] * dt; b[x] = 0.0; e[x] = -1
            continue
        f = K[x] * A[x] ** m * dt / rd[x]
        al = (h0[x] + U[x] * dt) / (1.0 + f)
        be = f / (1.0 + f)
        if w[r] - h0[r] > deep:                  # drains into deep water: fixed level
            a[x] = al + be * w[r]; b[x] = 0.0; e[x] = -1
        elif inside:                             # dry or puddled: regrade toward the receiver
            a[x] = al + be * a[r]; b[x] = be * b[r]; e[x] = e[r]
        else:
            a[x] = al; b[x] = be; e[x] = r


@njit(cache=True)
def downstream_max(w, rcv, d):
    out = d.copy()
    order = np.argsort(w)
    for x in order:
        r = rcv[x]
        if r != x and out[r] > out[x]:
            out[x] = out[r]
    return out


@njit(cache=True)
def diffuse(h, ptr, idx, dist, face, area, fixed, D, dt):
    out = h.copy()
    for x in range(h.size):
        if fixed[x]:
            continue
        s = 0.0
        for k in range(ptr[x], ptr[x + 1]):
            s += face[k] * (h[idx[k]] - h[x]) / dist[k]
        out[x] = h[x] + D * dt * s / area[x]
    return out


@njit(cache=True)
def _diffuse_var(h, ptr, idx, dist, face, area, fixed, Dc, dt):
    out = h.copy()
    for x in range(h.size):
        if fixed[x]:
            continue
        s = 0.0
        for k in range(ptr[x], ptr[x + 1]):
            s += 0.5 * (Dc[x] + Dc[idx[k]]) * face[k] * (h[idx[k]] - h[x]) / dist[k]
        out[x] = h[x] + dt * s / area[x]
    return out


def hillslope(M, h, p):
    """Hillslope diffusion for one timestep (explicit, substepped).

    p["hl"], if set, is the rule that a level must not form valleys it cannot
    resolve: diffusion in each cell is raised until the hillslope length
    (where diffusion hands over to channel incision, (D / K)^(1 / (2m + 1)))
    is at least hl cells. Finer cells get less, so finer valleys appear only
    where the mesh can hold them. p["D"] is the physical floor."""
    hl = p.get("hl", 0.0)
    if not hl and p["D"] <= 0:
        return h
    Dc = np.maximum(p["D"], p["K"] * (hl * M.size) ** (2 * p["m"] + 1)) if hl else np.full(M.n, float(p["D"]))
    key = (hl, float(np.max(p["D"])), float(np.max(p["K"])))
    if getattr(M, "diffkey", None) != key:
        M.diffkey = key
        src = np.repeat(np.arange(M.n), np.diff(M.ptr))
        M.diffmax = (np.add.reduceat(0.5 * (Dc[src] + Dc[M.idx]) * M.face / M.dist, M.ptr[:-1]) / M.area)[~M.fixed].max()
    # p["nsub"]: a substep count imposed from outside, so that every level of
    # a stack takes the same substeps and identical cells get identical results
    nsub = max(int(np.ceil(p["dt"] * M.diffmax / 0.5)), int(p.get("nsub", 0)))
    M.last_nsub = nsub
    for _ in range(nsub):
        h = _diffuse_var(h, M.ptr, M.idx, M.dist, M.face, M.area, M.fixed, Dc, p["dt"] / nsub)
    return h


@njit(cache=True)
def ring_inflow(w, ptr, idx, dist, fixed, ring_area):
    """Rivers entering through the boundary: each boundary cell carrying
    area hands it to its steepest lower interior neighbour."""
    out = np.zeros(w.size)
    for x in range(w.size):
        if ring_area[x] <= 0.0:
            continue
        best, to = 0.0, -1
        for k in range(ptr[x], ptr[x + 1]):
            y = idx[k]
            if not fixed[y]:
                sl = (w[x] - w[y]) / dist[k]
                if sl > best:
                    best, to = sl, y
        if to >= 0:
            out[to] += ring_area[x]
    return out


# ------------------------------------------------- nested linking solves ----
@njit(cache=True)
def link_levels(w, rcv, reg, fixed):
    """lam[x]: deepest tree depth at which x and its receiver share a region
    (-1 if the receiver is fixed). ent[y]: smallest lam among links into y.
    A cell is an exit of its depth-k region iff lam < k, an entry iff ent < k."""
    D = reg.shape[0] - 1
    n = w.size
    lam = np.full(n, D, np.int64)
    ent = np.full(n, D, np.int64)
    for x in range(n):
        r = rcv[x]
        if fixed[x] or r == x:
            continue
        if fixed[r]:
            lam[x] = -1
            continue
        d = D
        while reg[d, x] != reg[d, r]:
            d -= 1
        lam[x] = d
        if d < ent[r]:
            ent[r] = d
    ports = np.nonzero((lam < D) | (ent < D))[0]
    return lam, ent, ports[np.argsort(-w[ports])]     # highest first


@njit(cache=True)
def nested_area(ports, lam, ent, rcv, reg, fixed, aint_leaf, last_leaf, stats):
    """Up the tree: each region learns, from its four children's edge data
    only, how much area each of its exits collects and which exit each entry
    leaves by. Down the tree: true inflows are handed to the children.
    Returns the true total area leaving every leaf exit."""
    D = reg.shape[0] - 1
    n = rcv.size
    aint = np.zeros((D + 1, n)); last = np.zeros((D + 1, n), np.int64)
    aint[D] = aint_leaf; last[D] = last_leaf
    T = np.zeros(n); X = np.zeros(n)
    for k in range(D - 1, 0, -1):                 # up: depth k regions from depth k+1
        for c in ports:
            T[c] = 0.0; X[c] = 0.0
        for c in ports:
            if ent[c] < k + 1:
                X[last[k + 1, c]] += T[c]
            if lam[c] < k + 1:
                tot = aint[k + 1, c] + X[c]
                r = rcv[c]
                if (not fixed[r]) and reg[k, r] == reg[k, c]:
                    T[r] += tot
                else:
                    aint[k, c] = tot
        for q in range(ports.size - 1, -1, -1):   # lowest first
            y = ports[q]
            if ent[y] < k + 1:
                c = last[k + 1, y]
                r = rcv[c]
                if (not fixed[r]) and reg[k, r] == reg[k, y]:
                    last[k, y] = last[k, r]
                else:
                    last[k, y] = c
    Atot = np.zeros(n)
    for c in ports:
        T[c] = 0.0
    for k in range(D):                            # down: hand true inflows to children
        work = 0
        for c in ports:
            X[c] = 0.0
        for c in ports:
            if ent[c] < k + 1:
                X[last[k + 1, c]] += T[c]
                work += 1
            if lam[c] < k + 1:
                Atot[c] = aint[k + 1, c] + X[c]
                r = rcv[c]
                if (not fixed[r]) and reg[k, r] == reg[k, c] and lam[c] == k:
                    T[r] += Atot[c]
                work += 1
        stats[k] = work
    return Atot


@njit(cache=True)
def nested_erosion(ports, ent, reg, fixed, a, b, e, h1):
    """Up: rewrite each entry's summary relative to ever larger regions.
    Down: resolve entry elevations region by region. Writes h1 at entries."""
    D = reg.shape[0] - 1
    n = a.size
    A_ = np.zeros((D + 1, n)); B_ = np.zeros((D + 1, n)); E_ = np.zeros((D + 1, n), np.int64)
    A_[D] = a; B_[D] = b; E_[D] = e
    for k in range(D - 1, 0, -1):
        for q in range(ports.size - 1, -1, -1):   # lowest first
            y = ports[q]
            if ent[y] >= k + 1:
                continue
            ee = E_[k + 1, y]
            if ee >= 0 and (not fixed[ee]) and reg[k, ee] == reg[k, y]:
                A_[k, y] = A_[k + 1, y] + B_[k + 1, y] * A_[k, ee]
                B_[k, y] = B_[k + 1, y] * B_[k, ee]
                E_[k, y] = E_[k, ee]
            else:
                A_[k, y] = A_[k + 1, y]; B_[k, y] = B_[k + 1, y]; E_[k, y] = ee
    for k in range(D):
        for q in range(ports.size - 1, -1, -1):
            y = ports[q]
            if ent[y] == k:                       # entries first exposed at this depth
                ee = E_[k + 1, y]
                h1[y] = A_[k + 1, y] + (B_[k + 1, y] * h1[ee] if ee >= 0 else 0.0)


# ------------------------------------------------------------------ step ----
def fill(mesh, h, start, eps, max_sweeps=5000):
    g = np.maximum(start, h)
    chg = ~mesh.fixed
    sweeps = work = 0
    while chg.any() and sweeps < max_sweeps:
        g1, chg1 = g.copy(), np.zeros(mesh.n, np.bool_)
        for t, nodes, ring in mesh.tiles:
            if sweeps == 0 or chg[ring].any():
                fill_tile(h, g, g1, chg1, nodes, ring, mesh.loc, mesh.ptr, mesh.idx,
                          mesh.dist, mesh.tid, t, eps)
                work += 1
        g, chg = g1, chg1
        sweeps += 1
    return g, sweeps, work / len(mesh.tiles)


def step(mesh, st, p, eps=5e-6):
    """Advance state st = dict(h, w, dh) by one timestep. eps is the water
    surface tilt per metre. Returns the new state and a cost dict."""
    M = mesh
    h = st["h"]
    js = p.get("jitter", 0.0)
    Kc = p["K"] if np.ndim(p["K"]) else np.full(M.n, float(p["K"]))
    if st.get("w") is None:
        start = np.full(M.n, h.max() + 1.0)
    else:
        rcv0, _ = receivers(st["w"], M.ptr, M.idx, M.dist, M.fixed, M.jit, js)
        start = st["w"] + downstream_max(st["w"], rcv0, np.maximum(st["dh"], 0.0))
    start[M.fixed] = h[M.fixed]
    w, sf, wf = fill(M, h, start, eps)
    rcv, rd = receivers(w, M.ptr, M.idx, M.dist, M.fixed, M.jit, js)
    lam, ent, ports = link_levels(w, rcv, M.reg, M.fixed)
    area = M.area
    if p.get("ring_area") is not None:
        area = M.area + ring_inflow(w, M.ptr, M.idx, M.dist, M.fixed, p["ring_area"])

    z = np.zeros(M.n)
    aint, last = z.copy(), np.arange(M.n)
    a, b, e = z.copy(), z.copy(), np.full(M.n, -1, np.int64)
    # water shallower than `deep` is a puddle the river regrades (a stand-in
    # for sediment filling it); deeper water is a lake whose bed does not erode
    args = (p["U"], Kc, p["m"], p["dt"], p.get("deep", 10.0))
    for t, nodes, ring in M.tiles:
        accumulate_tile(w, z, rcv, area, nodes, ring, M.loc, M.tid, t, aint)
        summarize_tile(h, w, aint, rcv, rd, nodes, M.tid, t, last, a, b, e, *args, False)
    stats = np.zeros(max(M.depth, 1), np.int64)
    Aex = nested_area(ports, lam, ent, rcv, M.reg, M.fixed, aint, last, stats)
    A = z.copy()
    for t, nodes, ring in M.tiles:
        accumulate_tile(w, Aex, rcv, area, nodes, ring, M.loc, M.tid, t, A)
        summarize_tile(h, w, A, rcv, rd, nodes, M.tid, t, last, a, b, e, *args, True)
    h1 = h.copy()
    nested_erosion(ports, ent, M.reg, M.fixed, a, b, e, h1)
    ext = np.where(e >= 0, h1[np.maximum(e, 0)], 0.0)
    h1 = np.where(M.fixed, h, a + b * ext)
    hmid = h1                                    # after erosion, before hillslope smoothing
    if p.get("ring_final") is not None:          # held cells take their end-of-step value for the smoothing stage
        h1 = np.where(M.fixed, p["ring_final"], h1)
    h1 = hillslope(M, h1, p)
    cost = dict(fill_sweeps=sf, fills=wf, ports=ports.size, port_work=stats.copy())
    return dict(h=h1, w=w, dh=h1 - h, A=A, rcv=rcv, rd=rd, hmid=hmid), cost


# --------------------------------------------------------------- helpers ----
def make_leaves(base, boxes=()):
    """All tiles at level `base`, then refine to `level` wherever a tile
    overlaps a box (level, x0, y0, x1, y1 in world fractions), then split
    until neighbouring tiles differ by at most one level."""
    leaves = {(base, tx, ty) for tx in range(1 << base) for ty in range(1 << base)}

    def split(leaf):
        L, tx, ty = leaf
        leaves.remove(leaf)
        for a in (0, 1):
            for b in (0, 1):
                leaves.add((L + 1, 2 * tx + a, 2 * ty + b))

    for level, x0, y0, x1, y1 in boxes:
        again = True
        while again:
            again = False
            for (L, tx, ty) in list(leaves):
                s = 1.0 / (1 << L)
                if L < level and tx * s < x1 and (tx + 1) * s > x0 and ty * s < y1 and (ty + 1) * s > y0:
                    split((L, tx, ty)); again = True
    while True:                                   # 2:1 balance
        Lmax = max(L for L, _, _ in leaves)
        G = 1 << Lmax
        lev = np.zeros((G + 2, G + 2), np.int64)
        for (L, tx, ty) in leaves:
            s = 1 << (Lmax - L)
            lev[1 + ty * s:1 + (ty + 1) * s, 1 + tx * s:1 + (tx + 1) * s] = L
        bad = []
        for (L, tx, ty) in leaves:
            s = 1 << (Lmax - L)
            if lev[ty * s:(ty + 1) * s + 2, tx * s:(tx + 1) * s + 2].max() > L + 1:
                bad.append((L, tx, ty))
        if not bad:
            return sorted(leaves)
        for leaf in bad:
            split(leaf)


def transfer(old, f, new, smooth=True):
    """Carry a cell field from one mesh to another through the finest raster.
    Where the new mesh is finer than the old, the blocky field is smoothed
    over the old cell size first."""
    assert old.F == new.F
    R = old.to_raster(f).astype(float)
    if smooth:
        osz = old.to_raster(old.sz)
        nsz = new.to_raster(new.sz)
        for s in np.unique(osz):
            if s == 1:
                continue
            m = (osz == s) & (nsz < osz)
            if not m.any():
                continue
            k = int(s)
            pad = np.pad(R, k, mode="edge")
            c = np.cumsum(np.cumsum(np.pad(pad, ((1, 0), (1, 0))), 0), 1)
            lo, hi = k - k // 2, k - k // 2 + k
            box = (c[hi:hi + R.shape[0], hi:hi + R.shape[1]] - c[lo:lo + R.shape[0], hi:hi + R.shape[1]]
                   - c[hi:hi + R.shape[0], lo:lo + R.shape[1]] + c[lo:lo + R.shape[0], lo:lo + R.shape[1]]) / (k * k)
            R = np.where(m, box, R)
    ids = new.raster.ravel()
    out = np.bincount(ids, R.ravel(), new.n) / np.bincount(ids, minlength=new.n)
    out[new.fixed] = 0.0
    return out


def refine_state(old, h, new, noise=0.2, seed=1):
    """Elevation from mesh `old` on a mesh `new` that splits some of its tiles."""
    up = new.F // old.F
    big = np.repeat(np.repeat(old.to_raster(h), up, 0), up, 1)
    osz = np.repeat(np.repeat(old.to_raster(old.sz), up, 0), up, 1) * up

    class Old:
        F, sz = new.F, "sz"

        def to_raster(self, f):
            return osz if isinstance(f, str) else big

    h1 = transfer(Old(), None, new)
    h1 += np.where(new.fixed, 0.0, noise * np.random.default_rng(seed).random(new.n))
    return h1


def refine_warped(old, h, new, warp=0.6, noise=0.02, seed=1):
    """Elevation from mesh `old` on a mesh `new` that splits some of its tiles.

    Cells that are not split keep their value. A new, finer cell samples a
    smooth (cubic) interpolation of the old cells at its own position plus a
    random sideways displacement of up to about `warp` old cells, varying
    over a few old cells. That bends the straight, one-cell-wide valleys the
    old grid hands down. The displacement fades to zero at the edge of the
    split region so the two sides still meet."""
    from scipy import ndimage
    up = new.F // old.F
    Ro = old.to_raster(h)
    So = old.to_raster(old.sz)
    cx = (new.bx + 0.5 * new.sz) / up - 0.5       # new cell centres in old raster index space
    cy = (new.by + 0.5 * new.sz) / up - 0.5
    ix = np.clip(np.rint(cx).astype(int), 0, old.F - 1)
    iy = np.clip(np.rint(cy).astype(int), 0, old.F - 1)
    osz = So[iy, ix]
    out = Ro[iy, ix].copy()
    split = (new.sz / up) < osz
    if split.any():
        kmax = int(osz[split].max())
        pad = 6 * kmax
        i0, i1 = max(int(cy[split].min()) - pad, 0), min(int(cy[split].max()) + pad + 1, old.F)
        j0, j1 = max(int(cx[split].min()) - pad, 0), min(int(cx[split].max()) + pad + 1, old.F)
        crop = Ro[i0:i1, j0:j1]
        scrop = So[i0:i1, j0:j1]
        # how far inside the split region each point is (0 at its edge, 1 well inside)
        newsz = np.zeros(old.F * old.F)
        np.maximum.at(newsz, (iy * old.F + ix), new.sz / up)
        ind = (newsz.reshape(old.F, old.F)[i0:i1, j0:j1] < scrop).astype(float)
        for k in np.unique(osz[split]):
            m = split & (osz == k)
            k = int(k)
            sm = ndimage.uniform_filter(crop, size=k, mode="nearest") if k > 1 else crop
            inside = np.clip(2.0 * ndimage.uniform_filter(ind, size=2 * k + 1, mode="nearest") - 1.0, 0, 1)
            x_m = (new.bx[m] + 0.5 * new.sz[m]) * new.dxf
            y_m = (new.by[m] + 0.5 * new.sz[m]) * new.dxf
            lam = 4.0 * k * old.dxf
            t = ndimage.map_coordinates(inside, [cy[m] - i0, cx[m] - j0], order=1, mode="nearest")
            dx = warp * k * t * fbm(x_m, y_m, 7919 * seed + 1, lam, lam / 4)
            dy = warp * k * t * fbm(x_m, y_m, 7919 * seed + 2, lam, lam / 4)
            out[m] = ndimage.map_coordinates(sm, [cy[m] - i0 + dy, cx[m] - j0 + dx], order=3, mode="nearest")
    out += np.where(new.fixed, 0.0, noise * np.random.default_rng(seed).random(new.n))
    out[new.fixed] = 0.0
    return out


def straightness(M, st, mask, nstep=8, amin_cells=30):
    """How grid-locked the channels are. For channel cells in `mask`, follow
    the flow nstep cells downstream: returns the share of those paths that
    are dead straight (all steps in one grid direction) and the mean length
    of same-direction runs, in cells."""
    rcv, A = st["rcv"], st["A"]
    start = np.nonzero(mask & (A > amin_cells * M.area) & ~M.fixed)[0]
    cx, cy = M.bx + 0.5 * M.sz, M.by + 0.5 * M.sz
    cur = start.copy()
    same = np.ones(start.size, bool)
    ok = np.ones(start.size, bool)
    d0 = None
    changes = np.zeros(start.size)
    prev = None
    for _ in range(nstep):
        nxt = rcv[cur]
        ok &= (nxt != cur) & (M.sz[nxt] == M.sz[start])
        d = np.rint(np.arctan2(cy[nxt] - cy[cur], cx[nxt] - cx[cur]) / (np.pi / 4)).astype(int)
        if prev is not None:
            same &= d == d0
            changes += d != prev
        else:
            d0 = d
        prev, cur = d, nxt
    return float(same[ok].mean()), float(nstep / (1.0 + changes[ok]).mean()), int(ok.sum())
