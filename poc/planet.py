"""Whole-planet driver: cubed sphere, tiles on disk, a pool of worker processes.

The planet is six cube faces, each T x T tiles of N x N cells. A worker only
ever holds one tile plus a one-cell halo read from its neighbours' edge
strips, and computes that tile's geometry (cell positions, distances, edge
lengths, areas) from its coordinates. The master holds no cell fields at
all, only per-edge-cell data for the link solves that connect tiles.

One timestep (single-receiver routing, same physics as lem_graph.step):
  bound    largest terrain rise along each cell's old flow path -> start for the fill
  fill     tile-local fills swept until no edge changes         -> water surface
  route    flow directions, area inside each tile, exit pointers
  [link]   master: drainage area across tile edges
  erode    final area, erosion summary  new h = a + b * new h[e]
  [link]   master: new h at edge cells
  apply    new h everywhere
  smooth   hillslope diffusion substeps
Cells below sea level are ocean: fixed at 0, never solved; all-ocean tiles
are never touched."""
import os, time, functools, resource
import numpy as np
from numba import njit
from lem_graph import receivers, fill_tile, accumulate_tile, summarize_tile, _diffuse_var

FACES = np.array([[[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
                  [[-1, 0, 0], [0, -1, 0], [0, 0, 1]], [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
                  [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], [[0, 0, -1], [0, 1, 0], [1, 0, 0]]], float)
OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class Grid:
    """Equal-angle cubed sphere. All geometry comes from xyz() and lookup(),
    so another mapping (or tabulated cell metrics) only changes this class."""

    def __init__(self, T, N, R=6.371e6):
        self.T, self.N, self.R, self.n = T, N, R, T * N
        self.d = (np.pi / 2) / self.n
        self.ntiles = 6 * T * T

    def xyz(self, f, s, t):
        """Unit vectors at face coordinates s, t in cells (cell centres at +0.5, vertices at integers)."""
        c, u, v = FACES[f, 0], FACES[f, 1], FACES[f, 2]
        a = np.tan(-np.pi / 4 + np.asarray(s, float) * self.d)[..., None]
        b = np.tan(-np.pi / 4 + np.asarray(t, float) * self.d)[..., None]
        p = c + a * u + b * v
        return p / np.linalg.norm(p, axis=-1, keepdims=True)

    def lookup(self, p):
        """Face and cell indices containing unit vectors p."""
        f = np.argmax(p @ FACES[:, 0].T, axis=-1)
        c, u, v = FACES[f, 0], FACES[f, 1], FACES[f, 2]
        pc = (p * c).sum(-1)
        i = np.floor((np.arctan((p * u).sum(-1) / pc) + np.pi / 4) / self.d).astype(np.int64)
        j = np.floor((np.arctan((p * v).sum(-1) / pc) + np.pi / 4) / self.d).astype(np.int64)
        return f, np.clip(i, 0, self.n - 1), np.clip(j, 0, self.n - 1)

    def cell_area(self, f, i, j):
        p = [self.xyz(f, i + a, j + b) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
        return 0.5 * self.R ** 2 * np.linalg.norm(np.cross(p[2] - p[0], p[3] - p[1]), axis=-1)

    @functools.lru_cache(maxsize=24)
    def tile(self, t):
        """Everything a worker needs to know about tile t, on a local
        (N + 2) x (N + 2) array: the tile and its one-cell halo."""
        N, T, n = self.N, self.T, self.n
        L = N + 2
        f0, ti, tj = t // (T * T), (t // T) % T, t % T
        A, B = np.meshgrid(np.arange(-1, N + 1), np.arange(-1, N + 1), indexing="ij")
        gi, gj = ti * N + A, tj * N + B
        oi, oj = (gi < 0) | (gi >= n), (gj < 0) | (gj >= n)
        valid = ~(oi & oj)                              # beyond a cube corner there is no cell
        f = np.full((L, L), f0); ci, cj = gi.copy(), gj.copy()
        out = (oi | oj) & valid                         # across a cube edge: find the cell on the next face
        s = np.where(oi, np.where(gi < 0, -1e-3, n + 1e-3), gi + 0.5)[out]
        r = np.where(oj, np.where(gj < 0, -1e-3, n + 1e-3), gj + 0.5)[out]
        f[out], ci[out], cj[out] = self.lookup(self.xyz(f0, s, r))
        ci, cj = np.where(valid, ci, 0), np.where(valid, cj, 0)
        pos = np.empty((L, L, 3))
        for q in np.unique(f):
            m = f == q
            pos[m] = self.xyz(q, ci[m] + 0.5, cj[m] + 0.5)
        area = np.empty((L, L))
        for q in np.unique(f):
            m = f == q
            area[m] = self.cell_area(q, ci[m], cj[m])
        owner = f * T * T + (ci // N) * T + cj // N
        la, lb = ci % N, cj % N
        gid = np.where(valid, owner * N * N + la * N + lb, -1)
        halo = np.ones((L, L), bool); halo[1:-1, 1:-1] = False
        side = np.where(la == 0, 0, np.where(la == N - 1, 1, np.where(lb == 0, 2, 3)))
        spos = np.where(side < 2, lb, la)
        # links from every local cell to its 8 neighbours inside the local array
        vert = self.xyz(f0, ti * N + np.arange(-1, N + 2)[:, None], tj * N + np.arange(-1, N + 2)[None, :])
        flat = np.arange(L * L).reshape(L, L)
        S, D, DI, FA = [], [], [], []
        for k, (da, db) in enumerate(OFFS):
            a0, a1, b0, b1 = max(0, -da), L - max(0, da), max(0, -db), L - max(0, db)
            src = flat[a0:a1, b0:b1]; dst = flat[a0 + da:a1 + da, b0 + db:b1 + db]
            ok = valid[a0:a1, b0:b1] & valid[a0 + da:a1 + da, b0 + db:b1 + db]
            dist = self.R * np.linalg.norm(pos[a0:a1, b0:b1] - pos[a0 + da:a1 + da, b0 + db:b1 + db], axis=-1)
            face = np.zeros(src.shape)
            if da == 0 or db == 0:                      # shared edge, from the cell corners in this face's frame
                va = np.arange(a0, a1)[:, None] + (1 if da > 0 else 0); vb = np.arange(b0, b1)[None, :] + (1 if db > 0 else 0)
                if da != 0:
                    face = self.R * np.linalg.norm(vert[va, vb] - vert[va, vb + 1], axis=-1)
                else:
                    face = self.R * np.linalg.norm(vert[va, vb] - vert[va + 1, vb], axis=-1)
            S.append(src[ok]); D.append(dst[ok]); DI.append(dist[ok]); FA.append(face[ok])
        S, D, DI, FA = map(np.concatenate, (S, D, DI, FA))
        o = np.argsort(S, kind="stable")
        ptr = np.zeros(L * L + 1, np.int64); np.cumsum(np.bincount(S, minlength=L * L), out=ptr[1:])
        g = dict(L=L, valid=valid.ravel(), halo=halo.ravel(), pos=pos.reshape(-1, 3), area=area.ravel(), gid=gid.ravel(),
                 ptr=ptr, idx=D[o], dist=DI[o], face=FA[o],
                 hflat=np.nonzero((halo & valid).ravel())[0])
        hf = g["hflat"]
        g.update(h_tile=owner.ravel()[hf], h_side=side.ravel()[hf], h_pos=spos.ravel()[hf])
        inner = flat[1:-1, 1:-1]
        edge = np.zeros((L, L), bool); edge[1, 1:-1] = edge[-2, 1:-1] = edge[1:-1, 1] = edge[1:-1, -2] = True
        g.update(inner=inner.ravel(), edge=np.nonzero(edge.ravel())[0])
        return g


class Store:
    """Tile fields on disk. Each field is one file of ntiles x N x N values
    plus a small file of every tile's four edge rows, which is all a
    neighbour ever needs to read. Nothing is memory-mapped."""

    def __init__(self, path, ntiles, N):
        self.path, self.ntiles, self.N, self.fd = path, ntiles, N, {}
        os.makedirs(path, exist_ok=True)

    def _f(self, name):
        key = (os.getpid(), name)
        if key not in self.fd:
            self.fd[key] = os.open(os.path.join(self.path, name), os.O_RDWR | os.O_CREAT)
        return self.fd[key]

    def create(self, field):
        os.ftruncate(self._f(field), self.ntiles * self.N * self.N * 8)
        os.ftruncate(self._f(field + ".edges"), self.ntiles * 4 * self.N * 8)

    def read(self, field, t):
        n = self.N * self.N * 8
        return np.frombuffer(os.pread(self._f(field), n, t * n)).reshape(self.N, self.N).copy()

    def write(self, field, t, a):
        a = np.ascontiguousarray(a, float).reshape(self.N, self.N)
        os.pwrite(self._f(field), a.tobytes(), t * self.N * self.N * 8)
        s = np.stack([a[0], a[-1], a[:, 0], a[:, -1]])
        os.pwrite(self._f(field + ".edges"), s.tobytes(), t * 4 * self.N * 8)

    def edges(self, field, t):
        n = 4 * self.N * 8
        return np.frombuffer(os.pread(self._f(field + ".edges"), n, t * n)).reshape(4, self.N)

    def local(self, field, t, g):
        """Tile t with its halo, as a flat local array."""
        a = np.zeros((g["L"], g["L"]))
        a[1:-1, 1:-1] = self.read(field, t)
        a = a.ravel()
        for q in np.unique(g["h_tile"]):
            m = g["h_tile"] == q
            a[g["hflat"][m]] = self.edges(field, q)[g["h_side"][m], g["h_pos"][m]]
        return a


# ---------------------------------------------------------------- workers ----
G = ST = P = SCEN = None          # set in the master before the pool forks


def _ctx(t):
    g = G.tile(t)
    land = SCEN.land(g["pos"]) & g["valid"]
    node = land & ~g["halo"]
    nodes = np.nonzero(node)[0]
    ring = np.nonzero(g["valid"] & ~node)[0]
    tid = node.astype(np.int64)
    edge = g["edge"][node[g["edge"]]]                  # land cells on the tile's border
    return g, land, node, nodes, ring, tid, edge


def w_init(t):
    g, land, node, nodes, ring, tid, edge = _ctx(t)
    if nodes.size == 0:
        return t, 0, None, 0.0
    rng = np.random.default_rng(1000 + t)
    h = np.where(node, rng.random(node.size), 0.0)
    for f, v in (("h", h), (P["w0"], np.where(node, 2.0, 0.0)), ("dh", 0 * h)):
        ST.write(f, t, v[g["inner"]])
    Dc = _dc(g)
    src = np.repeat(np.arange(node.size), np.diff(g["ptr"]))
    k = np.bincount(src, 0.5 * (Dc[src] + Dc[g["idx"]]) * g["face"] / g["dist"], node.size) / g["area"]
    hal = np.full(g["L"] * g["L"], -1, np.int64); hal[g["hflat"]] = g["gid"][g["hflat"]]
    return t, nodes.size, g["gid"][g["hflat"]], float(k[nodes].max())


def _dc(g):
    if P.get("hl"):
        return np.maximum(P["D"], P["K"] * (P["hl"] * np.sqrt(g["area"])) ** (2 * P["m"] + 1))
    return np.full(g["area"].size, float(P["D"]))


@njit(cache=True)
def _bound(w, rcv, d, nodes, tid, land, m, e):
    order = np.argsort(w[nodes])
    for k in range(order.size):
        x = nodes[order[k]]
        r = rcv[x]
        if r == x:
            m[x] = d[x]; e[x] = -1
        elif tid[r] == 1:
            m[x] = max(d[x], m[r]); e[x] = e[r]
        else:
            m[x] = d[x]; e[x] = r if land[r] else -1


def w_bound(args):
    """Largest rise of the terrain along each cell's old flow path, as far as the tile edge."""
    t, wf = args
    g, land, node, nodes, ring, tid, edge = _ctx(t)
    w = ST.local(wf, t, g)
    d = np.zeros(w.size); d[g["inner"]] = np.maximum(ST.read("dh", t).ravel(), 0.0)
    rcv, _ = receivers(w, g["ptr"], g["idx"], g["dist"], ~node, np.zeros(g["idx"].size), 0.0)
    m, e = np.zeros(w.size), np.full(w.size, -1, np.int64)
    _bound(w, rcv, d, nodes, tid, land, m, e)
    ST.write("a", t, m[g["inner"]]); ST.write("e", t, e[g["inner"]].astype(float))
    return t, g["gid"][edge], w[edge], m[edge], np.where(e[edge] >= 0, g["gid"][np.maximum(e[edge], 0)], -1)


def w_start(args):
    t, wf, gf, ext = args
    g, land, node, nodes, ring, tid, edge = _ctx(t)
    out = np.zeros(g["L"] * g["L"]); out[g["hflat"]] = ext
    m, e = ST.read("a", t).ravel(), ST.read("e", t).ravel().astype(np.int64)
    w, h = ST.read(wf, t).ravel(), ST.read("h", t).ravel()
    start = w + np.maximum(m, np.where(e >= 0, out[np.maximum(e, 0)], 0.0))
    ST.write(gf, t, np.where(node[g["inner"]], np.maximum(start, h), 0.0))
    return t


def w_fill(args):
    t, gf = args
    g, land, node, nodes, ring, tid, edge = _ctx(t)
    gl = ST.local(gf, t, g)
    h = np.zeros(gl.size); h[g["inner"]] = ST.read("h", t).ravel()
    out, chg = gl.copy(), np.zeros(gl.size, np.bool_)
    fill_tile(h, gl, out, chg, nodes, ring, np.zeros(gl.size, np.int64), g["ptr"], g["idx"], g["dist"], tid, 1, P["eps"])
    if chg.any():
        ST.write(gf, t, out[g["inner"]])
    return t, bool(chg[edge].any())


def _route(t, wf):
    g, land, node, nodes, ring, tid, edge = _ctx(t)
    w = ST.local(wf, t, g)
    rcv, rd = receivers(w, g["ptr"], g["idx"], g["dist"], ~node, np.zeros(g["idx"].size), 0.0)
    return g, land, node, nodes, ring, tid, edge, w, rcv, rd


def w_route(args):
    t, wf = args
    g, land, node, nodes, ring, tid, edge, w, rcv, rd = _route(t, wf)
    n = w.size
    aint = np.zeros(n)
    accumulate_tile(w, np.zeros(n), rcv, g["area"], nodes, ring, np.zeros(n, np.int64), tid, 1, aint)
    last, z, e = np.arange(n), np.zeros(n), np.full(n, -1, np.int64)
    summarize_tile(z, w, aint, rcv, rd, nodes, tid, 1, last, z.copy(), z.copy(), e, z, z, P["m"], P["dt"], P["deep"], False)
    ex = nodes[(tid[rcv[nodes]] == 0) & land[rcv[nodes]] & (rcv[nodes] != nodes)]      # cells draining to a land cell of another tile
    return t, g["gid"][edge], g["gid"][last[edge]], g["gid"][ex], w[ex], aint[ex], g["gid"][rcv[ex]]


def w_erode(args):
    t, wf, qin = args
    g, land, node, nodes, ring, tid, edge, w, rcv, rd = _route(t, wf)
    n = w.size
    area = g["area"].copy(); area[edge] += qin
    A = np.zeros(n)
    accumulate_tile(w, np.zeros(n), rcv, area, nodes, ring, np.zeros(n, np.int64), tid, 1, A)
    h = ST.local("h", t, g)
    U = np.where(node, SCEN.uplift(g["pos"]), 0.0)
    last, a, b, e = np.arange(n), np.zeros(n), np.zeros(n), np.full(n, -1, np.int64)
    summarize_tile(h, w, A, rcv, rd, nodes, tid, 1, last, a, b, e, U, np.full(n, float(P["K"])), P["m"], P["dt"], P["deep"], True)
    sea = (e >= 0) & ~land[np.maximum(e, 0)]            # draining to the sea: a known level
    a = np.where(sea, a + b * h[np.maximum(e, 0)], a); b = np.where(sea, 0.0, b); e = np.where(sea, -1, e)
    a = np.where(node, a, h)
    for f, v in (("A", A), ("a", a), ("b", b), ("e", e.astype(float))):
        ST.write(f, t, v[g["inner"]])
    return t, g["gid"][edge], w[edge], a[edge], b[edge], np.where(e[edge] >= 0, g["gid"][np.maximum(e[edge], 0)], -1)


def w_apply(args):
    t, ext = args
    g = G.tile(t)
    out = np.zeros(g["L"] * g["L"]); out[g["hflat"]] = ext
    a, b, e = ST.read("a", t).ravel(), ST.read("b", t).ravel(), ST.read("e", t).ravel().astype(np.int64)
    ST.write("d0", t, a + b * np.where(e >= 0, out[np.maximum(e, 0)], 0.0))
    return t


def w_smooth(args):
    t, src, dst, nsub, last = args
    g, land, node, nodes, ring, tid, edge = _ctx(t)
    h = ST.local(src, t, g)
    new = _diffuse_var(h, g["ptr"], g["idx"], g["dist"], g["face"], g["area"], ~node, _dc(g), P["dt"] / nsub)[g["inner"]]
    if last:
        ST.write("dh", t, new - ST.read("h", t).ravel())
        ST.write("h", t, new)
    else:
        ST.write(dst, t, new)
    return t


# ----------------------------------------------------------------- master ----
@njit(cache=True)
def _area_loop(order, aint, to_edge, last_exit, n_edge):
    acc = np.zeros(aint.size)
    qin = np.zeros(n_edge)
    for p in order:
        tot = aint[p] + acc[p]
        y = to_edge[p]
        qin[y] += tot
        q = last_exit[y]
        if q >= 0:
            acc[q] += tot
    return qin


@njit(cache=True)
def _chain(order, a, b, tgt, use_max):
    out = np.zeros(a.size)
    for i in order:
        v = out[tgt[i]] if tgt[i] >= 0 else 0.0
        out[i] = max(a[i], v) if use_max else a[i] + b[i] * v
    return out


def _find(keys, q):
    """Index of each q in keys (-1 if absent)."""
    if keys.size == 0:
        return np.full(q.shape, -1, np.int64)
    o = np.argsort(keys)
    p = np.clip(np.searchsorted(keys[o], q), 0, keys.size - 1)
    return np.where(keys[o][p] == q, o[p], -1)


class Planet:
    def __init__(self, T, N, path, scen, p, workers=4):
        global G, ST, P, SCEN
        import multiprocessing as mp
        self.G = G = Grid(T, N)
        self.S = ST = Store(path, G.ntiles, N)
        self.p = P = dict(dict(eps=5e-6, deep=10.0, w0="w"), **p)
        SCEN = scen
        for f in ("h", "w", "g", "dh", "A", "a", "b", "e", "d0", "d1"):
            ST.create(f)
        self.wf, self.gf, self.first = "w", "g", True
        self.pool = mp.get_context("fork").Pool(workers)
        self.workers = workers
        res = self.pool.map(w_init, range(G.ntiles), chunksize=4)
        self.tiles = [t for t, n, _, _ in res if n]
        self.nland = sum(n for _, n, _, _ in res)
        self.halo = {t: hg for t, n, hg, _ in res if n}                  # gids of each tile's halo cells
        self.nbr = {t: np.unique(hg // (N * N)) for t, hg in self.halo.items()}
        self.nsub = int(np.ceil(self.p["dt"] * max(k for _, n, _, k in res if n) / 0.5))
        self.land = set(self.tiles)

    def _map(self, fn, args):
        return self.pool.map(fn, args, chunksize=max(1, len(args) // (8 * self.workers)))

    def _ext(self, gids, vals):
        """Values at every tile's halo cells, looked up by cell id."""
        return {t: np.where((i := _find(gids, hg)) >= 0, vals[np.maximum(i, 0)] if vals.size else 0.0, 0.0) for t, hg in self.halo.items()}

    def step(self):
        T = {}; t0 = time.time(); tl = self.tiles; wf, gf = self.wf, self.gf
        if self.first:                                   # w_init already wrote a start that lies above
            wf, gf = gf, wf
        else:
            r = self._map(w_bound, [(t, wf) for t in tl])
            gid, w, m, e = (np.concatenate([x[k] for x in r]) for k in (1, 2, 3, 4))
            out = _chain(np.argsort(w), m, m, _find(gid, e), True)
            ext = self._ext(gid, out)
            self._map(w_start, [(t, wf, gf, ext[t]) for t in tl])
        T["bound"] = time.time() - t0; t0 = time.time()
        active, sweeps, fills = list(tl), 0, 0
        while active:
            r = self._map(w_fill, [(t, gf) for t in active])
            fills += len(active); sweeps += 1
            nxt = set()
            for t, edge_changed in r:
                if edge_changed:
                    nxt.update(q for q in self.nbr[t] if q in self.land)
            active = sorted(nxt)
        T["fill"] = time.time() - t0; t0 = time.time()
        r = self._map(w_route, [(t, gf) for t in tl])
        egid = np.concatenate([x[1] for x in r]); elast = np.concatenate([x[2] for x in r])
        xgid, xw, xa, xto = (np.concatenate([x[k] for x in r]) for k in (3, 4, 5, 6))
        qin = _area_loop(np.argsort(-xw), xa, _find(egid, xto), _find(xgid, elast), egid.size)
        off = np.cumsum([0] + [x[1].size for x in r])
        T["route"] = time.time() - t0; t0 = time.time()
        r = self._map(w_erode, [(t, gf, qin[off[k]:off[k + 1]]) for k, t in enumerate(tl)])
        gid, w, a, b, e = (np.concatenate([x[k] for x in r]) for k in (1, 2, 3, 4, 5))
        h1 = _chain(np.argsort(w), a, b, _find(gid, e), False)
        ext = self._ext(gid, h1)
        self._map(w_apply, [(t, ext[t]) for t in tl])
        T["erode"] = time.time() - t0; t0 = time.time()
        for k in range(self.nsub):
            src, dst = ("d0", "d1") if k % 2 == 0 else ("d1", "d0")
            self._map(w_smooth, [(t, src, dst, self.nsub, k == self.nsub - 1) for t in tl])
        T["smooth"] = time.time() - t0
        self.wf, self.gf, self.first = gf, wf, False
        return dict(time=T, sweeps=sweeps, fills=fills / len(tl), edge_cells=int(egid.size), exits=int(xgid.size))

    def gather(self, field):
        f = self.wf if field == "w" else field
        return np.concatenate([self.S.read(f, t).ravel() for t in range(self.G.ntiles)])

    def close(self):
        self.pool.close(); self.pool.join()
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024


class Continents:
    """A test world: a few blobs of uplift on the sphere; everything else is sea."""

    def __init__(self, seed=3, k=7, umax=1e-3):
        rng = np.random.default_rng(seed)
        c = rng.normal(size=(k, 3)); self.c = c / np.linalg.norm(c, axis=1, keepdims=True)
        self.s = rng.uniform(0.25, 0.55, k); self.a = rng.uniform(0.7, 1.3, k); self.umax = umax

    def _f(self, pos):
        ang = np.arccos(np.clip(pos @ self.c.T, -1, 1))
        return (self.a * np.exp(-(ang / self.s) ** 2)).sum(-1) - 0.6

    def land(self, pos):
        return self._f(pos) > 0

    def uplift(self, pos):
        return self.umax * np.clip(self._f(pos), 0, None)
