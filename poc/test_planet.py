"""The out-of-core planet driver against a single in-memory solve of the same cubed-sphere mesh."""
import sys, time, shutil
import numpy as np
import planet
from planet import Planet, Continents
import lem_graph

T, N, STEPS = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
PP = dict(K=2e-5, m=0.5, D=0.01, dt=2e4, hl=1.5)
path = "/tmp/claude-0/s/618170570414/scratchpad/planet_test"
shutil.rmtree(path, ignore_errors=True)
pl = Planet(T, N, path, Continents(), PP, workers=4)
G = pl.G
print(f"planet: 6 x {T} x {T} tiles of {N} x {N}: {G.ntiles * N * N} cells, {pl.nland} land, {len(pl.tiles)} of {G.ntiles} tiles have land; "
      f"cell {G.R * G.d / 1e3:.0f} km at face centres; {pl.nsub} smoothing substeps", flush=True)

# the same mesh as one in-memory graph, for lem_graph.step
ptr, idx, dist, face, area, pos = [0], [], [], [], [], []
for t in range(G.ntiles):
    g = G.tile(t)
    for x in g["inner"]:
        s = slice(g["ptr"][x], g["ptr"][x + 1])
        idx.append(g["gid"][g["idx"][s]]); dist.append(g["dist"][s]); face.append(g["face"][s]); ptr.append(ptr[-1] + s.stop - s.start)
    area.append(g["area"][g["inner"]]); pos.append(g["pos"][g["inner"]])
M = object.__new__(lem_graph.Mesh)
M.ptr, M.idx, M.dist, M.face = np.array(ptr), np.concatenate(idx), np.concatenate(dist), np.concatenate(face)
M.area = np.concatenate(area); M.size = np.sqrt(M.area); M.n = M.area.size
pos = np.concatenate(pos)
M.fixed = ~planet.SCEN.land(pos)
M.jit = np.zeros(M.idx.size); M.depth = 0; M.loc = np.zeros(M.n, np.int64)
M.reg = np.where(M.fixed, -1, 0)[None, :]; M.tid = M.reg[0]
nodes = np.nonzero(~M.fixed)[0]
nb = np.unique(M.idx[np.concatenate([np.arange(M.ptr[x], M.ptr[x + 1]) for x in nodes])])
M.tiles = [(0, nodes, nb[M.fixed[nb]])]
nbc = np.diff(M.ptr)
print(f"mesh check: cells with 8 neighbours {np.sum(nbc == 8)}, with 7 (cube corners) {np.sum(nbc == 7)}, other {np.sum((nbc != 8) & (nbc != 7))}; "
      f"total area / sphere {M.area.sum() / (4 * np.pi * G.R ** 2):.6f}; cell area max/min {M.area.max() / M.area.min():.3f}", flush=True)
st = dict(h=pl.gather("h"), w=None, dh=np.zeros(M.n))
p = dict(PP, U=np.where(M.fixed, 0.0, planet.SCEN.uplift(pos)), nsub=pl.nsub)
for k in range(STEPS):
    t0 = time.time(); c = pl.step(); tp = time.time() - t0
    t0 = time.time(); st, _ = lem_graph.step(M, st, p); tr = time.time() - t0
    h, A = pl.gather("h"), pl.gather("A")
    land = ~M.fixed
    print(f"step {k + 1:3d}: max |h diff| {np.abs(h - st['h']).max():.2e} m, max rel area diff {(np.abs(A - st['A'])[land] / st['A'][land]).max():.1e}, "
          f"max h {h.max():.1f} m; fill sweeps {c['sweeps']}, fills/tile {c['fills']:.2f}, edge cells {100 * c['edge_cells'] / pl.nland:.1f}% of land; "
          f"driver {tp:.2f} s, in-memory {tr:.2f} s", flush=True)
print("peak memory, MB (master, largest worker):", pl.close())
