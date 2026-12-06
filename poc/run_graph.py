"""Mixed-resolution runs. World 102.4 km; tiles are 32 x 32 cells.
Level 2 tiles have 800 m cells, level 3 400 m, level 4 200 m.
  fine    : level 4 everywhere (the answer we would like)
  coarse  : level 2 everywhere
  mixed   : level 2, with a patch refined to level 4, from the start
  refined : coarse for 300 steps, then the same patch refined, 200 more steps
"""
import sys, time
import numpy as np
from lem_graph import Mesh, make_leaves, step, transfer

S, N = 512 * 200.0, 32
BASE = dict(K=2e-5, m=0.5, D=0.01, dt=2e4)
BOX = (0.5, 0.375, 1.0, 0.625)                   # x0, y0, x1, y1: from the interior to the east coast
PATCH = make_leaves(2, [(4,) + BOX])


def evolve(M, st, steps, log, tag):
    p = dict(BASE, U=np.full(M.n, 1e-3))
    t0 = time.time()
    for k in range(steps):
        st, cost = step(M, st, p)
        log.append((M.n, len(M.tiles), cost["fills"], cost["fill_sweeps"], cost["ports"]) + tuple(np.resize(cost["port_work"], 4)))
    print(f"  {tag}: {steps} steps on {M.n} cells in {len(M.tiles)} tiles, {time.time() - t0:.0f}s, "
          f"fills/tile {np.mean([l[2] for l in log[-steps:]]):.2f}", flush=True)
    return st


def fresh(M, seed=0):
    h = np.random.default_rng(seed).random(M.n)
    h[M.fixed] = 0.0
    return dict(h=h, w=None, dh=np.zeros(M.n))


def save(name, M, st, log, **extra):
    np.savez_compressed(f"g_{name}.npz", leaves=np.array(M.leaves), log=np.array(log),
                        **{k: st[k] for k in ("h", "w", "A", "rcv", "rd")}, **extra)


if __name__ == "__main__":
    which = sys.argv[1]
    print(which, flush=True)
    log = []
    if which == "fine":
        M = Mesh(make_leaves(4), N, S); st = evolve(M, fresh(M), 500, log, "fine"); save(which, M, st, log)
    elif which == "coarse":
        M = Mesh(make_leaves(2), N, S); st = evolve(M, fresh(M), 500, log, "coarse"); save(which, M, st, log)
    elif which == "mixed":
        M = Mesh(PATCH, N, S); st = evolve(M, fresh(M), 500, log, "mixed"); save(which, M, st, log)
    elif which == "refined":
        C = Mesh(make_leaves(2), N, S)
        st = evolve(C, fresh(C), 300, log, "coarse stage")
        M = Mesh(PATCH, N, S)
        # carry the coarse result over on the new mesh's finest raster
        up = M.F // C.F
        big = np.repeat(np.repeat(C.to_raster(st["h"]), up, 0), up, 1)
        osz = np.repeat(np.repeat(C.to_raster(C.sz), up, 0), up, 1) * up

        class Old:                                   # the coarse mesh seen on that raster
            F, sz = M.F, "sz"

            def to_raster(self, f):
                return osz if isinstance(f, str) else big
        h0 = transfer(Old(), None, M)
        h_at_refine = h0.copy()
        h0 += np.where(M.fixed, 0.0, 0.5 * np.random.default_rng(1).random(M.n))   # seed for new detail
        st = evolve(M, dict(h=h0, w=None, dh=np.zeros(M.n)), 200, log, "after refining")
        save(which, M, st, log, h_at_refine=h_at_refine)
