"""python3 test_explicit.py check|evolve case[:L] ..."""
import sys, time
import numpy as np
import lem_cascade as lc
import lem_explicit as ex
from lem_iter import finish
from test_iter import make, P, N

VAR = [("no tail, coarse x1", 0, 1.0, False), ("no tail, coarse x1, floor", 0, 1.0, True),
       ("tail 16, coarse x1", 16, 1.0, False), ("tail 16, coarse x1, floor", 16, 1.0, True),
       ("tail 64, coarse x1", 64, 1.0, False), ("tail 64, coarse x1, floor", 64, 1.0, True)]


def setup(S):
    lv = lc.build(S, 4, "min")
    ny, nx = S.h.shape[0] - 2, S.h.shape[1] - 2
    Um = np.where(S.land, S.U, 0.0)[1:-1, 1:-1].reshape(ny // 2, 2, nx // 2, 2).sum(axis=(1, 3)) / S.land[1:-1, 1:-1].reshape(ny // 2, 2, nx // 2, 2).sum(axis=(1, 3)).clip(1)
    lv[1].U = np.pad(Um, 1)
    return lv


def step(lv, tiles, cap, frac, floor=False):
    S, C = lv[0], lv[1]
    lc.flow(lv, P, N)
    dC = fl = None
    if frac > 0:                                   # the coarser level's predicted change, spread onto this grid
        hc, _, _ = ex.run(C, P)
        dC = np.pad(np.kron((hc - C.h)[1:-1, 1:-1], np.ones((2, 2))), 1)
        if floor:
            fl = np.pad(np.kron(hc[1:-1, 1:-1], np.ones((2, 2))), 1, constant_values=-1e30)
    S.hn, info, n = ex.run(S, P, N if tiles else 0, cap, frac, dC, fl)
    finish(S, P)
    lc.rebuild(lv, "min")
    return info, n


if __name__ == "__main__":
    for a in sys.argv[2:]:
        case, L = (a.split(":") + ["16"])[:2]
        S0 = make(case, int(L))
        if sys.argv[1] == "check":
            lv = setup(S0.copy()); lc.flow(lv, P, N)
            ref, _, n = ex.run(lv[0], P)
            got, info, _ = ex.run(lv[0], P, N, -1)
            land = lv[0].land
            print(f"{case}: one step, tiles with full tails vs whole world: max diff {np.abs(got - ref)[land].max():.2e} m | busiest cell fires {n.max()} times, mean {n[land.ravel()].mean():.2f}"
                  f" | cells stepped incl. tails {info[0]} vs {land.sum()} land cells, longest tail {info[1]}", flush=True)
            continue
        R = S0.copy(); lv = setup(R); t = time.time()
        for _ in range(100):
            step(lv, False, -1, 0.0)
        print(f"{case} {L}: 100 steps, relief {R.h.max():.0f} m (whole-world explicit run took {time.time() - t:.0f} s)", flush=True)
        for name, cap, frac, floor in VAR:
            T = S0.copy(); lv = setup(T); t = time.time(); work = []
            for _ in range(100):
                info, _ = step(lv, True, cap, frac, floor)
                work.append(info[0] / T.land.sum())
            d = (T.h - R.h)[R.land]
            print(f"  {name:26s}: rms {np.sqrt((d ** 2).mean()):7.3f}  mean {d.mean():+7.3f}  lowest {d.min():+8.2f}  highest {d.max():+8.2f} m"
                  f" | cells more than 0.5 m too low: {100 * (d < -0.5).mean():5.2f}% | cells stepped per land cell {np.mean(work):.2f} ({time.time() - t:.0f} s)", flush=True)
