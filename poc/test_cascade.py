"""python3 test_cascade.py one|evolve case..."""
import sys, time
import numpy as np
from lem_iter import exact, step_exact
from lem_cascade import build, step, flow, erode_more
from test_iter import make, P, N

NLEV = 4


def one(case, L, mode="min"):
    S = make(case, L)
    lv = build(S, NLEV, mode)
    for _ in range(2 if case != "plate" else 0):
        step(lv, P, N, mode)                       # so every level has last step's water surface to start from
    w, Wt, A, ref = exact(S, P)
    big = ((A > 100 * S.dx ** 2) & S.land) if case != "plate" else S.land
    for hand in (True, False):
        out = []
        for fp in (1, 2, 3, 4, 6):
            T = [s.copy() for s in lv]
            for s, o in zip(T, lv):
                s.rise = o.rise
            fills = flow(T, P, N, False, fp, hand)
            rel = (np.abs(T[0].A - A) / A)[big]
            out.append(f"{fp}: {100 * (rel > 0.01).mean():.1f}%")
        print(f"  {'hand-down   ' if hand else 'no hand-down'} | fill passes per level, coarse to fine: {fills} | channel cells >1% off after N flow passes:", "  ".join(out), flush=True)


def evolve(case, L, steps=100):
    S0 = make(case, L)
    R = S0.copy()
    for _ in range(steps):
        step_exact(R, P)
    Q = S0.copy()
    Q.h += 1e-3 * np.random.default_rng(7).random(Q.h.shape) * Q.land
    for _ in range(steps):
        step_exact(Q, P)
    d = lambda X: (np.sqrt(((X.h - R.h)[R.land] ** 2).mean()), np.abs(X.h - R.h)[R.land].max(), X.h[R.land].mean() - R.h[R.land].mean())
    print(f"{case} {L}: {steps} steps, relief {R.h.max():.0f} m")
    print("  global solve from a 1 mm different start: rms %.3f  max %.2f  mean diff %+.3f m" % d(Q))
    for extra, shift, carry in ((1, False, False), (1, True, False), (3, False, False), (3, True, False), (7, True, False),
                                (0, False, True), (1, True, True), (3, True, True)):
        T = S0.copy()
        lv = build(T, NLEV, "min")
        t = time.time()
        for _ in range(steps):
            step(lv, P, N, "min", extra, False, 4, shift, carry)
        print(f"  {extra + 1} erosion pass(es), {'shifted' if shift else 'fixed  '} tiles, {'carry last dh' if carry else 'old edge     '}: rms %.3f  max %.2f  mean diff %+.3f m" % d(T), f"({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    for a in sys.argv[2:]:
        case, L = (a.split(":") + ["16"])[:2]
        if sys.argv[1] == "one":
            print(case, L)
            one(case, int(L))
        else:
            evolve(case, int(L))
