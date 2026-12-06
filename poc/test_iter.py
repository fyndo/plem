"""python3 test_iter.py converge|evolve [case...]

converge: one timestep on a settled terrain; error against the global solve after each pass.
evolve:   many timesteps with a fixed number of passes each; final terrain against the global run.
"""
import sys, time
import numpy as np
from lem_iter import coarse_dh, State, exact, begin, one_pass, finish, step_exact, step_tiles, INF

P = dict(K=2e-5, m=0.5, D=0.01, dt=2e4, hl=1.5, eps=5e-6)
DXM, N = 400.0, 32


def pad(a, v=0.0):
    return np.pad(a, 1, constant_values=v)


def make(case, L=16):
    rng = np.random.default_rng(1)
    if case == "range":                                   # ridge 25 degrees off the grid, sea all round
        n = 512
        y, x = (np.mgrid[0:n, 0:n] - n / 2) * DXM
        a = np.deg2rad(25)
        across, along = -x * np.sin(a) + y * np.cos(a), x * np.cos(a) + y * np.sin(a)
        U = 5e-5 + 1e-3 * np.exp(-(across / 3e4) ** 2) * np.exp(-(along / 7e4) ** 4)
        h = 1 + rng.random((n, n))
        kind = pad(np.zeros((n, n), np.int64), 1)
        spin = 150
    elif case == "river":                                 # one valley L tiles long, sea at the west end only
        ny, nx = 64, N * L
        y, x = np.mgrid[0:ny, 0:nx]
        U = np.full((ny, nx), 2e-4)
        h = 1 + 2e-3 * x + 0.05 * np.abs(y - ny / 2) + 0.2 * rng.random((ny, nx))
        kind = pad(np.zeros((ny, nx), np.int64), 2)
        kind[1:-1, 0] = 1
        spin = 300
    elif case == "bowl":                                  # closed bowl, water leaves by a slit on the east
        n = 512
        y, x = np.mgrid[0:n, 0:n] - n / 2
        r = np.hypot(x, y) / (n / 2)
        h = 20 + 400 * r ** 2 + rng.random((n, n))
        ch = (np.abs(y) < 3) & (x >= 0)
        h[ch] = np.minimum(h[ch], 1 + 19 * (1 - x[ch] / (n / 2)))
        U = np.full((n, n), 2e-4)
        kind = pad(np.zeros((n, n), np.int64), 2)
        kind[n // 2 - 1:n // 2 + 4, -1] = 1
        spin = 100
    elif case == "plate":                                 # level sheet 1 m above the sea
        n = 256
        h, U = np.ones((n, n)), np.zeros((n, n))
        kind = pad(np.zeros((n, n), np.int64), 1)
        spin = 0
    S = State(pad(h), pad(U), kind, DXM)
    for _ in range(spin):
        step_exact(S, P)
    return S


def converge(case, guess, shift=True, mfd=False, L=16, maxpass=200, quiet=False):
    p = dict(P, mfd=mfd)
    S = make(case, L) if case != "plate" else make(case)
    if case != "plate":
        S.dhc = coarse_dh(S, p, 8)                        # the coarse change for the step before
        step_exact(S, p)                                  # one more step so the routing matches p; leaves warm data
    ref = exact(S, p)[3]
    scale = np.abs(ref - S.h)[S.land].max()
    begin(S, p, guess)
    out, prev = [], S.hn.copy()
    for k in range(maxpass):
        one_pass(S, p, N, (N // 2) if (shift and k % 2) else 0)
        err = np.abs(S.hn - ref)[S.land].max()
        chg = np.abs(S.hn - prev)[S.land].max()
        prev = S.hn.copy()
        out.append((err, chg))
        if err < 1e-9:
            break
    e = np.array(out)
    first = lambda col, tol: int(np.argmax(e[:, col] < tol)) + 1 if (e[:, col] < tol).any() else -1
    if not quiet:
        print(f"  {guess:7s} shift={int(shift)} mfd={int(mfd)}  max dh {scale:8.3f} m | err after 1,2,4,8 passes: "
              + " ".join(f"{e[min(i, len(e)) - 1, 0]:9.2e}" for i in (1, 2, 4, 8))
              + f" | passes to 1 cm: {first(0, 1e-2):3d}  to 1e-6 m: {first(0, 1e-6):3d}  until dh stops changing (1 cm): {first(1, 1e-2):3d}", flush=True)
    return first(0, 1e-2), first(0, 1e-6)


def evolve(case, steps=100, L=32):
    S0 = make(case, L)
    R = S0.copy()
    for _ in range(steps):
        step_exact(R, P)
    Q = S0.copy()                                          # same run from a start disturbed by 1 mm
    Q.h += 1e-3 * np.random.default_rng(7).random(Q.h.shape) * Q.land
    for _ in range(steps):
        step_exact(Q, P)
    d = lambda X: (np.sqrt(((X.h - R.h)[R.land] ** 2).mean()), np.abs(X.h - R.h)[R.land].max(), X.h[R.land].mean() - R.h[R.land].mean())
    print(f"{case}: {steps} steps, mean height {R.h[R.land].mean():.2f} m, relief {R.h.max():.0f} m")
    print("  global solve from a 1 mm different start: rms %.3f  max %.2f  mean diff %+.3f m" % d(Q))
    for guess in ("warm", "coarse", "both"):
        for passes in (2, 4, 8):
            T = S0.copy()
            t = time.time()
            for _ in range(steps):
                step_tiles(T, P, N, passes, guess)
            print(f"  tiles, {guess:6s} guess, {passes} passes/step: rms %.3f  max %.2f  mean diff %+.3f m" % d(T), f"({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    mode, cases = sys.argv[1], sys.argv[2:]
    if mode == "converge":
        for case in cases:
            print(case)
            if case == "plate":
                for mfd in (False, True):
                    converge(case, "cold", True, mfd)
                    converge(case, "coarse", True, mfd)
            elif case == "riverlen":
                for guess in ("warm", "coarse", "both"):
                    print("  ", guess, "passes to 1 cm / 1e-6 m by river length in tiles:",
                          {L: converge("river", guess, True, False, L, quiet=True) for L in (4, 8, 16, 32, 64)}, flush=True)
            else:
                for guess in ("cold", "warm", "coarse", "both"):
                    converge(case, guess, True)
                converge(case, "warm", False)
                converge(case, "warm", True, True)
    else:
        for case in cases:
            evolve(case)
