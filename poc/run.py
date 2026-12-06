"""Run the same setup single-domain and windowed, in converged and loose modes."""
import sys, time
import numpy as np
from lem import step, exact_area

n = 514                       # 512 interior + fixed base-level ring
P = dict(dx=200.0, K=2e-5, m=0.5, D=0.01, dt=2e4, U=np.full((n, n), 1e-3))
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 500
SNAP = (10, 25, 50, 100, 250, 500, 1000)


def initial():
    rng = np.random.default_rng(0)
    h = rng.random((n, n))
    h[0, :] = h[-1, :] = h[:, 0] = h[:, -1] = 0.0
    return h


def run(name, p=P, steps=STEPS, **kw):
    h = initial()
    A = exact_area(h, p["dx"])
    dh = np.zeros_like(h)
    log, snaps = [], {}
    t0 = time.time()
    for k in range(steps):
        h1, A, dh, cost = step(h, A, dh, p, phase=k, **kw)
        log.append((np.abs(dh).max(), np.abs(dh).mean(), h1.mean()) + cost)
        h = h1
        if k + 1 in SNAP:
            snaps[f"h{k + 1}"] = h.copy()
    L = np.array(log)
    print(f"{name:16s} {time.time() - t0:6.1f}s  mean h {h.mean():6.1f}  max h {h.max():6.1f}  "
          f"per step: area sweeps {L[:, 3].mean():5.1f}, area solves/window {L[:, 4].mean():5.2f}, "
          f"erosion sweeps {L[:, 5].mean():5.1f}, erosion solves/window {L[:, 6].mean():5.2f}", flush=True)
    np.savez_compressed(f"out_{name}.npz", h=h, A=A, log=L, **snaps)


if __name__ == "__main__":
    which = sys.argv[2:] 
    runs = dict(
        ref=dict(),
        conv_shift64=dict(N=64),
        conv_fixed64=dict(N=64, shifted=False),
        conv_shift16=dict(N=16),
        loose_shift64=dict(N=64, max_sweeps=1),
        loose_fixed64=dict(N=64, max_sweeps=1, shifted=False),
        loose_shift16=dict(N=16, max_sweeps=1),
        nopred_shift64=dict(N=64, max_sweeps=1, predictor=False),
        loose1c_shift64=dict(N=64, max_sweeps=1),
        loose2_shift64=dict(N=64, max_sweeps=2),
        loose3_shift64=dict(N=64, max_sweeps=3),
        loose3_fixed64=dict(N=64, max_sweeps=3, shifted=False),
        loose5_shift64=dict(N=64, max_sweeps=5),
        conv10_shift64=dict(N=64, rtol=0.1),
        conv01_shift64=dict(N=64, rtol=0.001),
    )
    for name, kw in runs.items():
        if not which or name in which:
            run(name, **kw)
