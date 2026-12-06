"""Lake runs. Scenario A: uniform uplift from noise. Scenario B: a fast-rising
ridge across an evolved landscape, which dams rivers into lakes that span
several windows and whose levels keep rising."""
import sys, time
import numpy as np
from lem import step_lakes, exact_area, global_fill

n = 514
BASE = dict(dx=200.0, K=2e-5, m=0.5, D=0.01, dt=2e4)
VERIFY = 10


def run(name, h, U, steps, snap=(), **kw):
    p = dict(BASE, U=U, tol=0.2)             # 1% of the background uplift per step
    A = exact_area(h, p["dx"])
    dh, w = np.zeros_like(h), None
    log, snaps, werr = [], {}, 0.0
    t0 = time.time()
    for k in range(steps):
        h0 = h
        h, A, dh, w, cost = step_lakes(h, A, dh, w, p, phase=k, **kw)
        if k % VERIFY == 0:                      # w was filled on h0
            werr = max(werr, float(np.abs(w - global_fill(h0)).max()))
        depth = w - h0
        log.append((np.abs(dh).max(), h.mean(), (depth > 0.5).sum(), depth.max()) + cost)
        if k + 1 in snap:
            snaps[f"h{k + 1}"] = h.copy()
            snaps[f"w{k + 1}"] = global_fill(h)
    L = np.array(log)
    print(f"{name:18s} {time.time() - t0:6.0f}s  mean h {h.mean():6.1f}  max h {h.max():6.1f}  "
          f"water-surface error vs global fill {werr:.1e} m  per window per step: "
          f"fills {L[:, 5].mean():.2f}, area {L[:, 7].mean():.2f}, erosion {L[:, 9].mean():.2f}  "
          f"sweeps: fill {L[:, 4].mean():.1f}, area {L[:, 6].mean():.1f}, erosion {L[:, 8].mean():.1f}", flush=True)
    np.savez_compressed(f"lk_{name}.npz", h=h, A=A, w=global_fill(h), log=L, **snaps)


def noise():
    rng = np.random.default_rng(0)
    h = rng.random((n, n))
    h[0, :] = h[-1, :] = h[:, 0] = h[:, -1] = 0.0
    return h


A_RUNS = dict(
    A_ref=dict(),
    A_conv_shift64=dict(N=64),
    A_conv_fixed64=dict(N=64, shifted=False),
    A_3sw_fixed64=dict(N=64, shifted=False, max_sweeps=3),
    A_2sw_shift64=dict(N=64, max_sweeps=2),
    A_1sw_shift64=dict(N=64, max_sweeps=1),
    A_sum_shift64=dict(N=64, summaries=True),
    A_sum_shift16=dict(N=16, summaries=True),
    A_sumpb_shift64=dict(N=64, summaries=True, path_bound=True),
    A_sumpb_shift16=dict(N=16, summaries=True, path_bound=True),
)
B_RUNS = dict(
    B_ref=dict(),
    B_conv_shift64=dict(N=64),
    B_conv_shift32=dict(N=32),
    B_3sw_shift64=dict(N=64, max_sweeps=3),
    B_sum_shift64=dict(N=64, summaries=True),
    B_sumpb_shift64=dict(N=64, summaries=True, path_bound=True),
    B_sumpb_shift16=dict(N=16, summaries=True, path_bound=True),
)

if __name__ == "__main__":
    steps = int(sys.argv[1])
    for name in sys.argv[2:]:
        if name in A_RUNS:
            run(name, noise(), np.full((n, n), 1e-3), steps, snap=(100, 300), **A_RUNS[name])
        else:
            h = np.load("lk_A_ref.npz")["h"]
            U = np.full((n, n), 1e-3)
            U[150:190, :] = 2e-2                 # ridge rising 20x faster, right across the drainage
            run(name, h, U, steps, snap=(10, 25, 50, 100, 150), **B_RUNS[name])
