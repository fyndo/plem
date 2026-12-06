"""A ramp tilted 20 degrees off the grid axis, with 1 m of noise, incised for a while.
Channels should run down the ramp, not along a grid axis."""
import sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from lem_graph import Mesh, make_leaves, step
from lem_mfd import step_mfd, orientation

N = 32; S = 400.0 * N * 8
M = Mesh(make_leaves(3), N, S, single=True)
x, y = (M.bx + 0.5 * M.sz) * M.dxf, (M.by + 0.5 * M.sz) * M.dxf
TH = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 60
NOISE = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
c, s = np.cos(np.radians(TH)), np.sin(np.radians(TH))
ramp = 0.01 * (x * c + y * s); ramp -= ramp.min()
down = (TH + 180.0) % 360.0
P = dict(K=2e-5, m=0.5, D=0.01, dt=2e4, U=np.zeros(M.n))
mid = (np.abs(x - S / 2) < 0.35 * S) & (np.abs(y - S / 2) < 0.35 * S)
fig, ax = plt.subplots(1, 3, figsize=(18, 6.4), constrained_layout=True)
ls = LightSource(azdeg=315, altdeg=40)
print(f"ramp sloping toward {down:.0f} deg (grid axes at 180 and 225), {steps} steps; channel reaches 16 cells long")
for a, (label, fn, extra) in zip(ax, (("single receiver", step, {}), ("split flow, p = 1", step_mfd, dict(p=1.0)),
                                      ("split flow, p = 2", step_mfd, dict(p=2.0)))):
    h = ramp + np.where(M.fixed, 0, NOISE * np.random.default_rng(0).random(M.n))
    st = dict(h=h, w=None, dh=np.zeros(M.n))
    for k in range(steps):
        st = fn(M, st, dict(P, **extra)); st = st[0] if isinstance(st, tuple) else st
    _, ang = orientation(M, st, mid, amin_cells=20)
    dev = (ang - down + 180) % 360 - 180
    print(f"  {label:18s} median direction {np.median(dev) + down:6.1f} deg; share within 5 deg of the true downslope {100 * (np.abs(dev) < 5).mean():4.1f}%, "
          f"within 5 deg of the grid axis (180) {100 * (np.abs(dev + (down - 180)) < 5).mean():4.1f}%, spread (10th-90th) {np.percentile(dev, 10) + down:.0f} to {np.percentile(dev, 90) + down:.0f}  n={ang.size}")
    R = M.to_raster(st["h"] - ramp)
    a.imshow(R, cmap="cividis", vmin=np.percentile(R, 1), vmax=np.percentile(R, 99), interpolation="nearest")
    a.arrow(128, 128, -60 * c, -60 * s, color="#f47230", width=1.5, head_width=7)
    a.set_title(f"{label}", fontsize=12); a.set_xticks([]); a.set_yticks([])
fig.suptitle(f"Ramp tilted {TH:.0f} degrees off the grid axis, after {steps} steps. Arrow: true downslope direction.", fontsize=12)
fig.savefig("ramp.png", dpi=75)
