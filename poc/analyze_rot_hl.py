"""Before / after maps for the grid-artifact fixes. usage: analyze_big2.py [TAG]"""
import sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from lem_graph import Mesh
from run_big import S, N, B6, B8

TAG = sys.argv[1] if len(sys.argv) > 1 else "all"
last = 4 if TAG != "block" else 2
B10 = (10, 0.609375, 0.328125, 0.625, 0.34375)
rows = [("before", "rot_mfd_4.npz"), ("with the rule", "rot_hl_4.npz")]
views = [("whole map, 819 km across", (0, 0, 1, 1), B6), ("400 m patch, 205 km across", B6[1:], B8), ("100 m core, 51 km across", B8[1:], None),
         ("inside the core, 12.8 km across", B10[1:], None)]
INK = "#191919"
fig, ax = plt.subplots(2, 3, figsize=(21, 14.6), constrained_layout=True)
ls = LightSource(azdeg=315, altdeg=40)
for r, (name, f) in enumerate(rows):
    d = np.load(f)
    M = Mesh([tuple(l) for l in d["leaves"]], N, S)
    R = M.to_raster(d["h"]).astype(np.float32); F = M.F
    for a, (title, (x0, y0, x1, y1), nxt) in zip(ax[r], views):
        i0, i1, j0, j1 = int(y0 * F), int(y1 * F), int(x0 * F), int(x1 * F)
        s = max(1, (j1 - j0) // 1024)
        crop = R[i0:i1:s, j0:j1:s]
        rgb = ls.shade(crop, cmap=plt.cm.cividis, blend_mode="soft", vert_exag=3, dx=M.dxf * s, dy=M.dxf * s,
                       vmin=float(np.percentile(crop, 0.5)), vmax=float(np.percentile(crop, 99.8)))
        a.imshow(rgb, extent=(x0, x1, y1, y0), interpolation="nearest", aspect="equal")
        if nxt:
            _, bx0, by0, bx1, by1 = nxt
            a.add_patch(plt.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec="#ffffff", lw=1.5))
        a.set_title(f"{name}: {title}", fontsize=12, color=INK)
        a.set_xticks([]); a.set_yticks([])
fig.suptitle("Range turned 25 degrees off the grid, split flow, uniform erodibility. Top: one diffusion value everywhere. Bottom: each cell smoothed to a hillslope length of 1.5 cells. White box: the next zoom.", color=INK, fontsize=12)
fig.savefig("rot_hl_maps.png", dpi=80)
