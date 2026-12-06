"""Figures for the 819 km world refined to 100 m."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from lem_graph import Mesh
from run_big import S, N, B6, B8

d = np.load("big_2.npz")
M = Mesh([tuple(l) for l in d["leaves"]], N, S)
h, w, A, rcv, rd = d["h"], d["w"], d["A"], d["rcv"], d["rd"]
R = M.to_raster(h).astype(np.float32)
F = M.F
INK, SUB = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": SUB,
                     "xtick.color": SUB, "ytick.color": SUB, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})
B10 = (10, 0.609375, 0.328125, 0.625, 0.34375)   # a 12.8 km window inside the core, for the last zoom
vmax = float(np.percentile(h, 99.9))
views = [("whole map, 819 km across (1.6 km cells outside the patches)", (0, 0, 1, 1), B6),
         ("400 m patch, 205 km across", B6[1:], B8),
         ("100 m core, 51 km across", B8[1:], B10),
         ("inside the core, 12.8 km across", B10[1:], None)]
fig, ax = plt.subplots(2, 2, figsize=(15, 15.4), constrained_layout=True)
ls = LightSource(azdeg=315, altdeg=40)
for a, (title, (x0, y0, x1, y1), nxt) in zip(ax.ravel(), views):
    i0, i1, j0, j1 = int(y0 * F), int(y1 * F), int(x0 * F), int(x1 * F)
    st = max(1, (j1 - j0) // 1024)
    crop = R[i0:i1:st, j0:j1:st]
    rgb = ls.shade(crop, cmap=plt.cm.cividis, blend_mode="soft", vert_exag=3, dx=M.dxf * st, dy=M.dxf * st,
                   vmin=0, vmax=vmax)
    a.imshow(rgb, extent=(x0, x1, y1, y0), interpolation="nearest", aspect="equal")
    if nxt:
        _, bx0, by0, bx1, by1 = nxt
        a.add_patch(plt.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec="#ffffff", lw=1.5))
    a.set_title(title, fontsize=11)
    a.set_xticks([]); a.set_yticks([])
fig.suptitle(f"One landscape at four zooms. White box: the next zoom. Colour is elevation (0 to {vmax:.0f} m), shaded.",
             color=INK, fontsize=12)
fig.savefig("big_maps.png", dpi=100)

lev = M.Lmax - np.log2(M.sz).astype(int)
slope = (h - h[rcv]) / rd
ok = (~M.fixed) & (slope > 0) & (w - h < 1e-9)
bins = np.linspace(3.8, 11.0, 25)
mid = 0.5 * (bins[1:] + bins[:-1])
fig, a = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
cx = (M.bx + 0.5 * M.sz) / M.F
cy = (M.by + 0.5 * M.sz) / M.F
print(f"{'level':>5s} {'cell (m)':>8s} {'cells':>8s} {'mean h (m)':>10s} {'max h (m)':>9s}")
for L in sorted(np.unique(lev)):
    m = (lev == L) & ~M.fixed
    print(f"{L:5d} {M.dxf * 2 ** (M.Lmax - L):8.0f} {int(m.sum()):8d} {h[m].mean():10.0f} {h[m].max():9.0f}")
# slope-area only where uplift is similar: inside the 400 m patch footprint is not possible for the coarse
# cells, so normalise slope by local uplift instead
from run_big import uplift
U = uplift(M)
for L, col in ((4, "#257de0"), (6, "#f47230"), (8, "#00b894")):
    m = ok & (lev == L)
    la, lsl = np.log10(A[m]), np.log10(slope[m] / (U[m] / 1e-3))
    med = np.array([np.median(lsl[(la >= p) & (la < q)]) if ((la >= p) & (la < q)).sum() > 15 else np.nan
                    for p, q in zip(bins[:-1], bins[1:])])
    a.plot(mid, med, color=col, lw=1.8, marker="o", ms=4, label=f"{int(M.dxf * 2 ** (M.Lmax - L))} m cells")
a.set(title="Slope against drainage area, by cell size", xlabel="log10 drainage area (m²)",
      ylabel="log10 slope per unit uplift (binned median)")
a.grid(color="#eeeeee", lw=0.8); a.set_axisbelow(True); a.legend(frameon=False, fontsize=9)
fig.savefig("big_stats.png", dpi=110)
