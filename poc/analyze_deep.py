"""Figures for the progressive subdivision run (final stage)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from lem_graph import Mesh
from run_deep import S, N, B4, B6, B7

d = np.load("deep_3.npz")
M = Mesh([tuple(l) for l in d["leaves"]], N, S)
h, w, A, rcv, rd = d["h"], d["w"], d["A"], d["rcv"], d["rd"]
R = M.to_raster(h)
F = M.F
INK, SUB = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": SUB,
                     "xtick.color": SUB, "ytick.color": SUB, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})

views = [("whole map, 102 km across (800 m cells outside the patches)", (0, 0, 1, 1), B4),
         ("200 m patch, 51 km across", B4[1:], B6),
         ("50 m patch, 12.8 km across", B6[1:], B7),
         ("25 m core, 3.2 km across", B7[1:], None)]
fig, ax = plt.subplots(2, 2, figsize=(15, 13), constrained_layout=True)
ls = LightSource(azdeg=315, altdeg=40)
for a, (title, (x0, y0, x1, y1), nxt) in zip(ax.ravel(), views):
    i0, i1, j0, j1 = int(y0 * F), int(y1 * F), int(x0 * F), int(x1 * F)
    st = max(1, (j1 - j0) // 1024)
    crop = R[i0:i1:st, j0:j1:st]
    rgb = ls.shade(crop, cmap=plt.cm.cividis, blend_mode="soft", vert_exag=4, dx=M.dxf * st, dy=M.dxf * st,
                   vmin=0, vmax=600)
    a.imshow(rgb, extent=(x0, x1, y1, y0), interpolation="nearest", aspect="equal")
    if nxt:
        _, bx0, by0, bx1, by1 = nxt
        a.add_patch(plt.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec="#ffffff", lw=1.5))
    a.set_title(title, fontsize=11)
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("One landscape at four zooms after progressive subdivision. White box: the next zoom. "
             "Colour is elevation (0 to 600 m), shaded.", color=INK, fontsize=12)
fig.savefig("deep_maps.png", dpi=100)

lev = M.Lmax - np.log2(M.sz).astype(int)
slope = (h - h[rcv]) / rd
ok = (~M.fixed) & (slope > 0) & (w - h < 1e-9)
bins = np.linspace(2.6, 8.6, 25)
mid = 0.5 * (bins[1:] + bins[:-1])
fig, a = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
print(f"{'level':>5s} {'cell (m)':>8s} {'cells':>7s} {'concavity (A > 1e6 m2)':>24s}")
for L, col in ((2, "#257de0"), (4, "#f47230"), (6, "#00b894"), (7, "#f2a600")):
    m = ok & (lev == L)
    la, lsl = np.log10(A[m]), np.log10(slope[m])
    med = np.array([np.median(lsl[(la >= p) & (la < q)]) if ((la >= p) & (la < q)).sum() > 15 else np.nan
                    for p, q in zip(bins[:-1], bins[1:])])
    a.plot(mid, med, color=col, lw=1.8, marker="o", ms=4, label=f"{int(M.dxf * 2 ** (M.Lmax - L))} m cells")
    c = la > 6
    th = -np.polyfit(la[c], lsl[c], 1)[0] if c.sum() > 30 else np.nan
    print(f"{L:5d} {M.dxf * 2 ** (M.Lmax - L):8.0f} {int((lev == L).sum()):7d} {th:24.3f}")
a.set(title="Slope against drainage area, by cell size", xlabel="log10 drainage area (m²)", ylabel="log10 slope (binned median)")
a.grid(color="#eeeeee", lw=0.8); a.set_axisbelow(True); a.legend(frameon=False, fontsize=9)
fig.savefig("deep_stats.png", dpi=110)
