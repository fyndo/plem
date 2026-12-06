"""Compare the mixed-resolution runs."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lem_graph import Mesh
from run_graph import S, N, BOX

RUNS = [("fine", "fine everywhere (200 m)", "#191919"),
        ("coarse", "coarse everywhere (800 m)", "#257de0"),
        ("mixed", "patch at 200 m from the start", "#f47230"),
        ("refined", "coarse, then patch refined", "#00b894")]
AC = 3.2e6                                        # channel threshold: 5 coarse cells, 80 fine ones

res = {}
print(f"{'run':30s} {'cells':>7s} {'tiles':>5s} {'fills/tile':>10s} {'edge cells':>10s} | whole map mean h | "
      f"inside the patch: {'mean h':>7s} {'p90':>6s} {'concav':>6s} {'ks':>6s} {'channel km/km2':>14s}")
for key, label, col in RUNS:
    d = np.load(f"g_{key}.npz")
    M = Mesh([tuple(l) for l in d["leaves"]], N, S)
    h, w, A, rcv, rd, L = d["h"], d["w"], d["A"], d["rcv"], d["rd"], d["log"]
    cx = (M.bx + 0.5 * M.sz) / M.F
    cy = (M.by + 0.5 * M.sz) / M.F
    inbox = (cx > BOX[0]) & (cx < BOX[2]) & (cy > BOX[1]) & (cy < BOX[3]) & ~M.fixed
    slope = (h - h[rcv]) / rd
    ok = inbox & (slope > 0) & (w - h < 1e-9)
    ch = ok & (A > AC)
    theta, lks = np.polyfit(np.log10(A[ch]), np.log10(slope[ch]), 1)
    dens = rd[inbox & (A > AC)].sum() / M.area[inbox].sum() * 1e3
    bins = np.linspace(4.6, 8.6, 17)
    la, ls = np.log10(A[ok]), np.log10(slope[ok])
    med = np.array([np.median(ls[(la >= a) & (la < b)]) if ((la >= a) & (la < b)).sum() > 10 else np.nan
                    for a, b in zip(bins[:-1], bins[1:])])
    hb = np.sort(np.repeat(h[inbox], (M.sz[inbox] ** 2)))        # area-weighted
    res[key] = dict(M=M, h=h, label=label, col=col, mid=0.5 * (bins[1:] + bins[:-1]), med=med, hb=hb, d=d)
    wm = np.average(h[~M.fixed], weights=M.area[~M.fixed])
    print(f"{label:30s} {M.n:7d} {len(M.tiles):5d} {L[-100:, 2].mean():10.2f} {100 * L[-100:, 4].mean() / M.n:9.1f}% | "
          f"{wm:16.1f} | {'':17s} {hb.mean():7.1f} {np.percentile(hb, 90):6.1f} {-theta:6.3f} {10 ** lks:6.1f} {dens:14.3f}")

d = res["refined"]["d"]
M = res["refined"]["M"]
moved = np.abs(res["refined"]["h"] - d["h_at_refine"])
far = M.sz == M.sz.max()
print(f"\nrefined run, 200 steps after refining: mean |change in h| in cells left coarse {moved[far & ~M.fixed].mean():.1f} m, "
      f"in refined cells {moved[~far & ~M.fixed].mean():.1f} m")

INK, SUB = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": SUB,
                     "xtick.color": SUB, "ytick.color": SUB, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 4, figsize=(18, 9.4), constrained_layout=True)
for c, (key, label, col) in enumerate(RUNS):
    r = res[key]
    M = r["M"]
    R = M.to_raster(r["h"])
    up = 512 // M.F
    R = np.repeat(np.repeat(R, up, 0), up, 1)
    for row in (0, 1):
        a = ax[row, c]
        im = a.imshow(R, cmap="cividis", vmin=0, vmax=600, interpolation="nearest", extent=(0, 1, 1, 0))
        if key in ("mixed", "refined"):
            for (L, tx, ty) in M.leaves:
                s = 1.0 / (1 << L)
                a.add_patch(plt.Rectangle((tx * s, ty * s), s, s, fill=False, ec="#ffffff", lw=0.4, alpha=0.6))
        a.set_xticks([]); a.set_yticks([])
    ax[0, c].set_title(f"{label}\n{M.n:,} cells", fontsize=11)
    ax[1, c].set_xlim(BOX[0], BOX[2]); ax[1, c].set_ylim(BOX[3], BOX[1])
    ax[1, c].set_title("the patch, enlarged", fontsize=10)
fig.colorbar(im, ax=ax, shrink=0.6, label="elevation (m)")
fig.suptitle("Elevation after 500 steps. White lines: tile edges (every tile is 32 x 32 cells).", color=INK, fontsize=12)
fig.savefig("graph_maps.png", dpi=100)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
for key, label, col in RUNS:
    r = res[key]
    lw = 2.6 if key == "fine" else 1.8
    ax[0].plot(np.linspace(0, 100, r["hb"].size), r["hb"], color=col, lw=lw, label=label)
    ax[1].plot(r["mid"], r["med"], color=col, lw=lw, marker="o", ms=4, label=label)
ax[0].set(title="Inside the patch: hypsometry", xlabel="percent of area below", ylabel="elevation (m)")
ax[1].set(title="Inside the patch: slope against drainage area", xlabel="log10 drainage area (m²)", ylabel="log10 slope (binned median)")
for a in ax:
    a.grid(color="#eeeeee", lw=0.8); a.set_axisbelow(True)
ax[0].legend(frameon=False, fontsize=9)
fig.savefig("graph_stats.png", dpi=110)
