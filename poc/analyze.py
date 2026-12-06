"""Compare windowed runs against the single-domain reference."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lem import receivers, exact_area

DX = 200.0
RUNS = [("ref", "reference (single domain)"),
        ("conv_shift64", "converged, shifted 64"),
        ("conv_fixed64", "converged, fixed 64"),
        ("conv_shift16", "converged, shifted 16"),
        ("conv10_shift64", "converged to 10%, shifted 64"),
        ("loose5_shift64", "5 sweeps, shifted 64"),
        ("loose3_shift64", "3 sweeps, shifted 64"),
        ("loose3_fixed64", "3 sweeps, fixed 64"),
        ("loose2_shift64", "2 sweeps, shifted 64"),
        ("loose1c_shift64", "1 sweep, shifted 64")]


def pits(h):
    ri, rj, _ = receivers(h, DX)
    ii, jj = np.indices(h.shape)
    p = (ri == ii) & (rj == jj)
    p[0, :] = p[-1, :] = p[:, 0] = p[:, -1] = False
    return p


def slope_area(h):
    ri, rj, rd = receivers(h, DX)
    S = (h - h[ri, rj]) / rd
    A = exact_area(h, DX)
    ok = (S > 0) & (A > 0)
    ok[0, :] = ok[-1, :] = ok[:, 0] = ok[:, -1] = False
    la, ls = np.log10(A[ok]), np.log10(S[ok])
    bins = np.linspace(4.6, 8.6, 17)
    mid = 0.5 * (bins[1:] + bins[:-1])
    med = np.array([np.median(ls[(la >= a) & (la < b)]) if ((la >= a) & (la < b)).sum() > 20 else np.nan
                    for a, b in zip(bins[:-1], bins[1:])])
    ch = la > 6.0                                 # channels only
    theta, logks = np.polyfit(la[ch], ls[ch], 1)
    return mid, med, -theta, 10 ** logks


def seam(h, period=32):
    """Roughness at window-edge lines against everywhere else.
    Edges (over all four phases of a 64 window) fall every 32 cells."""
    lap = np.abs(h[:-2, 1:-1] + h[2:, 1:-1] + h[1:-1, :-2] + h[1:-1, 2:] - 4 * h[1:-1, 1:-1])
    prof = np.zeros(period)
    for k in range(period):
        prof[k] = 0.5 * (lap[k::period, :].mean() + lap[:, k::period].mean())
    edge = prof[[0, period - 1]].mean()           # the two cells either side of an edge
    rest = prof[1:period - 1]
    return prof, (edge - rest.mean()) / rest.std()


ref = np.load("out_ref.npz")
print(f"{'run':30s} {'mean':>6s} {'max':>6s} {'p50':>6s} {'p90':>6s} {'pits':>5s} {'>1.3x ref max':>13s} "
      f"{'concav':>6s} {'ks':>6s} {'seam z':>6s} | late cost per window per step: area, erosion")
out = {}
for key, label in RUNS:
    d = np.load(f"out_{key}.npz")
    h, L = d["h"], d["log"]
    mid, med, theta, ks = slope_area(h)
    prof, z = seam(h)
    out[key] = dict(h=h, mid=mid, med=med, prof=prof, label=label, log=L, d=d)
    hi = h[1:-1, 1:-1]
    print(f"{label:30s} {hi.mean():6.1f} {hi.max():6.1f} {np.median(hi):6.1f} {np.percentile(hi, 90):6.1f} "
          f"{pits(h).sum():5d} {(hi > 1.3 * ref['h'].max()).sum():13d} {theta:6.3f} {ks:6.1f} {z:6.2f} | "
          f"{L[-100:, 4].mean():5.2f} {L[-100:, 6].mean():5.2f}")

print("\nmax |h - reference| in metres, early (before the networks diverge chaotically):")
for key, label in RUNS[1:]:
    d = out[key]["d"]
    print(f"{label:30s} " + "  ".join(f"step {k}: {np.abs(d[f'h{k}'] - ref[f'h{k}']).max():8.3f}" for k in (10, 25, 50, 100)))

# fixed-point check: one single-domain step from the windowed state
from lem import step
from run import P
print("\nstart from a windowed state and take one step: windowed vs single-domain increment")
for key in ("conv_shift64", "loose3_shift64"):
    h = out[key]["h"]; A = exact_area(h, DX); z0 = np.zeros_like(h)
    a = step(h, A, z0, P)[2]
    b = step(h, A, z0, P, N=64, phase=0)[2]
    print(f"{out[key]['label']:30s} max |difference| {np.abs(a - b).max():.3f} m  (step size U*dt = 20 m, tolerance 0.2 m)")

# ---------- figures ----------
INK, SUB = "#191919", "#666666"
COL = {"ref": "#191919", "conv_shift64": "#257de0", "loose3_shift64": "#f47230", "loose1c_shift64": "#00b894"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": SUB,
                     "xtick.color": SUB, "ytick.color": SUB, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})

show = ["ref", "conv_shift64", "loose3_shift64", "loose1c_shift64"]
fig, ax = plt.subplots(1, 4, figsize=(18, 5.2), constrained_layout=True)
vmax = 1.3 * ref["h"].max()
for a, key in zip(ax, show):
    h = out[key]["h"]
    im = a.imshow(h, cmap="cividis", vmin=0, vmax=vmax, interpolation="nearest")
    p = np.argwhere(pits(h))
    if len(p):
        a.plot(p[:, 1], p[:, 0], ".", color="#ec4647", ms=2.5, label=f"pits ({len(p)})")
        a.legend(loc="lower right", frameon=True, fontsize=9)
    a.set_title(out[key]["label"], fontsize=11)
    a.set_xticks([]); a.set_yticks([])
fig.colorbar(im, ax=ax, shrink=0.8, label="elevation (m), clipped at 1.3x reference peak")
fig.suptitle("Elevation after 10 Myr (500 steps), 512 x 512 cells at 200 m", color=INK, fontsize=12)
fig.savefig("maps.png", dpi=110)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)
for key in show:
    o = out[key]; c = COL[key]; lw = 2.6 if key == "ref" else 1.8
    hs = np.sort(o["h"][1:-1, 1:-1].ravel())
    ax[0].plot(np.linspace(0, 100, hs.size), hs, color=c, lw=lw, label=o["label"])
    ax[1].plot(o["mid"], o["med"], color=c, lw=lw, marker="o", ms=4, label=o["label"])
    ax[2].plot(np.arange(32), o["prof"], color=c, lw=lw, label=o["label"])
ax[0].set(title="Hypsometry", xlabel="percent of cells below", ylabel="elevation (m)", ylim=(0, 1200))
ax[1].set(title="Slope against drainage area (binned median)", xlabel="log10 drainage area (m²)", ylabel="log10 slope")
ax[2].set(title="Roughness by position across a window", xlabel="cell index modulo 32 (window edges at 0 and 31)",
          ylabel="mean |Laplacian of h| (m)", ylim=(0, None))
for a in ax:
    a.grid(color="#eeeeee", lw=0.8); a.set_axisbelow(True)
ax[0].legend(frameon=False, fontsize=9)
fig.savefig("stats.png", dpi=110)
