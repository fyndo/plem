"""Compare windowed lake runs against the single-domain lake reference."""
import os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lem import receivers, accumulate_region

DX = 200.0
A_RUNS = [("A_ref", "reference (single domain)"),
          ("A_conv_shift64", "converged, shifted 64"),
          ("A_conv_fixed64", "converged, fixed 64"),
          ("A_3sw_fixed64", "3 sweeps, fixed 64"),
          ("A_2sw_shift64", "2 sweeps, shifted 64"),
          ("A_1sw_shift64", "1 sweep, shifted 64")]
B_RUNS = [("B_ref", "reference (single domain)", "#191919"),
          ("B_conv_shift64", "converged, shifted 64", "#257de0"),
          ("B_conv_shift32", "converged, shifted 32", "#f47230"),
          ("B_3sw_shift64", "3 sweeps, shifted 64", "#00b894")]


def slope_area(h, w):
    n = h.shape[0]
    ri, rj, rd = receivers(w, DX)
    A = np.zeros_like(h)
    accumulate_region(w, A.copy(), ri, rj, A, np.zeros((n, n), np.bool_), 1, n - 1, 1, n - 1, DX)
    S = (h - h[ri, rj]) / rd
    ok = (S > 0) & (A > 1e6) & (w - h < 1e-6)
    ok[0, :] = ok[-1, :] = ok[:, 0] = ok[:, -1] = False
    theta, logks = np.polyfit(np.log10(A[ok]), np.log10(S[ok]), 1)
    return -theta, 10 ** logks


print("Scenario A: uniform uplift from noise, 500 steps, lakes on")
print(f"{'run':28s} {'mean':>6s} {'max':>6s} {'p50':>6s} {'p90':>6s} {'lake cells':>10s} {'>1.3x ref max':>13s} "
      f"{'concav':>6s} {'ks':>6s} | last 100 steps, per window per step: fills, area, erosion")
ref_max = np.load("lk_A_ref.npz")["h"].max()
for key, label in A_RUNS:
    if not os.path.exists(f"lk_{key}.npz"):
        continue
    d = np.load(f"lk_{key}.npz")
    h, w, L = d["h"], d["w"], d["log"]
    hi = h[1:-1, 1:-1]
    th, ks = slope_area(h, w)
    print(f"{label:28s} {hi.mean():6.1f} {hi.max():6.1f} {np.median(hi):6.1f} {np.percentile(hi, 90):6.1f} "
          f"{int((w - h > 0.5).sum()):10d} {int((hi > 1.3 * ref_max).sum()):13d} {th:6.3f} {ks:6.1f} | "
          f"{L[-100:, 5].mean():5.2f} {L[-100:, 7].mean():5.2f} {L[-100:, 9].mean():5.2f}")

print("\nScenario B: ridge rising 20x faster across an evolved landscape, 150 steps")
print(f"{'run':28s} {'peak lake cells':>15s} {'at step':>7s} {'deepest (m)':>11s} {'lake cells at 50, 100, 150':>27s} "
      f"| per window per step: fills, area, erosion | sweeps: fill, area, erosion")
B = {}
for key, label, col in B_RUNS:
    if not os.path.exists(f"lk_{key}.npz"):
        continue
    d = np.load(f"lk_{key}.npz")
    L = d["log"]
    B[key] = (d, label, col)
    print(f"{label:28s} {int(L[:, 2].max()):15d} {int(L[:, 2].argmax()):7d} {L[:, 3].max():11.1f} "
          f"{str([int(L[k, 2]) for k in (49, 99, 149)]):>27s} | {L[:, 5].mean():5.2f} {L[:, 7].mean():5.2f} "
          f"{L[:, 9].mean():5.2f} | {L[:, 4].mean():5.1f} {L[:, 6].mean():5.1f} {L[:, 8].mean():5.1f}")

if B:
    INK, SUB = "#191919", "#666666"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": SUB,
                         "xtick.color": SUB, "ytick.color": SUB, "axes.titlecolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False})
    rows = [k for k in ("B_ref", "B_conv_shift64") if k in B]
    cols = (10, 25, 50, 150)
    fig, ax = plt.subplots(len(rows), len(cols), figsize=(4.4 * len(cols), 4.5 * len(rows)),
                           constrained_layout=True, squeeze=False)
    for r, key in enumerate(rows):
        d, label, _ = B[key]
        for c, s in enumerate(cols):
            h, w = d[f"h{s}"], d[f"w{s}"]
            a = ax[r, c]
            a.imshow(h, cmap="Greys_r", vmin=0, vmax=700, interpolation="nearest")
            wet = np.zeros(h.shape + (4,))
            wet[w - h > 0.5] = (0.145, 0.490, 0.878, 1.0)
            a.imshow(wet, interpolation="nearest")
            for k in range(1, 514, 64):
                a.axhline(k - 0.5, color="#ffffff", lw=0.3, alpha=0.5)
                a.axvline(k - 0.5, color="#ffffff", lw=0.3, alpha=0.5)
            a.set_title(f"{label}\nstep {s}: {int((w - h > 0.5).sum())} lake cells", fontsize=10)
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Blue: water deeper than 0.5 m. Grey: elevation (the rising ridge saturates to white). "
                 "Lines: the unshifted 64-cell windows.", color=INK, fontsize=11)
    fig.savefig("lakes_maps.png", dpi=100)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True)
    for key, (d, label, col) in B.items():
        L = d["log"]
        lw = 2.6 if key == "B_ref" else 1.8
        ax[0].plot(L[:, 2], color=col, lw=lw, label=label)
        if key != "B_ref":
            ax[1].plot(L[:, 5], color=col, lw=lw, label=label)
    ax[0].set(title="Lake extent through the damming episode", xlabel="step", ylabel="cells with water deeper than 0.5 m")
    ax[1].set(title="Cost of the water-surface sweeps", xlabel="step", ylabel="fills per window per step", ylim=(0, None))
    for a in ax:
        a.grid(color="#eeeeee", lw=0.8); a.set_axisbelow(True); a.legend(frameon=False, fontsize=9)
    fig.savefig("lakes_series.png", dpi=110)
