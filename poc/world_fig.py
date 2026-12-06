import sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sphere as sp
tag = sys.argv[1]
Z = np.load(f"world/sphere_{tag}.npz"); W = np.load("world/world.npz")
n = Z["e10"].shape[1]; g = sp.Geo(n)
ll = lambda a: sp.to_latlon(g, a, 0.125)
land = ll(Z["land"].astype(float)) > 0.5
m = lambda a: np.where(land, a, np.nan)
ext = [-180, 180, -90, 90]
fig, ax = plt.subplots(3, 2, figsize=(20, 16))
def sh(a_, d, t, **k):
    im = a_.imshow(d, extent=ext, **k); a_.set_title(t); plt.colorbar(im, ax=a_, shrink=.8)
vm = dict(cmap="terrain", vmin=-2000, vmax=7000)
sh(ax[0, 0], m(ll(Z["e10"])), "start: your gen 10 on the cubed sphere (m)", **vm)
sh(ax[0, 1], np.where(W["e11"][:-1] > 0, W["e11"][:-1], np.nan), "your gen 11 (m), different physics", **vm)
sh(ax[1, 0], m(ll(Z["tiles_h"])), "independent tiles, coarse border, 10 Myr (m)", **vm)
sh(ax[1, 1], m(np.log10(ll(Z["tiles_A"]) / 1e6)), "drainage area, log10 km2", cmap="Blues", vmin=2.5, vmax=7.5)
sh(ax[2, 0], m(ll(Z["tiles_h"] - Z["whole_h"])), "independent tiles minus whole-level erosion (m)", cmap="RdBu_r", vmin=-20, vmax=20)
sh(ax[2, 1], m(ll(Z["tiles_h"] - Z["e10"])), "change over the run (m)", cmap="RdBu_r", vmin=-1500, vmax=1500)
# cube face edges
for a_ in ax.ravel():
    for f in range(6):
        e = np.linspace(-np.pi / 4, np.pi / 4, 200); c = np.full(200, np.pi / 4)
        for s_, t_ in ((e, c), (e, -c), (c, e), (-c, e)):
            p = sp.face_xyz(f, s_, t_); lo = np.rad2deg(np.arctan2(p[:, 1], p[:, 0])); la = np.rad2deg(np.arcsin(p[:, 2]))
            lo[np.abs(np.diff(lo, prepend=lo[0])) > 180] = np.nan
            a_.plot(lo, la, color="k", lw=.3, alpha=.4)
    a_.set_xlim(-180, 180); a_.set_ylim(-90, 90)
plt.tight_layout(); plt.savefig(f"world/sphere_{tag}.png", dpi=80)
