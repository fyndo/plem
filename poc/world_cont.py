"""One continent of the user's world on a flat grid: python3 world_cont.py
Placeholders: K, timestep, 10 Myr duration (see P below)."""
import sys, time
import numpy as np
from scipy import ndimage
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import lem_cascade as lc, lem_explicit as ex
from lem_iter import State, finish, exact, DD, DY, DX
import test_explicit as te

n, KK, WHICH, TAG = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4]      # e.g. 1024 1e-7 compare k7
LON0, LAT0, NT = -58.0, -42.0, 32
DXM = 14000.0 * 512 / n
NLEV = int(np.log2(n // 32))
P = dict(K=KK, m=0.5, D=0.01, dt=1e5, hl=1.5, eps=5e-6)
STEPS = 100
te.P, te.N = P, NT                                   # the shared step() reads these

W = np.load("world/world.npz")
R = 6.371e6
y, x = (np.mgrid[0:n, 0:n] - (n - 1) / 2) * DXM
y = -y
rho = np.hypot(x, y); c = 2 * np.arcsin(np.clip(rho / (2 * R), 0, 1))          # equal-area projection about the centre
la0, lo0 = np.deg2rad(LAT0), np.deg2rad(LON0)
lat = np.arcsin(np.cos(c) * np.sin(la0) + np.where(rho > 0, y * np.sin(c) * np.cos(la0) / np.maximum(rho, 1), 0))
lon = lo0 + np.arctan2(x * np.sin(c), rho * np.cos(la0) * np.cos(c) - y * np.sin(la0) * np.sin(c))
row = (90 - np.rad2deg(lat)) / 0.125
col = ((np.rad2deg(lon) + 180) % 360) / 0.125
samp = lambda a, o=1: ndimage.map_coordinates(np.concatenate([a, a[:, :1]], 1), [row, col], order=o, mode="nearest")
e10, e11, up = samp(W["e10"].astype(float), 3), samp(W["e11"].astype(float), 3), samp(W["up"].astype(float))
land = e10 > 0
e10 = e10 + np.where(land, np.random.default_rng(1).random(e10.shape), 0.0)      # up to 1 m of roughness so the smooth interpolated surface can form channels
pad = lambda a, v=0.0: np.pad(a, 1, constant_values=v)
S0 = State(pad(np.where(land, e10, 0.0)), pad(np.where(land, up, 0.0)), pad(np.where(land, 0, 1), 1), DXM)
print(f"continent grid {n}x{n} at {DXM/1e3:.0f} km: land cells {land.sum()} ({100*land.mean():.0f}%), height max {e10.max():.0f} m, uplift max {up.max()*1e3:.2f} mm/yr", flush=True)

def ksn(S):
    w, Wt, A, _ = exact(S, P); k = Wt.argmax(0); ii, jj = np.mgrid[0:S.h.shape[0], 0:S.h.shape[1]]
    hd = S.h[(ii + DY[k]).clip(0, S.h.shape[0] - 1), (jj + DX[k]).clip(0, S.h.shape[1] - 1)]
    s = (S.h - hd) / (S.dx * DD[k]); ok = S.land & (Wt.sum(0) > 0) & (s > 0)
    return A[ok] / S.dx ** 2, (s * A ** P["m"])[ok]

out, info = {}, {}
def setup(S):
    lv = lc.build(S, NLEV, "min")
    ny, nx = S.h.shape[0] - 2, S.h.shape[1] - 2
    b = lambda a: a[1:-1, 1:-1].reshape(ny // 2, 2, nx // 2, 2)
    lv[1].U = np.pad(b(np.where(S.land, S.U, 0.0)).sum(axis=(1, 3)) / b(S.land).sum(axis=(1, 3)).clip(1), 1)
    return lv

VARS = dict(compare=(("whole world", False, -1, 0.0, False), ("coarse border", True, 0, 1.0, False), ("coarse border + floor", True, 0, 1.0, True)),
            tails=(("full tails", True, -1, 0.0, False),))[WHICH]
for name, tiles, cap, frac, fl in VARS:
    T = S0.copy(); lv = setup(T); t = time.time(); rec = []
    for s in range(STEPS):
        i, nn = te.step(lv, tiles, cap, frac, fl)
        rec.append((i[0] / T.land.sum(), i[1], nn.max(), nn[T.land.ravel()].mean()))
    rec = np.array(rec)
    out[name] = T
    print(f"{name:22s}: {time.time()-t:4.0f} s | cells stepped per land cell {rec[:,0].mean():.2f} | longest tail {int(rec[:,1].max())} cells | busiest cell fires {int(rec[:,2].max())} times, mean {rec[:,3].mean():.2f}"
          f" | final mean height {T.h[T.land].mean():.0f} m, max {T.h.max():.0f} m", flush=True)

if WHICH != "compare":
    sys.exit()
Rf = out["whole world"]; L = Rf.land
bins = [(1, 10), (10, 100), (100, 1000), (1000, 1e9)]
aR, kR = ksn(Rf)
print(f"start: mean {S0.h[L].mean():.0f} m, max {S0.h.max():.0f} m | your gen 11 on the same grid: mean {e11[land].mean():.0f} m, max {e11.max():.0f} m")
for name in ("coarse border", "coarse border + floor"):
    T = out[name]; xx, yy = Rf.h[L], T.h[L]
    a, b = np.polyfit(xx, yy, 1); aT, kT = ksn(T)
    rat = ["%.2f" % (np.median(kT[(aT >= lo) & (aT < hi)]) / np.median(kR[(aR >= lo) & (aR < hi)])) for lo, hi in bins]
    print(f"{name:22s} vs whole world: rms {np.sqrt(((yy-xx)**2).mean()):6.1f} m, mean {(yy-xx).mean():+6.1f} m | fit scale {a:.3f}, leftover rms {(yy-(a*xx+b)).std():.1f} m | steepness ratio by area 1-10, 10-100, 100-1000, >1000 cells: " + " ".join(rat), flush=True)
np.savez_compressed(f"world/cont_{TAG}.npz", e10=e10, e11=e11, up=up, **{k.replace(" ", "_").replace("+", "plus"): v.h[1:-1, 1:-1] for k, v in out.items()})
fig, ax = plt.subplots(2, 3, figsize=(17, 11))
sh = lambda a_, d, t, **k: (a_.set_title(t), plt.colorbar(a_.imshow(d, **k), ax=a_, shrink=.75), a_.set_xticks([]), a_.set_yticks([]))
vm = dict(cmap="terrain", vmin=-1500, vmax=6000)
sh(ax[0, 0], np.where(land, e10, np.nan), "start: your gen 10 (m)", **vm)
sh(ax[0, 1], np.where(land, out["whole world"].h[1:-1, 1:-1], np.nan), "whole-world explicit, 10 Myr (m)", **vm)
sh(ax[0, 2], np.where(land, e11, np.nan), "your gen 11 (m), different physics", **vm)
sh(ax[1, 0], np.where(land, out["coarse border"].h[1:-1, 1:-1], np.nan), "independent tiles, coarse border (m)", **vm)
dv = dict(cmap="RdBu_r", vmin=-100, vmax=100)
sh(ax[1, 1], np.where(land, (out["coarse border"].h - Rf.h)[1:-1, 1:-1], np.nan), "coarse border minus whole world (m)", **dv)
sh(ax[1, 2], np.where(land, (out["coarse border + floor"].h - Rf.h)[1:-1, 1:-1], np.nan), "coarse border + floor minus whole world (m)", **dv)
plt.tight_layout(); plt.savefig(f"world/cont_{TAG}.png", dpi=95)
