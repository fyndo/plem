"""python3 world_sphere.py N_PER_FACE K STEPS MODES TAG      e.g. 256 1e-7 5 whole,tiles t256
The user's world (gen 10 elevation + gen 11 uplift) on the cubed sphere."""
import sys, time
import numpy as np
import sphere as sp

n, K, STEPS, MODES, TAG = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(","), sys.argv[5]
FP = int(sys.argv[6]) if len(sys.argv) > 6 else 4
P = dict(K=K, m=0.5, D=0.01, dt=1e5, hl=1.5, eps=5e-6)
import os
NT = int(os.environ.get("NT", 32))
W = np.load("world/world.npz")
g = sp.Geo(n)
e10 = sp.from_latlon(g, W["e10"].astype(float), 3)
up = sp.from_latlon(g, W["up"].astype(float), 1)
land = e10 > 0
e10 = e10 + np.where(land, np.random.default_rng(1).random(e10.shape), 0.0)       # up to 1 m of roughness
lat, lon = g.latlon()
print(f"cube face {n} cells, {6*n*n/1e6:.2f}M cells, land {land.sum()/1e6:.2f}M ({100*land.mean():.0f}% of cells); cell size {np.sqrt(g.ar[:,1:-1,1:-1].min())/1e3:.1f}-{np.sqrt(g.ar[:,1:-1,1:-1].max())/1e3:.1f} km;"
      f" land area {(g.ar[:,1:-1,1:-1]*land).sum()/1e12:.1f}e6 km2", flush=True)
cn = [(f, i, j) for f in range(6) for i in (0, n - 1) for j in (0, n - 1)]
print("cube corners on land:", sum(bool(land[c]) for c in cn), "of 24 corner cells", flush=True)
res = {}
for mode in MODES:
    lv = sp.build(n, e10, land, up, NT)
    t0 = time.time()
    for s in range(STEPS):
        t = time.time()
        st = sp.step(lv, P, NT, "whole" if mode == "whole" else "tiles", mode == "floor", FP, True)
        F = lv[0]
        if s < 3 or s % 10 == 9 or s == STEPS - 1:
            hh = F.h[F.own]
            print(f"  {mode:6s} step {s+1:3d}: {time.time()-t:5.1f} s | fill passes coarse->fine {st['fill']} | busiest cell fires {st['fires_max']}, mean {st['fires_mean']:.2f}"
                  f" | land mean {hh.mean():.1f} m, max {hh.max():.0f} m | largest drainage area {F.A[F.own].max()/1e12:.2f}e6 km2", flush=True)
    F = lv[0]; g2 = F.g; k = F.Wt.argmax(1); n2 = n + 2
    ii, jj = np.mgrid[0:n2, 0:n2]
    rk = np.stack([F.kind[f][(ii + sp.DY[k[f]]).clip(0, n2 - 1), (jj + sp.DX[k[f]]).clip(0, n2 - 1)] for f in range(6)])
    tosea = F.own & (F.Wt.sum(1) > 0) & (rk == 1)
    print(f"{mode}: {STEPS} steps in {time.time()-t0:.0f} s | check: drainage area reaching the sea / land area = {F.A[tosea].sum() / g2.ar[F.own].sum():.4f}", flush=True)
    res[mode] = (lv[0].h[:, 1:-1, 1:-1].copy(), lv[0].A[:, 1:-1, 1:-1].copy())
np.savez_compressed(f"world/sphere_{TAG}.npz", e10=e10, land=land, **{m + "_h": v[0] for m, v in res.items()}, **{m + "_A": v[1] for m, v in res.items()})
if "whole" in res:
    for m in MODES:
        if m != "whole":
            d = (res[m][0] - res["whole"][0])[land]
            x, y = res["whole"][0][land], res[m][0][land]
            a, b = np.polyfit(x, y, 1)
            print(f"{m} vs whole: rms {np.sqrt((d**2).mean()):.2f} m, mean {d.mean():+.2f} m, 99.9th pct of |diff| {np.percentile(np.abs(d), 99.9):.1f} m | fit scale {a:.4f}, leftover rms {(y-(a*x+b)).std():.2f} m", flush=True)
