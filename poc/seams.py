"""python3 seams.py FILE MODE NT [TAG]   - look for tile seams and cube seams in a whole-planet result (world/sphere_*.npz)."""
import sys
import numpy as np
import sphere as sp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

FILE, MODE, NT = sys.argv[1], sys.argv[2], int(sys.argv[3]); TAG = sys.argv[4] if len(sys.argv) > 4 else MODE
z = np.load(FILE); land = z["land"]; h = np.where(land, z[MODE + "_h"], 0.0); A = z[MODE + "_A"]; e0 = np.where(land, z["e10"], 0.0)
n = h.shape[1]; g = sp.Geo(n); dh = h - e0
pad = lambda a: (lambda o: (o.__setitem__((slice(None), slice(1, -1), slice(1, -1)), a), g.fill(o), o)[2])(np.zeros((6, n + 2, n + 2), a.dtype))
print(f"{FILE} [{MODE}]: {n} per face, tiles of {NT}; land mean {h[land].mean():.1f} m, max {h.max():.0f} m; change over the run: mean {dh[land].mean():+.1f} m, rms {np.sqrt((dh[land]**2).mean()):.1f} m")

# ---- tile seams: differences between neighbouring cells, by where the pair sits relative to the tile grid
P = 8 * NT
def by_offset(F, second=False):
    s, c = np.zeros(P), np.zeros(P)
    for ax in (1, 2):
        Fm = np.moveaxis(F, ax, 2); Lm = np.moveaxis(land, ax, 2)
        if second:
            d = np.abs(Fm[:, :, 3:] - 3 * Fm[:, :, 2:-1] + 3 * Fm[:, :, 1:-2] - Fm[:, :, :-3]); ok = Lm[:, :, 3:] & Lm[:, :, 2:-1] & Lm[:, :, 1:-2] & Lm[:, :, :-3]
            off = np.arange(2, n - 1) % P          # the pair in the middle is (j+1, j+2): its right cell index
        else:
            d = np.abs(Fm[:, :, 1:] - Fm[:, :, :-1]); ok = Lm[:, :, 1:] & Lm[:, :, :-1]
            off = np.arange(1, n) % P
        np.add.at(s, off, np.where(ok, d, 0).sum(axis=(0, 1))); np.add.at(c, off, ok.sum(axis=(0, 1)))
    return s / c
def report(name, m):
    o = np.arange(P); inner = m[o % NT != 0]
    line = f"   {name:44s} away from tile edges {inner.mean():9.4f} (spread between positions {inner.std():.4f})"
    for lev, per in enumerate((NT, 2 * NT, 4 * NT, 8 * NT)):
        sel = (o % per == 0) & ((o % (2 * per) != 0) if per < 8 * NT else True)
        line += f" | across level-{lev} tile edges {m[sel].mean():9.4f} ({(m[sel].mean() - inner.mean()) / inner.std():+.1f} sd)"
    print(line)
    return m
print("tile seams: mean difference between neighbouring cells, in metres ('level-0' = the finest level's tile edges only, 'level-1' = edges shared with the next coarser level's tiles, ...)")
m1 = report("height, neighbour difference", by_offset(h))
m2 = report("change over the run, neighbour difference", by_offset(dh))
m3 = report("change over the run, kink (third difference)", by_offset(dh, True))
la = np.log10(np.maximum(A, 1.0)); m4 = report("log10 drainage area, neighbour difference", by_offset(np.where(land, la, 0.0)))
ch = land & (A > 100 * g.ar[:, 1:-1, 1:-1]); ii = np.arange(n) % NT
cnt = np.array([ch[:, ii == k, :].sum() + ch[:, :, ii == k].sum() for k in range(NT)]) / np.array([land[:, ii == k, :].sum() + land[:, :, ii == k].sum() for k in range(NT)])
print(f"   share of cells that are channels, by position in the tile: edge rows {100*(cnt[0]+cnt[-1])/2:.2f}%, next rows {100*(cnt[1]+cnt[-2])/2:.2f}%, middle {100*cnt[2:-2].mean():.2f}% (spread {100*cnt[2:-2].std():.2f}%)")

# ---- cube seams: the same differences by distance from a face edge (0 = the pair that straddles the edge)
print("cube seams: mean difference between neighbouring cells across / near the edges of the cube faces")
Lp = pad(land.astype(np.int8)) > 0
for name, F in (("height", pad(h)), ("change over the run", pad(dh)), ("log10 drainage area", pad(np.where(land, la, 0.0)))):
    out = []
    for k in range(0, 10):
        s = c = 0.0
        for a, b in ((F[:, k, 1:-1], F[:, k + 1, 1:-1]), (F[:, n + 1 - k, 1:-1], F[:, n - k, 1:-1]), (F[:, 1:-1, k], F[:, 1:-1, k + 1]), (F[:, 1:-1, n + 1 - k], F[:, 1:-1, n - k])):
            pass
        for (ia, ib, axis) in ((k, k + 1, 1), (n + 1 - k, n - k, 1), (k, k + 1, 2), (n + 1 - k, n - k, 2)):
            a = np.take(F, ia, axis=axis)[:, 1:-1]; b = np.take(F, ib, axis=axis)[:, 1:-1]
            ok = np.take(Lp, ia, axis=axis)[:, 1:-1] & np.take(Lp, ib, axis=axis)[:, 1:-1]
            s += np.abs(a - b)[ok].sum(); c += ok.sum()
        out.append(s / c)
    far = np.array(out[3:])
    print(f"   {name:22s} straddling the edge {out[0]:9.4f} | one cell in {out[1]:9.4f} | two in {out[2]:9.4f} | 3-9 cells in {far.mean():9.4f} (spread {far.std():.4f}) -> straddling is {(out[0]-far.mean())/far.std():+.1f} sd  ({int(c/1)} pairs per row)")
# corners
cn = [(f, i, j) for f in range(6) for i in (0, n - 1) for j in (0, n - 1) if land[f, i, j]]
if cn:
    v = []
    for f, i, j in cn:
        blk = dh[f, max(i - 6, 0):i + 7, max(j - 6, 0):j + 7]; lb = land[f, max(i - 6, 0):i + 7, max(j - 6, 0):j + 7]
        v.append((dh[f, i, j] - np.median(blk[lb])) / (blk[lb].std() + 1e-9))
    print(f"   cube corners on land: {len(cn)} cells; their change over the run relative to their 7x7 surroundings, in local standard deviations: {np.round(v, 1)}")

# ---- pictures: the face with most land, in its own grid (tile seams would be straight lines every NT cells)
f = int(land.reshape(6, -1).sum(1).argmax())
Wd = np.load("world/world.npz"); upf = np.where(land, sp.from_latlon(g, Wd["up"].astype(float), 1), 0.0)[f] * 1e3
def shade(a):
    gy, gx = np.gradient(a); s = np.sqrt(g.ar[f, 1:-1, 1:-1])
    return np.clip(0.5 + 0.5 * (-gx - gy) / np.sqrt((gx ** 2 + gy ** 2) + (2 * s / 80) ** 2), 0, 1)
fig, ax = plt.subplots(1, 4, figsize=(40, 10.4), dpi=90)
sea = ~land[f]
ax[0].imshow(np.ma.masked_array(shade(h[f]), sea), cmap="gray", interpolation="nearest"); ax[0].set_title(f"face {f}: shaded relief, native grid")
lim = np.percentile(np.abs(dh[f][land[f]]), 98)
ax[1].imshow(np.ma.masked_array(dh[f], sea), cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest"); ax[1].set_title("change over the run (m)")
gy, gx = np.gradient(dh[f]); lap = np.abs(np.gradient(gy, axis=0) + np.gradient(gx, axis=1))
ax[2].imshow(np.ma.masked_array(lap, sea), cmap="magma", vmax=np.percentile(lap[land[f]], 98), interpolation="nearest"); ax[2].set_title("roughness of the change (|Laplacian|): seams would show as a grid")
ul = np.abs(upf[land[f]]).max()
ax[3].imshow(np.ma.masked_array(upf, sea), cmap="RdBu_r", vmin=-ul, vmax=ul, interpolation="nearest"); ax[3].set_title("INPUT: uplift rate (mm/yr)")
for a in ax:
    a.set_xticks(np.arange(0, n + 1, 4 * NT)); a.set_yticks(np.arange(0, n + 1, 4 * NT)); a.tick_params(labelsize=6)
plt.tight_layout(); plt.savefig(f"world/seams_{TAG}_face.png"); plt.close()
ys, xs = np.nonzero(land[f]); cy, cx = int(np.median(ys)), int(np.median(xs)); w = 4 * NT
y0, x0 = min(max(cy - w, 0), n - 2 * w) // NT * NT, min(max(cx - w, 0), n - 2 * w) // NT * NT
fig, ax = plt.subplots(1, 4, figsize=(40, 10.4), dpi=90)
sl = (slice(y0, y0 + 2 * w), slice(x0, x0 + 2 * w)); ex_ = (x0 - .5, x0 + 2 * w - .5, y0 + 2 * w - .5, y0 - .5)
ax[0].imshow(np.ma.masked_array(shade(h[f]), sea)[sl], cmap="gray", interpolation="nearest", extent=ex_)
ax[1].imshow(np.ma.masked_array(dh[f], sea)[sl], cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest", extent=ex_)
ax[2].imshow(np.ma.masked_array(lap, sea)[sl], cmap="magma", vmax=np.percentile(lap[land[f]], 98), interpolation="nearest", extent=ex_)
ax[3].imshow(np.ma.masked_array(upf, sea)[sl], cmap="RdBu_r", vmin=-ul, vmax=ul, interpolation="nearest", extent=ex_)
for a, t in zip(ax, ("shaded relief", "change over the run (m)", "roughness of the change", "INPUT: uplift rate")):
    a.set_title(f"zoom, {2*w} x {2*w} cells; ticks mark tile edges - {t}")
    a.set_xticks(np.arange(x0, x0 + 2 * w + 1, NT) - .5); a.set_yticks(np.arange(y0, y0 + 2 * w + 1, NT) - .5); a.set_xticklabels([]); a.set_yticklabels([]); a.tick_params(length=8, color="lime", width=2)
plt.tight_layout(); plt.savefig(f"world/seams_{TAG}_zoom.png"); plt.close()
print(f"pictures: world/seams_{TAG}_face.png, world/seams_{TAG}_zoom.png")
