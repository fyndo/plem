"""python3 lazy.py STEPS [K_TILES]
Lazy refinement test.  The planet runs at 256 per face on its own.  One region (K x K tiles of the 256 level) is
refined to 512 and 1024 per face, taking everything at its boundary from the 256 planet (one way: the region never
feeds back).  Compared with a whole-planet run at 1024 per face."""
import sys, time, os
import numpy as np
import numba as nb
from scipy import ndimage
import sphere as sp
from sphere import DY, DX, INF

STEPS = int(sys.argv[1]); KT = int(sys.argv[2]) if len(sys.argv) > 2 else 2
P = dict(K=1e-7, m=0.5, D=0.01, dt=1e5, hl=1.5, eps=5e-6); NT = 32; NF = 1024
WALL, LOWEST = int(os.environ.get('WALL', 0)), int(os.environ.get('LOWEST', 0))


def up(a, g):
    """Padded coarse faces -> padded fine faces (each cell copied to its four children)."""
    o = np.zeros((6, 2 * (a.shape[1] - 2) + 2, 2 * (a.shape[2] - 2) + 2), a.dtype)
    o[:, 1:-1, 1:-1] = np.kron(a[:, 1:-1, 1:-1], np.ones((1, 2, 2), a.dtype))
    g.fill(o)
    return o


@nb.njit(cache=True)
def handdown_region(pA, pWt, pk, pw, inreg, fh, fk, Q, lowest):
    """Coarse flow crossing INTO the region becomes inflow on the lower of the two fine cells just inside."""
    n = pA.shape[0] - 2
    for I in range(0, n + 2):
        for J in range(0, n + 2):
            if pk[I, J] != 0 or pw[I, J] >= INF or inreg[I, J]:
                continue
            for k in range(8):
                wt = pWt[k, I, J]
                if wt <= 0:
                    continue
                I2, J2 = I + DY[k], J + DX[k]
                if I2 < 1 or I2 > n or J2 < 1 or J2 > n or pk[I2, J2] != 0 or not inreg[I2, J2]:
                    continue
                F = pA[I, J] * wt
                r0, c0 = 2 * (I2 - 1) + 1, 2 * (J2 - 1) + 1
                ra, rb = (r0, r0) if DY[k] == 1 else ((r0 + 1, r0 + 1) if DY[k] == -1 else (r0, r0 + 1))
                ca, cb = (c0, c0) if DX[k] == 1 else ((c0 + 1, c0 + 1) if DX[k] == -1 else (c0, c0 + 1))
                if lowest:                                   # anywhere in the coarse cell, not only on the face crossed
                    ra, rb, ca, cb = r0, r0 + 1, c0, c0 + 1
                by, bx, bh = -1, -1, INF
                for r in range(ra, rb + 1):
                    for c in range(ca, cb + 1):
                        if fk[r, c] == 0 and fh[r, c] < bh:
                            by, bx, bh = r, c, fh[r, c]
                if by >= 0:
                    Q[by, bx] += F


@nb.njit(cache=True)
def pushdown(Qc, fh, fk, Q):
    """Boundary inflow on a coarse cell goes to its lowest land child."""
    n = Qc.shape[0] - 2
    for I in range(1, n + 1):
        for J in range(1, n + 1):
            if Qc[I, J] <= 0:
                continue
            by, bx, bh = -1, -1, INF
            for r in range(2 * I - 1, 2 * I + 1):
                for c in range(2 * J - 1, 2 * J + 1):
                    if fk[r, c] == 0 and fh[r, c] < bh:
                        by, bx, bh = r, c, fh[r, c]
            if by >= 0:
                Q[by, bx] += Qc[I, J]


def region_step(L, reg, tiles, out_w, out_h, pred, base, Qfix, passes):
    """One step of a region level.  reg/tiles: the region as cells (padded) and as tiles.  out_w, out_h: the coarser
    level's water surface and ground copied onto this level's cells (used outside the region).  pred/base: the coarser
    level's new and old ground (for the border cells).  Qfix: inflow across the region boundary."""
    g, n = L.g, L.n
    inside = reg & L.land
    L.h = np.where(reg | ~L.land, L.h, out_h); g.fill(L.h)
    # fill, cold, region tiles only; everything outside is a fixed level
    L.w = np.where(inside, INF, np.where(L.land, out_w, L.h))
    act = tiles & (L.kind[:, 1:-1, 1:-1].reshape(6, n // NT, NT, n // NT, NT).min(axis=(2, 4)) == 0)
    landt = act.copy(); fills = 0
    while act.any():
        g.fill(L.w); w0 = L.w.copy(); ch = np.zeros(L.h.shape, np.bool_)
        for f in range(6):
            sp.fill_face(L.h[f], L.kind[f], w0[f], L.w[f], NT, P["eps"], g.dl[f], act[f], ch[f])
        fills += 1
        g.fill(ch)
        for f in range(6):
            sp.next_active(ch[f], L.kind[f], NT, act[f])
        act &= landt
    # receivers, then drainage area with the boundary inflow fixed
    sp.set_shares(L, NT)
    L.cnt[~landt] = 0
    L.Wt *= inside[:, None]
    L.A = np.where(inside, L.g.ar, 0.0)
    for k in range(passes):
        g.fill(L.A); A0 = L.A.copy()
        for f in range(6):
            sp.area_face(L.kind[f], L.kd[f], L.order[f], L.cnt[f], A0[f], L.Wt[f], L.A[f], Qfix[f], g.ar[f], NT)
        if k and np.array_equal(A0[inside], L.A[inside]):
            break
    L.A = np.where(inside, L.A, 0.0); g.fill(L.A)
    # erosion: independent tiles, border cells follow the coarser level (outside cells are "land" at the coarse height)
    old = L.h.copy()
    new, _ = sp.erode_tiles(L, P, NT, pred, base)
    L.h = np.where(inside, new, L.h); g.fill(L.h)
    sp.smooth(L, P)
    L.h = np.where(inside, L.h, old); g.fill(L.h)
    return fills, k + 1


W = np.load("world/world.npz"); g = sp.Geo(NF)
e10 = sp.from_latlon(g, W["e10"].astype(float), 3); upl = sp.from_latlon(g, W["up"].astype(float), 1); land = e10 > 0
e10 = e10 + np.where(land, np.random.default_rng(1).random(e10.shape), 0.0)
lvB = sp.build(NF, e10, land, upl, NT)
F1, F5, G = lvB[0], lvB[1], lvB[2]            # 1024, 512 (region levels) and the 256 planet
glob = lvB[2:]

# pick the region: mid-course of the largest river, away from face edges, all land
sp.flow(glob, P, NT, 4, False)
nt = G.n // NT; best = None
for f in range(6):
    for ty in range(1, nt - KT):
        for tx in range(1, nt - KT):
            blk = (slice(1 + ty * NT, 1 + (ty + KT) * NT), slice(1 + tx * NT, 1 + (tx + KT) * NT))
            if not G.land[f][blk].all():
                continue
            a = G.A[f][blk].max()
            if a < 0.6 * G.A[G.own].max() and (best is None or a > best[0]):
                best = (a, f, ty, tx)
a, rf, rty, rtx = best
MARG = int(os.environ.get("MARG", 0))             # discard margin, in cells of the 256 planet (multiple of 16)
core256 = np.zeros(G.h.shape, np.bool_); core256[rf, 1 + rty * NT:1 + (rty + KT) * NT, 1 + rtx * NT:1 + (rtx + KT) * NT] = True
reg256 = np.zeros(G.h.shape, np.bool_); reg256[rf, 1 + rty * NT - MARG:1 + (rty + KT) * NT + MARG, 1 + rtx * NT - MARG:1 + (rtx + KT) * NT + MARG] = True
print(f"discard margin: {MARG} planet cells = {4*MARG} fine cells; refined area is {reg256.sum()/core256.sum():.2f}x the region kept")
lat, lon = G.g.latlon(); cy, cx = rty * NT + KT * NT // 2, rtx * NT + KT * NT // 2
print(f"region: face {rf}, {KT}x{KT} tiles of the 256 level ({KT*NT} cells, about {KT*NT*np.sqrt(G.g.ar[rf,cy,cx])/1e3:.0f} km) centred near {lat[rf,cy,cx]:.0f}N {lon[rf,cy,cx]:.0f}E;"
      f" largest river in it {a/1e12:.1f}e6 km2 of {G.A[G.own].max()/1e12:.1f}e6 km2; refined to {4*KT*NT} x {4*KT*NT} cells", flush=True)
reg512 = up(reg256, F5.g); reg512[:, [0, -1], :] = False; reg512[:, :, [0, -1]] = False
reg1024 = up(reg512, F1.g); reg1024[:, [0, -1], :] = False; reg1024[:, :, [0, -1]] = False
tl = lambda r, n: r[:, 1:-1, 1:-1].reshape(6, n // NT, NT, n // NT, NT).any(axis=(2, 4))
t512, t1024 = tl(reg512, 512), tl(reg1024, 1024)

# reference: the whole planet at 1024
t0 = time.time()
lvR = sp.build(NF, e10, land, upl, NT)
for s in range(0 if os.environ.get("NOREF") else STEPS):
    sp.step(lvR, P, NT, "tiles", False, 4, True)
print(f"whole planet at 1024: {STEPS} steps in {time.time()-t0:.0f} s", flush=True)

# lazy: 256 planet + region
t0 = time.time(); tr = 0.0
for s in range(STEPS):
    old256 = G.h.copy()
    sp.step(glob, P, NT, "tiles", False, 4, True)
    w256, new256 = G.w, G.h
    if WALL:        # outside cells that drain INTO the region are not outlets for it: closed to the region's fill
        n2 = G.n + 2; kk = G.Wt.argmax(1); ii, jj = np.mgrid[0:n2, 0:n2]
        into = np.stack([reg256[f][(ii + DY[kk[f]]).clip(0, n2 - 1), (jj + DX[kk[f]]).clip(0, n2 - 1)] for f in range(6)])
        w256 = np.where(~reg256 & G.land & (G.Wt.sum(1) > 0) & into, INF, G.w)
    t1 = time.time()
    # --- 512 in the region
    Q5 = np.zeros(F5.h.shape)
    for f in range(6):
        handdown_region(G.A[f], G.Wt[f], G.kind[f], G.w[f], reg256[f], F5.h[f], F5.kind[f], Q5[f], LOWEST)
    old512 = np.where(reg512 | ~F5.land, F5.h, up(old256, F5.g)); F5.g.fill(old512)
    st5 = region_step(F5, reg512, t512, up(w256, F5.g), up(old256, F5.g), new256, old256, Q5, 4 * KT + 20)
    new512 = np.where(reg512 | ~F5.land, F5.h, up(new256, F5.g)); F5.g.fill(new512)
    # --- 1024 in the region
    Q1 = np.zeros(F1.h.shape)
    for f in range(6):
        pushdown(Q5[f], F1.h[f], F1.kind[f], Q1[f])
    st1 = region_step(F1, reg1024, t1024, up(F5.w, F1.g), up(old512, F1.g), new512, old512, Q1, 8 * KT + 40)
    # the 512 region level becomes the lowest points of the 1024 region; outside it is the 256 planet
    low = sp.blocks(np.where(F1.inner(F1.land), F1.inner(F1.h), INF)).min(axis=(2, 4))
    F5.h[:, 1:-1, 1:-1] = np.where(F5.inner(reg512 & F5.land), low, F5.inner(new512)); F5.g.fill(F5.h)
    tr += time.time() - t1
    if os.environ.get("NOREF") and s in (0, STEPS - 1):
        for nm, L, Q, rg_ in (("512", F5, Q5, reg512), ("1024", F1, Q1, reg1024)):
            ins = rg_ & L.land
            idx = np.argwhere(Q > 0); tot = Q.sum()
            back = 0.0; n2 = L.n + 2
            for f, y, x in idx:
                k = L.kd[f, y, x]
                if k >= 0 and not rg_[f, y + DY[k], x + DX[k]]:
                    back += Q[f, y, x]
            k = L.Wt.argmax(1); ii, jj = np.mgrid[0:n2, 0:n2]
            outc = np.stack([rg_[f][(ii + DY[k[f]]).clip(0, n2 - 1), (jj + DX[k[f]]).clip(0, n2 - 1)] for f in range(6)])
            leaving = L.A[ins & (L.Wt.sum(1) > 0) & ~outc].sum()
            print(f"    level {nm}: inflow handed in {tot/1e12:.2f}e6 km2 at {len(idx)} cells (largest {Q.max()/1e12:.2f}); of that, {back/1e12:.2f} lands on a cell that drains straight back out;"
                  f" region's own area {L.g.ar[ins].sum()/1e12:.2f}; leaving the region {leaving/1e12:.2f}; largest A inside {L.A[ins].max()/1e12:.2f}; 256 planet's largest A in region {G.A[reg256].max()/1e12:.2f}", flush=True)
    if s in (0, STEPS - 1):
        print(f"  step {s+1}: region fill passes {st5[0]} / {st1[0]}, flow passes {st5[1]} / {st1[1]}", flush=True)
print(f"lazy: 256 planet + region, {STEPS} steps in {time.time()-t0:.0f} s, of which region work {tr:.0f} s (not optimised: whole-level arrays are copied)", flush=True)

# compare inside the region, by distance from the region boundary
core1024 = up(up(core256, F5.g), F1.g); core1024[:, [0, -1], :] = False; core1024[:, :, [0, -1]] = False
R = lvR[0]; m = core1024 & F1.land
dist = ndimage.distance_transform_edt(core1024[rf, 1:-1, 1:-1]); D = np.zeros(F1.h.shape); D[rf, 1:-1, 1:-1] = dist
d = F1.h - R.h
print("refined region against the whole-planet 1024 run (heights):")
for lo, hi in ((0, 4), (4, 16), (16, 48), (48, 9999)):
    q = m & (D > lo) & (D <= hi)
    print(f"   {lo:3d}-{hi if hi < 9999 else '...':>4} cells from the kept region's edge: rms {np.sqrt((d[q]**2).mean()):7.2f} m, mean {d[q].mean():+7.2f} m, 99th pct {np.percentile(np.abs(d[q]), 99):7.1f} m  ({q.sum()} cells)")
# how different is the 256 planet from the 1024 planet seen at 256?
c2 = lambda a: sp.blocks(sp.blocks(a).min(axis=(2, 4))).min(axis=(2, 4))
ref256 = c2(np.where(R.inner(R.land), R.inner(R.h), INF)); mm = core256[:, 1:-1, 1:-1]
laz256 = c2(np.where(F1.inner(F1.land), F1.inner(F1.h), INF))
print(f"for scale, in the same region at 256 resolution: 256 planet vs 1024 planet rms {np.sqrt(((G.inner(G.h) - ref256)[mm]**2).mean()):.2f} m;"
      f" refined region vs 1024 planet rms {np.sqrt(((laz256 - ref256)[mm]**2).mean()):.2f} m")
relief = R.h[m].std()
print(f"   (height spread inside the region: {relief:.0f} m; change over the run, rms: {np.sqrt(((R.h - lvB[0].U*0 - (e10_pad := np.pad(np.where(land, e10, 0.0), ((0,0),(1,1),(1,1)))))[m]**2).mean()):.1f} m)")
ch = m & (R.A > 100 * R.g.ar)
rel = np.abs(F1.A - R.A)[ch] / R.A[ch]
print(f"drainage area on channel cells in the region: off by >1%: {100*(rel > .01).mean():.1f}%, by >10%: {100*(rel > .1).mean():.1f}%; largest river {F1.A[m].max()/1e12:.2f} vs {R.A[m].max()/1e12:.2f}e6 km2")
np.savez_compressed(f"world/lazy_m{MARG}.npz", lazy=F1.h[rf][core1024[rf]].reshape(4 * KT * NT, -1), full=R.h[rf][core1024[rf]].reshape(4 * KT * NT, -1),
                    coarse=G.h[rf][core256[rf]].reshape(KT * NT, -1), lazyA=F1.A[rf][core1024[rf]].reshape(4 * KT * NT, -1), fullA=R.A[rf][core1024[rf]].reshape(4 * KT * NT, -1))
