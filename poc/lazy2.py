"""python3 lazy2.py LEVELS STEPS [BASE]
Lazy refinement through several levels.  The planet runs at 256 per face on its own.  A region (64 x 64 planet cells
on the largest river's mid-course) is refined LEVELS times (512, 1024, 2048, ...).  Each level is a patch held on
its own (never the whole planet), a little larger than the next finer one; everything at a patch's edge comes from
the level above.  Compared, where a whole-planet run at 2048 exists (world/sphere_ref2048.npz), with that run."""
import sys, time, os
import numpy as np
import numba as nb
from scipy import ndimage
import sphere as sp
import lem_explicit as ex
from sphere import DY, DX, DD, INF, R, face_xyz

LEVELS, STEPS = int(sys.argv[1]), int(sys.argv[2]); BASE = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
P = dict(K=1e-7, m=0.5, D=0.01, dt=1e5, hl=1.5, eps=5e-6); NT = 32; CORE = 64; EXITS = int(os.environ.get('EXITS', 1))
MARG = {1: [24], 2: [24, 16], 3: [24, 12, 8], 4: [24, 12, 6, 4], 5: [24, 12, 6, 4, 3]}[LEVELS]     # per level, in planet cells


class Patch:
    def __init__(s, f, n, y0, x0, m):
        s.f, s.n, s.y0, s.x0, s.m = f, n, y0, x0, m
        d = (np.pi / 2) / n
        t, sg = np.meshgrid(-np.pi / 4 + (np.arange(y0 - 1, y0 + m + 1) + 0.5) * d, -np.pi / 4 + (np.arange(x0 - 1, x0 + m + 1) + 0.5) * d, indexing="ij")
        a, b = np.tan(sg), np.tan(t)
        s.ar = R * R * d * d * (1 + a * a) * (1 + b * b) / (1 + a * a + b * b) ** 1.5
        s.dl = np.sqrt(s.ar)
        xyz = face_xyz(f, sg, t)
        s.lat, s.lon = np.rad2deg(np.arcsin(xyz[..., 2])), np.rad2deg(np.arctan2(xyz[..., 1], xyz[..., 0]))
        sh = (m + 2, m + 2)
        s.h, s.U, s.w, s.A = [np.zeros(sh) for _ in range(4)]
        s.kind = np.full(sh, 2, np.int64)
        s.Wt = np.zeros((8,) + sh, np.float32); s.kd = np.full(sh, -1, np.int8)
        s.order = np.zeros((m // NT, m // NT, NT * NT), np.int32); s.cnt = np.zeros((m // NT, m // NT), np.int64)
        s.inner = np.zeros(sh, np.bool_); s.inner[1:-1, 1:-1] = True


def sample(arr, oy, ox, c):
    """Parent array (padded, first inner cell = parent cell (oy, ox)) copied onto child patch c's cells, border included."""
    pr = (c.y0 + np.arange(-1, c.m + 1)) // 2 - oy + 1
    pc = (c.x0 + np.arange(-1, c.m + 1)) // 2 - ox + 1
    return arr[np.ix_(pr, pc)]


@nb.njit(cache=True)
def boundary(pA, pkd, pk, pw, poy, pox, cy0, cx0, m, fh, fk, Q, wall, exits_only):
    """Parent cells just outside the child's footprint that drain into it: their flow becomes inflow on the lower of the
    two child cells just inside, and they are marked as walls (not outlets) for the child's fill."""
    P0y, P0x, M = cy0 // 2 - poy + 1, cx0 // 2 - pox + 1, m // 2
    if exits_only:
        # the child's only outlets are where the parent's flow leaves the footprint: every other land cell around it is a wall
        for I in range(P0y - 1, P0y + M + 1):
            for J in range(P0x - 1, P0x + M + 1):
                if not (P0y <= I < P0y + M and P0x <= J < P0x + M) and pk[I, J] == 0:
                    wall[I, J] = True
        for I in range(P0y, P0y + M):
            for J in range(P0x, P0x + M):
                k = pkd[I, J]
                if pk[I, J] == 0 and k >= 0:
                    I2, J2 = I + DY[k], J + DX[k]
                    if not (P0y <= I2 < P0y + M and P0x <= J2 < P0x + M):
                        wall[I2, J2] = False
    for I in range(P0y - 1, P0y + M + 1):
        for J in range(P0x - 1, P0x + M + 1):
            if (P0y <= I < P0y + M and P0x <= J < P0x + M) or pk[I, J] != 0 or pw[I, J] >= INF:
                continue
            k = pkd[I, J]
            if k < 0:
                continue
            I2, J2 = I + DY[k], J + DX[k]
            if not (P0y <= I2 < P0y + M and P0x <= J2 < P0x + M) or pk[I2, J2] != 0:
                continue
            wall[I, J] = True
            r0, c0 = 2 * (I2 - P0y) + 1, 2 * (J2 - P0x) + 1
            ra, rb = (r0, r0) if DY[k] == 1 else ((r0 + 1, r0 + 1) if DY[k] == -1 else (r0, r0 + 1))
            ca, cb = (c0, c0) if DX[k] == 1 else ((c0 + 1, c0 + 1) if DX[k] == -1 else (c0, c0 + 1))
            by, bx, bh = -1, -1, INF
            for r in range(ra, rb + 1):
                for c in range(ca, cb + 1):
                    if fk[r, c] == 0 and fh[r, c] < bh:
                        by, bx, bh = r, c, fh[r, c]
            if by >= 0:
                Q[by, bx] += pA[I, J]


def patch_step(p, out_w, oh_old, oh_new, Q):
    m, n2 = p.m, p.m + 2
    land = p.kind == 0; own = land & p.inner
    p.h = np.where(p.inner, p.h, oh_old)
    old = p.h.copy()
    p.w = np.where(own, INF, np.where(land, out_w, p.h))
    act = p.kind[1:-1, 1:-1].reshape(m // NT, NT, m // NT, NT).min(axis=(1, 3)) == 0
    landt = act.copy(); fills = 0
    while act.any():
        w0 = p.w.copy(); ch = np.zeros(p.h.shape, np.bool_)
        sp.fill_face(p.h, p.kind, w0, p.w, NT, P["eps"], p.dl, act, ch); fills += 1
        sp.next_active(ch, p.kind, NT, act); act &= landt
    sp.shares_face(p.kind, p.w, p.dl, NT, p.Wt, p.kd, p.order, p.cnt)
    p.A = np.where(own, p.ar, 0.0)
    for k in range(4 * (m // NT) + 8):
        A0 = np.where(p.inner, p.A, 0.0)
        sp.area_face(p.kind, p.kd, p.order, p.cnt, A0, p.Wt, p.A, Q, p.ar, NT)
        if k and np.array_equal(A0[own], p.A[own]):
            break
    p.A = np.where(own, p.A, 0.0)
    ii, jj = np.mgrid[0:n2, 0:n2]
    kc = p.kd.astype(np.int64).clip(0); has = own & (p.kd >= 0) & (p.w < INF)
    rcv = np.where(has, (ii + DY[kc]) * n2 + jj + DX[kc], -1)
    co = np.where(has, P["K"] * p.A ** P["m"] / (p.dl * DD[kc]), 0.0)
    cnt = (2 ** np.ceil(np.log2(np.maximum(co * P["dt"], 1.0)))).astype(np.int64)
    out = p.h.ravel().copy()
    ex.erode(p.h.ravel(), land.ravel(), rcv.ravel(), cnt.ravel(), p.U.ravel(), co.ravel(), (oh_new - oh_old).ravel(),
             np.full(p.h.size, -1e30), n2, n2, NT, 0, 1.0, P["dt"], out)
    h = np.where(own, out.reshape(n2, n2), p.h)
    c = np.maximum(P["D"], P["K"] * (P["hl"] * p.dl) ** (2 * P["m"] + 1)) * P["dt"] / p.ar
    nsub = max(int(np.ceil(4 * c.max() / 0.5)), 1)
    for _ in range(nsub):
        o = h.copy()
        sp._diffuse(h, o, p.kind, c / nsub)
    p.h = h
    return old, fills, k + 1, int(cnt[own].max())


def coarsen(h, land, U):
    b = sp.blocks
    cl = b(land).any(axis=(2, 4))
    return np.where(cl, b(np.where(land, h, INF)).min(axis=(2, 4)), 0.0), cl, b(np.where(land, U, 0.0)).sum(axis=(2, 4)) / b(land).sum(axis=(2, 4)).clip(1)


# ---- input terrain at BASE per face, as the whole-planet runs build it, and its lowest-point coarsenings
W = np.load("world/world.npz")
t0 = time.time()
gB = sp.Geo(BASE)
eB = sp.from_latlon(gB, W["e10"].astype(float), 3); UB = sp.from_latlon(gB, W["up"].astype(float), 1); lB = eB > 0
eB = eB + np.where(lB, np.random.default_rng(1).random(eB.shape), 0.0)
del gB
full = {BASE: (np.where(lB, eB, 0.0), lB, np.where(lB, UB, 0.0))}
n = BASE
while n > 256:
    full[n // 2] = coarsen(*full[n]); n //= 2
glob = sp.build(256, *full[256], NT); G = glob[0]
print(f"input terrain at {BASE} per face and its coarsenings: {time.time()-t0:.0f} s", flush=True)

# ---- the region: mid-course of the largest river, away from face edges, all land (same rule as lazy.py)
sp.flow(glob, P, NT, 4, False)
nt = 256 // NT; best = None
for f in range(6):
    for ty in range(1, nt - 2):
        for tx in range(1, nt - 2):
            blk = (slice(1 + ty * NT, 1 + (ty + 2) * NT), slice(1 + tx * NT, 1 + (tx + 2) * NT))
            if G.land[f][blk].all():
                a = G.A[f][blk].max()
                if a < 0.6 * G.A[G.own].max() and (best is None or a > best[0]):
                    best = (a, f, ty, tx)
a, rf, rty, rtx = best
cy, cx = rty * NT, rtx * NT                      # the core's first planet cell
print(f"region: face {rf}, {CORE} x {CORE} planet cells from ({cy},{cx}); largest river in it {a/1e12:.1f}e6 km2", flush=True)

patches = []
for l in range(1, LEVELS + 1):
    n, mg = 256 * 2 ** l, MARG[l - 1]
    p = Patch(rf, n, (cy - mg) * 2 ** l, (cx - mg) * 2 ** l, (CORE + 2 * mg) * 2 ** l)
    sl = (rf, slice(p.y0, p.y0 + p.m), slice(p.x0, p.x0 + p.m))
    if n <= BASE:
        hh, ll, uu = (x[sl] for x in full[n])
    else:                                         # finer than any whole-planet array: straight from the input rasters
        row, col = (90 - p.lat[1:-1, 1:-1]) / 0.125, ((p.lon[1:-1, 1:-1] + 180) % 360) / 0.125
        pad = lambda q: np.concatenate([q, q[:, :2]], 1)
        hh = ndimage.map_coordinates(pad(W["e10"].astype(float)), [row, col], order=3, mode="nearest")
        uu = ndimage.map_coordinates(pad(W["up"].astype(float)), [row, col], order=1, mode="nearest")
        ll = hh > 0; hh = np.where(ll, hh + np.random.default_rng(2 + l).random(hh.shape), 0.0); uu = np.where(ll, uu, 0.0)
    p.h[1:-1, 1:-1], p.U[1:-1, 1:-1] = hh, uu
    p.kind[1:-1, 1:-1] = np.where(ll, 0, 1)
    patches.append(p)
    print(f"  level {l}: {n} per face, patch {p.m} x {p.m} cells ({p.m//NT} tiles a side), cell {np.sqrt(p.ar.mean())/1e3:.2f} km, {mg * 2**l} cells kept clear of the core", flush=True)


def footprint(c, p):
    """Child patch c's footprint in parent patch p's padded arrays."""
    return slice(c.y0 // 2 - p.y0 + 1, c.y0 // 2 - p.y0 + 1 + c.m // 2), slice(c.x0 // 2 - p.x0 + 1, c.x0 // 2 - p.x0 + 1 + c.m // 2)


def pull_up():
    for i in range(LEVELS - 1, 0, -1):
        c, p = patches[i], patches[i - 1]
        ci = c.kind[1:-1, 1:-1] == 0
        low = np.where(ci, c.h[1:-1, 1:-1], INF).reshape(c.m // 2, 2, c.m // 2, 2).min(axis=(1, 3))
        fp = footprint(c, p)
        p.h[fp] = np.where((p.kind[fp] == 0) & (low < INF), low, p.h[fp])


# border cell types from the level above; coarser patches start as the lowest points of the finer ones
for i, p in enumerate(patches):
    pk = (G.kind[rf], 0, 0) if i == 0 else (patches[i - 1].kind, patches[i - 1].y0, patches[i - 1].x0)
    p.kind = np.where(p.inner, p.kind, sample(*pk, p))
pull_up()

t0 = time.time(); tp = np.zeros(LEVELS)
for s in range(STEPS):
    old256 = G.h.copy()
    sp.step(glob, P, NT, "tiles", False, 4, True)
    kd = np.where(G.Wt[rf].sum(0) > 0, G.Wt[rf].argmax(0), -1).astype(np.int8)
    src = dict(h_old=old256[rf], h_new=G.h[rf], w=G.w[rf], A=G.A[rf], kd=kd, kind=G.kind[rf], oy=0, ox=0)
    st = []
    for i, p in enumerate(patches):
        t1 = time.time()
        wall = np.zeros(src["w"].shape, np.bool_); Q = np.zeros(p.h.shape)
        boundary(src["A"], src["kd"], src["kind"], src["w"], src["oy"], src["ox"], p.y0, p.x0, p.m, p.h, p.kind, Q, wall, EXITS)
        o = (src["oy"], src["ox"], p)
        oh_new = sample(src["h_new"], *o)
        old, fills, flows, fires = patch_step(p, sample(np.where(wall, INF, src["w"]), *o), sample(src["h_old"], *o), oh_new, Q)
        src = dict(h_old=old, h_new=np.where(p.inner, p.h, oh_new), w=p.w, A=p.A, kd=p.kd, kind=p.kind, oy=p.y0, ox=p.x0)
        st.append((fills, flows, fires)); tp[i] += time.time() - t1
        if os.environ.get("DIAG") and s == STEPS - 1 and i == 0:
            n2 = p.m + 2; ii, jj = np.mgrid[0:n2, 0:n2]; kc = p.kd.astype(np.int64).clip(0)
            own = (p.kind == 0) & p.inner
            ex_ = own & (p.kd >= 0) & ~p.inner[(ii + DY[kc]).clip(0, n2 - 1), (jj + DX[kc]).clip(0, n2 - 1)]
            top = np.argsort(-np.where(ex_, p.A, 0).ravel())[:5]
            print("    level 1 inflow total %.2f, largest inflows %s; exits: %s" % (Q.sum() / 1e12, np.round(np.sort(Q.ravel())[-4:] / 1e12, 2),
                  [(int(t // n2), int(t % n2), round(p.A.ravel()[t] / 1e12, 2)) for t in top]))
            # the planet's own flow across the same window
            y0, x0, M = p.y0 // 2, p.x0 // 2, p.m // 2
            win = np.zeros(G.h[rf].shape, bool); win[1 + y0:1 + y0 + M, 1 + x0:1 + x0 + M] = True
            I, J = np.mgrid[0:258, 0:258]; kk = kd.astype(np.int64).clip(0)
            tgt = win[(I + DY[kk]).clip(0, 257), (J + DX[kk]).clip(0, 257)]
            pin = np.where(~win & (kd >= 0) & tgt, G.A[rf], 0); pout = np.where(win & (kd >= 0) & ~tgt, G.A[rf], 0)
            print("    planet across the same window: in total %.2f, largest in %s; out largest %s (window rows %d-%d cols %d-%d, core rows %d-%d cols %d-%d in planet cells)" % (
                  pin.sum() / 1e12, np.round(np.sort(pin.ravel())[-4:] / 1e12, 2),
                  [(int(t // 258) - 1, int(t % 258) - 1, round(pout.ravel()[t] / 1e12, 2)) for t in np.argsort(-pout.ravel())[:5]], y0, y0 + M, x0, x0 + M, cy, cy + CORE, cx, cx + CORE))
            print("    largest A anywhere in the level-1 patch %.2f; in the planet window %.2f" % (p.A.max() / 1e12, np.where(win, G.A[rf], 0).max() / 1e12))
    pull_up()
    if s in (0, STEPS - 1):
        print(f"  step {s+1}: per level (fill passes, flow passes, busiest cell fires): {st}", flush=True)
print(f"lazy: {STEPS} steps in {time.time()-t0:.0f} s; patch time per step by level: {[round(x / STEPS, 2) for x in tp]} s; planet {(time.time()-t0-tp.sum())/STEPS:.2f} s", flush=True)

fine = patches[-1]
print(f"main river in the core: planet {G.A[rf, 1 + cy:1 + cy + CORE, 1 + cx:1 + cx + CORE].max()/1e12:.2f}e6 km2; by level "
      + ", ".join(f"{p.A[1 + MARG[i] * 2**(i+1):-1 - MARG[i] * 2**(i+1), 1 + MARG[i] * 2**(i+1):-1 - MARG[i] * 2**(i+1)].max()/1e12:.2f}" for i, p in enumerate(patches)))
np.savez_compressed(f"world/lazy2_L{LEVELS}.npz", **{f"h{i+1}": p.h for i, p in enumerate(patches)}, **{f"A{i+1}": p.A for i, p in enumerate(patches)},
                    marg=np.array(MARG), core=np.array([rf, cy, cx]), planet=G.h[rf, 1 + cy:1 + cy + CORE, 1 + cx:1 + cx + CORE])

# ---- against the whole-planet run at 2048
if os.path.exists("world/sphere_ref2048.npz") and LEVELS >= 3 and STEPS == 20:
    ref = np.load("world/sphere_ref2048.npz"); p = patches[2]; mg = MARG[2] * 8; C = CORE * 8
    sl = (rf, slice(cy * 8, cy * 8 + C), slice(cx * 8, cx * 8 + C))
    rh, rA = ref["tiles_h"][sl], ref["tiles_A"][sl]
    lh, lA = p.h[1 + mg:1 + mg + C, 1 + mg:1 + mg + C], p.A[1 + mg:1 + mg + C, 1 + mg:1 + mg + C]
    ar = p.ar[1 + mg:1 + mg + C, 1 + mg:1 + mg + C]
    e0 = full[2048][0][sl]
    D = ndimage.distance_transform_edt(np.pad(np.ones((C, C), bool), 1))[1:-1, 1:-1]
    d = lh - rh
    print(f"the 2048 level of the refined region against the whole-planet 2048 run, inside the core ({C} x {C} cells; change over the run {np.sqrt(((rh - e0)**2).mean()):.1f} m rms):")
    for lo, hi in ((0, 4), (4, 16), (16, 64), (64, 9999)):
        q = (D > lo) & (D <= hi)
        print(f"   {lo:3d}-{hi if hi < 9999 else '...':>4} cells from the core's edge: rms {np.sqrt((d[q]**2).mean()):7.2f} m, mean {d[q].mean():+7.2f} m, 99th pct {np.percentile(np.abs(d[q]), 99):7.1f} m")
    chn = rA > 100 * ar; rel = np.abs(lA - rA)[chn] / rA[chn]
    print(f"   channel cells off by >1%: {100*(rel > .01).mean():.1f}%, by >10%: {100*(rel > .1).mean():.1f}%; largest river {lA.max()/1e12:.2f} vs {rA.max()/1e12:.2f}e6 km2")
    c3 = lambda x: x.reshape(CORE, 8, CORE, 8).min(axis=(1, 3))
    print(f"   at planet resolution: 256 planet vs 2048 planet rms {np.sqrt(((G.h[rf, 1 + cy:1 + cy + CORE, 1 + cx:1 + cx + CORE] - c3(rh))**2).mean()):.2f} m; refined region vs 2048 planet rms {np.sqrt(((c3(lh) - c3(rh))**2).mean()):.2f} m")
