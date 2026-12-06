"""python3 world_warm.py N_PER_FACE STEPS FLOW_PASSES warm|hand
After each step's flow: how much of the land's drainage reaches the sea, and how far the areas are from a fully settled flow."""
import sys, time
import numpy as np
import sphere as sp
n, STEPS, FP, HOW = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
P = dict(K=1e-7, m=0.5, D=0.01, dt=1e5, hl=1.5, eps=5e-6); import os; NT = int(os.environ.get("NT", 32))
W = np.load("world/world.npz"); g = sp.Geo(n)
e10 = sp.from_latlon(g, W["e10"].astype(float), 3); up = sp.from_latlon(g, W["up"].astype(float), 1); land = e10 > 0
e10 = e10 + np.where(land, np.random.default_rng(1).random(e10.shape), 0.0)
lv = sp.build(n, e10, land, up, NT); F = lv[0]; n2 = n + 2; ii, jj = np.mgrid[0:n2, 0:n2]
def tosea():
    k = F.Wt.argmax(1)
    rk = np.stack([F.kind[f][(ii + sp.DY[k[f]]).clip(0, n2 - 1), (jj + sp.DX[k[f]]).clip(0, n2 - 1)] for f in range(6)])
    return F.A[F.own & (F.Wt.sum(1) > 0) & (rk == 1)].sum() / F.g.ar[F.own].sum()
orig = sp.flow
def flow_and_measure(lv_, P_, N_, fp, warm=False):
    global s_now
    t = time.time(); st = orig(lv_, P_, N_, fp, warm); tt = time.time() - t
    A1, ratio = F.A.copy(), tosea()
    line = f"step {s_now+1:3d}: fill+flow {tt:5.1f} s, fill passes {[x[0] for x in st]}, tile-fills per land tile {[round(L.fill_work, 2) for L in lv_[::-1]]} | reaching the sea {100*ratio:6.2f}%"
    if s_now < 2 or s_now % 5 == 4:
        keep = F.w.copy(), F.Wt.copy(), F.A.copy(), F.hn.copy(); extra = 0
        for _ in range(200):
            _, A0 = sp.one_pass(F, P, NT); extra += 1
            if (np.abs(F.A - A0)[F.own] <= 1e-6 * A0[F.own]).all(): break
        ch = F.own & (F.A > 100 * F.g.ar); rel = (np.abs(A1 - F.A) / F.A)[ch]
        line += f" | vs settled ({extra} more passes): channel cells off by >1%: {100*(rel > .01).mean():.2f}%, by >10%: {100*(rel > .1).mean():.2f}%; largest river {A1[F.own].max()/1e12:.2f} vs {F.A[F.own].max()/1e12:.2f}e6 km2"
        F.w, F.Wt, F.A, F.hn = keep
    print(line, flush=True)
    return st
sp.flow = flow_and_measure
for s_now in range(STEPS):
    sp.step(lv, P, NT, "tiles", False, FP, HOW == "warm")
