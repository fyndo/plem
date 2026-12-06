"""python3 world_sed.py N_PER_FACE STEPS G RUNS...     run = whole | tiles:PASSES:START   (START = zero|coarse|prev)
Sediment test on the user's world: tiles against the whole-level reference."""
import sys, time, os
import numpy as np
import sphere as sp, sphere_sed as ss
n, STEPS, G, RUNS = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4:]
P = dict(K=1e-7, m=0.5, D=0.01, dt=1e5, hl=1.5, eps=5e-6); NT = int(os.environ.get("NT", 32)); FP = int(os.environ.get("FP", 4))
W = np.load("world/world.npz"); g = sp.Geo(n)
e10 = sp.from_latlon(g, W["e10"].astype(float), 3); up = sp.from_latlon(g, W["up"].astype(float), 1); land = e10 > 0
e10 = e10 + np.where(land, np.random.default_rng(1).random(e10.shape), 0.0)
res = {}
ss.DIAG = int(os.environ.get("DIAG", 0))
for run in RUNS:
    a = run.split(":"); mode = a[0]; passes = int(a[1]) if len(a) > 1 else 0; start = a[2] if len(a) > 2 else "prev"; cons = a[3] if len(a) > 3 else False
    lv = sp.build(n, e10, land, up, NT); F = lv[0]; t0 = time.time(); bal = []; bk = []
    for s in range(STEPS):
        st = ss.step(lv, P, NT, G, mode, passes, start, FP, cons)
        cum = (cum[0] + st['tosea'], cum[1] + st['removed']) if s else (st['tosea'], st['removed'])
        bal.append(st["tosea"] / st["removed"])
        if st['books']: bk.append(st['books'])
        if s in (0, 1, STEPS // 2, STEPS - 1):
            print(f"  {run:16s} step {s+1:3d}: {'iterations ' + str(st['its']) if mode == 'whole' else ''} sediment reaching the sea / net removed from land = {100*bal[-1]:7.2f}%"
                  f" | deposited on land = {100*st['dep']/st['gross']:.1f}% of what was eroded | land mean {F.h[F.own].mean():.2f} m", flush=True)
    res[run] = F.h.copy()
    if bk:
        b = np.array(bk[len(bk)//2:])
        print(f"  {run:16s} books stage, last {len(b)} steps: passes {int(b[:,0].min())}-{int(b[:,0].max())}, tile-sums per land tile {b[:,1].mean():.2f}, {b[:,2].mean():.2f} s per step; river-mouth flux differs from the deposition flux by {100*b[:,3].min():.1f}-{100*b[:,3].max():.1f}% of net removal")
    print(f"  {run:16s} whole run: sediment to sea {100*cum[0]/cum[1]:.3f}% of net removed; still owed in the books {100*st['owed']/cum[1]:+.3f}%; sum {100*(cum[0]+st['owed'])/cum[1]:.4f}% | owed (absolute sum) = {st['owed_abs']/st['removed']:.2f} steps' worth of removal")
    line = f"{run:16s}: {STEPS} steps in {time.time()-t0:.0f} s | sea/removed over the last {STEPS//2} steps: {100*min(bal[STEPS//2:]):.1f}-{100*max(bal[STEPS//2:]):.1f}%"
    if "whole" in res and run != "whole":
        d = (F.h - res["whole"])[F.own]
        line += f" | vs whole: rms {np.sqrt((d**2).mean()):.2f} m, mean {d.mean():+.3f} m, 99.9th pct {np.percentile(np.abs(d), 99.9):.1f} m, max {np.abs(d).max():.0f} m"
    print(line, flush=True)
if G > 0 and "whole" in res:
    np.save(f"world/sed_whole_{n}_{G:g}.npy", res["whole"])
