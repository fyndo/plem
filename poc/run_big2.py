"""The 819 km / 100 m world again, with the three fixes for grid-aligned valleys:
erodibility that varies with position at every scale, routing with a frozen
per-link jitter, and refinement one level at a time through refine_warped.
usage: run_big2.py TAG JITTER KSIGMA MODE     MODE = warp | interp (smooth interpolation only, white-noise start) | block (old transfer, two levels at once)"""
import sys, time
import numpy as np
from lem_graph import Mesh, make_leaves, step, refine_state, refine_warped, fbm, straightness
from run_big import N, S, BASE, B6, B8, uplift

TAG = sys.argv[1] if len(sys.argv) > 1 else "all"
JIT = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
KSIG = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
MODE = sys.argv[4] if len(sys.argv) > 4 else "warp"
lv = lambda b, L: (L,) + b[1:]
if MODE != "block":
    STAGES = [("1.6 km everywhere", [], 400), ("patch at 800 m", [lv(B6, 5)], 50), ("patch at 400 m", [B6], 60),
              ("core at 200 m", [B6, lv(B8, 7)], 50), ("core at 100 m", [B6, B8], 80)]
else:
    STAGES = [("1.6 km everywhere", [], 400), ("patch at 400 m", [B6], 100), ("core at 100 m", [B6, B8], 100)]


def centres(M):
    return (M.bx + 0.5 * M.sz) * M.dxf, (M.by + 0.5 * M.sz) * M.dxf


def params(M):
    x, y = centres(M)
    K = BASE["K"] * np.exp(KSIG * fbm(x, y, 11, 1.0e5, 200.0, size=M.size))
    return dict(BASE, K=K, U=uplift(M), jitter=JIT)


if __name__ == "__main__":
    M = st = None
    for q, (label, boxes, steps) in enumerate(STAGES):
        t0 = time.time()
        M1 = Mesh(make_leaves(4, boxes), N, S)
        if M is None:
            x, y = centres(M1)
            h = (30.0 * (1 + fbm(x, y, 5, 2.0e5, 3200.0)) if MODE == "warp" else 0.0) + np.random.default_rng(0).random(M1.n)
            h[M1.fixed] = 0.0
        elif MODE != "block":
            h = refine_warped(M, st["h"], M1, seed=q, warp=0.6 if MODE == "warp" else 0.0)
        else:
            h = refine_state(M, st["h"], M1, noise=0.05, seed=q)
        tb = time.time() - t0
        M, st, h_in = M1, dict(h=h, w=None, dh=np.zeros(M1.n)), h.copy()
        p = params(M)
        t0 = time.time(); fills = []; dmean = []
        for k in range(steps):
            st, cost = step(M, st, p)
            fills.append(cost["fills"]); dmean.append(np.abs(st["dh"][~M.fixed]).mean())
        t = time.time() - t0
        fine = M.sz == M.sz.min()
        s = straightness(M, st, fine)
        print(f"{TAG:8s} {label:18s} cells {M.n:7d} transfer {tb:5.1f}s {t / steps:5.2f} s/step fills/tile {np.mean(fills[1:]):.2f} "
              f"|dh| first5 {np.mean(dmean[:5]):.2f} last5 {np.mean(dmean[-5:]):.3f} m  max h {st['h'].max():.0f} m  "
              f"finest cells: straight 8-step paths {100 * s[0]:.1f}%, mean run {s[1]:.2f} cells (n={s[2]})", flush=True)
        np.savez_compressed(f"big2_{TAG}_{q}.npz", leaves=np.array(M.leaves), h_in=h_in,
                            **{k: st[k] for k in ("h", "w", "A", "rcv", "rd")})
    R = Mesh(M.leaves, N, S, single=True)
    ref, _ = step(R, st, p); st2, _ = step(M, st, p)
    print(f"{TAG}: nested vs single region max |h diff| {np.abs(st2['h'] - ref['h']).max():.1e} m", flush=True)
