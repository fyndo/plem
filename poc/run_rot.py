"""The 819 km / 100 m world with the mountain range turned 25 degrees off the grid,
so real drainage directions are not grid directions. Uniform erodibility,
white-noise start, plain smooth interpolation at each refinement, no jitter.
usage: run_rot.py sfd|mfd [hillslope length in cells] [tag]"""
import sys, time
import numpy as np
from lem_graph import Mesh, make_leaves, refine_warped
from lem_graph import step as step_sfd
from lem_mfd import step_mfd, orientation
from lem_split import step as step_tree
from run_big import N, S, BASE, B6, B8
lv = lambda b, L: (L,) + b[1:]
STAGES = [("1.6 km everywhere", [], 400), ("patch at 800 m", [lv(B6, 5)], 50), ("patch at 400 m", [B6], 60),
          ("core at 200 m", [B6, lv(B8, 7)], 50), ("core at 100 m", [B6, B8], 80)]

MODE = sys.argv[1] if len(sys.argv) > 1 else "mfd"
HL = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
TAG = sys.argv[3] if len(sys.argv) > 3 else MODE
TH = np.radians(25.0)


def uplift(M):
    x = (M.bx + 0.5 * M.sz) / M.F - 0.5
    y = (M.by + 0.5 * M.sz) / M.F - 0.42
    u, v = x * np.cos(TH) + y * np.sin(TH), -x * np.sin(TH) + y * np.cos(TH)
    return 1e-4 + 1.4e-3 * np.exp(-(v / 0.12) ** 2 - (u / 0.3) ** 2)


if __name__ == "__main__":
    M = st = None
    for q, (label, boxes, steps) in enumerate(STAGES):
        M1 = Mesh(make_leaves(4, boxes), N, S, single=(MODE == "mfd"))
        if M is None:
            h = np.random.default_rng(0).random(M1.n); h[M1.fixed] = 0.0
        else:
            h = refine_warped(M, st["h"], M1, seed=q, warp=0.0)
        M, st, h_in = M1, dict(h=h, w=None, dh=np.zeros(M1.n)), h.copy()
        p = dict(BASE, U=uplift(M), p=1.0, hl=HL)
        t0 = time.time(); dmean = []
        for k in range(steps):
            st = step_mfd(M, st, p) if MODE == "mfd" else step_sfd(M, st, p)[0]
            dmean.append(np.abs(st["dh"][~M.fixed]).mean())
        fine = M.sz == M.sz.min()
        cx, cy = (M.bx + 0.5 * M.sz) / M.F, (M.by + 0.5 * M.sz) / M.F
        core = (cx > B8[1]) & (cx < B8[3]) & (cy > B8[2]) & (cy < B8[4])
        mean = np.average(st['h'][core], weights=M.area[core])
        print(f"{TAG} {label:18s} cells {M.n:7d} {(time.time() - t0) / steps:5.2f} s/step |dh| last5 {np.mean(dmean[-5:]):.3f} m  max h {st['h'].max():.0f} m  "
              f"mean h inside the core box {mean:.1f} m", flush=True)
        np.savez_compressed(f"rot_{TAG}_{q}.npz", leaves=np.array(M.leaves), h_in=h_in, **{k: st[k] for k in ("h", "w", "A", "rcv", "rd")})
    if MODE == "mfd":                              # the tile tree on the final mesh against the one-region step
        T = Mesh(M.leaves, N, S)
        for k in range(2):
            ref = step_mfd(M, st, p)
            t0 = time.time(); st, cost = step_tree(T, st, p)
            print(f"tile tree vs one region, step {k}: max |h diff| {np.abs(st['h'] - ref['h']).max():.1e} m, rel area diff "
                  f"{(np.abs(st['A'] - ref['A']) / ref['A']).max():.1e}; {time.time() - t0:.1f} s; edge cells {100 * cost['ports'] / T.n:.1f}%, "
                  f"largest seam {cost['max_seam']}; " + ", ".join(f"{a} {b:.1f}s" for a, b in cost["time"].items()), flush=True)
