"""Memory and core scaling of the planet driver. usage: run_planet.py T N steps workers"""
import sys, time, shutil, subprocess
import numpy as np
from planet import Planet, Continents

T, N, STEPS, W = (int(a) for a in sys.argv[1:5])
path = f"/tmp/claude-0/s/618170570414/scratchpad/planet_{T}_{N}_{W}"
shutil.rmtree(path, ignore_errors=True)
t0 = time.time()
pl = Planet(T, N, path, Continents(), dict(K=2e-5, m=0.5, D=0.01, dt=2e4, hl=1.5), workers=W)
ti = time.time() - t0
ts, parts = [], {}
for k in range(STEPS):
    t0 = time.time(); c = pl.step(); ts.append(time.time() - t0)
    if k >= 2:
        for a, b in c["time"].items():
            parts[a] = parts.get(a, 0) + b / (STEPS - 2)
hmax = max(pl.S.read("h", t).max() for t in pl.tiles)
mm, mw = pl.close()                    # read memory before starting any other child process
disk = int(subprocess.run(["du", "-sm", path], capture_output=True, text=True).stdout.split()[0])
tm = np.mean(ts[2:])
print(f"{6 * T * T * N * N / 1e6:6.2f}M cells ({pl.nland / 1e6:.2f}M land, {len(pl.tiles)} land tiles, {pl.G.R * pl.G.d / 1e3:.1f} km) workers {W}: "
      f"setup {ti:.0f} s, step {tm:.1f} s ({1e6 * tm * W / pl.nland:.0f} core-us per land cell) [" + ", ".join(f"{a} {b:.1f}" for a, b in parts.items()) +
      f"], fills/tile {c['fills']:.2f}, edge cells {100 * c['edge_cells'] / pl.nland:.1f}%; on disk {disk} MB; peak memory master {mm:.0f} MB, largest worker {mw:.0f} MB; max h {hmax:.0f} m", flush=True)
shutil.rmtree(path, ignore_errors=True)
