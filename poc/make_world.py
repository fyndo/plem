"""python3 make_world.py ELEV_GEN10.tif ELEV_GEN11.tif UPLIFT_GEN11.tif
Packs the three input rasters (1441 x 2880, 1/8 degree, node-registered lat/lon; elevation in m, uplift in m/yr) into
world/world.npz, which the world_*.py, lazy*.py and seams.py scripts read."""
import sys, os
import numpy as np
import tifffile

e10, e11, up = (tifffile.imread(p).astype(np.float32) for p in sys.argv[1:4])
assert e10.shape == e11.shape == up.shape, (e10.shape, e11.shape, up.shape)
os.makedirs("world", exist_ok=True)
np.savez_compressed("world/world.npz", e10=e10, e11=e11, up=up)
print("world/world.npz:", e10.shape, "land %.0f%%" % (100 * (e10 > 0).mean()), "uplift %.2e .. %.2e" % (up.min(), up.max()))
