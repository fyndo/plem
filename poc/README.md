# Proof of concept (NumPy / Numba)

Disposable experiments for a landscape evolution model built for memory locality and parallelism, tested on a whole
planet. Nothing here is production code: it runs in memory, in one process, and the files were written in the order
the ideas were tried.

Needs Python 3 with `numpy`, `numba`, `scipy`, `matplotlib`, and `tifffile` for `make_world.py`.

## The method as it stands

Physics so far is the minimum: stream power `K A^m S` (m = 0.5, slope exponent 1), uplift, hillslope smoothing, and
a first sediment law (`dh/dt = U - K A^m S + G Qs / A`). Constants other than `K = 1e-7` are placeholders.

- **Grid.** Equal-angle cubed sphere. Each face is stored with a one-cell border that mirrors its neighbours. A stack
  of levels, each half the resolution of the one below; a coarser terrain is the lowest point of each 2 x 2 block.
- **Fill.** Water surface = max(ground, lowest neighbour + a small tilt). Each tile fills itself from the levels on
  its ring; tiles repeat until nothing changes. It starts at or above the true surface, so every pass is valid.
  A tile is re-run only if a level in it or on its ring changed.
- **Flow.** Receivers and each tile's high-to-low order are fixed once the fill is done. A flow pass is then only a
  drainage-area sum down the receivers, taking what the ring cells sent on the previous pass. The first pass of a
  step uses the previous step's flow. Passes x tile size has to cover a fixed distance on the ground (about 2,400 km
  on the test world) for the flow to stay settled.
- **Erosion.** Explicit, each cell at its own power-of-two interval within the step. Tiles are independent: the cell
  below each tile exit follows the coarser level's predicted change over the step.
- **Sediment.** A few erosion passes with the sediment flux carried between steps as a concentration (Qs / A), a
  per-cell correction so the deposit matches the final flux, then a sum-only stage run to convergence that gives the
  flux that actually happened. The budget closes exactly at every river mouth.
- **Lazy refinement.** The planet runs coarse on its own. A region is refined level by level in standalone patches,
  each a little larger than the next finer one. A patch takes its border heights, inflows and outlets from the level
  above; its only outlets are where the parent's flow leaves it.

## Files for the current method

| File | What it is |
|---|---|
| `sphere.py` | Cubed-sphere geometry, levels, fill, flow, tiled explicit erosion, whole-planet step |
| `sphere_kernel.py` | Older full tile kernel (fill + flow + implicit erosion); kept for comparison (`sphere.OLD_KERNEL`) |
| `lem_explicit.py` | Explicit per-cell-interval erosion, tile loop |
| `lem_iter.py` | Flat-grid tile iteration; also the shared constants |
| `sphere_sed.py`, `world_sed.py` | Sediment and its test against a whole-level solve |
| `lazy.py`, `lazy2.py` | Lazy refinement: first version on whole-planet arrays, then standalone patches at several levels |
| `world_sphere.py` | Whole-planet run on the test world |
| `world_warm.py` | Per-step flow diagnostics |
| `seams.py` | Looks for tile seams and cube-face seams in a result |
| `world_fig.py`, `world_cont.py` | A map of a result; one continent on a flat grid |
| `make_world.py` | Packs the three input rasters into `world/world.npz` |

## Running

The test world is not in the repository. Build it from the three rasters (elevation before, elevation after, uplift
rate; 1441 x 2880 at 1/8 degree):

    python3 make_world.py elev_gen010.tif elev_gen011.tif uplift_rate_gen11.tif

Then, from this directory:

    NT=128 python3 world_sphere.py 1024 1e-7 20 tiles demo     # cells per face, K, steps, mode, tag
    python3 seams.py world/sphere_demo.npz tiles 128
    python3 world_sed.py 512 20 1 whole tiles:1:conc:b          # sediment: reference, then tiles
    NT=128 python3 world_sphere.py 2048 1e-7 20 tiles ref2048   # reference for the next line (about 9 GB)
    python3 lazy2.py 3 20                                       # refine a region three levels

`NT` is the tile size in cells (default 32).

## Earlier experiments

Kept for the record; none is part of the current method. `lem.py`, `lem_split.py`, `lem_mfd.py`, `lem_levels.py`,
`lem_graph.py` and `planet.py` are the first rounds (the last two reduce each tile to an edge graph and solve the
edges in one serial pass, which was dropped because it reproduces a conventional ordered solver).
`lem_cascade.py` is the flat-grid version of the level-by-level flow. The `run_*.py`, `analyze_*.py`, `test_*.py`
and `coarse_test.py` scripts drive and compare those.

## Measured so far (test world)

- Tiled against whole-level erosion: 1.0 m rms after 200 steps at 1,024 per face, against 410 m rms of change.
- No tile seams in the terrain after 200 steps. One small unexplained effect at cube-face edges (the change over the
  run is about 10% smoother between the two cells straddling an edge).
- Sediment: about 0.4 m rms from a whole-level solve after 20 steps at 512 per face, budget exact. Only tested where
  about 2% of eroded material deposits on land.
- Lazy refinement, three levels (256 planet to 2,048): about 0.4 m rms from a whole-planet 2,048 run inside the kept
  region; main river 1.6% low.

## Known gaps

- Sea cells are inert and the coastline is fixed: no marine deposition, wave erosion or drowning land.
- No flexure, variable hardness or per-cell rainfall yet.
- Rivers cross filled flats in straight grid-aligned lines (single receiver on a tilted fill surface).
- Fill passes grow with resolution at a fixed tile size.
- Lazy patches are untested on coasts, across cube-face edges, with sediment, and beyond 20 steps.
- In memory, one process; nothing is threaded or out of core.
