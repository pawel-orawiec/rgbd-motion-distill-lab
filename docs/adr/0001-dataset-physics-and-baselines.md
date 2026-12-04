# ADR-0001: Dataset pin, motion-physics model and static baselines (Gate R0)

- **Status:** accepted (2026-12-04)
- **Context gate:** `R0`. Spec: [`docs/specs/r0-dataset-physics-and-baselines.md`](../specs/r0-dataset-physics-and-baselines.md)

## 1. Dataset: T-LESS real test scenes (BOP format), CC BY 4.0

**Decision.** The evaluation and distillation source is the 20 real test scenes of T-LESS,
captured with a Primesense Carmine 1.09 RGB-D sensor, from `bop-benchmark/tless` at revision
`5fd309a0`. Licence, archive SHA-256s and URLs are in [`benchmarks/PROVENANCE.md`](../../benchmarks/PROVENANCE.md).

**Why.**

- Texture-less industrial parts (connectors, sockets, housings) on a planar support are the
  closest public match to industrial parts on a conveyor.
- The dataset ships metric depth (0.1 mm units), per-frame intrinsics, GT 6D poses, visible
  instance masks and visible fractions, and CAD models for independent verification.
- One archive (8.33 GB) downloads in about 2 minutes on Colab.
- The licence is CC BY 4.0, verified on both the canonical BOP page and the HF card.

**Alternatives rejected.**

- *Licence:* LM-O, HOPE, TUD-L, HANDAL and IPD are CC BY-SA (share-alike). XYZ-IBD, ITODD and TYO-L are non-commercial.
- *Reserves:* YCB-V (MIT; household objects, 75 GB of real training video) and HB (CC0) are kept in reserve.
- *Not pursued:* OCID, because no clear permissive licence was found.

**Known limitations.**

1. *Static scenes.* There is no real conveyor motion. All motion is simulated by the physics
   model (§3), which is the intended design: GT stays exact while motion is controlled.
2. *Camera distance.* The camera is at ~0.79 m rather than the nominal 0.50 m. The simulator
   uses per-pixel metric depth, so the physics is exact, but pixel skews at a given belt speed
   are about 37% smaller than at 0.5 m. R1 reports skew in pixels as well as m/s.
3. *Scene-disjoint, not object-disjoint.* The 30 part types recur across splits, as a fixed parts
   catalogue would on a real line. Generalisation to unseen part types is not claimed.
4. *Viewing angle.* The views are from a turntable, not strictly top-down. Evaluation is
   restricted to elevations 55–75°, which is ≤ 35° from vertical.

## 2. Frozen splits and regimes (`benchmarks/frozen/rgbd-eval-v1.lock.json`)

The split rule was pre-registered in code (`src/rgbd_lab/data/splits.py`, seed `20261204`)
before any image or baseline was inspected, and the result was accepted as drawn:

1. **Families.** Scenes with an identical object multiset (8/10 and 17/18) form one family and
   stay in one split.
2. **Strata.** Families are stratified by objects per scene: ≤ 5, 6–7 and ≥ 8.
3. **Assignment.** Each stratum deals 2 families to `test_eval` and 1 to `val_tune`. The rest go to `train_distill`.

| Split | Scenes | Frames | Valid GT instances |
|---|---|---|---|
| `train_distill` | 1, 3, 5, 11, 13, 14, 16, 17, 18, 20 | all 504 views per scene | — |
| `val_tune` | 2, 9, 15 | elevations 55/65/75°, every 2nd azimuth | see lockfile summary |
| `test_eval` | 4, 6, 7, 8, 10, 12, 19 | elevations 55/65/75°, every 2nd azimuth | see lockfile summary |

**Regime tags**, computed per valid object (`visib_fract ≥ 0.1`) from GT depth, GT masks and the
GT-pose support plane. Priority is thin > touching > isolated:

- `thin_or_low_height`: p95 height above the plane < 15 mm, or visible footprint < 600 mm².
- `cluttered_touching`: the visible mask touches another annotated object after a 2-px
  dilation, or the 3D gap to it is < 10 mm.
- `isolated`: everything else.

Objects with `visib_fract < 0.1` are *ignore regions*: predictions lying ≥ 50% inside them are
neither TP nor FP.

**3D centroid** (the same estimator for GT and predictions): the mask's valid depth pixels are
back-projected, points beyond 3·MAD (floor 2 mm) of the median depth are rejected, and the
remaining points are averaged in camera-frame mm. At least 20 points are required.
`tests/test_split_integrity.py` enforces:

- zero scene, frame and file overlap between splits;
- families kept intact;
- the re-derived split rule;
- pinned dataset revision and file checksum;
- `test_eval` ≥ 400 frames and ≥ 1,500 instances.

**Metric depth vs. GT pose verification.** On a frame sample, each object's CAD model is
rendered at its GT pose and compared with sensor depth inside the visible mask
(`artifacts/r0/dataset_verification.json`). The results are summarised in the
[R0 README](../../artifacts/r0/README.md).

## 3. Motion-physics model (`src/rgbd_lab/physics/`)

**Timing and motion.**

- Depth is global-shutter at `t = 0`. RGB row `r` is exposed at
  `t_c(r) = τ_dc + (r/(H−1) − 0.5)·T_ro`.
- Exposure blur is the average of `n` sub-exposures uniformly spaced over `t_exp`.
- The belt moves rigidly with velocity `v·b̂` in the camera frame; `b̂` can be any direction,
  for example the support-plane x-axis with yaw.

**Forward model.** A 3D point `X` appears in the RGB image at `π(X + v·b̂·t_c(r))`, where `r`
is its own image row. This implicit row equation is solved by fixed-point iteration, which
contracts because `|∂r/∂t|·T_ro/(H−1) ≪ 1` for belt speeds up to 0.25 m/s.

**Image synthesis.** Backward mapping from the target grid, z-buffer aware:

1. Two fixed-point candidates are solved: one starting from local depth and one starting from
   local-minimum depth.
2. The self-consistent candidate nearest the camera wins.

A single start converged to occluded background at the leading edges of raised objects,
leaving a 0.72-px centroid bias. With two candidates, raster and point physics agree to 0.02 px.

**Inverse compensation** uses only quantities available at runtime: the global-shutter depth,
`K` and the calibrated `(v, τ_dc, T_ro)`. It supports two modes:

- `frame`: τ_dc only;
- `per_row`: τ_dc + T_ro.

Calibration residuals (`σ_τ`, `σ_T_ro`, `σ_v`) are injected through `perturb_params`.

**Depth noise.** Axial stereo noise follows `σ_z = Z²·σ_d/(f·B)`. Pixels at depth
discontinuities drop out with a configurable probability.

**Closed-form tests** (`tests/test_motion_physics.py`, CPU, float64):

| Test | Requirement | Achieved |
|---|---|---|
| Pixel shift and row slant | < 1e-5 px | < 1e-5 px |
| Uncompensated centroid error = `v·t_c(r̄)` | < 1e-4 mm | < 1e-4 mm |
| Per-row inverse recovers the true centroid | < 1e-3 mm | < 1e-3 mm |
| Residual under injected τ error | linear, as predicted | linear, as predicted |

## 4. Static baselines (`artifacts/r0/`)

- **Depth-geometric (non-learned).** The pipeline runs in PyTorch on the GPU:
  1. RANSAC support plane;
  2. height map;
  3. height threshold, with edge-jump cuts and erosion to split touching parts;
  4. connected components, then masks grown back inside the height mask;
  5. robust 3D centroid.

  Its parameters were tuned on `val_tune` only, with a pre-registered objective (overall F1@0.5;
  tie-break lower centroid p95 within 0.002 F1). The grid and choice are in
  `artifacts/r0/depth_baseline_tuning_val.json`.
- **Teacher: SAM 2.1 Hiera-L (Apache-2.0).** Three variants:
  - *Automatic mask generation with a depth filter:* masks below the plane-height threshold or
    larger than 30% of the image are dropped, and duplicates are removed with greedy mask NMS
    and a containment check.
  - *Depth-proposal prompts:* box + interior point from each depth component.
  - *GT-box oracle ceiling:* uses test labels as input and is reported only as an upper bound,
    never as a baseline.

  All variants use bf16 autocast. They were measured on `colab_a100_sm80`, because L4
  capacity was unavailable during the gate.

Results, Rule-1 latency and peak VRAM are in [`artifacts/r0/README.md`](../../artifacts/r0/README.md)
and the generated table [`artifacts/summary/r0_baselines.md`](../../artifacts/summary/r0_baselines.md).

**Results** (`test_eval`, 756 frames, F1@0.5 / centroid p95 mm):

| Method | F1@0.5 | Centroid p95 |
|---|---|---|
| Depth-geometric | 0.717 | 23.7 |
| SAM 2.1 automatic masks + depth filter | 0.878 | 7.7 |
| SAM 2.1 depth-prompted | 0.745 | 25.0 |
| GT-box oracle ceiling | 0.994 | 3.97 |

The full generated table, with bootstrap intervals and Rule-1 latency, is in
[`artifacts/summary/r0_baselines.md`](../../artifacts/summary/r0_baselines.md).

## Consequences

- R1 stress tests run the physics model on `test_eval` frames, using each frame's own depth as
  the global-shutter reference. Motion seeds are fixed per frame.
- The depth-geometric baseline is motion-immune by construction, because it only reads
  global-shutter depth. RGB-based methods carry the motion penalty, which is the effect R1 measures.
- Even with oracle prompts, centroid p95 against GT is about 4 mm on static frames, and the GT
  centroids carry about 1–4 mm of depth bias. R1 therefore measures motion-induced centroid
  error against each method's own static prediction as well as against GT.
- The `thin_or_low_height` regime is empty on T-LESS. Covering it needs a second, permissively
  licensed source (an owner decision); it is not added silently.
