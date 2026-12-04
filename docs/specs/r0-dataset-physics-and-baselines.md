# Spec R0 — RGB-D Dataset Pin, Analytic Motion-Physics Simulator, Depth Baseline & Teacher Oracle

**Status:** Approved for execution (2026-12-04; Plan Brief `docs/briefing/rgbd-r0/brief.md`)  
**Parent:** [`docs/roadmap.md`](../roadmap.md) Gate `R0`; [`docs/IMPLEMENTATION_PLAN.md`](../IMPLEMENTATION_PLAN.md) Section 2.  
**Platforms:** `colab_l4_sm89` / `colab_a100_sm80` (all GPU runs; **hard cap ≤ 50 CCU**); local workstation **CPU-only** (`CUDA_VISIBLE_DEVICES=""`, zero RTX 3090 usage).

---

## 1. Objective

Build a leak-free, physically grounded, reproducible 3D RGB-D evaluation and sensor-motion simulation harness on Google Colab before running stress sweeps or distillation:

1. Audit licences and pin a real cluttered-object RGB-D dataset with metric depth, calibrated intrinsics, and ground-truth instance masks/poses in `docs/adr/0001-dataset-physics-and-baselines.md` and `benchmarks/PROVENANCE.md`.
2. Freeze strictly scene-disjoint `train_distill` / `val_tune` / `test_eval` manifests (`benchmarks/frozen/rgbd-eval-v1.lock.json`) with per-object difficulty regime tags (`isolated`, `cluttered_touching`, `thin_or_low_height`).
3. Implement and unit-test (CPU-only) the **Global-Shutter Depth vs. Rolling-Shutter RGB + Motion-Blur physics simulator**, the inverse geometric compensator, the 3D centroid & instance-mask statistical evaluator, and hardware-truth guards.
4. Measure and commit clean static `test_eval` baselines on Colab: (a) **Non-learned Depth-Geometric Baseline** and (b) **Heavy Permissive Teacher Oracle** (e.g., `SAM 2 / SAM 2.1`, Apache-2.0) with Rule-1 timing and peak VRAM.

---

## 2. Part A — Dataset Reconnaissance & Scene-Disjoint Freeze (`ADR-0001`)

The implementing agent has broad discretion to evaluate candidates in a short `< 3 CCU` reconnaissance script on Colab and pick the cleanest dataset stack, provided every requirement holds:

### Dataset Requirements
- **Strict permissive licence:** Must allow public redistribution of derived metrics, scripts, and model weights (Apache-2.0, MIT, BSD, CC-BY, CC0). Verify exact licence URL/card in `benchmarks/PROVENANCE.md`.
- **Recommended shortlist (real cluttered tabletop/industrial RGB-D):**
  1. **BOP Benchmark (`bop-benchmark` on Hugging Face)** — e.g., **`YCB-Video`** (MIT, real cluttered RGB-D scenes + exact 6D object poses + instance masks + intrinsics) and/or **`T-LESS`** (CC-BY, texture-less industrial parts) and/or **`HOPE`** / **`LM-O`**.
  2. **OCID (Object Clutter Indoor Dataset)** — real RGB-D clutter with plane support and instance masks (verify exact licence before selecting).
- **Rich, balanced frozen subset:** Curate a fast-fetching, statistically substantial subset:
  - Target **≥ 15–30 distinct scenes/sequences** split strictly by scene ID (`train_distill` / `val_tune` / `test_eval`, zero scene overlap!),
  - Target **≥ 400 `test_eval` RGB-D frames** containing **≥ 1,500–2,500 ground-truth object instances** spanning all three regimes:
    - `isolated` (clear geometric separation from neighbors, height ≥ 10 mm above support plane),
    - `cluttered_touching` (bounding/mask contact or < 10 mm 3D gap to a neighboring object),
    - `thin_or_low_height` (object height above support plane < 15 mm or small footprint where stereo depth SNR is low).
- **Frozen lockfile (`benchmarks/frozen/rgbd-eval-v1.lock.json`):** Lock every scene ID, frame ID, RGB/depth relative paths, camera intrinsics `K`, depth scale, support-plane parameters, ground-truth object count/regime tags, and SHA-256 checksums. Enforce zero scene leakage and zero duplicate frame IDs in `tests/test_split_integrity.py`.

---

## 3. Part B — Analytic Conveyor & Sensor Motion-Physics Simulator (`src/rgbd_lab/physics/`)

Model a top-down active-stereo industrial RGB-D camera over a moving conveyor (reference nominal envelope: `z_w ≈ 0.50 m`, conveyor `+X` along image `+u` with optional yaw, depth global shutter, RGB rolling shutter top-to-bottom):

1. **Per-Row Rolling-Shutter + `τ_dc` Timing Model:**
   - Depth frame captured globally at `t_d = 0`.
   - RGB image row `r ∈ [0, H-1]` captured at:
     `t_c(r) = τ_dc + (r / (H - 1) - 0.5) · T_ro`
   - Default physical parameter envelope: `v ∈ {0.0, 0.10, 0.15, 0.20, 0.25} m/s`, `τ_dc ∈ [0.0, 33.3] ms`, `T_ro ∈ [20.0, 30.0] ms`, exposure duration `t_exp ∈ [0.0, 10.0] ms`.
2. **Depth-Aware Forward Motion Warp + Exposure Blur:**
   - Given metric depth `Z(u, v)` and camera intrinsics `(f_x, f_y, c_x, c_y)`, shift RGB pixel coordinates by the physically exact conveyor displacement `Δp_3d(r) = v · t_c(r) · x_hat_belt` projected into the colour camera, plus directional motion blur along the projected velocity vector over exposure window `t_exp`, plus configurable stereo depth noise (`σ_z(Z)`) and depth edge-dropout simulation.
3. **Inverse Geometric Compensation (`compensate_rgb_to_depth_time`):**
   - Implement both **frame-level (`τ_dc`-only)** compensation and **per-row rolling-shutter (`τ_dc` + `T_ro`)** compensation, supporting injected calibration estimation residuals (`σ_τ`, `σ_T_ro`, `σ_v`) to test real-world robustness rather than oracle-only perfection.
4. **Closed-Form Analytic Unit Tests (`tests/test_motion_physics.py`):**
   - Synthetic rigid planar/box object at known depth `Z = 0.50 m`, moving at `v = 0.20 m/s`, `τ_dc = 16.7 ms`, `T_ro = 25.0 ms`:
     - Verify forward pixel shift `Δu` and slant `∂u/∂r` match exact analytical formula to `< 1e-5 px`,
     - Verify induced uncompensated 3D centroid error matches `v · t_c(r_centroid)` to `< 1e-4 mm`,
     - Verify inverse per-row compensation recovers true 3D centroid to `< 1e-3 mm` (noise-free) and behaves predictably under injected timing residual `σ_τ`.

---

## 4. Part C — CPU-Tested 3D Evaluator & Clean Static Baselines (`artifacts/r0/`)

### Required Metrics & CPU Unit Tests (`src/rgbd_lab/eval/`, `tests/`)
1. **3D Metric Geometry (`mm`):**
   - Match predicted instance masks to ground-truth objects (Hungarian matching by mask IoU ≥ 0.50, reporting unmatched false positives & missed objects separately!).
   - Back-project each matched mask's metric depth points (with robust outlier rejection, e.g. median / IQR / trimmed top-surface or 3D point-cloud centroid matching ground truth definition consistently!) into 3D metric coordinates `(X, Y, Z)` in **mm**.
   - Report 3D Euclidean centroid error: **`p50`, `p95` with cluster-bootstrap 95% upper confidence bound (clustered by scene ID, $B = 2000$, fixed seed), `p99`, `max`**, and **fraction `≤ 3.0 mm`**.
2. **2D Instance Segmentation Quality:**
   - Class-agnostic instance **`F1@0.5`**, **`F1@0.75`**, **`mAP@[0.5:0.95]`**, mean matched mask `IoU`, precision, and recall — overall and stratified by `isolated`, `cluttered_touching`, and `thin_or_low_height`.
3. **Rule-1 Synchronized GPU Timing & Platform Guards (`tests/test_platform_guard.py`):**
   - `p50`, `p95`, `p99`, `max` ms per frame at `bs=1` (≥ 20 warmup, ≥ 200 timed frames), deadline miss rate vs. `10.0 ms` and `33.3 ms`, peak VRAM (GiB).
   - Reject fake `rtx3090_server` / `jetson_edge_verified` flags from Colab; verify full provenance schema.

### Clean Static Baselines on `test_eval` (`artifacts/r0/`)
1. **Depth-Geometric Baseline (no learned model):** RANSAC support-plane removal + height-above-plane thresholding + connected components / morphological separation + 3D centroid extraction. Evaluates cleanly on CPU or Colab GPU.
2. **Heavy Permissive Teacher Oracle (`colab_l4_sm89` or `colab_a100_sm80`):** Strictly permissive **SAM 2 / SAM 2.1** (`Apache-2.0`, exact checkpoint + commit SHA logged in `benchmarks/PROVENANCE.md`) running automatic mask generation and/or depth-assisted prompting + 3D centroid projection on `test_eval`, with Rule-1 timing & peak VRAM.

---

## 5. Exit Criteria (Gate R0)

- [x] `docs/adr/0001-dataset-physics-and-baselines.md` and `benchmarks/PROVENANCE.md` committed with verified permissive licences for dataset and Teacher checkpoint.
- [x] `benchmarks/frozen/rgbd-eval-v1.lock.json` committed with verified zero scene leakage. (Regime coverage: `thin_or_low_height` missed, see decision log.)
- [x] CPU-only quality gates pass: `CUDA_VISIBLE_DEVICES="" uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run pytest` (including closed-form analytic physics tests).
- [x] Clean static `test_eval` baselines (Depth-Geometric + Permissive Teacher Oracle) committed in `artifacts/r0/baselines_static.json` and `artifacts/r0/README.md` (`platform: "colab_l4_sm89"` or `"colab_a100_sm80"`, zero local RTX 3090 usage).
- [x] Total `R0` Colab spend logged and **`≤ 50 CCU`**; all Colab sessions started by this project are stopped.

---

## Decision log

- 2026-12-04 decision: Created Gate `R0` specification enforcing 100% Google Colab GPU execution (zero local RTX 3090 usage), strictly permissive RGB-D datasets and Teacher models (`Apache-2.0`/`MIT`/`BSD`/`CC-BY`/`CC0`, zero AGPL/YOLO), scene-disjoint frozen splits, closed-form analytic rolling-shutter + `τ_dc` physics verification, 3D centroid metrics in `mm` with cluster-bootstrap 95% upper confidence bounds, and a 50 CCU cap for Gate `R0`.
- 2026-12-04 decision: Dataset pin = **T-LESS (BOP format) real test scenes, Primesense** (`bop-benchmark/tless` @ `5fd309a0`, archive `tless_test_primesense_all.zip` SHA-256 `ee2cbf63…`), licence **CC BY 4.0** confirmed on the canonical BOP datasets page and the HF card. 20 static scenes of texture-less industrial parts, 10,080 RGB-D frames, 69,552 visible-mask instances, metric depth (0.1 mm units), GT 6D poses and per-frame camera elevation. (Closest public match to industrial parts on a moving support; single archive, full GT.)
- 2026-12-04 decision: Excluded candidates: LM-O, HOPE, TUD-L, HANDAL (CC BY-SA — share-alike, not on the permissive list); XYZ-IBD, ITODD, TYO-L (non-commercial); IPD (HF card says CC-BY-4.0 but the canonical BOP page says CC BY-SA 4.0 — canonical wins, excluded); YCB-V (MIT) and HB (CC0) kept as permissive reserves (YCB-V train_real is 75 GB; HB has fewer, less industrial scenes). OCID not pursued (no clear permissive licence found quickly; T-LESS satisfies every requirement).
- 2026-12-04 finding: Colab CPU-runtime smoke test (`benchmarks/colab/r0_smoke_download.py`, ~0 CCU): 8.33 GB archive downloaded in 119 s (70 MB/s), SHA-256 verified; RGB 720x540 uint8, depth uint16 x 0.1 mm, 99.5% valid; background world-z median ≈ 0 mm (±4–5 mm), so the GT camera pose gives an exact support plane (world z = 0) for regime tagging.
- 2026-12-04 decision: Split rule pre-registered in `src/rgbd_lab/data/splits.py` before looking at any image or result: scene families with identical object multisets (8/10, 17/18) stay in one split; strata by objects per scene (≤5 / 6–7 / ≥8); seeded shuffle (seed 20261204) deals 2 families per stratum to `test_eval`, 1 to `val_tune`, rest to `train_distill`. Result accepted as drawn (no re-roll): test_eval {4,6,7,8,10,12,19}, val_tune {2,9,15}, train_distill {1,3,5,11,13,14,16,17,18,20}. Splits are scene-disjoint, not object-type-disjoint: the same 30 CAD part types recur across splits (a fixed parts catalogue, as on a real line); recorded as a limitation.
- 2026-12-04 decision: `val_tune`/`test_eval` keep only near-top-down views (elevation 55/65/75°, ≤ 35° from vertical; closest to a conveyor camera) and every 2nd azimuth (108 frames per scene); `train_distill` keeps all 504 views per scene. Camera distance is ~0.79 m (not the 0.50 m nominal); the physics simulator takes per-pixel metric depth so this is handled, but absolute pixel skews are ~37% smaller than at 0.5 m.
- 2026-12-04 decision: Regime thresholds fixed before any baseline ran: thin = p95 height above GT plane < 15 mm **or** visible footprint < 600 mm² (low depth SNR); touching = 2-px dilated mask contact or 3D gap < 10 mm to any annotated neighbour; priority thin > touching > isolated. Valid GT = visib_fract ≥ 0.1 (BOP convention), others are ignore regions. 3D centroid estimator (GT and predictions alike): MAD-trimmed (k = 3, floor 2 mm) mean of back-projected mask depth points, ≥ 20 points.
- 2026-12-04 finding: Single-start fixed-point warping converged to occluded background solutions at the leading edge of raised objects (raster mask centroid 0.72 px short of the point physics). Fixed by solving from two starts (local depth and local-minimum depth) and keeping the self-consistent nearest surface (z-buffer semantics); raster vs. point physics now agree to 0.02 px. Point-level closed-form tests pass at < 1e-5 px / < 1e-4 mm / < 1e-3 mm as specified.
- 2026-12-04 decision: Workstation venv (`/data/rgbd-motion-distill-lab/.venv`) installs the CPU-only PyTorch wheel, so local runs physically cannot touch the RTX 3090; `tests/test_platform_guard.py` asserts `CUDA_VISIBLE_DEVICES=""` and no visible CUDA device.
- 2026-12-04 deviation: `colab ssh` returns HTTP 403 for this account/runtime, so VM shell steps run through `colab exec` with a detached-subprocess wrapper (`benchmarks/colab/vm_shell.py`) and logs are read with `colab download` (file API; a kernel-side `exec` stalled once while the kernel reported IDLE). (Tooling only; no effect on measurements.)
- 2026-12-04 decision: Lockfile **frozen** before any tuning: `benchmarks/frozen/rgbd-eval-v1.lock.json` (file SHA-256 `59cb3e26…a06`, pinned in `rgbd-eval-v1.lock.json.sha256` and checked by `tests/test_split_integrity.py`). Built on a Colab CPU runtime (session `rgbd-r0-lock`, ~0 CCU: balance fell 0.69 CCU in 15 min, equal to the other project's concurrent L4 rate). test_eval = 756 frames / 4,752 valid instances (isolated 1,306, cluttered_touching 3,445, thin_or_low_height 1); val_tune = 324 frames / 2,268 instances; train_distill = 5,040 frames.
- 2026-12-04 finding: **`thin_or_low_height` regime is effectively empty on T-LESS** (val 0, test 1 instance): the smallest p95 height above the plane of any valid test object is 16.8 mm (1st percentile 40 mm) and the smallest visible footprint is 460 mm² (1st percentile 1,057 mm²); T-LESS contains no flat parts. The pre-registered thresholds are not changed after seeing the data; thin-regime metrics are reported as not estimable, and the spec requirement "test_eval spans all three regimes" is recorded as **missed** for this lockfile. Remedy needs an owner decision (e.g. a supplementary permissive thin-object set as lockfile v2).
- 2026-12-04 finding: No ignore regions in val/test (minimum visib_fract 0.186 in test, 0.40 in val) because the near-top-down eval views (elevation ≥ 55°) see every object; the ignore-region code path stays tested on synthetic data.
- 2026-12-04 finding: Metric depth vs. GT pose (`artifacts/r0/dataset_verification.json`, 120 sampled eval frames, 780 objects, CAD `models_eval` rendered at the GT pose): median per-object depth residual 0.16 mm (5–95%: −3.5 to +3.8 mm), median |residual| 1.47 mm, median 73% of mask pixels within ±5 mm. GT-pose support plane vs. background depth: median 0.51 mm, but the 95th percentile of per-frame medians is 20 mm, because in some views the "background" includes the floor beyond the marker board. Consequence: GT 3D centroids carry ~1–4 mm of sensor depth bias per object, which is comparable to the 3.0 mm budget; this floor is reported next to every centroid metric.
- 2026-12-04 decision: Depth-geometric baseline gains an optional **enclosed-part merge** step (`merge_enclosed`): a component whose 3-px ring contains ≤ 5% support-plane pixels and is ≥ 30% covered by one larger component is merged into it. Designed after inspecting `val_tune` scene 2 only: socket inserts cut off by the edge-jump step were counted as separate instances (precision 0.40 on 22 val frames; with merge 0.88, F1 0.57 → 0.94). The step is a tuning-grid dimension (`merge_enclosed ∈ {off, on}`), so the full `val_tune` grid decides; `test_eval` untouched. CPU test added.
- 2026-12-04 finding: The SAM 2 package's distribution name is `SAM-2` (pip requirement `SAM-2 @ git+…@2b90b9f`). It is installed with `SAM2_BUILD_CUDA=0 --no-deps` so Colab's torch is not replaced; the optional `_C` hole-filling extension is therefore absent, which is a no-op for the image predictor (`max_hole_area = 0`). A CPU dry run of all three Teacher variants on 2 val + 2 test frames confirmed the API, checkpoint SHA-256 and artifact schema before any GPU spend.
- 2026-12-04 finding: From 13:29 on, Colab returned "Service Unavailable" for L4 and, alternately, A100, and refused any second GPU assignment ("precondition failed") while another project's GPU session was active: the account allows one GPU assignment at a time. The other projects' sessions are not touched; an automatic retry every 5 minutes (L4 first, then A100, both allowed by the brief) launches the baseline job as soon as a GPU is assigned. No CCU is spent while waiting.
- 2026-12-04 decision: RANSAC hypotheses of the depth baseline are drawn from a CPU-seeded generator, so CPU dry runs and GPU runs sample identical planes (previously the CUDA generator would have given a different, equally valid stream).
- 2026-12-04 finding: First GPU attempt lost. A100 session `rgbd-r0-gpu` (assigned 15:09, NVIDIA A100-SXM4-40GB) disappeared at about 15:30 during the val tuning stage (config 137/144), not stopped by this project; nothing had been saved off the VM. Cost ≈ 3.0 CCU (balance 140.09 → 135.80 between 15:10 and 15:39, minus ≈ 1.3 CCU for another project's concurrent L4 at 2.73/h). Likely cause: the job ran as a detached process while the kernel was idle, so the runtime looked inactive.
- 2026-12-04 decision: Retry runs the job in the kernel foreground (`benchmarks/colab/vm_run_job.py`, `colab exec --timeout 0`), streams its output locally, and downloads each artifact as soon as it is written, so a lost VM costs at most one stage.
- 2026-12-04 deviation: Second GPU attempt (A100 `rgbd-r0-gpu`, assigned 15:40, kernel-foreground run) completed `val_tune` tuning (144 configs × 324 frames, 894 s, commit `ce5621d`) and then crashed in the depth stage on a self-recursion bug in `reset_peak()` that a bulk text replacement had introduced; CPU dry runs skip that CUDA-only branch. Fixed in `1558a19`; depth and Teacher stages re-ran on the same VM, reusing the saved tuning result (tuning code unaffected by the fix).
- 2026-12-04 deviation: The tuning tie-break as implemented sorts finalists by F1@0.5 rounded to 3 decimals, then by centroid p95, whereas the recorded objective says "within 0.002 F1, lower p95". The documented rule would have chosen `height_min_mm = 10` instead of `6` (val F1 0.8025 vs 0.8026, val centroid p95 8.105 vs 8.124 mm). The implemented choice was kept, because the run was already measuring and the two configs are practically equivalent; noticed before any test result was read.
- 2026-12-04 decision: Depth baseline chosen on `val_tune`: height ≥ 6 mm, edge jump 10 mm, erosion 4 px, min core 300 px, enclosed-part merge on (val F1@0.5 0.803; best without merge 0.796).
- 2026-12-04 finding: R0 static `test_eval` results (`colab_a100_sm80`, commit `1558a19`, all Rule-1 compliant, generated table `artifacts/summary/r0_baselines.md`): depth-geometric F1@0.5 0.717 (isolated 0.904, touching 0.665), centroid p50 2.4 / p95 23.7 mm, p99 41 ms; SAM 2.1 AMG + depth filter F1 0.878 (isolated 0.985, touching 0.867), centroid p95 7.7 mm, 1.56 s/frame; SAM 2.1 depth-prompted F1 0.745; GT-box oracle ceiling F1 0.994 but centroid p95 3.97 mm (UCB95 6.4 mm), i.e. the 3.0 mm p95 budget is not met even by near-perfect static masks against these GT centroids.
- 2026-12-04 finding: R0 Colab spend ≈ 10–12 CCU (≤ 50 cap): CPU runtimes ≈ 0; lost A100 attempt ≈ 3.0 CCU by balance (≤ 4.8 by duration × 9.59/h); successful A100 session 15:40–16:27 ≈ 6.6 CCU by balance (≤ 7.4 by duration). Upper bound for the whole gate, including other projects' concurrent sessions: balance 149.07 → 127.05 = 22.0 CCU. All `rgbd-` sessions stopped (`colab sessions` at 16:27 lists only another project's L4).
