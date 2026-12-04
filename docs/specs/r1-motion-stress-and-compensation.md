# Spec R1 — Conveyor-Motion Stress Benchmark, Compensation Comparison & Edge-Candidate Screening

**Status:** Done 2026-12-05 (Plan Brief `rgbd-r1`, approved 2026-12-04)  
**Parent:** [`docs/roadmap.md`](../roadmap.md) Gate `R1`; [`docs/IMPLEMENTATION_PLAN.md`](../IMPLEMENTATION_PLAN.md) Section 2 (hypothesis `H1`).  
**Inputs frozen in R0:** `benchmarks/frozen/rgbd-eval-v1.lock.json`, physics model `src/rgbd_lab/physics/`, evaluator `src/rgbd_lab/eval/`, baselines in `artifacts/r0/`.  
**Platforms:** `colab_l4_sm89` for every timed run (cap **≤ 80 CCU**); local workstation CPU-only.

---

## 1. Objective

Quantify how conveyor motion changes RGB-D instance masks and 3D centroids on the frozen R0 `test_eval`, under three fusion modes, and screen permissive edge-deployable segmenters, so that R2 distils into the right student with the right targets.

## 2. Frozen stress matrix (`benchmarks/frozen/motion-stress-v1.lock.json`)

| Factor | Levels |
|---|---|
| Belt speed `v` | 0, 100, 150, 200, 250 mm/s |
| Depth-vs-colour offset `τ_dc` | 16.7 ms (nominal), 33.3 ms (worst case) |
| RGB readout `T_ro` | 25.0 ms |
| Exposure `t_exp` | 5.0 ms (sub-exposure average, `n_sub` fixed in the lockfile) |
| Belt direction | support-plane x-axis of each frame, yaw fixed per frame from its seed (uniform in ±15°) |
| Stereo depth noise | `σ_d` and baseline from the lockfile; edge dropout probability fixed |
| Calibration residual given to the compensator | `σ_τ = 1.0 ms`, `σ_T_ro = 0.5 ms`, `σ_v = 2%` (drawn per frame from its seed) |

- **Seeds.** `seed(frame, cell) = SHA-256(lock_content_sha256 ‖ scene ‖ im_id ‖ cell_id)` truncated to 64 bits, so every method sees identical motion, noise and residuals (Rule 4).
- **References.** The lockfile records the R0 lockfile content hash and its own content hash; a CPU test re-derives the seeds and checks the hashes.
- **Depth reference.** Depth is the global-shutter reference at `t = 0`. The synthetic moving RGB is produced from the real static RGB and its own real depth. Real depth holes are carried through as invalid.

## 3. Fusion modes

1. `none`: the moving RGB is used as if it were aligned with depth.
2. `frame`: the RGB is unwarped by the calibrated `τ_dc` only.
3. `per_row`: the RGB is unwarped by the calibrated `τ_dc + row time`.

Both compensated modes use the *perturbed* calibration (§2), never the true one. An oracle `per_row` with the true parameters is reported once as a ceiling.

## 4. Metrics

- **Masks:** class-agnostic F1@0.5, F1@0.75 and mAP@[.5:.95] against the static GT masks. GT masks are at depth time `t = 0`.
- **3D centroids** (mm): measured against GT, and *motion-only* against the same method's static (`v000`) prediction of the same GT instance. Motion-only counts an instance only where both the static and the moving prediction match that GT at IoU ≥ 0.5, so it equals `|c_moving − c_static|`. Statistics are p50, p95 with the scene-cluster bootstrap UCB95 (B = 2000, seed 0), p99, max and fraction ≤ 3 mm.
- **H1 verdict rule** (fixed before any motion run; `rgbd_lab.stress.metrics.h1_verdict`), applied separately against GT and motion-only:
  - *supported* if, in every moving cell, the uncompensated p95 exceeds 3.0 mm and the `per_row` p95 UCB95 is below 3.0 mm;
  - *falsified* otherwise, listing the cells with no inflation or no restoration.
- **Paired comparisons** between fusion modes use a paired scene-cluster bootstrap on per-instance differences.
- **Regime breakdown:** `isolated` and `cluttered_touching`. `thin_or_low_height` is reported as not estimable (n = 1, R0 finding).
- **Timing:** Rule-1 batch-1 latency on L4 for every candidate and for the unwarp step itself.

## 5. Methods

- **Depth-geometric baseline** (R0 config, unchanged). It reads only global-shutter depth, so it is a motion-immune control.
- **SAM 2.1 Hiera-L, depth-prompted** (R0 Teacher). Masks come from the moving or unwarped RGB, centroids from depth.
- **Edge candidates.** Each exact checkpoint's licence is verified before download:
  - EfficientViT-SAM (L0 / L1), prompted by depth proposals;
  - RF-DETR-Seg Nano / Small (only the Apache-2.0 checkpoints).

  Prompt and score thresholds are tuned on `val_tune` only.

## 6. Exit criteria (Gate R1)

- [x] `motion-stress-v1.lock.json` committed with CPU seed and hash tests before any motion run.
- [x] `artifacts/r1/` speed × mode results with paired bootstrap CIs; H1 stated as supported or falsified against GT and against the static prediction.
- [x] Two or more permissive edge candidates screened on clean and moving `test_eval` with Rule-1 L4 timing.
- [x] `docs/adr/0002-motion-stress-and-compensation.md` selects the R2 student family and distillation targets.
- [x] R1 spend ≤ 80 CCU logged; project Colab sessions stopped.

---

## Decision log
- 2026-12-04 decision (provisional, draft brief rgbd-r1): R1 spec drafted from the roadmap and R0 findings; thin regime reported as not estimable and centroid error measured against both GT and the method's own static prediction (R0 oracle ceiling 3.97 mm p95 against GT). The H1 threshold itself is unchanged.
- 2026-12-04 decision (provisional, draft brief rgbd-r1): `motion-stress-v1.lock.json` frozen (content SHA-256 `443dab06…afab8`, file SHA-256 `e6facf0c…27ed`) before any motion run. It has 9 cells: one static `v000` plus 4 speeds × 2 offsets. It covers `val_tune` (324 frames) and `test_eval` (756 frames); `train_distill` is excluded (R2 draws its own augmentation). All draws come from SHA-256 plus an inverse normal CDF instead of an RNG library, so they re-derive bit-exactly on any platform and in CPU tests.
- 2026-12-04 decision (provisional, draft brief rgbd-r1): The belt lies in each frame's GT support plane, along image +u rotated by a per-frame yaw (uniform ±15°). With the T-LESS tilt of up to 35°, it has a small camera-z component (about 0.06 at 75° elevation). This is physically consistent, because objects move with the plane they sit on.
- 2026-12-04 decision (provisional, draft brief rgbd-r1): No synthetic stereo noise is added (`depth_noise: as_recorded`). The T-LESS depth is a real Primesense measurement that already carries sensor noise and holes, and adding a stereo model on top would double-count. Exposure blur uses adaptive sub-exposure spacing (`blur_max_step_px = 0.5`) instead of a fixed `n_sub`; it is deterministic given the frame's depth.
- 2026-12-04 decision (provisional, draft brief rgbd-r1): The motion-only centroid error is anchored on the GT instance: both the static and the moving prediction must match the same GT at IoU ≥ 0.5. This replaces direct prediction-to-prediction matching. It is well defined for every method without a second matching step, and it cancels both the static segmentation error and the GT-centroid noise floor found in R0.
- 2026-12-04 decision (provisional, draft brief rgbd-r1): The H1 verdict rule is pre-registered in code before any run: in every moving cell, uncompensated p95 > 3.0 mm AND per-row compensated p95 UCB95 < 3.0 mm. It is reported separately against GT and motion-only. Paired mode comparisons use a paired scene-cluster bootstrap on per-instance errors defined in both modes.
- 2026-12-04 finding (provisional, draft brief rgbd-r1): Edge-candidate licences were verified on canonical pages before any download (`benchmarks/PROVENANCE.md`). EfficientViT-SAM L0/L1 weights and code are Apache-2.0; the weights come from SAM distillation on SA-1B, the same origin as the R0 Teacher. All RF-DETR-Seg sizes are Apache-2.0; PML 1.0 covers only some detection sizes and NAS models, which are not used. Exact revisions and file SHA-256s are pinned at first download.
- 2026-12-04 decision (provisional, draft brief rgbd-r1): The sweep runner (`benchmarks/colab/r1_stress.py`) appends one JSON line per frame and resumes after a lost session. The report stage is CPU-only and can run locally from the downloaded lines. Beyond the spec's two methods, it also scores the GT-box SAM 2.1 oracle under motion: decode only, about 15 ms per call on the shared embedding, labelled as an oracle ceiling. This separates prompt misalignment from mask degradation.
- 2026-12-04 decision (owner): The thin/flat regime gap is accepted until the physical-camera tests. No supplementary dataset is added, and `rgbd-eval-v1` stays as frozen. R1–R2 per-regime results cover `isolated` and `cluttered_touching`.
- 2026-12-04 decision (owner): H1 keeps its 3.0 mm target against GT exactly as written. The motion-only error (moving vs. the same method's static prediction of the same GT instance) is the primary H1 measure, and both verdicts are reported.
- 2026-12-04 decision (owner): Plan Brief `rgbd-r1` approved (cap 80 CCU). Provisional work done under the draft was re-checked against the approved text, which was unchanged, and it stands.
- 2026-12-04 decision: Edge screening protocol, fixed before any screening result (`benchmarks/colab/r1_edge.py`).
  - EfficientViT-SAM L0/L1 get the same depth-baseline box + interior-point prompts as the R0 depth-prompted Teacher, so the comparison isolates the mask decoder. They have nothing to tune.
  - RF-DETR-Seg Nano/Small are scored class-agnostically. Their only tuned parameter is the score threshold, swept over 0.05–0.70 in 0.05 steps on static `val_tune` (objective: overall F1@0.5; ties go to the lower threshold).
  - Every candidate runs on static `test_eval` with Rule-1 timing (20 `val_tune` warm-up frames). It also runs on the two corner moving cells, `v150_t16.7` (mildest offset at mid speed) and `v250_t33.3` (worst), under `none` and `per_row`. The full 8-cell × 4-mode matrix stays reserved for the R0 methods. This keeps Phase 3 at about 1–2 CCU.
- 2026-12-04 decision: Candidates run in FP32 with TF32 matmul on CUDA. Quantization belongs to R3.
  - RF-DETR uses the vendor's optimized predictor, `model.inference(compile=True, batch_size=1, dtype=float32)` (cudagraph backend), because the package itself warns that plain `predict` is unoptimized. A zero-shot screen should not penalize a candidate for an unoptimized call path.
  - Timing covers RGB array → masks on the host. For EfficientViT-SAM that is the encoder plus prompt decode; the depth prompts (shared with the depth baseline) are computed outside the timed region.
- 2026-12-04 finding: Pins taken at first download and verified at load: EfficientViT-SAM HF revision `a2f0c592…`, all four file SHA-256s, and the RF-DETR upstream MD5s matched (`benchmarks/PROVENANCE.md`). The upstream `efficientvit` and `rfdetr` dependency lists are much broader than what is needed at import, so on Colab they are installed with `--no-deps`. Only the import-time helpers found by a CPU dry run are added, each with a permissive licence; the job aborts if torch changes.
- 2026-12-04 decision: Phase 3 runs on the same L4 VM, after the sweep's results are packed. One allocation serves both phases; L4 allocation was being refused for over an hour. A Phase 3 failure prints `R1_EDGE_FAILED` without losing sweep evidence.
- 2026-12-04 decision: The brief's warp-artefact risk response ("compare bilinear and nearest sampling on a subset") is implemented as `benchmarks/colab/r1_sampling.py`. It uses 60 `val_tune` frames spread evenly over the split, the depth-prompted SAM 2.1 Teacher, and the two screen cells. It compares `none` with `per_row` under bilinear vs. nearest unwarp resampling, using a paired bootstrap on the motion-only and vs-GT centroid errors. Only the compensation sampling varies; the moving image is always rendered bilinearly with exposure blur, because nearest rendering would also remove the blur and change the physics. It runs on `val_tune` and selects nothing, so it cannot leak into `test_eval`.
- 2026-12-04 deviation: Colab refused L4 allocation ("precondition failed") every 5 minutes from 17:11 to 22:28, while another project's L4 session held the account's only GPU assignment. As the brief requires, timing work waited for L4 instead of moving to A100, and no other project's session was touched. The allocation succeeded at 22:34.
- 2026-12-05 finding: The sweep, report, sampling check and edge screen all ran in one L4 session (`rgbd-r1-gpu`, 22:34–00:33, `JOB_OK`). The session was then stopped and `Active assignments: 0` verified. The balance went from 110.29 to 101.02 units, a delta of 9.27. Rate × time gives ≈ 5.4 units, so 9.27 is logged as the R1 upper bound. Evidence: `artifacts/r1/`; raw sweep (72 MB, SHA-256 `ce5b193f…`) kept in `/data/rgbd-motion-distill-lab/r1/`.
- 2026-12-05 finding: Platform parity holds. On L4 the static Teacher reproduces its R0 A100 result exactly: F1@0.5 0.7446, centroid p95 25.02 mm.
- 2026-12-05 finding: H1 is falsified under the pre-registered rule on both measures.
  - Motion-only: `per_row` p95 UCB95 is ≤ 1.06 mm in all 8 cells for the Teacher (≤ 0.68 mm for the oracle). The rule fails only at 100 mm/s with a 16.7 ms offset, where uncompensated p95 is 2.13 mm (UCB95 2.27 mm) and so never exceeds 3 mm.
  - Against GT: the static floor is already above 3 mm (Teacher 25.0 mm, oracle 3.96 mm), so no cell can be restored below it.
  - The rule is not changed; see ADR-0002 §2.
- 2026-12-05 finding: `frame` compensation (3.4 ms) keeps motion-only p95 UCB95 ≤ 1.75 mm in every cell. `per_row` costs 16.1 ms p50 in PyTorch and misses 10 ms on 54% of frames; it is the R3 kernel target.
- 2026-12-05 finding: The warp-sampling check (`val_tune`, 60 frames) shows nearest − bilinear motion-only p95 of +0.14 mm [−0.17, 0.43] and +0.04 mm [−0.10, 0.28], with identical F1. Bilinear stays.
- 2026-12-05 finding: Zero-shot screen on `test_eval`:
  - EfficientViT-SAM L0 reaches F1 0.739 at 31.1 ms p50 (L1: 0.737, 36.1 ms); it inherits the depth-prompt ceiling.
  - RF-DETR-Seg Nano/Small reach F1 0.393/0.420 at 7.8/8.5 ms p50, with the threshold 0.15 chosen on `val_tune`.
  - Each candidate was scored once; nothing was re-run.
- 2026-12-05 decision: ADR-0002 names the R2 student family as RF-DETR-Seg, primary size Nano, with a pre-written rule for switching to Small. Input is RGB + height-above-plane with a zero-initialised fourth channel. Distillation targets are SAM 2.1 AMG + depth-filter masks, confirmed on `val_tune`, plus a GT-supervised reference. There is no centroid head.
