# Spec R2 — Teacher → RF-DETR-Seg Distillation and the Static vs. Motion-Aware A/B

**Status:** Done (2026-12-06). Plan Brief `rgbd-r2` approved by the owner on 2026-12-05 (cap 120 Colab units); spend ≈ 101.3 units. Decision: [`docs/adr/0003-distillation-and-motion-training.md`](../adr/0003-distillation-and-motion-training.md).
**Parent:** [`docs/IMPLEMENTATION_PLAN.md`](../IMPLEMENTATION_PLAN.md) Gate `R2` (hypotheses `H2`, `H3`); decision [`docs/adr/0002-motion-stress-and-compensation.md`](../adr/0002-motion-stress-and-compensation.md).
**Frozen inputs:** `benchmarks/frozen/rgbd-eval-v1.lock.json`, `benchmarks/frozen/motion-stress-v1.lock.json`, physics in `src/rgbd_lab/physics/`, evaluator in `src/rgbd_lab/eval/`, R0/R1 evidence in `artifacts/r0/` and `artifacts/r1/`.

## 1. Questions

- **H2.** Does a distilled RGB-D student close the clutter gap of the depth baseline (F1 on touching parts 0.665) at edge speed?
- **H3.** Does training on simulated conveyor motion beat clean training when the belt moves?
  - Both students are scored with no correction (`none`) and with `per_row` correction, in every frozen R1 cell.
  - R1 showed that `per_row` alone already brings motion-only p95 to ≤ 1.06 mm. H3 is therefore judged mainly under `none`, and reported under both modes.

## 2. Student (ADR-0002)

- **Model.** RF-DETR-Seg Nano (`rf-detr-seg-n-ft.pth`, Apache-2.0, pinned SHA-256), with one class, `part`.
- **Resolution.** The default 312 px, so latency stays comparable with the R1 screen.
- **Input.** 4 channels: RGB plus height above the support plane.
  - **Height channel.** It is computed from the global-shutter depth and the R0 depth-baseline RANSAC plane, with the same config chosen on `val_tune` in R0. Encoding: 0.5 mm per level, clipped to [0, 127.5] mm, stored as uint8. Invalid depth and points below the plane map to 0.
  - **Container.** The four channels are stored as an RGBA PNG, which RF-DETR reads natively when `num_channels=4`.
  - **Stem.** The pretrained 3-channel stem is widened to 4 input channels before training: the RGB filters are copied unchanged and the new filter is all zeros. The prepared checkpoint is loaded as `pretrain_weights`, and RF-DETR loads an already-widened stem as is. At step 0 the student therefore computes exactly what the pretrained RGB model computes.
- **Size switch (fixed before training).** Small replaces Nano for both arms only if Nano's `student_static` scores below the depth baseline's `val_tune` F1@0.5 after training. The test uses the clean `val_tune` frames and is logged before any `test_eval` scoring.

## 3. Labels (Phase 1)

- **Candidate Teachers.** Both are SAM 2.1 Hiera-L, as pinned in R0.
  1. `sam2_amg_depth_filter`: the default; R0 `test_eval` F1 0.878.
  2. `sam2_depth_prompted`: R0 F1 0.745.
- **Selection rule (fixed now).** Both Teachers are run on clean `val_tune` and scored against GT with the R0 evaluator. Candidate 1 is used unless its `val_tune` F1@0.5 is lower than candidate 2's. `test_eval` is never read for this.
- **Labelling.** The chosen Teacher labels all 5,040 `train_distill` frames, clean and static. Masks are stored as COCO uncompressed RLE, with Teacher scores, outside git (`/data/rgbd-motion-distill-lab/r2/labels/`). A committed manifest records the SHA-256 of each per-scene file and of the whole set.
- **GT reference.** The dataset's own visible masks (`mask_visib`) on the same frames, with no regime or visibility filtering beyond the R0 loader's.
- **Mask timing.** Labels are defined on the depth grid at depth time. Under motion they stay where they are: the student must output masks aligned with depth, because that is what makes the 3D centroid right.

## 4. Training data for the two arms

Each arm gets K = 4 samples per `train_distill` frame (20,160 samples). Both arms see the same frames, labels, epochs, schedule, seed and depth augmentation, and differ only in motion.

| Arm | Samples per frame | RGB | Height channel |
|---|---|---|---|
| `student_static` | 4 | clean RGB | from depth with the draw's depth noise/dropout |
| `student_motion_aware` | 4 | draw-dependent RGB (below) | from depth with the draw's depth noise/dropout |
| `student_gt_ref` | 4 | as `student_static` | as `student_static`, trained on GT masks |

- **Motion draws (`student_motion_aware`).** Draw `k` of a frame uses the seed `sha256("rgbd-r2-train|{eval_sha}|{scene}|{im_id}|{k}")`. This namespace is disjoint from the frozen stress seeds, which are `sha256("{eval_sha}|{scene}|{im_id}|{cell}")` and exist only for `val_tune`/`test_eval`. A test checks that the two never collide.
  - Speed: 0 with probability 0.2, otherwise U[50, 250] mm/s.
  - Offset `τ_dc` ~ U[0, 33.3] ms; readout `T_ro` ~ U[20, 30] ms; exposure ~ U[2, 8] ms.
  - Belt yaw ~ U[−15°, 15°] in the support plane.
  - With probability 0.5 the moving RGB is `per_row`-corrected using an estimate perturbed by σ_τ = 1 ms, σ_Tro = 0.5 ms and σ_v = 2%; otherwise it is left raw.
- **Depth augmentation (both arms, identical draws).** Stereo disparity noise and dropout at depth edges are drawn from the same seed. The nominal sensor is a 50 mm baseline with 0.1 px disparity σ, and dropout applies at depth jumps > 10 mm. Noise scale ~ U[0, 1] × nominal; dropout probability ~ U[0, 0.3]. The constants are in `rgbd_lab.distill.draws.DrawConfig`.
- **Rendering.** The datasets are pre-rendered once, so the vendor trainer and its loader stay unchanged. Each arm's COCO JSON lists its own files.

## 5. Training and checkpoint selection (fixed before training)

- **Trainer.** The vendor trainer: `RFDETRSegNano(num_channels=4, pretrain_weights=<widened>).train(...)`, run on `colab_a100_sm80`.
- **Shared settings.** Epochs, learning rate, batch size and the vendor's photometric augmentation are identical across arms, with seed 0. Values are fixed in `benchmarks/colab/r2_train.py` before the first run and logged.
- **Validation set.** The same for all arms: clean `val_tune` (324 frames) plus one fixed motion draw per frame, labelled with GT masks. The draw is seeded in a third namespace, `rgbd-r2-val`, and is never corrected.
- **Selection.** The vendor's best-on-validation checkpoint (mask mAP), the same rule for every arm. The training curves and the selected epoch are committed in `artifacts/r2/`.

## 6. One-time `test_eval` scoring (Phase 3)

- Frozen checkpoints are scored once, with the R1 machinery:
  - every `motion-stress-v1` cell;
  - modes `none` and `per_row` (plus `frame` for the chosen student);
  - motion-only and vs-GT centroids;
  - per-regime F1.
- **Comparisons.** The depth baseline and the Teacher are paired against the students using the committed R1 per-frame sweep, not a re-run. Paired scene-cluster bootstrap CIs cover:
  - `student_motion_aware − student_static`;
  - `student − depth_geometric`;
  - `student − Teacher`.
- **Latency.** Rule-1 batch-1 latency on `colab_l4_sm89`.
- **Thresholds.** Each arm's score threshold is chosen on the validation set: overall F1@0.5, grid 0.05–0.90, ties to the lower value. The checkpoints are then frozen by SHA-256 in `val_students.json`. `benchmarks/colab/r2_eval.py --stage sweep` refuses to score `test_eval` for any other set of checkpoints (`test_eval_marker.json`).
- **Verdict rules, fixed 2026-12-05 before any student is trained** (`src/rgbd_lab/distill/scoring.py`):
  - **H2.** Judged on `student_static` in the static `test_eval` cell against the depth baseline. It is supported only if all three hold:
    1. the touching-part F1@0.5 gain has a paired scene-bootstrap CI95 low > 0;
    2. the student's isolated − touching F1 gap is at most half of the depth baseline's;
    3. the paired vs-GT centroid p95 difference has CI95 high < 1 mm.

    The 3 mm absolute budget is reported but is not part of the verdict, because R1 showed the GT floor is above it for every method.
  - **H3.** `student_motion_aware − student_static` under mode `none`, pooled over the six cells at 150–250 mm/s. It is supported only if the paired F1@0.5 difference has CI95 low > 0 *and* the paired vs-GT centroid p95 difference has CI95 high < 0. The same test under `per_row` is reported as a secondary result.
- **Verdicts.** H2 and H3 are stated as supported or falsified by these rules.

## 7. Budget estimate (Colab units)

| Step | Platform | Estimate |
|---|---|---|
| Teacher `val_tune` check + 5,040-frame AMG labelling | A100 | 15–25 |
| Dataset rendering (3 arms × 20,160 samples) | A100 (same VM) | 3–5 |
| Three training runs (Nano) | A100 | 30–45 |
| One-time `test_eval` scoring + timing | L4 | 5–8 |
| **Total** | | **55–85** (cap 120) |

## 8. Exit criteria (Gate R2)

- [x] Teacher labels for `train_distill` with a committed SHA-256 manifest; Teacher choice and its `val_tune` agreement with GT reported.
- [x] `student_static`, `student_motion_aware` and `student_gt_ref` trained with identical settings; curves and selection committed.
- [x] One-time `test_eval` scoring with paired CIs; H2 and H3 stated; L4 latency recorded.
- [x] `docs/adr/0003-distillation-and-motion-training.md`; CPU gates pass; spend ≤ 120 units; sessions stopped.

## Decision log

- 2026-12-05 decision (provisional, draft brief rgbd-r2): The student's fourth channel uses a zero-initialised widened stem checkpoint, not RF-DETR's own `adapt_input_channels`. The vendor version tiles the RGB filters and rescales them by 3/4, which would change the pretrained RGB response at step 0.
- 2026-12-05 decision (provisional, draft brief rgbd-r2): Depth noise and dropout augmentation is identical in all arms, so the A/B isolates motion. Labels stay at depth time under motion.
- 2026-12-05 decision (provisional, draft brief rgbd-r2): Building blocks are in `src/rgbd_lab/distill/` with CPU tests in `tests/test_distill.py`. They cover hash-derived sample seeds, whose disjointness from the frozen stress seeds is tested over all 20,160 training and 324 validation samples; motion and depth draws; RGB + height rendering; COCO uncompressed RLE; and the zero-initialised stem, whose output is tested equal to the RGB stem. The stereo parameters had no earlier default in the repository, so nominal values were chosen here.
- 2026-12-05 decision (provisional, draft brief rgbd-r2): Datasets are pre-rendered instead of augmented on the fly, so the vendor trainer and loader are used unchanged. K = 4 samples per frame for every arm, which keeps the step budget matched.
- 2026-12-05 decision (provisional, draft brief rgbd-r2): Dataset layout, in `src/rgbd_lab/distill/dataset.py`:
  - one shared `valid/` folder that every arm links to;
  - `student_gt_ref` reuses the `student_static` images through symlinks, because its draws are the same, so only the annotations differ;
  - the vendor trainer requires a `test/` folder, so it is a link to `valid/`. `test_eval` is never rendered in R2 Phase 1–2.
- 2026-12-05 decision (provisional, draft brief rgbd-r2): The validation motion draw always moves (`p_static` = 0) and is never compensated. Validation therefore holds the harder condition, and it is the same for every arm.
- 2026-12-05 decision (provisional, draft brief rgbd-r2): GT instances below the lockfile's visibility rule (`visib_fract` < 0.1, the R0 `valid` flag) are COCO `iscrowd` ignore regions, in validation and in `student_gt_ref` training. This keeps the R0 evaluator's semantics. Teacher labels have no visibility information, so all of them are instances.
- 2026-12-05 finding: CPU check with the real pinned Nano checkpoint (`a44613a4…`). After widening the stem with zeros and loading it with `num_channels=4`, the model gives the same 3 detections as the 3-channel model on a real `val_tune` RGBA frame: box difference 0.0 px, masks identical. RF-DETR normalises the extra channel with the cycled ImageNet R statistics (mean 0.485, std 0.229).
- 2026-12-05 finding: CPU dry run of `benchmarks/colab/r2_data.py --stage build` on 6 local `val_tune` frames: 12 images, 36 instances, about 0.4 s per image on the CPU, platform recorded as `cpu_reference`. Overlays checked by eye: GT masks sit on the parts and the height channel shows them. The Teacher stages need SAM 2 on the VM; they reuse the R0 Teacher code unchanged.
- 2026-12-05 decision (provisional, draft brief rgbd-r2): The shared training settings are fixed in `benchmarks/colab/r2_train.py` (`TRAIN`):
  - 12 epochs, batch 16, lr 1e-4 (encoder 1.5e-4), weight decay 1e-4, seed 0, EMA on;
  - the vendor's default augmentation (horizontal flip and multi-scale resize, geometric only, so all 4 channels move together);
  - `run_test` off, no early stopping.

  12 epochs over 20,160 samples is about 15k steps per arm. If the first arm's first epoch projects the three arms past the 45-unit Phase 2 estimate, the run stops and asks. Epochs are never changed per arm.
- 2026-12-05 finding: CPU smoke test of the vendor trainer on 8 synthetic RGBA images, with the training extras installed outside the project environment (`/data/rgbd-motion-distill-lab/train-site`, `uv.lock` unchanged):
  - The pipeline works end to end: 4-channel PNG, RLE masks, an `iscrowd` region, best-checkpoint selection, and `metrics.csv`. The height filter receives gradient.
  - With EMA on, the vendor scores only the EMA weights; the regular-weight columns repeat the EMA values. The summary therefore reads the selected checkpoint's own `global_step` and `best_total_source` rather than re-deriving the choice.
- 2026-12-05 decision (provisional, draft brief rgbd-r2): The H2 and H3 rules above were fixed in code and tests before any training, the same way H1 was in R1. H2 is judged on `student_static`, because H2 concerns clutter rather than motion. Pairing against the depth baseline and the depth-prompted Teacher reuses the R1 per-frame sweep (`/data/rgbd-motion-distill-lab/r1/r1_sweep.jsonl`, checked against its committed SHA-256), so the baselines are not re-scored. The AMG Teacher has only R0 static aggregates and is compared unpaired.
- 2026-12-05 decision (provisional, draft brief rgbd-r2): In the stress sweep, the student's height channel comes from the recorded global-shutter depth, the same depth R1 used for synthesis and correction. Mode `frame` is scored for every arm; it costs about a third more inference and saves choosing a "chosen" student before scoring.
- 2026-12-05 finding: CPU dry runs of `r2_eval.py` `val`, `sweep` and `report`, on 6 and 2 local `val_tune` frames, with the zero-initialised pretrained Nano standing in for a trained student. `test_eval` was not read. Every stage ran end to end, with the platform recorded as `cpu_reference`. The stand-in's clean F1 on the 6 frames was 0.82 at threshold 0.30. Two identical checkpoints give an A/B difference of exactly 0 and H3 "falsified", which is the expected result.
- 2026-12-05 decision (provisional, draft brief rgbd-r2): Colab jobs.
  - `benchmarks/colab/r2_a100_job.sh` runs Phases 1–2 on one A100 VM: Teacher check, labels, datasets, the three training runs and the `val_tune` freeze. Only `train_distill` and `val_tune` scenes are fetched to that VM. Every step resumes.
  - `benchmarks/colab/r2_l4_job.sh` runs the one-time `test_eval` sweep on an L4.
  - `r2_install.sh` installs RF-DETR at the R1-pinned commit, plus the licence-checked training extras, with no dependencies, and fails if Colab's torch changes.
  - `r2_train.py` has a watchdog: if the first epoch projects an arm past 1.5 h (about 14 units on an A100), it stops with exit 4 and `BUDGET_STOP.json`. CPU-tested.
  - A Small size-rule result stops the job with exit 3 before any `test_eval` work, because Small training needs extra units.
- 2026-12-05 decision: Brief `rgbd-r2` approved unchanged; the provisional decisions above stand.
- 2026-12-05 finding: Teacher choice on `val_tune` (324 frames, `colab_a100_sm80`): `sam2_depth_prompted` F1@0.5 0.8228 vs. `sam2_amg_depth_filter` 0.8102, so by the pre-fixed rule the depth-prompted Teacher labels `train_distill`. This reverses the R0 `test_eval` ordering (AMG 0.878 vs. prompted 0.745); `test_eval` cannot inform the choice, so the rule stands, and the `student_gt_ref` arm measures what the label source costs.
- 2026-12-05 finding: The first-epoch budget stop fired on `student_static` (A100): 661.5 s to the first validation row (setup included) projects 12 epochs to 2.2 h, above the 1.5 h per-arm limit. Spend to that point 21.83 units (balance 101.02 → 79.19): labels 11 min, dataset rendering 1.7 h (≈ 0.47 s per training frame, slower than estimated). After one epoch the EMA weights already reached validation mask mAP@50:95 0.709 (box F1 0.91).
- 2026-12-05 decision (owner): keep 12 epochs for every arm as fixed. The watchdog limit is raised to 2.5 h per arm (`TRAIN_BUDGET_H`), still a guard against a runaway; the projected R2 total is about 90 units, under the 120 cap. `student_static` restarts from scratch, so all three arms train with identical settings.
- 2026-12-05 finding: While the owner was being asked about the budget stop, Colab reclaimed the idle A100 (about 20 min after the job ended; balance 79.19 → 76.01, total R2 spend 25.01 units), so the rendered datasets were lost. The labels, their manifest, the Teacher choice and the dataset manifest had already been saved locally (`/data/rgbd-motion-distill-lab/r2/results/`).
- 2026-12-05 decision: The rerun reuses the saved labels after a per-file SHA-256 check against `label_manifest.json` (`REUSED_LABELS`), so the Teacher choice and labelling are not repeated. PNG encoding in `SplitWriter` now runs on 8 threads with bounded look-ahead (files are byte-identical to the serial write; 49 → 8 ms per image on the workstation CPU). Each arm's checkpoint, run metadata and curves are packed and saved locally right after it trains, so a lost VM costs at most one arm. Launches end with downloading the results and stopping the VM rather than leaving it idle.
- 2026-12-05 decision (owner): rerun the A100 job now with 12 epochs; the owner tops up the Colab balance during the run (rerun ≈ 70 units on A100 + 5–8 on L4 vs. balance 76.0; R2 total stays under the 120 cap). The L4 test run waits for the top-up.
- 2026-12-05 finding: The rerun's streaming `colab exec` lost its connection while starting the job; the job never ran and the A100 sat idle for about 10 minutes. From here the job runs detached on the VM (`vm_shell.py`, `VM_DETACH=1`), and a reconnectable follower (`benchmarks/colab/vm_tail.py`, offset markers every 20 s) keeps the kernel busy and streams the log. A lost follower is restarted from its last offset; the job keeps running.
- 2026-12-05 finding: The owner topped up the Colab balance during the rerun (19:07: 160.43 units). The rerun rendered the datasets in 60 min instead of 101 min; the annotation SHA-256 of every split matches the first build exactly, so both runs produced the same training data. The first epoch of `student_static` again took 662 s (projection 2.2 h per arm, under the 2.5 h limit).
- 2026-12-05 finding: `student_static` trained 12 epochs in 2.0 h (A100). Validation mask mAP@50:95 (EMA) peaks at epoch 2 (0.7035; box F1 0.901) and then drifts to 0.68–0.69, while the validation loss rises from 7.43 to 8.44 and the training loss falls from 1.68 to 1.03: the student overfits the 10 training scenes and the Teacher's label style after about two epochs. The pre-fixed best-on-validation rule selects epoch 2 (consistent with the curve's arg-max).
- 2026-12-05 finding: `student_motion_aware` trained 12 epochs in 2.0 h (A100). Validation mask mAP@50:95 (EMA) peaks at epoch 5 (0.7584; box F1 0.902) and stays at 0.74–0.76; the validation loss bottoms at 6.53 (vs. 7.43 for `student_static`). On the shared validation set (half uncompensated motion) it is ahead of `student_static` (0.7035); this is a validation observation, not the H3 test.
- 2026-12-06 finding: `student_gt_ref` (GT labels, clean images) trained 12 epochs in 1.95 h. Validation mask mAP@50:95 (EMA) rises steadily to 0.795 at epoch 7 (box F1 0.9996) without the late drift seen in the Teacher-labelled arms; the gap to `student_static` (0.70) and `student_motion_aware` (0.76) on validation is the cost of learning from depth-prompted Teacher labels rather than ground truth.
- 2026-12-06 decision: `val_tune` freeze (`val_students.json`). Thresholds chosen by the fixed rule: `student_static` 0.40, `student_motion_aware` 0.45, `student_gt_ref` 0.70. Size rule: Nano clean `val_tune` F1@0.5 0.905 ≥ depth-geometric 0.803, so Nano stays (no switch to Small). Frozen checkpoint SHA-256: static `3e34b5fa…`, motion_aware `c11740bc…`, gt_ref `b8c62217…`. Validation observation (not a verdict): clean F1 0.905 / 0.898 / 0.999 and centroid p95 3.54 / 3.54 / 2.36 mm; with one uncorrected motion draw the centroid p95 is 6.11 (static) vs. 4.11 mm (motion_aware) at equal F1. The thin regime is empty on `val_tune` as in R0 (F1 0.000 = no instances).
- 2026-12-06 finding: A100 rerun job finished cleanly at 01:07 (JOB_OK); the VM was stopped at 01:09 with no active sessions. Balance 102.09 units. R2 spend so far ≈ 98.9 units: first attempt 25.01, rerun ≈ 73.9 (74.81 at launch + the owner's top-up − 102.09; the top-up is inferred as 100 units from the steady 9.59/h rate). About 21 units remain under the 120 cap for the L4 `test_eval` run. At 01:10 Colab answered "Service Unavailable" for L4; the launcher retries every 5 min (no session is held while waiting).
- 2026-12-06 finding: The L4 VM (asia-southeast1) refused every upload of 100 MB or more (HTTP 500, five tries per file), while 56 MB and smaller went through. The frozen checkpoint archive (370 MB) was split into 40 MB parts, uploaded, reassembled on the VM and checked: SHA-256 `c5a50bec…` equals the local archive, so the VM holds exactly the frozen checkpoints (the sweep re-checks each checkpoint hash against `val_students.json`). The launcher was stopped before the VM setup and restarted with the upload skipped; no job had started.
- 2026-12-06 decision: The one-time `test_eval` sweep ran on `colab_l4_sm89` (session `rgbd-r2-l4`, 01:30–02:25, 2.37 units: 102.09 → 99.72) at commit `9e9dcc5` with the frozen checkpoints; `test_eval_marker.json` records their hashes. 756 frames × (static + 8 cells × 3 modes) × 3 arms, 20 `val_tune` warm-up frames. The report stage ran on CPU against the hash-checked R1 per-frame record. R2 total spend ≈ 101.3 units (cap 120). No session is active.
- 2026-12-06 finding: **H2 supported** under the pre-registered rule. `student_static` vs. the depth baseline on static `test_eval`: touching F1@0.5 0.851 vs. 0.665 (+0.186, CI [0.059, 0.347]); isolated − touching gap 0.093 vs. 0.239; centroid p95 vs. GT 16.68 mm, paired difference −4.72 mm (CI [−18.03, −0.70]) on instances both methods match. The plan's wording "while preserving ≤ 3.0 mm centroid p95" is **missed**: no Teacher-labelled student is under 3 mm against GT (p95 16.7–18.1 mm, UCB95 22.9–24.0); the GT-labelled reference reaches 4.52 mm (UCB95 15.8).
- 2026-12-06 finding: **H3 falsified** under the pre-registered rule (mode `none`, pooled 150–250 mm/s): `student_motion_aware` − `student_static` F1 +0.027 (CI [0.012, 0.040], passes) but centroid p95 vs. GT +0.83 mm (CI [−6.30, 2.50], does not pass). The vs-GT tail is set by the Teacher-label error, which hides the motion effect. Secondary, not part of the verdict: without correction the motion-aware student's motion-only p95 is 0.95–3.45 mm vs. 2.37–13.50 mm for `student_static` across the eight cells, so it learned to keep its masks on the depth support; with per-row correction both are ≤ 1.26 mm (UCB95). On static frames the motion-aware student has higher F1 (+0.021, CI [0.005, 0.037]) and a slightly worse centroid p95 (+1.67 mm, CI [0.01, 6.79]).
- 2026-12-06 finding: Both Teacher-labelled students beat their own Teacher (`sam2_depth_prompted`, R1) on static `test_eval`: F1 +0.120 / +0.141 and touching F1 +0.147 / +0.170, all CIs above 0, and centroid p95 −6.4 / −5.4 mm. The proposal-free student is not held to the Teacher's depth-proposal ceiling. The GT-labelled reference is far ahead (F1 0.963, touching 0.971, centroid p95 4.52 mm): label quality, not the student, is now the main limit.
- 2026-12-06 finding: `val_tune` → `test_eval` generalisation gap. `student_static` F1 0.905 → 0.864 and centroid p95 3.54 → 16.68 mm; the share of instances ≤ 3 mm is 0.83 on test. The Teacher drops similarly (0.823 → 0.744), so the test scenes are harder, and the 10 training scenes are a narrow set (brief risk 3).
- 2026-12-06 finding: Student latency on L4 (batch 1, FP32, vendor compiled predictor, Rule 1, 18,900 timed calls each): p50 7.6–7.7 ms, p95 9.0–9.1 ms, p99 10.7–10.8 ms, 0% misses of 33.3 ms, 3.6–3.7% misses of 10 ms; peak VRAM 0.53 GiB. One 211 ms outlier (`student_static` max). The height channel is computed on the VM's CPU: p50 12.0 ms, 70% over 10 ms. It joins the per-row unwarp as an R3 target.
