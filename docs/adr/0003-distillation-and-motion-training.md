# ADR-0003: Distillation, motion training and the R3 checkpoint (Gate R2)

- **Status:** accepted (2026-12-06)
- **Context gate:** `R2`. Spec: [`docs/specs/r2-distillation-and-motion-training.md`](../specs/r2-distillation-and-motion-training.md).
  Evidence: [`artifacts/r2/`](../../artifacts/r2/README.md); generated tables:
  [`artifacts/summary/r2_distill.md`](../../artifacts/summary/r2_distill.md).

`test_eval` numbers come from the one-time scoring on `colab_l4_sm89` (7 scenes, 756
frames, the frozen `motion-stress-v1` cells). `val_tune` numbers come from the A100 freeze.
CIs are paired, scene-cluster bootstrap 95% intervals.

## 1. What was trained

- **Student.** RF-DETR-Seg Nano (Apache-2.0), single class, 312 px, RGB plus a
  height-above-plane channel whose input weights start at zero (ADR-0002 §6).
- **Teacher labels.** The pre-set rule compared both SAM 2.1 Teachers on `val_tune`. The
  depth-prompted Teacher scored F1@0.5 0.823, the automatic-mask Teacher 0.810, so the
  depth-prompted one labelled `train_distill`: 5,040 frames, 39,494 instances. This reverses
  ADR-0002's default, as the rule allowed.
- **Three arms, identical settings.** 12 epochs, batch 16, seed 0, vendor learning rates,
  EMA, best checkpoint by validation mask mAP. Four rendered images per frame, so 20,160
  per arm. One shared validation set: each `val_tune` frame clean and with one uncorrected
  motion draw.
  - `student_static`: Teacher labels, clean images.
  - `student_motion_aware`: Teacher labels, with simulated motion. Random speed 0–250 mm/s,
    offset, readout, blur, timing error and depth noise; half the moving images per-row
    corrected.
  - `student_gt_ref`: the dataset's own masks, clean images. This is the supervision
    reference.
- **Selection.** Both Teacher-labelled arms peak early and then drift down on validation:
  - `student_static` at epoch 2, mAP 0.704;
  - `student_motion_aware` at epoch 5, mAP 0.758;
  - `student_gt_ref` at epoch 7, mAP 0.795, without the drift.

  The pre-set rule picks the peak in each case.
- **Freeze on `val_tune`.** The score thresholds are 0.40, 0.45 and 0.70. The size rule keeps
  Nano: clean F1 0.905 against the depth baseline's 0.803.

## 2. H2: supported

H2 is judged on `student_static` against the depth baseline, on static frames.

| Check (pre-registered) | Result | Passes |
|---|---|---|
| Touching-part F1 gain, CI above 0 | 0.851 vs. 0.665; +0.186 [0.059, 0.347] | yes |
| Isolated − touching gap ≤ ½ of depth's | 0.093 vs. 0.239 | yes |
| Centroid p95 vs GT not worse by ≥ 1 mm | −4.72 mm [−18.03, −0.70] | yes |

**Caveat.** The plan's wording of H2 also asks for "≤ 3.0 mm centroid p95". That target is
**missed**:

- the Teacher-labelled students reach 16.7–18.1 mm against GT (UCB95 22.9–24.0);
- the GT-labelled reference reaches 4.52 mm (UCB95 15.8);
- the share of instances within 3 mm is 0.83 (`student_static`) and 0.91 (`student_gt_ref`).

The thin/flat half of H2 remains untestable on T-LESS (accepted gap).

## 3. H3: falsified

H3 compares `student_motion_aware` − `student_static` with no correction, pooled over the
150–250 mm/s cells.

| Mode | F1 diff [CI] | Centroid p95 vs GT diff mm [CI] | Both better |
|---|---|---|---|
| `none` (verdict) | +0.027 [0.012, 0.040] | +0.83 [−6.30, 2.50] | no |
| `per_row` (secondary) | +0.020 [−0.000, 0.044] | +2.03 [−0.02, 8.85] | no |

The F1 gain is real. The centroid error against GT does not improve, because the
Teacher-label error dominates its tail. What motion training does change is how far the
masks move under motion (motion-only error, secondary, not part of the verdict):

- **Without correction**, motion-only p95 is 0.95–3.45 mm for `student_motion_aware` against
  2.37–13.50 mm for `student_static` across the eight cells. The worst cell is 250 mm/s with
  a 33.3 ms offset.
- **With per-row correction**, both are ≤ 1.26 mm (UCB95).
- **On static frames**, the motion-aware student has higher F1 (+0.021 [0.005, 0.037]) and a
  slightly worse centroid p95 (+1.67 mm [0.01, 6.79]).

## 4. Other findings

1. **The students beat their Teacher.** On static `test_eval`, against `sam2_depth_prompted`:

   | Student | F1 | Touching F1 | Centroid p95 |
   |---|---|---|---|
   | `student_static` | +0.120 | +0.147 | −6.4 mm |
   | `student_motion_aware` | +0.141 | +0.170 | −5.4 mm |

   Every F1 CI is above 0. A proposal-free student is not held to the depth-proposal
   ceiling that limits every prompted method (ADR-0002 §4.1).
2. **Label quality is now the main limit.** The GT-labelled reference scores F1 0.963,
   touching F1 0.971 and centroid p95 4.52 mm, against 0.864 / 0.851 / 16.7 mm for
   `student_static`. Same student, same recipe; only the labels differ.
3. **Generalisation gap from `val_tune` to `test_eval`.** For `student_static`, F1 drops from
   0.905 to 0.864 and centroid p95 rises from 3.54 to 16.7 mm. The Teacher drops similarly,
   from 0.823 to 0.744. The test scenes are harder, and ten training scenes are a narrow set.
4. **Latency on L4.** Batch 1, FP32, vendor compiled predictor, Rule 1:

   | Segment | p50 | p95 | p99 | Misses of 10 ms | Note |
   |---|---|---|---|---|---|
   | Student `predict` | 7.6–7.7 ms | 9.0–9.1 ms | 10.7–10.8 ms | 3.7% | 0% misses of 33.3 ms; peak VRAM 0.53 GiB |
   | Height channel | 12.0 ms | — | — | 70% | computed on the VM's CPU |

## 5. Decision: the R3 checkpoint

**R3 optimises `student_motion_aware` (`c11740bc…`, threshold 0.45).**

**Why.**

- **On `val_tune`, the only split allowed for selection,** it matches the clean student's
  F1: 0.898 vs. 0.905. With one uncorrected motion draw, its centroid p95 is 4.11 mm against
  6.11 mm.
- **The one-time test confirms the direction.**
  - Its F1 is higher in the static cell and in every uncorrected moving cell, with the CI
    above 0 in each.
  - Its uncorrected motion-only error stays ≤ 3.45 mm p95, against up to 13.5 mm.

  That matters on the edge, where the timing estimate can be missing or wrong. It is the
  case the per-row correction cannot cover.
- **It costs nothing extra at inference.** Same architecture, same input, same latency.

**What is not claimed.** H3 is falsified as pre-registered. Motion training is **not**
shown to improve centroid accuracy against GT, and on static frames it costs about 1.7 mm of
centroid p95 (CI just above 0). Per-row correction stays in the pipeline (ADR-0002 §3).

**Not chosen.**

- `student_static` remains the A/B control.
- `student_gt_ref` is the strongest model, but it learned from the dataset's own masks.
  A real conveyor has none of those, so the deployable path is Teacher labels. It stays as
  the reference that shows the label ceiling. It is the alternative if accuracy on this
  benchmark matters more than the distillation path.

## 6. Consequences for R3

- **Accuracy baseline.** R3 measures quantisation and kernel changes as drift from this
  checkpoint's FP32/BF16 results on `test_eval`, under the same frozen seeds.
- **First R3 targets.** Profile first, but the R2 timings already point to two:
  - the height channel: 12 ms on the CPU, to be moved to the GPU and fused with the
    `per_row` unwarp (16.1 ms in R1) and normalisation into the planned Triton kernel;
  - the predictor tail: p99 10.7 ms at FP32.
- **Better labels come before more training.** The largest accuracy gain left is in label
  quality, not in the student. That is a decision for a later gate and is out of R3's scope.
