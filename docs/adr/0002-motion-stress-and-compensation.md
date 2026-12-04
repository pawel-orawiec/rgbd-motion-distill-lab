# ADR-0002: Motion stress, compensation and the R2 student (Gate R1)

- **Status:** accepted (2026-12-05), with the R2 plan brief to be approved by the owner
- **Context gate:** `R1`. Spec: [`docs/specs/r1-motion-stress-and-compensation.md`](../specs/r1-motion-stress-and-compensation.md).
  Evidence: [`artifacts/r1/`](../../artifacts/r1/README.md); generated tables:
  [`artifacts/summary/r1_stress.md`](../../artifacts/summary/r1_stress.md).

All numbers are from `test_eval` (7 scenes, 756 frames) on `colab_l4_sm89`, except where
`val_tune` is named. Centroid p95 upper bounds (UCB95) are scene-cluster bootstrap bounds.

## 1. Stress matrix (`benchmarks/frozen/motion-stress-v1.lock.json`)

**Decision.** The matrix stays as frozen before any run: 0, 100, 150, 200 and 250 mm/s ×
colour/depth offsets of 16.7 and 33.3 ms, 25 ms readout, 5 ms exposure blur, stereo depth
noise and a 1 ms timing-calibration error, with per-frame seeds. The `test_eval` seeds are
used only for evaluation. R2's motion training draws its own random parameters.

## 2. H1 verdict

H1 is **falsified** under the rule fixed before the run: in every moving cell, `none` p95
must be > 3 mm *and* `per_row` p95 UCB95 must be < 3 mm.

- **Motion-only, the primary measure.** This compares the same method's moving and static
  prediction for each GT instance.
  - Compensation works in every cell. `per_row` p95 UCB95 is 0.77–1.06 mm for the Teacher and
    0.30–0.68 mm for the GT-box oracle.
  - The paired `per_row − none` differences are negative, with 95% CIs excluding zero, in all
    8 cells. They run from −1.6 to −10.5 mm.
  - The rule fails on one cell only. At 100 mm/s with a 16.7 ms offset, uncompensated motion
    reaches just 2.13 mm p95 (UCB95 2.27 mm) for the Teacher and 2.16 mm for the oracle, so
    it never breaks the budget. Every other cell inflates past 3 mm, up to 11.2 mm at
    250 mm/s with a 33.3 ms offset.
- **Against GT (secondary).** No method gets below 3 mm, because the static floor is already
  above it:
  - Teacher: 25.0 mm p95 (UCB95 29.4 mm). The floor is set by proposal errors, not motion.
  - GT-box oracle: 3.96 mm p95 (UCB95 6.44 mm).
  - For the oracle, `per_row` gives back the whole motion loss: in each cell its vs-GT p95 is
    within 0.3 mm of static. For the Teacher, the `per_row − none` difference against GT
    is not significant. The motion loss is small next to its segmentation error.

**What this means.** The motion effect is real and grows with speed × offset. Geometry alone
removes it, to below 1.1 mm in the simulator. The remaining 3D error is a segmentation
problem: depth proposals merge touching parts. Timing skew is not what drives it.

## 3. Compensation in the pipeline

**Decision.**

- The reference fusion mode is **`per_row`**: the full rolling-shutter + offset unwarp, using
  the *estimated* timing with its 1 ms error. Students in R2 are evaluated under `none` and
  `per_row` in every frozen cell.
- **`frame`** is the cheap fallback. It costs 3.4 ms p50 against 16.1 ms for `per_row`, and
  its motion-only p95 UCB95 stays ≤ 1.75 mm in every cell, still inside the budget.
- The PyTorch `per_row` unwarp misses the 10 ms budget on 54% of frames (p50 16.1 ms). It is
  the target for R3's fused Triton kernel.

**Warp-sampling check (`val_tune`, 60 frames).** Switching the unwarp from bilinear to
nearest changes motion-only p95 by +0.14 mm (95% CI [−0.17, 0.43]) and +0.04 mm
([−0.10, 0.28]) in the two screen cells. F1 is identical. The conclusions do not depend on
the resampler. Bilinear stays.

## 4. Failure taxonomy

1. **Depth proposals merge touching parts.** This caps every depth-prompted method on
   touching parts:
   - depth baseline: F1 0.665;
   - SAM 2.1 Teacher: 0.704;
   - EfficientViT-SAM L0: 0.699;
   - the same SAM 2.1 decoder with GT boxes: 0.992.

   This is the largest error source, in motion or not.
2. **Uncompensated colour shift.** Masks slide off their depth support. At 250 mm/s with a
   33.3 ms offset, Teacher F1 on touching parts falls from 0.704 to 0.603 (isolated: 0.920 to
   0.855). `per_row` restores it to 0.702 / 0.919.
3. **Residual after compensation.** This is blur plus the 1 ms calibration error. `per_row`
   p95 is 0.52–0.79 mm against 0.49–0.65 mm with true timing (`oracle_per_row`). The
   remainder is sub-millimetre.
4. **Identity flips.** A few instances match a different predicted mask in motion than when
   static. These give motion-only maxima of 27–45 mm even after compensation. Fewer than
   1.1% of instances are affected (≤ 3 mm fraction ≥ 0.989).
5. **Thin parts vanishing from depth.** This cannot be tested on T-LESS. It is an accepted
   gap until the physical-camera tests.

## 5. Edge candidates (zero-shot screen)

| Candidate | F1@0.5 (touching) | p50 / p95 ms, L4 FP32 | Comment |
|---|---|---|---|
| EfficientViT-SAM L0, depth-prompted | 0.739 (0.699) | 31.1 / 44.3 | ≈ Teacher quality; misses 33.3 ms on 33% of frames |
| EfficientViT-SAM L1, depth-prompted | 0.737 | 36.1 / 49.3 | no gain over L0, slower |
| RF-DETR-Seg Nano, class-agnostic | 0.393 (0.375) | 7.8 / 9.6 | COCO classes do not fit texture-less parts |
| RF-DETR-Seg Small, class-agnostic | 0.420 (0.407) | 8.5 / 10.3 | slightly better than Nano |

Under motion, every candidate behaves like the Teacher. `per_row` brings motion-only p95 to
0.6–1.3 mm in both screen cells; `none` gives 3.6–14.5 mm.

## 6. Decision: the R2 student

**Student family: RF-DETR-Seg (Apache-2.0 code and weights), fine-tuned as a single-class,
class-agnostic instance segmenter.** The primary size is **Nano**
(`rf-detr-seg-n-ft.pth`, SHA-256 `a44613a4…`). **Small** (`6de3da31…`) is the in-family
alternative. Both checkpoints are already pinned in `benchmarks/PROVENANCE.md`.

**Why.**

- **Speed.** It is the only screened family inside the real-time envelope today: p95 9.6 ms
  (Nano) on L4 at FP32, before any R3 optimisation, which leaves headroom for the slower
  edge GPU.
- **No proposal ceiling.** It does not depend on depth proposals. A proposal-free segmenter
  can *learn* to separate touching parts from labels, which is exactly the error that caps
  every prompted method (§4.1).
- **The zero-shot score does not reflect the family.** It measures COCO class transfer to
  texture-less industrial parts, and a fine-tune on `train_distill` is the intended use.
- **Clean export.** It has an ONNX export path; R3 checks parity.

**Rejected as the R2 student.**

- *EfficientViT-SAM.* Zero-shot it already matches the Teacher, because it shares the
  Teacher's prompts. Distilling the Teacher into it therefore cannot fix the proposal
  ceiling. It is also two-stage and runs at 31 ms at FP32. It stays as a measured
  zero-shot reference; R2 does not re-run it.
- *A custom ConvNeXt/MobileOne student.* It is allowed by the plan, but it would need a new
  head and pretraining choices. A pinned, permissive, pretrained instance segmenter is the
  lower-risk single family for a matched A/B. It may be revisited if RF-DETR-Seg fails to
  fit `train_distill`.

**Input.** RGB plus one extra channel: height above the support plane, computed from the
global-shutter depth with the R0 depth-baseline plane fit. The patch embedding gains one
input channel whose weights start at zero, so at initialisation the model behaves exactly
like the pretrained RGB model. This makes the student RGB-D (hypothesis H2) without
discarding its pretraining. Both A/B arms use the identical input. Under motion the height
channel stays at depth time, and the colour is what moves, as on the real sensor.

**Size rule (written before training).** Nano is trained first, for both arms. Small is
used instead only if Nano's static `val_tune` F1@0.5 after training is below the depth
baseline's `val_tune` F1. The decision is made on `val_tune` before any `test_eval` scoring
and is logged. No other size switch is allowed.

## 7. Decision: distillation targets

- **Teacher labels.** Class-agnostic instance masks on `train_distill`, from SAM 2.1
  Hiera-L. The default source is **AMG + depth filter**: R0 `test_eval` F1@0.5 0.878, 0.867
  on touching parts. It is not limited by depth proposals, whereas the depth-prompted
  variant scores 0.745 and is. R2 Phase 1 confirms this choice on `val_tune` against GT
  before training; `test_eval` is not used to choose.
- **GT-supervised reference.** The same student and recipe, trained on the dataset's own
  visible masks. This separates distillation loss from supervision.
- **No centroid head.** 3D centroids come from the student's mask and the sensor depth,
  with the shared R0 estimator, so every method's centroid is computed the same way.
- **Motion-aware arm (H3).** It trains on images drawn by the same simulator, with random
  speeds of 0–250 mm/s, offsets of 0–33.3 ms, a random readout time, blur, timing-calibration
  error and depth noise/dropout. It does not use the frozen `test_eval` seeds or cells.
  Per batch, a random half of the moving images is compensated (`per_row` with a perturbed
  estimate), so the student sees both raw and compensated inputs. The static arm sees only
  `v = 0`. Everything else is identical: seed, epochs, schedule and budget.

## 8. Consequences

- The R2 brief (`rgbd-r2`, draft) is revised to name RF-DETR-Seg Nano/Small, the RGB +
  height input and the AMG + depth-filter labels.
- H3 now has a narrower question. Compensation already restores motion-only error to about
  1 mm, so motion-aware training matters mainly where compensation is absent or
  mis-calibrated. R2 reports both students under `none` and `per_row`.
- H1's against-GT target is unreachable for any proposal-limited method. The R2 student is
  judged against GT, motion-only, and against the Teacher with paired CIs.
- The R3 Triton kernel targets the 16.1 ms `per_row` unwarp.
