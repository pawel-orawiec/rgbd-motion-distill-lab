# ADR-0004: Edge optimisation, fused pre-processing and VLM crop stress (Gate R3)

- **Status:** accepted (2026-12-07)
- **Context gate:** `R3`. Spec: [`docs/specs/r3-edge-optimization-and-vlm-stress.md`](../specs/r3-edge-optimization-and-vlm-stress.md).
  Evidence: [`artifacts/r3/`](../../artifacts/r3/README.md); generated tables:
  [`artifacts/summary/r3_edge.md`](../../artifacts/summary/r3_edge.md).
- **Input:** ADR-0003. The checkpoint is `student_motion_aware` (RF-DETR-Seg Nano, RGB +
  height channel, `c11740bc…`), with the score threshold frozen at 0.45.

Selection and every `val_tune` number come from `val_tune` run 4 on `colab_l4_sm89` (commit
`f637e47`, 324 frames × static, `v200_t33.3/per_row`, `v250_t33.3/per_row`). H4 is judged on
the second `test_eval` record (756 frames, same cells), which the owner approved after the
first record was found defective (§4). Latency is batch 1, Rule 1. End to end runs from the
uploaded frame to the centroids on the host: plane fit, prep, network with post-processing,
then robust centroids. CIs are scene-cluster bootstrap 95% intervals.

## 1. Decision: deploy `bf16_compile` with the fused Triton prep

**The edge pipeline is BF16 RF-DETR in the vendor's CUDA-graph predictor, fed by one fused
Triton kernel.** That kernel does the per-row unwarp, height above the plane and uint8
packing in one pass.

The pre-registered rule picked it on `val_tune`: the lowest end-to-end p99 among variants
within the limits against both `fp32_vendor` and `bf16_eager` (relative F1 loss < 1.5%,
centroid drift p95 < 0.3 mm). Four `val_tune` runs, each after a pipeline fix, all applied
the same rule. Three of them selected `bf16_compile`; the history table in the summary
shows every run.

| `val_tune` run 4 | plane | prep | network + post | centroids | end to end p50 / p99 | misses of 10 ms |
|---|---|---|---|---|---|---|
| `bf16_compile` | 2.47 | 0.79 | 3.70 | 1.68 | 8.66 / 9.56 ms | 0.4% |
| `fp32_vendor` | 2.11 | 0.73 | 5.75 | 1.66 | 10.30 / 11.16 ms | 93% |
| `bf16_eager` + PyTorch prep (H4 baseline) | 2.60 | 3.26 | 19.74 | 1.71 | 27.10 / 29.79 ms | 100% |

Stage columns are p50 ms.

## 2. H4: met

Judged on `test_eval` record 2: 756 frames, every variant in its own process, selection
unchanged from `val_tune` run 4.

| Check (pre-registered) | Result | Passes |
|---|---|---|
| End-to-end p99 < 10.0 ms at batch 1 on L4 | 9.54 ms (p50 8.75, max 11.3; misses of 10 ms 0.5%) | yes |
| or ≥ 2.5× over `bf16_eager` + PyTorch prep | 3.12× (29.75 ms) | yes |
| Static: rel. F1 loss < 1.5%, drift p95 < 0.3 mm vs `fp32_vendor` | 0.05%; 0.056 mm (UCB95 0.069) | yes |
| `v200_t33.3`, per-row | 0.07%; 0.054 mm (UCB95 0.067) | yes |
| `v250_t33.3`, per-row | −0.09%; 0.058 mm (UCB95 0.072) | yes |

The latency is met by the budget, so the speed-up criterion is not needed.

**The margin is small.** p99 is 0.46 ms under the budget on `test_eval`, and 0.44 ms on
`val_tune` (9.56 ms). The max is above 10 ms. A busier device or a slower plane fit would
break it; §7 names the cheapest margin.

Centroid error against GT does not change measurably: the paired p95 differences against
`fp32_vendor` are −0.07, +0.11 and −0.27 mm, and each CI includes 0. The FP32 reference
itself scores static F1 0.886, which reproduces R2's record for this checkpoint (0.8855).

## 3. The precision and compiler matrix

Run 4 scored every variant in its own CUDA process. All ten selectable variants meet the
limits against both references. The worst relative F1 loss is 0.27% (`int8_ptq`), and the
worst drift p95 is 0.27 mm (`fp8_l4`).

| Variant | end to end p99 ms | network p50 ms | worst drift p95 mm |
|---|---|---|---|
| `bf16_compile` | 9.56 | 3.70 | 0.058 |
| `bf16_inductor` | 10.65 | 4.94 | 0.061 |
| `fp32_vendor` | 11.16 | 5.75 | 0.062 |
| `int8_ptq_mixed` | 12.55 | 6.73 | 0.184 |
| `int8_ptq` | 12.77 | 6.92 | 0.199 |
| `fp8_l4_mixed` | 13.01 | 6.94 | 0.219 |
| `fp8_l4` | 13.33 | 7.19 | 0.269 |
| `onnx_ort` | 15.27 | 8.91 | 0.062 |
| `int8_qdq_onnx` (TensorRT accuracy record) | 20.38 | 12.51 | 0.354 ✗ |

1. **Native L4 FP8 and INT8 lose to BF16 at batch 1.** torchao's dynamic activation
   quantisation adds per-call quantise and scale kernels. In a network this small, at one
   frame, that launch and quantisation overhead outweighs the cheaper matrix multiplies.
   FP8 at 7.19 ms and INT8 at 6.92 ms are both slower than FP32 in the vendor predictor
   (5.75 ms) and BF16 CUDA graphs (3.70 ms). Quantisation is not where the latency is on
   this model.
2. **ONNX export is clean and accurate.** `onnx_ort` matches FP32 (relative F1 loss 0.12%,
   drift 0.013 mm). It is slower under ONNX Runtime CUDA, but it is the input to TensorRT.
3. **The INT8 QDQ graph for TensorRT misses the drift limit** (0.35 mm against 0.3 mm), with
   the 256-frame `train_distill` calibration. ONNX Runtime has no INT8 kernels for it, so
   its timing is not an edge number. The miss is in the centroid, not the masks (relative F1
   loss 0.41%), so INT8 on TensorRT needs mixed precision or a better calibration before it
   is used.
4. **Raw-output parity.** The order-free top-20 query scores differ from `fp32_eager` by up to
   0.58 on the worst of 64 frames, even for `fp32_vendor`. The mean logit error is 0.058. A
   two-stage DETR picks its proposals by score, so a small change can swap one proposal on
   one frame. The task metrics are the binding check (spec §3), and they agree.
5. **INT8 PTQ builds are not bit-stable.** Rebuilt for the test record, `int8_ptq` and
   `int8_ptq_mixed` gave fixed-frame top scores up to 0.007 and 0.020 away from their
   `val_tune` builds. Every other variant, the ONNX graphs included, rebuilt bit-identically.
   An INT8 engine for the edge should be built once and pinned by hash, not rebuilt at
   start-up.
6. **`test_eval` agrees with `val_tune`.** Every variant except `int8_qdq_onnx` stays
   within the limits on `test_eval` too (worst drift 0.28 mm, `fp8_l4`, static).

## 4. Finding: models built in one CUDA process corrupt each other

The first `test_eval` record built every variant in one process, BF16 first. It printed H4
**missed**. In that record the FP32 reference scored static F1 0.791, below every other
variant (0.885–0.889) and below R2's record for the same checkpoint (0.8855). The
selected `bf16_compile` scored 0.885 at p99 9.40 ms.

A diagnostic on `val_tune` only (`artifacts/r3/diagnostics/`) rebuilt the variants in several
orders, each order in a fresh process. It ran 48 frames, static and `v250_t33.3/per_row`, and
recorded the FP32 top query score on one fixed frame:

| Build order | `fp32_vendor` top score | `fp32_eager` top score |
|---|---|---|
| FP32 alone, or after any single BF16 variant | 0.980 | 0.980 |
| after all three BF16 variants, before any frame runs | 0.302 | 0.763 |
| same, after a sweep that also runs the BF16 variants | 0.208 | 0.866 |

In the third case `fp32_vendor` finds almost nothing (F1 ≤ 0.014 on these frames). Building
in the `val_tune` order, FP32 first, crashed with "unspecified launch failure". That is the
same class of fault as the "illegal memory access" that ended `val_tune` try 4.

The effect is deterministic and depends on what was built before. It keeps changing while
the other predictors run. Something shared between predictors in one process, inside the
vendor or PyTorch stack, is being corrupted. The exact cause is not isolated.

**Fix:**

- every variant now runs in its own CUDA process (`--stage worker`);
- each records a fingerprint, its top-20 scores on one fixed `val_tune` frame, before
  warm-up and again after its sweep;
- raw parity is computed across processes against a saved `fp32_eager` reference.

In run 4 and in test record 2, every fingerprint was unchanged after the sweep.

**Consequences:**

- The first test record's H4 verdict rests on a damaged reference, so it is not used. It
  stays in `artifacts/r3/history/` as evidence of the defect.
- Two `val_tune` run-3 findings are withdrawn: `fp8_l4_mixed` NaN outputs and a collapse of
  full INT8. Neither recurs in isolation.
- Timing in the record is now taken with one model resident, which is the deployment case.
- **For the edge:** one model per process (or per CUDA context) is a deployment rule for
  this stack, not only a test rule.

## 5. Fused Triton pre-processing

The fused kernel was justified by the profile. The PyTorch prep took 3.2 ms p50, and the R2
host path 9.3 ms, against a network of 3.7 ms.

- **Parity over 972 `val_tune` frame-conditions:**
  - normalised-input float error 5.7e-4 (limit 1e-3);
  - uint8 output equal to the kernel's own floats rounded half to even;
  - at most 1 level on ≤ 0.026% of pixels against the PyTorch reference, and on ≤ 0.018%
    against the R2 path.
- **Time:** p50 0.6 ms, p99 0.8 ms, against 3.2 / 3.7 ms for PyTorch (5.3× at p50).
- **One outlier:** a single call took 263.7 ms, reported as measured.

The roofline shows the kernel moves ≥ 11 B/px × 388,800 px in 0.69 ms on L4. That is
6.2 GB/s, about 2% of the L4's 300 GB/s. The kernel is bound by launch and latency, not by
memory bandwidth, so more fusion (plane fit or centroids) would gain more than a
bandwidth-tuned kernel.

On A100 (`roofline_colab_a100_sm80.json`, same frames, one CUDA process per part) the kernel
takes the same 0.69 ms p50 (6.2 GB/s), although the A100's HBM2e peak is about five times the
L4's; the PyTorch path is also unchanged (3.12 vs. 3.18 ms). Run time that does not follow peak
bandwidth confirms the launch-and-latency reading. The batch-1 networks behave the same way:
`bf16_compile` 2.40 ms p50 on A100 vs. 2.46 ms on L4, `fp32_vendor` 3.76 vs. 4.57 ms, and
`int8_ptq` is slower on A100 (6.11 vs. 5.43 ms). At this frame size neither platform's
bandwidth or tensor throughput is the limit; the bigger GPU buys almost nothing for System 1.

## 6. VLM crop stress (System 2)

`Qwen/Qwen3-VL-2B-Instruct` (Apache-2.0, revision `8964489…`), BF16, greedy decoding. The
test uses 600 `test_eval` part crops in cell `v200_t33.3`, and each answer is compared with
the same model's answer on the static crop.

| Question | uncorrected | per-row corrected | difference [CI] |
|---|---|---|---|
| object count | 0.725 | 0.887 | +0.162 [0.124, 0.212] |
| shape, exact | 0.470 | 0.615 | +0.145 [0.091, 0.192] |
| shape, token F1 | 0.773 | 0.851 | +0.078 [0.062, 0.093] |
| "blurred?" | 0.820 | 0.835 | +0.015 [−0.013, 0.053] |

The correction the System 1 path already computes also stabilises what a System 2 VLM says
about a crop. Count and shape answers recover most of their agreement. The blur question
does not separate the conditions: the per-row correction removes the shear, not the
exposure blur. Count accuracy against the ground truth is about 0.4 in all three
conditions, so this small VLM is not a reliable counter of texture-less parts. The test
measures stability under motion, not semantic accuracy (spec §7).

## 7. Consequences and next steps

- **The edge target** (Jetson, TensorRT 10.3) takes the ONNX graph of `onnx_ort`, which
  matches FP32. Run it in BF16/FP16, one engine per process. The INT8 QDQ graph needs mixed
  precision or a better calibration before use (§3).
- **Remaining latency is outside the network.** In `bf16_compile`, the network is 3.7 ms of
  8.7 ms at p50. The rest is the RANSAC plane fit (2.5 ms) and the robust centroids
  (1.7 ms). A fixed or once-calibrated conveyor plane removes most of the first. That is
  the cheapest next gain and keeps p99 clear of the 10 ms budget.
- **R4** builds the cross-gate summary and release audit from the committed JSON. It
  carries the defect in §4 as a known limitation of in-process multi-model runs.
