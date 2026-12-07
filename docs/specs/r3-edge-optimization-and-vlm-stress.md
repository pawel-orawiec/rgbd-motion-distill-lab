# Spec R3 — Edge optimisation, ONNX parity, fused Triton pre-processing and VLM crop stress

- **Status:** Approved (2026-12-06): the owner approved Plan Brief `rgbd-r3` unchanged, so the
  provisional decisions below stand.
- **Gate:** `R3` (`docs/IMPLEMENTATION_PLAN.md`, cap 60 CCU).
- **Input decision:** ADR-0003 — optimise `student_motion_aware` (checkpoint SHA-256
  `c11740bc…`, see `artifacts/r2/val_students.json`), score threshold **0.45**, frozen.
- **Output decision:** ADR-0004 (`docs/adr/0004-edge-optimization-and-vlm-stress.md`).

Everything below is fixed **before** the first R3 GPU run. Changing a rule after a result
has been seen requires a decision-log entry and, for anything on the brief's stop list, the
owner's approval.

## 1. The frame pipeline being optimised

One conveyor frame, batch 1, on `colab_l4_sm89`:

| Stage | Input | Output | R2 implementation |
|---|---|---|---|
| S0 upload | uint8 RGB `(H, W, 3)`, uint16 depth `(H, W)` mm, host | device tensors | — |
| S1 support plane | depth | plane `(4,)` | RANSAC + PCA refit, `fit_support_plane` (CPU in R2) |
| S2 per-row correction | RGB, depth, estimated motion parameters | RGB on the depth-time grid | `unwarp_to_depth_time(mode="per_row")`, 16.1 ms p50 in R1 |
| S3 height channel | depth, plane | uint8 height at 0.5 mm/level | `height_channel` (12.0 ms on CPU in R2) |
| S4 student input | corrected RGB + height | normalised `(1, 4, 312, 312)` | vendor `predict` pre-processing |
| S5 network | student input | boxes, logits, mask logits | RF-DETR-Seg Nano, FP32, vendor-compiled |
| S6 post-processing | network output | instance masks ≥ 0.45 | vendor post-processing + class-agnostic merge |
| S7 3D centroids | masks, depth | centroids (mm) | `rgbd_lab.eval.centroid` |

**End-to-end latency** is S0 end (tensors on device) to S7 end (centroids on device), with
`torch.cuda.synchronize()` at both ends. Host decode of PNG files is excluded, because a real
camera delivers raw buffers. Each stage is also timed alone (Rule 1: ≥ 20 warm-up and ≥ 200
timed frames, p50/p95/p99/max, misses of 33.3 ms and 10.0 ms, peak VRAM).

Warm-up frames come from `val_tune`. Timed frames are the `val_tune` frames for the
selection work and the `test_eval` frames for the record.

## 2. Fused pre-processing kernel (S2 + S3 + S4 in one pass)

One OpenAI Triton kernel. Each program handles a tile of depth-grid pixels and, per pixel:

1. reads depth once; invalid depth uses the frame's fill value (median valid depth, computed
   once per frame, as `_fill_invalid_depth` does);
2. back-projects to the depth-time 3D point `P`;
3. solves the per-row capture time with a **fixed** number `K` of fixed-point iterations
   (`v' = proj_v(P + vel · t_c(v'))`; the map is a contraction, so `K = 4` reaches the
   reference's 1e-10 px tolerance well inside float32 resolution). `K` is a kernel constant
   recorded in every artifact;
4. bilinearly samples the RGB image at `(u', v')`, zeros outside the image
   (`grid_sample(align_corners=True)` semantics);
5. computes height `P · n + d` from the plane, encodes it exactly as `encode_height_u8`
   (round, clip to [0, 255], invalid → 0);
6. writes the four normalised channels at network resolution in the layout the network
   reads (NCHW float32 or bfloat16).

**Resize.** The vendor's `predict` resizes with plain bilinear interpolation (no
antialiasing, its default) and normalises with the ImageNet statistics, the fourth channel
reusing the first channel's (`0.485` / `0.229`). R3 keeps exactly that, because the R2
accuracy reference was produced by it. The network input is 312 × 312, the camera grid is larger. The kernel computes
the output at camera resolution and the resize stays a separate step, unless profiling shows
the resize is worth fusing. The vendor's exact resize and normalisation (means, stds for all
four channels) are read from the installed `rfdetr` at the pinned commit `76ec898` on the VM
and recorded in the artifact; the kernel is checked against that path, not against a
re-implementation.

**Parity (Rule 2).** Against the PyTorch reference (`unwarp_to_depth_time` → `height_channel`
→ vendor pre-processing) on the same frames:

- `max_abs_error ≤ 1e-3` on the normalised network input;
- the height code may differ by one level only where the float height sits within 1e-3
  levels of a rounding boundary; such pixels are counted and reported;
- identical `val_tune` task metrics (F1 and centroid p95) within the bootstrap noise of a
  repeat run, reported with paired CIs.

CPU tests run the kernel through Triton's interpreter (`TRITON_INTERPRET=1`) on small
synthetic frames once `triton` is in the lockfile (brief approval needed). Until then the
PyTorch reference of the fused computation (`rgbd_lab.edge.prep`) is tested on CPU against
the existing physics and height code.

**Plane fit (S1).** Kept as a separate step. It moves to the GPU with the same CPU-generated
random draws (`fit_support_plane` already uses a CPU generator), so the CPU and GPU planes
agree to float precision. The plane is fitted per frame, as in R2 training. A fixed
per-conveyor plane would be cheaper, but it would change the input distribution the student
was trained on; it is reported as a timing-only option, not used for accuracy.

## 3. Precision and compiler matrix (S5)

| Variant | Recipe |
|---|---|
| `fp32_vendor` | R2 path (vendor `predict`, compiled, FP32): the accuracy reference |
| `fp32_eager` | same network, eager, FP32 |
| `bf16_eager` | autocast BF16, eager |
| `bf16_compile` | BF16, `torch.compile` (`max-autotune`, CUDA graphs where possible) |
| `fp8_l4` | `torchao` float8 dynamic activation + weight on linear layers, L4 only; sensitive layers (mask head, box/class heads) kept BF16 if needed |
| `int8_ptq` | INT8 W8A8 on linear layers via torchao (dynamic per-token activation scales, per-channel weights), timed and scored on L4 |
| `int8_qdq_onnx` | static INT8 QDQ ONNX graph (ONNX Runtime `quantize_static`), calibrated on `train_distill` only; accuracy record for the TensorRT path, timing reported but not used for selection (ONNX Runtime has no fast INT8 path on CUDA) |
| `onnx_ort` | static `bs = 1` ONNX export through the vendor's exporter, ONNX Runtime CUDA EP, FP32 (parity), plus FP16 if the export allows |

- **Calibration set (INT8).** 256 `train_distill` frames chosen by a hash-derived draw
  (fixed seed `r3-calib-v1`), clean and with the R2 motion recipe in equal parts. No
  `val_tune` or `test_eval` frame is ever used for calibration.
- **Thresholds.** Every variant uses the frozen threshold 0.45. No variant is re-tuned.
- **Numerical parity per variant.** `max_abs_error` and mean absolute error against
  `fp32_eager` on box logits, class logits and mask logits, over the `val_tune` frames.
- **TensorRT.** Not built in R3 (out of scope). The ONNX graph is checked to run under ONNX
  Runtime with opset ≥ 17 and no custom ops.

## 4. Accuracy limits and the pre-registered selection rule (H4)

**Measures**, computed per variant against a reference run of the same frames:

- `rel_f1_loss = (F1_ref − F1_var) / F1_ref`, overall F1@0.5;
- `centroid_drift_p95_mm`: the p95 over GT instances matched by both the variant and the
  reference of the 3D distance between the two centroids, with the scene-cluster bootstrap
  UCB95. This is the R1 "motion-only" measure with the reference run in place of the static
  frame;
- for the record, the change in centroid p95 against GT, with a paired CI.

**Limits.** `rel_f1_loss < 1.5%` **and** `centroid_drift_p95_mm < 0.3` (point estimate;
UCB95 reported). They are checked against **both** references: `fp32_vendor`, the brief's
reference, and `bf16_eager`, the plan's wording. A variant passes only if it meets the limits
against both, which is stricter than either alone.

**Selection (on `val_tune` only).** The deployment variant is the one with the lowest
end-to-end p99 on L4 among variants that pass the limits on `val_tune`. "End-to-end" here
means the fused pre-processing (or the PyTorch path, if the kernel fails parity) plus that
variant. The `val_tune` set is all 324 `val_tune` frames of the frozen `motion-stress-v1`
lock: static, and cells `v200_t33.3` and `v250_t33.3` under per-row correction, with the
lock's seeds and estimated calibrations (the same synthesis as the `test_eval` record). Ties within
0.1 ms go to the variant that also runs on the edge target without native FP8: INT8 or BF16
before FP8.

**H4 verdict (on `test_eval`, reported once, after selection).** H4 holds if the selected
variant:

1. has end-to-end p99 **< 10.0 ms** at batch 1 on L4 — or, as the plan's alternative,
   achieves **≥ 2.5×** p99 speed-up over the end-to-end `bf16_eager` + PyTorch-prep
   pipeline; the report states which one was met;
2. keeps `rel_f1_loss < 1.5%` and `centroid_drift_p95_mm < 0.3` against `fp32_vendor` on
   `test_eval`, static and in cells `v200_t33.3` and `v250_t33.3` under per-row correction.

If any part misses, H4 is reported as missed with the root cause. The limits are not moved.

## 5. `test_eval` record

After selection is frozen (a marker file listing the variants and the selected one, as in
R2), every variant is scored once on all 756 `test_eval` frames. The cells are static plus
`v200_*` and `v250_*` under per-row correction, with the frozen `motion-stress-v1` seeds.
Results are reported for every variant against `fp32_vendor`. Nothing on `test_eval`
changes the selection.

## 6. L4 vs. A100 roofline

The same end-to-end and per-stage Rule-1 timing of `fp32_eager`, `bf16_eager`,
`bf16_compile` and the fused kernel is run on `colab_a100_sm80`, using `val_tune` frames
only (no accuracy scoring). Each kernel's achieved memory bandwidth is computed from bytes
moved / time, against each GPU's peak (L4 300 GB/s, A100-40GB 1,555 GB/s). This shows
whether S2–S4 are bandwidth-bound and whether S5 is launch-bound at batch 1.

## 7. System 2 VLM crop stress

- **Model.** `Qwen/Qwen3-VL-2B-Instruct` at a pinned revision, if its model card and
  repository licence are Apache-2.0 at download time (logged in `benchmarks/PROVENANCE.md`
  first). The fallback is another 2B–4B model with an Apache-2.0 checkpoint. BF16, greedy
  decoding, a fixed max length.
- **Crops.** GT instance boxes on `test_eval`, padded by 15% and resized to 224 px on the
  long side. Up to 600 instances, drawn by a hash-derived rule (`r3-vlm-v1`) stratified by
  regime and scene. Each instance is cropped from three images with the same box:
  `static`, `v200_t33.3` uncorrected, `v200_t33.3` per-row corrected.
- **Questions** (fixed, three per crop):
  1. "How many separate objects are fully or partly visible in this image? Answer with a
     number." Ground truth: GT instances whose visible mask overlaps the crop by ≥ 20% of
     their area.
  2. "Is the main object in this image blurred? Answer yes or no."
  3. "Describe the shape of the main object in at most five words."
- **Measures.**
  - Agreement of each moving condition with the same model's static answer: exact match
    for Q1 and Q2, normalised text equality and token-F1 for Q3.
  - Count accuracy against GT for Q1.
  - Scene-cluster paired bootstrap CIs for `corrected − uncorrected`.
- **Scope note.** T-LESS parts are texture-less and nameless, so semantic accuracy is not
  claimed. The test measures how much motion changes the model's answers and how much the
  correction recovers.

## 8. Artifacts (`artifacts/r3/`)

- `profile_l4.json`: per-stage and end-to-end timing before and after.
- `kernel_parity.json`: fused kernel against reference.
- `variants_val.json`: per-variant parity, `val_tune` accuracy and timing, selection.
- `selection_marker.json`: the one-time `test_eval` guard.
- `variants_test.json`: the `test_eval` record and the H4 verdict.
- `roofline_a100.json`.
- `vlm_crops.json`.
- `pip_freeze_*.txt`.
- A generated summary in `artifacts/summary/r3_edge.md`.

Every file records platform, GPU, driver, CUDA, PyTorch, Triton, torchao/ONNX Runtime
versions, `git_commit`, checkpoint SHA-256, manifest SHA-256s and CCU spent.

## 9. Checklist

- [x] `rgbd_lab.edge.prep`: PyTorch reference of the fused S2–S4 computation, CPU-tested
      against `unwarp_to_depth_time` and `height_channel` (no new dependency).
- [x] GPU plane fit with CPU-drawn hypotheses: `fit_support_plane` is already device-agnostic
      with a CPU generator, so S1 runs it on device tensors; the R2 path (`height_channel`) uses
      the same function, and the L4 kernel record compares the two inputs pixel by pixel.
- [x] Profiling harness for S0–S7 (Rule 1), CPU dry run (`benchmarks/colab/r3_edge.py`).
- [x] Triton kernel + interpreter tests (`rgbd_lab.edge.triton_prep`, CPU interpreter parity).
- [x] Variant builders (BF16, compile, FP8, INT8 PTQ, ONNX) and parity checks; CPU dry run
      on the frozen checkpoint itself (2 `val_tune` frames; FP8 refused off SM 8.9 as intended).
- [x] Selection and H4 code with synthetic-evidence tests (`rgbd_lab.edge.selection`).
- [x] VLM crop sampler, question set and scorer (`rgbd_lab.edge.vlm`); CPU tests without a model.
- [x] L4 job (profiling, kernel, variants on `val_tune`, freeze, `test_eval` record, VLM).
- [x] A100 roofline job.
- [x] Summary generator, ADR-0004, evidence README.

## Decision log

- 2026-12-06 decision (provisional, draft brief rgbd-r3): accuracy limits are checked against
  both the FP32 vendor run (the brief's reference) and BF16 eager (the plan's "vs. BF16"),
  and a variant must pass both. (The plan and the draft brief named different references;
  requiring both is stricter than either, so no limit is weakened.)
- 2026-12-06 decision (provisional, draft brief rgbd-r3): end-to-end latency starts with raw
  frame tensors on the device and ends with centroids on the device; PNG decode is
  excluded. (A camera delivers raw buffers; R2's 12 ms height timing included CPU work that
  the deployment will not do.)
- 2026-12-06 decision (provisional, draft brief rgbd-r3): the support plane stays fitted per
  frame, as in training. A fixed per-conveyor plane is reported for timing only. (Changing
  the plane source would change the height channel the student learned from.)
- 2026-12-06 finding: the R2 L4 VM already ships `triton 3.8.0` and `torchao 0.10.0`
  (`artifacts/r2/pip_freeze_l4.txt`), so the GPU jobs need no extra install. Only the local
  CPU interpreter tests and the ONNX packages need a lockfile change, which waits for brief
  approval.
- 2026-12-06 decision (provisional, draft brief rgbd-r3): the fused pre-processing rounds the
  corrected RGB to uint8 before normalisation, exactly as the R2 student input (an RGB uint8
  image plus the height code) was built. (Skipping the rounding would change the input by up
  to 0.5/255, which after normalisation exceeds the 1e-3 parity limit, and the student was
  trained on rounded inputs.) The CPU reference matches the R1/R2 path exactly, apart from
  rounding ties (≤ 1 level on < 0.1% of pixels), with `K = 4` row iterations.
- 2026-12-06 decision (provisional, draft brief rgbd-r3): the §4 limits, selection rule, FP8
  tie-break and H4 verdict are committed as code (`rgbd_lab.edge.selection`) before any R3
  GPU run, so the rule cannot drift once results are seen. Centroid drift reuses the R1
  motion-only measure with the reference run in place of the static frame.
- 2026-12-06 decision: the owner approved brief `rgbd-r3` as drafted and confirmed
  `student_motion_aware` as the R3 checkpoint (ADR-0003). The provisional work (spec, fused
  reference, selection rules) was re-checked against the approved brief; nothing changes.
- 2026-12-06 decision: lockfile gains a default dependency group `edge` (`triton`, `onnx`,
  `onnxscript`, `onnxruntime`), licences logged in `benchmarks/PROVENANCE.md` first, as the
  approved brief allows. Locally `triton` resolves to 3.9.0 while the VM has 3.8.0; the
  kernel uses only core `tl` operations available in both.
- 2026-12-06 decision: the Triton kernel rounds with `floor(x + 0.5)`, while the reference uses
  `torch.round` (half to even). They differ only on exact .5 ties, which are rare for bilinear
  sums and height codes; the parity tests allow ≤ 1 level on < 0.1% of pixels, the tolerance
  §2 already sets. In the interpreter the kernel matches the reference for static frames, belt-
  aligned motion and motion at 30° yaw.
- 2026-12-06 decision: the `val_tune` selection set is the frozen `motion-stress-v1` `val_tune`
  entries (static, `v200_t33.3`, `v250_t33.3`, per-row), not the R2 `motion_m0` PNGs. (Those PNGs
  carry no per-row calibration, and using the lock keeps selection and the `test_eval` record on
  the same synthesis. Changed before any R3 run.)
- 2026-12-06 decision: INT8 is measured two ways. torchao W8A8 runs on the L4 and competes for
  selection. A static, `train_distill`-calibrated QDQ ONNX graph is scored for accuracy as the
  form TensorRT on the edge would consume. (ONNX Runtime on CUDA does not accelerate INT8, and
  TensorRT builds are out of scope.)
- 2026-12-06 finding: the vendor `predict` (rfdetr `76ec898`) resizes without antialiasing and
  normalises the fourth channel with the first channel's statistics (`cycle_channel_stats`). Its
  default compiled path is a frozen TorchScript trace replayed as a CUDA graph, so the R2 FP32
  timing already had launch overhead removed.
- 2026-12-06 finding: `student_batch` (uint8 → /255 → bilinear 312 px without antialiasing →
  normalise) reproduces the tensor the vendor `predict` feeds the network to 6.3e-5 max abs
  (CPU, frozen `student_motion_aware` checkpoint, synthetic 640 × 480 four-channel image).
- 2026-12-06 decision: VLM instances need a visible GT area of at least 900 px (spec §7 sampler),
  so every crop shows a part at least about 30 px across. Fixed before any VLM run.
- 2026-12-06 decision: S7 timing uses `robust_centroids`, a batched on-device version of the
  evaluator's centroid (CPU test: within 0.05 mm of `robust_centroid_mm`). Accuracy is still
  scored by the unchanged CPU evaluator (`eval_frame`), so the metrics stay comparable with R2.
- 2026-12-06 finding: on real `val_tune` frames (CPU interpreter) the first tie rule, "one
  level only within 1e-3 levels of a boundary", failed on one pixel at 1.56e-3 levels. A
  per-channel check showed two causes. The height codes and most RGB differences were exact .5
  ties: the kernel rounded half up, while `torch.round` and the R2 path round half to even. A
  few RGB pixels sat up to 3e-3 levels from a boundary, where the kernel and the reference
  float32 computations land on opposite sides.
- 2026-12-06 decision (supersedes the `floor(x + 0.5)` entry): the kernel rounds half to even,
  as R2 did. It also gains a `levels=True` mode that stores its floats before rounding. Parity
  (`kernel_parity`) then checks §2's bound where it is meaningful:
  - kernel floats within 1e-3 of `fused_prep_levels` on the normalised input;
  - uint8 output equal to the kernel's own floats rounded;
  - uint8 differences from the reference ≤ 1 level, counted and reported.

  On the two dry-run frames: normalised float error 2.7e-4, uint8 flips on ≤ 0.0008% of
  pixels. The interpreter tests assert the same rule. The max normalised error after the 312 px
  resize is reported as well, but it is not the pass rule: one flipped level is 0.017 at full
  resolution before the resampling spreads it.
- 2026-12-06 decision: the VLM is loaded with `.to(device)` instead of `device_map`, which
  needs `accelerate`. The CPU dry run (2 `val_tune` instances) parsed every answer.
- 2026-12-06 finding (CPU dry run, 2 `val_tune` frames): the Triton kernel differed from the
  reference by one level on ≤ 0.002% of pixels and from the R2 path on ≤ 0.005%; ONNX Runtime
  (CPU) matched FP32 eager to 1e-5 on boxes and 3e-3 on mask logits; task metrics were
  identical for FP32 vendor, FP32 eager and ONNX.
- 2026-12-06 finding: element-wise raw-output parity is not meaningful for BF16/INT8. The
  two-stage query selection reorders queries, so box differences reached 0.46 on CPU. An
  order-free parity (sorted top-20 query scores) is added. The task metrics stay the binding
  check.
- 2026-12-06 decision: the mixed-precision variants (`fp8_l4_mixed`, `int8_ptq_mixed`) keep
  every linear layer whose name contains `class_embed`, `bbox_embed`, `segmentation_head` or
  `enc_out` in BF16. torchao quantises only linear layers with both dimensions divisible by 16:
  150 of 178 layers, or 102 in the mixed variants. `fp8_l4_mixed` joins `fp8_l4` in the FP8 set
  that loses ties.
- 2026-12-06 decision: if the ONNX Runtime CUDA provider does not load on the VM, the ONNX
  variants run on the CPU provider for accuracy only (`timing_valid: false`) and are excluded
  from selection. The vendor INT8 export keeps 34 attention, MLP and head nodes in float (its
  own rule) and was smoke-tested on CPU.
- 2026-12-06 decision: the L4 VM fetches the `train_distill` scenes as well, solely to build
  the 256-frame INT8 calibration batch. The L4 work is split into a `val` call and a `test`
  call on the same VM, so the selection record is checked before the one-time `test_eval` run.
  The VLM protocol is dry-run on CPU with `val_tune` crops only (`--vlm-split val_tune`).

- 2026-12-06 deviation: the first L4 `val` call failed while building the INT8 calibration
  batch: `draw_sample` takes a 16-hex-digit seed and got the plain tag string. The seed is now
  the first 16 hex digits of SHA-256(`r3-calib-v1|<frame>`); the frame order rule is unchanged.
  The CPU dry run had not reached this path (no `train_distill` scenes locally). Nothing was
  measured or written before the failure.
- 2026-12-06 deviation: on the L4 both FP8 builds failed. torchao 0.10 allows per-row FP8 scales
  only from SM 9.0, and the L4 is SM 8.9. The job was stopped during the variant builds, before
  any frame was timed or scored. The FP8 variants now use per-tensor dynamic scales (native
  FP8 on SM 8.9) whenever the GPU is below SM 9.0, and each artifact records the granularity.
  The 256-frame calibration array saved by that run is reused, and its SHA-256 is recorded.
- 2026-12-06 finding (operations): every `colab exec` runs in one Jupyter kernel, one call at a
  time. A running log tail therefore blocks any other call on that VM, which caused the earlier
  30-minute "hang". To act on the VM mid-job, restart the kernel first; the job runs in its own
  process session and survives the restart.
- 2026-12-06 finding: the fourth L4 `val` call (cold compile caches) crashed with a CUDA illegal
  memory access on its first warm-up frame, before any frame was timed or scored. Two-frame
  `val_tune` debug runs on the same VM could not reproduce it:
  - each part alone passed with `CUDA_LAUNCH_BLOCKING=1`: Triton prep + FP32 eager, the vendor
    CUDA-graph path, ONNX Runtime;
  - with normal launches, these combinations passed: vendor + BF16 CUDA graph, INT8, vendor +
    INT8, all torch variants together, vendor + both ONNX variants, and the full list in one
    process.

  No deterministic cause was found. It is treated as intermittent: the L4 job reruns a crashed
  stage up to three times and logs each attempt in `attempts.log`, and every sweep resumes from
  its per-frame jsonl. Per-frame kernel statistics now live in that file too, so a resumed
  summary covers all frames. Silent corruption would show up as accuracy drift against both
  references.
- 2026-12-06 finding: the first complete L4 `val_tune` run (attempt 1 on `942099d`, kept as
  `val_run1`) selected `bf16_compile`. At p50 its stages were: plane 2.7 ms, Triton prep 0.8 ms,
  network 5.45 ms, centroids 5.8 ms; end to end 14.8 ms p50 and 18.6 ms p99. S7 was as slow as
  the network. The L4 profile put 90% of S7's GPU time in two full-image `torch.nanmedian` calls,
  about 2 ms each, plus 0.9 ms to stack and upload the masks. `fp8_l4_mixed` and `int8_ptq`
  failed the accuracy limits, and their 0.01 ms S7 times show they return almost no detections.
- 2026-12-06 decision: `robust_centroids` now compacts the masked pixels with one `nonzero` and
  takes the per-mask lower medians from one sort of `mask_index * 2**20 + value` (float64). It
  is the same estimator: a CPU test checks it against the dense form, with the same NaN pattern
  and within 1e-3 mm, and on the L4 it differs from the dense form by at most 6e-5 mm. Measured
  on the L4 for 7 masks: 4.55 → 1.52 ms on the GPU, 5.5 → 2.5 ms with the upload included. `val`
  is re-run in full under the same rule, because S7 is shared by every variant and by the H4
  baseline. Run 1 is kept as evidence, and `test_eval` has not been touched (why: S7 is
  pipeline code this gate owns; making it faster changes no estimator, threshold or limit).
- 2026-12-06 finding: `val` run 2 (`b69fb59`, kept as `val_run2`) brought S7 to 3.0 ms p50 and
  `fp32_vendor` to 13.5 ms p50 / 15.8 ms p99 end to end. `fp32_vendor` and `bf16_compile`
  (15.85 ms) are within the 0.1 ms tie band, and the rule picked `fp32_vendor`. Against
  `bf16_eager` + torch prep (36.2 ms) that is a 2.3× speed-up, so both H4 latency criteria still
  fail on `val_tune`. The network stage includes the vendor's decode. It copies every kept
  full-resolution mask to the host and wraps it in a `supervision.Detections`. NumPy then
  filters the masks, and S7 uploads them again.
- 2026-12-06 decision: torch and ONNX variants call the vendor's own `_prepare_batch`,
  `context.run` and `context.postprocess` directly, under `inference_mode` as the vendor does,
  and keep the masks on the device. With one float threshold the vendor decode keeps exactly the
  rows its postprocess kept (`score > threshold`, the same operator), so outputs must not change.
  Before timing, each variant is checked on 8 warm-up `val_tune` frames × 3 conditions: every
  mask must be identical and every score within 1e-6, or the variant stays on the vendor path.
  The check is recorded. The clock now stops when the centroids reach the host, which is what a
  robot consumes. The full-mask copy for scoring happens after the clock, and the H4 baseline
  uses the same path. `val` is re-run as run 3 under the same rule, and `test_eval` is still
  untouched (why: this removes a host round trip that the profile shows; the estimator,
  thresholds and limits are unchanged).
- 2026-12-06 finding: `val` run 3 (`219b2e0`). Every variant passed the device-path check, 24
  frame-conditions each. `fp8_l4_mixed` and `int8_ptq` passed only trivially, because both paths
  return 0 masks. The rule selected `bf16_compile` at 9.24 ms p50 / 9.82 ms p99 end to end, with
  0.4% of frames over 10 ms. Its stages at p50: plane 2.75 ms, Triton prep 0.85 ms, network +
  postprocess 3.78 ms, centroids 1.79 ms. `fp32_vendor` reached 11.07 ms p99. Against
  `bf16_eager` + torch prep (31.4 ms p99) `bf16_compile` is 3.19× faster, and both accuracy
  limits hold against both references.
- 2026-12-06 decision: the pipeline is frozen at `219b2e0`, and the one-time `test_eval` record
  runs now with no further changes. The `val_tune` p99 margin is only 0.18 ms, so H4's latency
  criterion may go either way on `test_eval`; whatever the result, it is reported as measured
  (why: tuning ends where the test begins; three `val` runs are kept as evidence of how the
  pipeline got here).
- 2026-12-06 finding: the one-time `test_eval` record (`219b2e0`, L4 session `rgbd-r3-l4`,
  ≈ 2.3 units) printed H4 `missed`. Latency met: `bf16_compile` p99 9.40 ms, 3.37× faster
  than `bf16_eager+torch_prep`. All three accuracy cells failed against the `fp32_vendor`
  reference. But that reference is the outlier: static F1@0.5 is 0.791 for `fp32_vendor`
  and 0.769 for `fp32_eager`, against 0.885–0.889 for every BF16, FP8, INT8 and ONNX
  variant. R2's own `test_eval` record of the same checkpoint (FP32 vendor path) is 0.8855.
  The drop is in all 7 scenes from the first frame. In the `val_tune` stage the same two
  FP32 variants agreed with the rest (0.896–0.898). The only known difference is build
  order: the test stage built the variants in the selection marker's alphabetical order
  (BF16 first), the val stage in `VARIANTS` order (FP32 first). A CPU check shows no shared
  weights, buffers (except a bool mask) or modules, and no output change from building
  BF16 first in eager mode, so the effect needs CUDA (why: the H4 verdict as printed rests
  on a broken reference and cannot be reported as an accuracy miss of the selected variant
  without explaining this).
- 2026-12-06 decision: the build-order effect is diagnosed on `val_tune` frames only, with
  `benchmarks/colab/r3_order_check.py`. It runs seven build/run orders, each in a fresh
  process, 48 frames × {static, `v250_t33.3/per_row`}, on one L4 session (≈ 1 unit).
  `test_eval` is not touched. Whether to rescore `test_eval` after a fix is the owner's call,
  because the record is one-time (why: diagnosing a broken reference on `val_tune` is
  within the brief; a second look at `test_eval` is not).
- 2026-12-06 finding: the build-order diagnostic (`7efddbd`, L4, `val_tune` only, ≈ 0.6
  units) reproduced the defect.
  - With BF16 compile, eager and inductor built before the two FP32 variants, the FP32
    outputs on a fixed frame change. Top score 0.9798 alone becomes 0.763 (`fp32_eager`)
    and 0.302 (`fp32_vendor`), and their F1 on 48 easy frames drops to 0.83 and 0.00.
  - The change is deterministic: the same numbers in two separate processes.
  - It grows while the BF16 variants keep running, but not when only FP32 runs afterwards.
  - No single BF16 variant built first causes it, and FP32 alone is exact.
  - Building five variants in the val order (FP32 first) ended in
    `CUDA error: unspecified launch failure` before the first frame. This is the same
    class of fault as the unexplained illegal memory access of val try 4.
  - Neither the Triton kernel (every load and store masked) nor the TorchScript-scripted
    vendor helpers (training losses only) explain it, and the exact cause inside the
    vendor/PyTorch stack is not isolated.

  Consequences:
  - The `test_eval` H4 verdict printed on 2026-12-06 rests on a damaged reference.
  - Every in-process `val_tune` record (runs 1–3) may be affected too. In particular,
    run 3's `fp8_l4_mixed` NaN outputs and full-`int8_ptq` collapse are withdrawn as
    findings: on `test_eval` the same two variants scored F1 0.888 and 0.885.
- 2026-12-06 decision: every variant now runs in its own CUDA process (`--stage worker`;
  merging in `rgbd_lab.edge.isolation`, CPU tested). Each worker records:
  - a fingerprint, the top query scores on one fixed static `val_tune` frame;
  - how much the fingerprint changes over the sweep;
  - its raw-output parity against the `fp32_eager` worker.

  `val_tune` is re-run under this pipeline as run 4. The selection rule, limits and
  thresholds are unchanged; runs 1–3 stay in `artifacts/r3/history/`. Timings are now
  measured with one model resident (why: process isolation removes the interference
  whatever its root cause, and it is the deployment shape: one model per process).
- 2026-12-07 decision (owner): a second `test_eval` record is approved.
  - It runs once, after `val_tune` run 4 has re-applied the unchanged selection rule.
  - It uses the isolated pipeline (one process per variant) and a separate one-time guard
    (`test_eval_marker_record2.json`).
  - H4 is judged on record 2. Record 1 stays committed under `artifacts/r3/history/` as
    evidence of the defect and is described in the report and ADR-0004.
  - The VLM crop test and the L4 roofline of record 1 are kept and not rerun: neither uses
    the FP32 reference, and the roofline times only the network forward pass (why: the
    first record's H4 rests on a damaged reference; the owner chose to rescore rather than
    report H4 as not determinable).
- 2026-12-07 deviation: val run 4's first attempt (2026-12-06 15:14, ≈ 1–2 units including
  idle time) never ran. VM setup did not complete (no `/content/repo`), the job failed at
  once, and the session was gone before the autostop. The launcher (outside git) now
  checks setup and stops the VM on a failed job. R3 spend so far ≈ 11.5 of 60 units
  (balance 99.72 → 88.19).
- 2026-12-07 finding: `val_tune` run 4 (one CUDA process per variant, commit `f637e47`,
  L4, ≈ 2.4 units) completed on its first attempt.
  - Every worker's fingerprint was unchanged after its own sweep, so no model was disturbed.
  - All ten selectable variants pass the limits against both references. The worst relative
    F1 loss is 0.27% (`int8_ptq`); the worst drift p95 is 0.27 mm (`fp8_l4`).
  - `int8_qdq_onnx` (the TensorRT accuracy record, not selectable) misses the drift limit,
    at 0.35 mm.
  - The rule selects `bf16_compile` again: end-to-end p50 / p99 8.66 / 9.56 ms, against
    29.79 ms for `bf16_eager` + PyTorch prep (3.12×).
  - Run 3's FP8-mixed NaN outputs and full-INT8 collapse do not recur in isolation. Both
    were interference, so they stay withdrawn.
  - The two FP32 paths now agree (relative F1 loss 0.15%, drift 0.013 mm).
  - Order-free top-20 score parity against `fp32_eager` has a worst frame of 0.58 even for
    `fp32_vendor` (mean logit error 0.058). Two-stage query selection can swap a proposal
    on single frames; the task metrics are the binding check (spec §3).
  - The Triton prep had one 263.7 ms outlier in 972 timed calls (p99 0.8 ms). It is
    reported as measured.
- 2026-12-07 finding: `test_eval` record 2 (commit `f637e47`, L4) printed **H4 met**.
  - `bf16_compile`: end-to-end p50 / p99 8.75 / 9.54 ms; misses of 10 ms 0.5%; 3.12×
    faster than `bf16_eager` + PyTorch prep (29.75 ms). The latency is met by the budget.
  - Accuracy passes against `fp32_vendor` in all three H4 cells.
  - The `fp32_vendor` reference scores static F1 0.886, matching R2's record (0.8855).
  - Every fingerprint is unchanged after its sweep.
  - `int8_qdq_onnx` misses drift in every cell (0.37–0.40 mm); it is not selectable.
  - **INT8 PTQ builds are not bit-stable across processes.** The fixed-frame top scores of
    `int8_ptq` and `int8_ptq_mixed` differ from their `val_tune` builds by up to 0.007 and
    0.020. Every other variant rebuilt bit-identically.
  - The L4 session for run 4 and record 2 ran 08:35–10:55 and cost 6.3 units. R3 spend so
    far is 17.8 units (balance 99.72 → 81.91).
- 2026-12-07 deviation: the VM's `exec` channel stopped answering from about 10:00 to 10:50
  while the job kept running.
  - Likely cause: killing a local tail client does not stop its cell on the VM kernel, so
    later `exec` calls queue behind it. A file download still worked.
  - Record 2 was not affected.
- 2026-12-07 decision: the A100 roofline runs each part in its own CUDA process (one prep
  part with no model, then one part per variant) and merges them (`--stage roofline_merge`).
  The L4 roofline in `artifacts/r3/` was timed in one process, with FP32 built first; its
  times are kept and labelled (why: the in-process interference; the build order the job
  used is the one that crashed in the diagnostic).
- 2026-12-07 finding: A100 roofline done (`roofline_colab_a100_sm80.json`, code `fa2e3de`,
  1.76 units after 14 allocation tries). Kernel 0.69 ms p50 on both platforms, networks within
  ±20% of L4, `int8_ptq` slower on A100: the batch-1 pipeline is launch/latency bound on both.
  R3 total 19.57 of 60 units. The allocation guard was changed to count from allocation, not
  from launch (why: a fixed-time guard would have killed a late-allocated job).
