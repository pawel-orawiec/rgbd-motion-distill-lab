# Implementation Plan: Offline 3D RGB-D Distillation & Rolling-Shutter Motion Stress Lab

> **Status:** Gate `R0` Plan Brief approved (2026-12-04; ready for autonomous execution)  
> **Target Implementer:** Strong autonomous engineering agent (e.g., Gemini Neon, Claude Opus 5.5, or GPT 6.2 Sol) working under [`AGENTS.md`](../AGENTS.md)  
> **Hardware Envelope:** **100% Google Colab GPU** (`colab_a100_sm80` HBM2e + `colab_l4_sm89` native FP8, cumulative cap **≤ 330 CCU**; owner is prepared to expand compute-unit balance if needed to keep velocity high). **Zero local RTX 3090 GPU usage** (workstation is CPU-only for code, tests, plots, and CLI orchestration).  
> **Design Philosophy:** Define sharp, falsifiable 3D perception & sensor-physics hypotheses, non-negotiable anti-leakage / metric-geometry invariants, and generous CCU budgets — while giving the implementing agent genuine engineering autonomy over dataset curation, Teacher/Student architectures, distillation losses, and custom GPU kernels.

---

## 0. Executive Summary & Core Hypotheses

### 0.1 Why This Project Exists (Anti-Slop Framing)
Most 2D/3D perception benchmarks evaluate models on **static, perfectly synchronized RGB-D frames**. When deployed over a real moving conveyor with an active-stereo camera (such as a top-down sensor combining **Global-Shutter Depth** at `1280×800 @ 30 fps` with **Rolling-Shutter RGB** at `1280×720 @ 30 fps` at `z_w ≈ 0.50 m`), four real-world failure modes break static pipelines:
1. A depth-vs-colour timestamp offset `τ_dc` (up to `33.3 ms`) plus rolling-shutter row readout `T_ro` (`20–30 ms`) creates `3–8 mm` of cross-modal misalignment at `100–250 mm/s` — exceeding a `3.0 mm` 3D pick-centroid budget even with a perfect segmenter.
2. Pure depth-plane + connected-components baselines excel on isolated rigid blocks but collapse on **touching/cluttered parts, thin/flat items (< 5 mm), and noisy stereo edges**.
3. Heavy open-vocabulary Teachers (`SAM 2 / SAM 2.1`) cannot meet a 30 Hz real-time System 1 latency budget (`< 10 ms` `p99` headroom inside `33.3 ms`), while naive static distillation leaves small Students brittle under motion blur and residual RGB-D skew.
4. Edge deployment requires **strictly permissive** models (`Apache-2.0`/`MIT`/`BSD`, zero AGPL) with verified **ONNX export parity** and **`INT8`/`FP8` quantization accuracy** — not just PyTorch checkpoints.

This repository isolates and solves these perception and physics bottlenecks offline on cloud GPUs (`A100` + `L4`), testing four concrete hypotheses:

| ID | Hypothesis | How We Falsify / Verify It |
| :--- | :--- | :--- |
| **H1 (Sensor Physics > Static mAP)** | At conveyor speeds `v = 0.10–0.25 m/s`, uncompensated Global-Shutter Depth vs. Rolling-Shutter RGB skew (`τ_dc` + per-row `T_ro`) and RGB motion blur inflate 3D centroid `p95` error well past `3.0 mm` even for a strong static segmenter; explicit per-row geometric unwarping + `τ_dc` compensation restores `p95` 3D centroid error cleanly under `3.0 mm`. | Gate `R1`: speed & offset sweep (`v ∈ {0, 0.10, 0.15, 0.20, 0.25} m/s`) comparing uncompensated vs. frame-level vs. per-row compensated RGB-D fusion with cluster-bootstrap 95% upper confidence bounds. |
| **H2 (Learned RGB-D Beats Pure Depth in Clutter)** | A non-learned depth-plane height-threshold baseline meets `≤ 3.0 mm` on isolated tall objects but degrades sharply (`≥ 15–20 pp` lower instance F1) on **touching/cluttered and thin/flat** objects; an RGB-D distilled Student closes the clutter/thin-object gap while preserving `≤ 3.0 mm` 3D centroid `p95`. | Gate `R0` & `R2`: stratified regime breakdown (`isolated`, `cluttered_touching`, `thin_or_low_height`, `overall`) on frozen scene-disjoint `test_eval`. |
| **H3 (Motion-Aware Distillation > Static Distillation)** | Distilling the Student with **physically faithful rolling-shutter skew, `τ_dc` residual jitter, directional motion blur, and stereo depth noise** yields measurably lower 3D centroid `p95` error and higher instance F1 under moving-conveyor stress (`0.15–0.25 m/s`) than an identical Student distilled on clean static frames alone. | Gate `R2`: controlled A/B distillation ablation on `colab_a100_sm80` evaluated on identical frozen moving-conveyor stress seeds. |
| **H4 (Edge-Ready Compression, ONNX & Fused Triton Unwarp)** | Quantizing the winning RGB-D Student (`INT8` / native `L4` `FP8`) with verified `ONNX` export parity and replacing PyTorch/OpenCV RGB-D rolling-shutter unwarp + preprocessing with a **fused OpenAI Triton kernel** achieves **`p99 < 10.0 ms` at `bs=1` on `L4`** (≥ 2.5× faster than eager `BF16`, leaving > 20 ms headroom inside 33.3 ms) with `< 1.5%` relative mask F1 loss and `< 0.3 mm` 3D centroid drift. | Gate `R3`: Rule-1 synchronized timing (`bs=1` on `L4` + `A100` roofline), `torch.profiler`/`nsys` breakdown, Triton parity (`≤ 1e-3`), ONNX Runtime parity, and full `test_eval` verification. |

---

## 1. Google Colab CCU Budget & Zero-Local-GPU Policy

All GPU compute runs on **Google Colab** (`colab --auth=adc --config /tmp/rgbd-motion-distill-lab.json`), keeping the local workstation's RTX 3090 100% free. The owner prioritizes high engineering velocity over micro-optimizing CCU spend (and can expand the monthly compute-unit tier if needed), while still maintaining clean anti-leak VM hygiene.

| Gate | Cloud GPU Usage | Soft Target | Hard Cap (Stop & Ask) |
| :--- | :--- | ---: | ---: |
| **`R0`** | `colab_l4_sm89` / `colab_a100_sm80`: RGB-D dataset download & freeze, depth-geometric baseline, permissive Teacher (`SAM 2`) clean baseline | 15–30 CCU | **50 CCU** |
| **`R1`** | `colab_l4_sm89` / `colab_a100_sm80`: rolling-shutter + `τ_dc` + motion-blur speed sweep across depth baseline, Teacher, and zero-shot edge models (`EfficientViT-SAM` / `RF-DETR-Seg`) | 25–50 CCU | **80 CCU** |
| **`R2`** | `colab_a100_sm80`: Teacher pseudo-labeling + Static vs. Motion-Aware RGB-D Student distillation (≥ 2 architectures or fusion ablations) | 50–90 CCU | **120 CCU** |
| **`R3`** | `colab_l4_sm89` + `colab_a100_sm80`: `FP8`/`INT8` quantization, ONNX parity, `torch.compile`, fused Triton unwarp kernel, `L4` vs. `A100` roofline + System 2 VLM crop stress test | 25–45 CCU | **60 CCU** |
| **`R4`** | CPU-only programmatic report & plots + quick `L4` spot reproducibility check | 0–10 CCU | **20 CCU** |
| **Total** | High-velocity end-to-end execution | **~115–225 CCU** | **330 CCU** |

**Operational rules (non-negotiable):**
- Always pass `--auth=adc --config /tmp/rgbd-motion-distill-lab.json` (strictly isolated from any concurrent Colab project!).
- Run `colab --auth=adc usage` before any `A100` job or run expected to exceed 15 CCUs, and log actual CCU delta in the decision log and artifact provenance.
- Default to `colab --auth=adc run` (auto-teardown). If a persistent session (`colab new -s rgbd-...`) is used to retain downloaded RGB-D datasets across steps, **always** stop *your own named session* (`colab stop -s rgbd-...`) before ending a turn or gate (never touch sessions belonging to other projects).
- Keep large datasets and checkpoints off the local root disk (on Colab `/content/` ephemeral storage, or `/data/rgbd-motion-distill-lab/` if anything is cached locally).

---

## 2. Gate-by-Gate Plan (With Explicit Agent Design Space)

### Gate R0 — Dataset Pin, Analytic Motion-Physics Simulator, Depth Baseline & Teacher Oracle *(Cap: 50 CCU)*

**Objective:** Lock a real, cluttered, strictly permissive RGB-D dataset with metric depth and ground-truth 3D poses/masks, prove our rolling-shutter & temporal-offset physics simulator with closed-form unit tests, and establish clean static baselines (non-learned depth-geometric vs. heavy permissive Teacher).

**Agent Design Space (investigate, decide, and document in `docs/adr/0001-dataset-physics-and-baselines.md`):**
1. **Public Real RGB-D Clutter Dataset Pin (strictly permissive!):**
   - Audit exact download URLs, formats, depth units, camera intrinsics, and licences in `benchmarks/PROVENANCE.md`.
   - *Top permissive candidates (check availability & download speed directly from Colab):*
     - **BOP Benchmark datasets on Hugging Face (`bop-benchmark`)**, e.g., **`YCB-Video`** (MIT, 92 real RGB-D scenes, cluttered tabletop objects, metric depth + exact 6D poses + instance masks), **`HOPE`** (CC-BY / permissive household clutter), **`T-LESS`** (CC-BY / industrial texture-less parts — awesome for industrial realism!), or **`LM-O`** (occluded clutter). Combining a curated multi-scene subset (e.g., 15–30 scenes across `train_distill` / `val_tune` / `test_eval` with ≥ 400–800 `test_eval` frames and ≥ 2,000+ object instances) keeps downloads fast on Colab while giving rich statistical power!
     - **OCID (Object Clutter Indoor Dataset)** — real RGB-D tabletop/floor clutter with instance masks and plane support (verify licence cleanly before use).
   - **Strict anti-leakage split rule:** Split **strictly by scene/sequence ID** (`train_distill` / `val_tune` / `test_eval` have zero overlapping scene IDs). Freeze exact frame lists, scene IDs, object-regime labels (`isolated`, `cluttered_touching`, `thin_or_low_height`), and SHA-256 checksums in `benchmarks/frozen/rgbd-eval-v1.lock.json`.
   - **Metric 3D Ground Truth:** Derive ground-truth 3D object centroids (and supporting plane / height above plane) in **millimetres (`mm`)** directly from calibrated depth + ground-truth instance masks (cross-checked against ground-truth 6D pose translation when BOP poses are available!).
2. **Conveyor & Sensor Motion-Physics Simulator (`src/rgbd_lab/physics/`):**
   - Model an active-stereo industrial RGB-D camera mounted at `z_w ≈ 0.50 m` above a moving conveyor (`+X` aligned along image `+u` within configurable yaw):
     - **Global-Shutter Depth (`D`):** captured instantaneously at `t_depth` (subject to realistic stereo disparity noise `σ_z(z)` and optional flying-pixel edge dropout).
     - **Rolling-Shutter RGB (`I_rgb`):** row `r ∈ [0, H-1]` captured at `t_rgb(r) = t_depth + τ_dc + (r / (H - 1) - 0.5) · T_ro`, where `τ_dc ∈ [0, 33.3] ms` and `T_ro ∈ [20, 30] ms`.
     - **Physical Pixel Displacement & Warp:** For each pixel at metric depth `Z(u, v)` and belt speed `v` (m/s), compute exact induced image-plane shift `Δu(u, v) = (f_x / Z(u, v)) · v · (t_rgb(v) - t_depth)` (generalized cleanly for arbitrary conveyor direction vector in camera coordinates!) plus directional exposure motion blur (`t_exp ∈ [2, 10] ms`) via depth-aware/occlusion-safe forward/backward resampling.
     - **Inverse Geometric Compensation (`unwarp_rgb_to_depth_time`):** Given calibrated `(v, τ_dc, T_ro, K, T_camera_conveyor)` (plus controlled calibration residual noise `σ_τ`, `σ_T_ro`, `σ_v` for realism!), warp rolling-shutter RGB back to `t_depth` so RGB masks and depth heights align geometrically.
   - Must pass **closed-form analytic unit tests** (`tests/test_motion_physics.py`) verifying exact pixel skew, exact 3D shift in `mm` (`atol < 1e-4 mm` noise-free), and exact recovery under inverse compensation!
3. **Clean Static Baselines on `test_eval`:**
   - **Baseline 1 — Non-learned Depth-Geometric Baseline:** RANSAC support-plane removal + height-above-plane thresholding + connected components / Euclidean clustering (pure geometry, zero training — directly mirrors an industrial fallback).
   - **Baseline 2 — Heavy Permissive Teacher Oracle:** e.g., **SAM 2 / SAM 2.1** (`Apache-2.0`, Hiera-Large or Base+, prompted by depth-proposals or automatic mask generation + 3D centroid back-projection) evaluated on `test_eval` (`colab_l4_sm89` or `colab_a100_sm80`) with Rule-1 timing and peak VRAM.

**Exit Criteria (`R0`):**
- [ ] `docs/adr/0001-dataset-physics-and-baselines.md` and `benchmarks/PROVENANCE.md` committed with verified permissive licences.
- [ ] Frozen scene-disjoint manifests (`benchmarks/frozen/rgbd-eval-v1.lock.json`) committed; all CPU tests (`ruff`, `mypy`, `pytest` including analytic physics + split-leakage + 3D centroid bootstrap CI + platform guards) pass with `CUDA_VISIBLE_DEVICES=""`.
- [ ] Clean static `test_eval` results for Depth-Geometric Baseline and Teacher Oracle committed in `artifacts/r0/` with Rule-1 timing & VRAM.
- [x] Total `R0` Colab spend logged and `≤ 50 CCU`; project Colab sessions stopped.

---

### Gate R1 — Rolling-Shutter, Temporal-Offset & Motion-Blur Stress Benchmark + Compensation *(Cap: 80 CCU)*

**Objective:** Quantify how real conveyor motion breaks RGB-D 3D perception and validate geometric compensation across baselines and zero-shot edge candidates before spending GPU hours on distillation.

**Agent Design Space (document in `docs/adr/0002-motion-stress-and-compensation.md`):**
1. **Deterministic Conveyor-Motion Stress Matrix (`benchmarks/frozen/motion-stress-v1.lock.json`):**
   - Sweep belt speeds `v ∈ {0.0, 0.10, 0.15, 0.20, 0.25} m/s` across realistic sensor parameters (nominal: `τ_dc = 16.7 ms` and worst-case `33.3 ms`, `T_ro = 25.0 ms`, exposure blur `t_exp = 5.0 ms`, realistic stereo depth noise + calibration estimation residual `σ_τ = 1.0 ms`).
   - Compare **three fusion modes**:
     1. *Uncompensated RGB-D* (naive spatial alignment only — proves H1 failure mode),
     2. *Frame-level `τ_dc`-only compensation* (ignores per-row rolling shutter `T_ro`),
     3. *Full per-row Rolling-Shutter + `τ_dc` compensation* (including realistic residual calibration error!).
2. **Zero-Shot Edge Candidate Screening (Strictly Permissive, Edge-Deployable!):**
   - Benchmark zero-shot permissive System 1 edge candidates directly on clean and motion-stressed `test_eval` (`colab_l4_sm89`):
     - **EfficientViT-SAM (L0 / L1)** (MIT Han Lab, Apache-2.0 — prompted by depth-geometric proposals!),
     - **RF-DETR-Seg (Nano / Small)** (Apache-2.0 — class-agnostic / fine-tune baseline check),
     - Plus the Depth-Geometric baseline and Teacher Oracle from `R0`.
   - Record **3D centroid error (`p50`, `p95` + cluster-bootstrap 95% upper bound, `p99`, `max` in `mm`)**, **instance mask `mAP` / `F1@0.5`**, **per-regime breakdown** (`isolated`, `cluttered_touching`, `thin_or_low_height`), and Rule-1 latency (`bs=1` on `L4`).
   - Diagnose exact failure taxonomy (e.g., where unwarped RGB still suffers directional motion blur, where depth proposals merge touching parts, and where thin objects vanish from depth).

**Exit Criteria (`R1`):**
- [x] Full speed-sweep and compensation comparison committed in `artifacts/r1/` proving/falsifying `H1` with paired cluster-bootstrap 95% CIs.
- [x] Zero-shot edge candidates (`EfficientViT-SAM` / `RF-DETR-Seg` or documented permissive equivalents) benchmarked on clean + moving `test_eval` with Rule-1 `L4` timing.
- [x] `docs/adr/0002-motion-stress-and-compensation.md` selects the exact Student architecture(s) and distillation targets for Gate `R2`.
- [x] Total `R1` spend `≤ 80 CCU`; project Colab sessions stopped.

---

### Gate R2 — Teacher → Student 3D RGB-D Distillation (`colab_a100_sm80`) *(Cap: 120 CCU)*

**Objective:** Distill fast, edge-deployable permissive RGB-D Student model(s) on `colab_a100_sm80` and run a rigorous A/B test of **Static Distillation vs. Motion-Aware RGB-D Distillation**.

**Agent Design Space (design & document in `docs/adr/0003-distillation-and-motion-training.md`):**
1. **Teacher Pseudo-Label Generation (`train_distill` only — zero `test_eval` touch!):**
   - Generate dense Teacher supervision on `train_distill` (class-agnostic instance masks, soft mask logits / boundary maps, and/or Teacher feature maps from `SAM 2` + metric height-above-plane maps).
   - Compare Teacher pseudo-label supervision vs. dataset ground-truth labels cleanly so it is transparent how much accuracy comes from Teacher distillation vs. supervised RGB-D fusion.
2. **Edge-Deployable Student Architecture(s) (strictly Apache-2.0 / MIT, clean ONNX export, NO AGPL!):**
   - Design/adapt at least **one compact end-to-end 4-channel RGB-D (or RGB + Height-Above-Plane + Surface-Normal) Student** that avoids heavy multi-stage prompting overhead (e.g., fine-tuned/distilled `RF-DETR-Seg Nano`, distilled `EfficientViT-SAM` student encoder/decoder, or a lean `ConvNeXt-Tiny`/`MobileOne`/`ResNet-34` FPN/Mask2Former-lite RGB-D instance/boundary + 3D centroid head) — and optionally compare **two contrasting Student designs** (e.g., *Depth-Prompted EfficientViT-SAM* vs. *Single-Pass 4-Channel RGB-D Student*)!
   - Target Student footprint: easily fits inside a 16 GB edge unified-memory envelope alongside a 2B–4B VLM and runs fast at `bs=1` (`< 10 ms` target after Gate `R3`).
3. **Controlled Distillation A/B (Testing H2 & H3):**
   - Train two strictly matched runs (same architecture, seed, epochs, optimizer, compute budget):
     1. **`student_static`:** distilled on clean static RGB-D frames from `train_distill`.
     2. **`student_motion_aware`:** distilled with on-the-fly **physical conveyor-motion augmentation** (random `v ∈ [0, 0.25] m/s`, residual uncompensated `τ_dc` / `T_ro` jitter, directional motion blur, realistic stereo depth noise/dropout, and lighting/contrast jitter).
   - Select checkpoints strictly on `val_tune`; evaluate final frozen checkpoints ONCE on `test_eval` across clean + moving-conveyor stress suites (`0, 0.10, 0.15, 0.20, 0.25 m/s`), stratified by `isolated`, `cluttered_touching`, and `thin_or_low_height`.

**Exit Criteria (`R2`):**
- [x] Controlled `student_static` vs. `student_motion_aware` vs. Depth-Geometric Baseline vs. Teacher comparison committed in `artifacts/r2/` with paired 95% bootstrap CIs (testing `H2` and `H3`).
- [x] Stratified clutter / thin-object / speed-sweep results recorded honestly (including any missed targets or edge cases).
- [x] `docs/adr/0003-distillation-and-motion-training.md` selects the winning Student checkpoint(s) for Gate `R3`.
- [x] Total `R2` spend `≤ 120 CCU`; project Colab sessions stopped.

---

### Gate R3 — Edge-Ready Quantization (`FP8`/`INT8`), ONNX Parity, Fused Triton Kernel & System 2 VLM Crop Stress *(Cap: 60 CCU)*

**Objective:** Turn the winning distilled Student into a **sub-10 ms, quantized, ONNX-verified, profiler-backed perception pipeline** on `colab_l4_sm89`, contrast `L4` vs. `A100` roofline, and verify downstream VLM crop robustness under motion blur.

**Agent Design Space (profile first, optimize second, document in `docs/adr/0004-edge-optimization-and-vlm-stress.md`):**
1. **Stage-Level Profiling (`profiling/`):**
   - Profile the full end-to-end frame pipeline on `colab_l4_sm89` (`torch.profiler` / `nsys`): RGB-D rolling-shutter unwarp + plane-height projection + normalization → Student forward pass → mask/connected-component/centroid 3D back-projection.
   - Quantify exact millisecond shares (`p50`, `p95`, `p99`, `max` at `bs=1`) against the `33.3 ms` (30 Hz) frame period and `10.0 ms` System 1 budget.
2. **Quantization & Compiler Optimization (`L4` SM 8.9 + `A100` SM 8.0 Roofline):**
   - Benchmark on `colab_l4_sm89`: `FP32`/`BF16` eager → `BF16` `torch.compile` → **native Ada `FP8`** (`torchao` / `_scaled_mm`) → **`INT8` PTQ / QAT** (critical because edge SoCs like Orin lack native FP8 and use INT8 TensorRT!).
   - Verify **ONNX export & ONNX Runtime CUDA/TensorRT-EP parity** (static `bs=1` export, `max_abs_error` on logits/masks, and full `test_eval` 3D centroid `p95` + F1) so the exported graph is genuinely ready for downstream TensorRT 10.3 compilation.
   - Run matched Rule-1 timing on **`colab_a100_sm80`** vs. **`colab_l4_sm89`** to separate memory-bandwidth vs. compute vs. launch-overhead bottlenecks.
3. **Custom Fused OpenAI Triton Kernel (Profiler-Driven):**
   - Implement a fused **OpenAI Triton** GPU kernel combining **per-row rolling-shutter RGB unwarping + depth-to-height-above-plane conversion + RGB-D tensor normalization & layout cast** in a single VRAM pass (eliminating multiple intermediate image-sized memory round-trips!).
   - Verify numerical parity (`max_abs_error ≤ 1e-3` against PyTorch reference) and Rule-1 speedup on `L4` and `A100`.
4. **Targeted System 2 Edge-VLM ROI-Crop Stress Test:**
   - Using a strictly permissive 2B–4B VLM candidate (e.g., **`Qwen3-VL-2B-Instruct`** or **`Gemma 4 E2B`**, verified Apache-2.0 from model card), run a focused ablation on cropped object ROIs extracted from `test_eval` (`static clean` vs. `uncompensated moving 200 mm/s` vs. `compensated moving 200 mm/s`): measure exact semantic classification / attribute / OCR degradation caused by rolling-shutter skew & motion blur and how much our geometric compensation recovers!

**Exit Criteria (`R3`):**
- [x] Before/after profiling breakdown, quantization matrix (`BF16`/`FP8`/`INT8` + `torch.compile`), ONNX parity check, and `L4` vs. `A100` roofline committed in `artifacts/r3/`.
- [x] Fused OpenAI Triton RGB-D unwarp/prep kernel committed, unit-tested to `≤ 1e-3` parity, and benchmarked with Rule-1 timing.
- [x] System 2 VLM ROI-crop motion-stress results committed in `artifacts/r3/`.
- [x] Target checked honestly: `p99 < 10.0 ms` (`bs=1` on `L4`, or ≥ 2.5× speedup vs. eager), `< 1.5%` relative mask F1 loss, `< 0.3 mm` centroid drift vs. `BF16` (or honest `missed` root-cause report).
- [x] `docs/adr/0004-edge-optimization-and-vlm-stress.md` committed; `R3` spend `≤ 60 CCU`; project Colab sessions stopped.

---

### Gate R4 — Script-Generated Summary Report, Reproducibility & Public Release Audit *(Cap: 20 CCU)*

**Objective:** Produce one crisp, script-generated engineering report and verify fresh-clone reproducibility, licence hygiene, and clean handoff artifacts.

**Exit Criteria (`R4`):**
- [x] Script-generated `artifacts/summary/summary.json`, `artifacts/summary/report.md`, and master figures (`artifacts/summary/figures/`):
  1. **3D Centroid `p95` Error (mm) vs. Conveyor Speed (`0–250 mm/s`)** — Uncompensated vs. Frame-Compensated vs. Per-Row Rolling-Shutter Compensated (with `3.0 mm` gate line),
  2. **Regime Breakdown (`Isolated` vs. `Cluttered/Touching` vs. `Thin/Flat`)** — Depth Baseline vs. Teacher vs. Static Student vs. Motion-Aware Student,
  3. **Accuracy / 3D Precision vs. `L4` `p99` Latency Pareto Frontier** (with `10 ms` System 1 budget and `33.3 ms` 30 Hz frame period),
  4. **Fused OpenAI Triton Unwarp/Prep Kernel Speedup & `L4` vs. `A100` Roofline**,
  5. **System 2 VLM ROI-Crop Accuracy Under Motion Blur & Skew** (uncompensated vs. compensated).
- [x] Fresh-clone CPU quality gates (`ruff`, `mypy`, `pytest`) pass with `CUDA_VISIBLE_DEVICES=""`; quick `L4` spot reproducibility check confirms committed artifacts match within tolerance. *(2026-12-07: fresh clone passes; the selected `bf16_compile` reproduces F1, drift and p99 within tolerance, but its p99 of 10.48 ms is above 10 ms; the `fp32_vendor` reference p99 **missed** (+10.9% against ±10%); see `artifacts/r4/README.md`.)*
- [x] Full licence audit (`benchmarks/PROVENANCE.md` + `LICENSE`, zero GPL/AGPL/NC assets) and privacy audit (zero employer, client, financial, or private HQ references); cumulative CCU spend logged and `≤ 330 CCU`.

---

## 3. Key Risks & Practical Stop Rules

| Risk | Likelihood | Concrete Mitigation / Stop Rule |
| :--- | :--- | :--- |
| **Large BOP / RGB-D archives slow to download on ephemeral Colab VMs** | High | Pick a clean, fast-fetching Hugging Face dataset (`bop-benchmark` individual splits/chunks) and freeze a curated multi-scene subset (e.g., 15–30 diverse scenes, `< 5–10 GB` compressed) rather than downloading 100 GB of unused sequences. Verify download speed in a `< 2 CCU` smoke test in `R0`. |
| **Dataset has non-metric or noisy/uncalibrated depth** | Medium | Verify depth units, intrinsics `K`, and 3D back-projection against ground-truth 6D poses (when available) in `R0` before freezing splits. Reject any sequence with missing/corrupt depth. |
| **Synthetic rolling-shutter warp introduces artificial interpolation artifacts** | Medium | Validate forward warp + inverse unwarp on closed-form synthetic scenes (`tests/test_motion_physics.py`) and compare bilinear/bicubic/depth-aware splatting in `ADR-0001` so motion-aware training does not overfit to warp artifacts. |
| **AGPL / non-commercial licence trap (e.g., Ultralytics YOLO or NC dataset)** | Medium | Strictly audit every dataset and checkpoint card before downloading (`benchmarks/PROVENANCE.md`). Ultralytics YOLO is strictly prohibited. Stop and ask before touching any non-Apache/MIT/BSD/CC-BY/CC0 asset. |
| **Colab VM collision with concurrent project (`vla-quant-control-lab`)** | Medium | Always pass `--config /tmp/rgbd-motion-distill-lab.json`, prefix named sessions with `rgbd-`, and only stop sessions created by this project (`colab stop -s rgbd-...`). |
| **Accidental use of local RTX 3090** | Low (strictly guarded) | Prefix all local workstation commands with `CUDA_VISIBLE_DEVICES=""` and enforce a unit test/guard rejecting local GPU execution. |

---

## Decision log

- 2026-12-04 decision: Initialized `rgbd-motion-distill-lab` as a standalone, 100% Google Colab GPU (`colab_a100_sm80` + `colab_l4_sm89`, zero local RTX 3090 usage) offline 3D RGB-D distillation, rolling-shutter/conveyor-motion stress-testing, and edge-ready quantization/ONNX/Triton lab (`R0`–`R4`, Gate `R0` cap 50 CCU, cumulative cap 330 CCU).
- 2026-12-04 decision: Gate R0 closed. Dataset T-LESS (CC BY 4.0) frozen as `rgbd-eval-v1`; static baselines measured on `colab_a100_sm80` (L4 capacity unavailable); spend ≈ 10–12 CCU. Details and findings in `docs/specs/r0-dataset-physics-and-baselines.md` (decision log) and `docs/adr/0001-dataset-physics-and-baselines.md`.
- 2026-12-04 finding: H2 (depth baseline degrades on clutter) is supported for clutter: depth-geometric F1@0.5 drops 24 pp from isolated (0.904) to touching (0.665) on `test_eval`. The thin/flat half of H2 cannot be tested on T-LESS (1 thin instance).
- 2026-12-04 finding: H1's target "compensation restores p95 < 3.0 mm" is at risk independent of motion: the static GT-box oracle already has centroid p95 3.97 mm against GT. R1 will report motion-induced error against each method's static prediction as well as against GT; the H1 threshold itself is not changed.
- 2026-12-04 decision (owner): The thin/flat regime gap is accepted until the physical-camera tests. H1 is judged primarily on motion-only centroid error, with the 3.0 mm target against GT kept and reported alongside. Gate R1 brief approved (≤ 80 CCU).
- 2026-12-05 decision: Gate R1 closed on `colab_l4_sm89` (≤ 9.27 CCU). H1 is falsified under its pre-registered rule: compensation restores motion-only p95 UCB95 to ≤ 1.06 mm in every cell, but uncompensated motion stays under 3 mm at 100 mm/s with a 16.7 ms offset, and the GT floor is above 3 mm even when static. The R2 student is RF-DETR-Seg (ADR-0002). Details in `docs/specs/r1-motion-stress-and-compensation.md` and `artifacts/r1/`.
- 2026-12-05 decision (owner): Plan Brief `rgbd-r2` approved as drafted (cap 120 CCU); the provisional R2 work (commits `9d39ffc`…`9377e1e`) was re-checked against the approved text, which is unchanged, so it stands. H1 keeps its falsified verdict as the R1 gate result; the per-speed restatement ("correction keeps motion-only p95 under 3 mm at all speeds; uncompensated error exceeds 3 mm from 100 mm/s at the 33.3 ms offset and from 150 mm/s at 16.7 ms") is carried as a finding in the final report, not as a new hypothesis.
- 2026-12-06 decision: Gate R2 closed (≈ 101.3 CCU of 120; sessions stopped). H2 supported under its pre-registered rule (touching F1 0.851 vs. 0.665); its "≤ 3.0 mm centroid p95" wording missed (16.7 mm vs GT; Teacher-label floor). H3 falsified under its pre-registered rule (F1 +0.027 with CI > 0, centroid vs GT not better); without correction the motion-aware student's motion-only p95 is ≤ 3.45 mm vs. up to 13.5 mm. R3 optimises `student_motion_aware` (ADR-0003). Details in `docs/specs/r2-distillation-and-motion-training.md` and `artifacts/r2/`.
- 2026-12-07 decision: Gate R3 closed (19.57 CCU of 60; sessions stopped). H4 met on the owner-approved `test_eval` record 2: `bf16_compile` + fused Triton prep, end-to-end p99 9.54 ms on `colab_l4_sm89` (3.12× vs. FP32 eager), every accuracy cell within limits. Variants built in one CUDA process changed each other's outputs, so every variant runs in its own process; record 1 is kept as evidence. The Triton kernel takes 0.69 ms p50 on both L4 and A100 (launch/latency bound). Per-row correction raises the VLM's crop count agreement from 0.725 to 0.887. Details in `docs/specs/r3-edge-optimization-and-vlm-stress.md` and ADR-0004. Cumulative spend R0–R3 ≈ 140–142 of 330 CCU.
- 2026-12-07 decision: Gate R4 closed (0.23 CCU of 20; cumulative R0–R4 ≈ 140–142 of 330; sessions stopped). The cross-gate report and five figures are generated from committed evidence, and a fresh clone at `9fe4b0f` passes every CPU gate and regenerates them byte for byte. The L4 spot check reproduces accuracy and the paired Triton-vs-PyTorch prep check exactly. Latency moved between VMs (`fp32_vendor` p99 +10.9%, a miss; `bf16_compile` +9.7% to 10.48 ms), so H4's thin margin is stated in the report. The audit's tree scan is clean, its only history hits are reviewed synthetic test inputs, and the owner accepted the flagged permissive library licences. Publishing waits for the owner.
