# Roadmap — rgbd-motion-distill-lab

## Problem

Build and rigorously benchmark an **offline 3D RGB-D perception distillation, rolling-shutter / conveyor-motion stress-testing, and edge-ready optimization lab** running 100% on cloud GPUs (**Google Colab A100** and **L4**, zero local GPU usage):

1. **Leak-free RGB-D benchmark & baselines (`R0`):** Pin a strictly permissive real cluttered-object RGB-D dataset (e.g., BOP `YCB-Video` / `HOPE` / `T-LESS` or `OCID`) with calibrated intrinsics, metric depth, and ground-truth instance masks/poses. Freeze scene-disjoint `train_distill` / `val_tune` / `test_eval` splits, build and analytically unit-test the **Global-Shutter Depth vs. Rolling-Shutter RGB + Motion-Blur physics simulator** (`v = 0–250 mm/s`), and measure both a non-learned **depth-geometric baseline** and a heavy permissive **Teacher stack** (e.g., `SAM 2 / SAM 2.1`, Apache-2.0) on `test_eval`.
2. **Rolling-shutter & motion-blur stress benchmark (`R1`):** Sweep conveyor speeds (`0, 100, 150, 200, 250 mm/s`), depth-vs-colour offsets (`τ_dc ∈ [0, 33.3] ms`), rolling-shutter readout times (`T_ro ∈ [20, 30] ms`), and exposure motion blur on `test_eval`. Quantify exactly how uncompensated modality skew blows past the **`≤ 3.0 mm` `p95` 3D centroid error budget**, and verify per-row geometric rolling-shutter + `τ_dc` compensation across static baselines and zero-shot edge candidates (`EfficientViT-SAM`, `RF-DETR-Seg`).
3. **Motion-aware Teacher → Student 3D RGB-D distillation (`R2`):** Generate Teacher pseudo-labels and distill fast, edge-deployable permissive Student architectures (strictly no AGPL/YOLO) on `colab_a100_sm80` — directly comparing **Static-Distilled Student** vs. **Motion-Aware RGB-D Student** (trained with synthetic rolling-shutter skew, temporal jitter, depth noise, and directional motion blur) on isolated, cluttered/touching, and thin/flat regimes.
4. **Edge-ready quantization, ONNX parity, Triton unwarp kernel & roofline (`R3`):** Quantize the winning Student(s) on `colab_l4_sm89` (`FP16`/`BF16` vs. native `L4` `FP8` vs. `INT8` PTQ/QAT + `torch.compile`), verify clean **ONNX export + ORT numerical & task parity** (ready for downstream TensorRT 10.3 deployment), implement a profiler-justified **fused OpenAI Triton kernel** (rolling-shutter unwarp + depth-height projection + RGB-D normalization), benchmark `colab_l4_sm89` vs. `colab_a100_sm80` roofline, and run a targeted **System 2 edge-VLM ROI-crop stress test** (`Qwen3-VL-2B-Instruct` or `Gemma 4 E2B`, Apache-2.0) under motion blur vs. unwarped crops.
5. **Script-generated summary & release audit (`R4`):** Produce one programmatic cross-speed, cross-model, cross-GPU engineering report (`artifacts/summary/`) with fresh-clone CPU tests, Colab spot reproducibility, licence provenance, and privacy hygiene.

## Target Hardware

All GPU execution runs on Google Colab (`colab --auth=adc --config /tmp/rgbd-motion-distill-lab.json`). **The local workstation RTX 3090 is never used** (reserved for concurrent work).

- **Distillation & Heavy Teacher GPU (`colab_a100_sm80`):** Google Colab NVIDIA A100 (Ampere SM 8.0, 40/80 GB HBM2e, ~1.55–2.0 TB/s) for fast Teacher labeling, Student training/distillation, and HBM2e roofline contrast.
- **Real-Time Inference & Quantization GPU (`colab_l4_sm89`):** Google Colab NVIDIA L4 (Ada Lovelace SM 8.9, 22–24 GB GDDR6, ~300 GB/s, **native FP8 Tensor Cores**) for `FP8`/`INT8` quantization, ONNX parity, `torch.compile`, Triton kernel benchmarks, and 30 Hz (`p99 < 10 ms` headroom) latency profiling.

## Gates

### R0 — Dataset Pin, Analytic Motion-Physics Simulator, Depth Baseline & Teacher Oracle *(Cap: 50 CCU)*
Audit licences and pin a real cluttered RGB-D dataset in `ADR-0001` (`benchmarks/PROVENANCE.md`), freeze scene-disjoint `train_distill` / `val_tune` / `test_eval` lockfiles, implement and analytically test the CPU evaluator (3D centroid error in `mm` with cluster-bootstrap 95% upper bound, mask `mAP` / `F1@0.5`, and closed-form rolling-shutter + `τ_dc` forward/inverse physics), and measure the **depth-geometric baseline** plus heavy permissive **Teacher** on clean static `test_eval`.

### R1 — Rolling-Shutter, Temporal-Offset & Motion-Blur Stress Test + Compensation *(Cap: 80 CCU)*
Run the deterministic conveyor-motion stress matrix (`v ∈ {0, 0.10, 0.15, 0.20, 0.25} m/s`, `τ_dc`, `T_ro`, blur, depth noise) across the depth baseline, Teacher, and zero-shot edge candidates (`EfficientViT-SAM L0` / `RF-DETR-Seg Nano` or documented permissive equivalents). Prove where uncompensated skew breaks the `3.0 mm` 3D centroid gate, validate explicit per-row rolling-shutter + `τ_dc` unwarping, and identify failure modes (clutter, touching objects, motion blur) that require distillation (`ADR-0002`).

### R2 — Teacher → Student 3D RGB-D Distillation (`colab_a100_sm80`) *(Cap: 120 CCU)*
Distill permissive, TensorRT-friendly Student architecture(s) using Teacher pseudo-labels and real RGB-D inputs on `colab_a100_sm80`. Run a controlled head-to-head ablation between **Static-Distilled Student** and **Motion-Aware RGB-D Student** (trained with rolling-shutter/blur/depth-noise synthesis), comparing both against the depth baseline and Teacher on clean and moving-conveyor `test_eval` regimes (`ADR-0003`).

### R3 — Edge-Ready Quantization (`FP8`/`INT8`), ONNX Parity, Fused Triton Kernel & VLM Crop Stress *(Cap: 60 CCU)*
Optimize and compress the winning Student on `colab_l4_sm89`: `FP16`/`BF16` vs. native `FP8` vs. `INT8` (PTQ/QAT) + `torch.compile`, verify clean **ONNX** export & parity (`max_abs_error` + full `test_eval` 3D centroid & F1), implement a profiler-justified **fused OpenAI Triton kernel** (rolling-shutter unwarp + depth height-map + RGB-D normalization) verified to `≤ 1e-3`, contrast `L4` vs. `A100` roofline, and measure a small permissive **System 2 VLM** (`Qwen3-VL-2B` / `Gemma 4 E2B`) on motion-blurred vs. compensated ROI crops (`ADR-0004`).

### R4 — Script-Generated Summary Report, Reproducibility & Public Release Audit *(Cap: 20 CCU)*
Generate `artifacts/summary/summary.json`, `artifacts/summary/report.md`, and master figures (3D Centroid `p95` Error vs. Belt Speed `v`, Clutter/Thin-Object F1 vs. Latency Pareto Frontier, Static vs. Motion-Aware Distillation Ablation, Quantization/ONNX Parity & `L4` vs. `A100` Roofline, Fused Triton Unwarp Speedup) purely from committed JSON evidence. Verify fresh-clone CPU tests, Colab spot reproducibility, licence provenance, and privacy hygiene.
