# rgbd-motion-distill-lab

Offline **3D RGB-D Perception Distillation, Global-Shutter Depth vs. Rolling-Shutter RGB Stress Testing, and Edge-Ready Quantization Lab** running 100% on cloud GPUs (**Google Colab A100** and **L4**, zero local GPU contention).

**Status:** Gates `R0`–`R4` complete (2026-12-07), including the cross-gate report, the reproducibility check and the release audit. Full results: [`artifacts/summary/report.md`](artifacts/summary/report.md), generated from the committed evidence, with every number traced to its source file in [`summary.json`](artifacts/summary/summary.json).

## Results in brief

All numbers are on the frozen, scene-disjoint T-LESS `test_eval` split unless noted.

| Hypothesis | Verdict | Key evidence |
|---|---|---|
| H1: uncorrected conveyor motion pushes the 3D centroid p95 past 3.0 mm, and per-row rolling-shutter correction brings it back | **falsified** by its pre-registered rule | uncorrected motion-only p95 stays at 2.1 mm at 100 mm/s (16.7 ms offset), under the budget; per-row correction brings every moving cell to p95 UCB95 ≤ 1.06 mm ([R1](artifacts/r1/README.md), [ADR-0002](docs/adr/0002-motion-stress-and-compensation.md)) |
| H2: a distilled student closes the depth baseline's clutter gap | **supported** | touching-object F1@0.5 0.851 vs. 0.665 for the depth baseline; the 3.0 mm centroid target is **missed** (16.7 mm p95 against ground truth, set by label quality) ([R2](artifacts/r2/README.md)) |
| H3: motion-aware training beats static training under uncorrected motion | **falsified** by its pre-registered rule | F1 +0.027, centroid not better ([ADR-0003](docs/adr/0003-distillation-and-motion-training.md)) |
| H4: the optimised pipeline meets 10 ms p99 at batch 1 within the accuracy limits | **met** | BF16 + `torch.compile` with CUDA graphs and a fused Triton pre-processing kernel: 9.54 ms p99 end to end on an L4, 3.12× faster than FP32 eager, every accuracy cell within limits ([R3](artifacts/r3/README.md), [ADR-0004](docs/adr/0004-edge-optimization-and-vlm-stress.md)). The margin is thin: a re-run on another L4 VM reproduced accuracy exactly, but p99 rose to 10.48 ms on the tuning split ([R4 spot check](artifacts/r4/README.md)) |

Other findings: student models built in one CUDA process changed each other's outputs, so every variant is measured in its own process; the fused kernel takes 0.69 ms on both L4 and A100 (launch-bound, not bandwidth-bound); per-row correction raises an edge VLM's crop object-count agreement from 0.725 to 0.887 at 200 mm/s.

## Reproduce (CPU only)

```bash
uv sync
CUDA_VISIBLE_DEVICES="" uv run pytest
CUDA_VISIBLE_DEVICES="" uv run --extra plots python -m rgbd_lab.report   # regenerates artifacts/summary/
```

GPU runs use Google Colab; the job scripts are in `benchmarks/colab/` and every artifact records its platform, versions, commit and checkpoint hashes. A fresh-clone check is recorded in [`artifacts/r4/fresh_clone.json`](artifacts/r4/fresh_clone.json).

## Motivation

Deploying real-time 3D RGB-D perception above a moving industrial conveyor (e.g., active-stereo global-shutter depth paired with rolling-shutter RGB at `100–250 mm/s`) fails in ways that standard static 2D benchmarks completely hide:

1. **Global-Shutter Depth vs. Rolling-Shutter RGB Skew:** Even when depth and colour are perfectly calibrated spatially, a `15–33 ms` depth-to-colour timestamp offset (`τ_dc`) plus a `20–30 ms` rolling-shutter readout sweep (`T_ro`) displaces moving objects by `3–8 mm` between modalities — blowing past a `3.0 mm` 3D pick-centroid error budget before any neural network even runs.
2. **Clutter, Touching Objects, and Thin Parts Break Pure Depth Baselines:** Simple belt-plane removal + height-map connected components works well on isolated tall blocks, but merges touching objects and misses thin/flat or low-SNR parts. Conversely, heavy open-vocabulary Teachers (e.g., SAM 2) cannot run at 30 Hz on an edge SoC.
3. **Static Distillation Fails Under Motion Blur & Modality Lag:** Distilling a fast edge Student solely on static RGB-D frames leaves it fragile to directional motion blur and residual colour-depth skew. Training with physically faithful conveyor-motion synthesis — and validating `FP8`/`INT8` quantization, ONNX export parity, and a fused OpenAI Triton unwarping/preprocessing kernel — de-risks downstream edge deployment before touching physical hardware.

## Target Hardware

All GPU execution runs on **Google Colab** via `colab --auth=adc` (zero local GPU usage).

| Platform Flag | Accelerator | Architecture & Memory | Primary Role in This Project |
| :--- | :--- | :--- | :--- |
| `colab_a100_sm80` | Google Colab NVIDIA A100 | Ampere SM 8.0, 40/80 GB HBM2e (~1.55–2.0 TB/s) | Teacher pseudo-label generation (SAM 2 / open-vocab), motion-aware Student distillation, and HBM2e roofline contrast |
| `colab_l4_sm89` | Google Colab NVIDIA L4 | Ada Lovelace SM 8.9, 22–24 GB GDDR6 (~300 GB/s) | Primary real-time inference & quantization target: **native FP8**, `INT8`, `torch.compile`, ONNX export parity, fused Triton kernel, and 30 Hz (`< 10 ms` headroom) latency profiling |

## Layout

| Path | Purpose |
| :--- | :--- |
| `AGENTS.md` | Authoritative engineering rules, hard invariants, autonomy scope, and measurement standards |
| `CLAUDE.md` | Thin agent entrypoint pointing to `AGENTS.md` |
| `docs/roadmap.md` | Problem statement, target hardware, and Gates `R0`–`R4` |
| `docs/IMPLEMENTATION_PLAN.md` | Full execution plan, hypotheses `H1`–`H4`, CCU budget, agent design space, and decision log |
| `docs/specs/` | Focused per-gate contracts (starting with `r0-dataset-physics-and-baselines.md`) |
| `docs/adr/` | Architecture Decision Records (dataset/physics/baseline pin, motion-compensation validation, distillation recipe, quantization/ONNX/Triton optimization) |
| `benchmarks/` | Frozen scene-disjoint manifests, provenance, and Colab evaluation scripts |
| `profiling/` | `torch.profiler` / `nsys` capture scripts and breakdown parsers |
| `src/` | Sensor motion-physics simulator, depth-geometric baseline, teacher/student pipelines, 3D centroid & mask evaluators, fused Triton kernels, ONNX export/parity |
| `tests/` | CPU-only unit tests (split integrity, analytic rolling-shutter physics, 3D centroid & bootstrap CI math, platform guards) |
| `artifacts/` | Generated, versioned JSON evidence, speed-sweep curves, Pareto plots, and summary report |

## Data credit

Built on **T-LESS** (CC BY 4.0): Hodaň et al., *T-LESS: An RGB-D Dataset for 6D Pose Estimation of Texture-less Objects*, WACV 2017, obtained through the BOP benchmark. Models used: SAM 2.1 Hiera-L, RF-DETR-Seg Nano, Qwen3-VL-2B-Instruct (all Apache-2.0); see [`benchmarks/PROVENANCE.md`](benchmarks/PROVENANCE.md).

## Licence

Apache License 2.0, see [`LICENSE`](LICENSE). All third-party datasets, model checkpoints, and runtime libraries must carry verified permissive open licences (Apache-2.0, MIT, BSD, CC-BY, CC0 — strictly no GPL/AGPL or non-commercial weights), logged in `benchmarks/PROVENANCE.md` and `docs/adr/0001-dataset-physics-and-baselines.md`.
