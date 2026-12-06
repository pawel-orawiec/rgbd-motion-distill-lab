# rgbd-motion-distill-lab

Offline **3D RGB-D Perception Distillation, Global-Shutter Depth vs. Rolling-Shutter RGB Stress Testing, and Edge-Ready Quantization Lab** running 100% on cloud GPUs (**Google Colab A100** and **L4**, zero local GPU contention).

**Status:** Gates `R0`–`R2` complete (2026-12-06). `R0`: frozen T-LESS benchmark, tested motion physics, static baselines ([`artifacts/r0/`](artifacts/r0/README.md)). `R1`: motion stress and per-row compensation ([`artifacts/r1/`](artifacts/r1/README.md), [ADR-0002](docs/adr/0002-motion-stress-and-compensation.md)). `R2`: RF-DETR-Seg Nano RGB + height students distilled from SAM 2.1; H2 supported, H3 falsified, `student_motion_aware` goes to `R3` ([`artifacts/r2/`](artifacts/r2/README.md), [ADR-0003](docs/adr/0003-distillation-and-motion-training.md)). See [`docs/roadmap.md`](docs/roadmap.md) and [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md).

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

## Licence

Apache License 2.0, see [`LICENSE`](LICENSE). All third-party datasets, model checkpoints, and runtime libraries must carry verified permissive open licences (Apache-2.0, MIT, BSD, CC-BY, CC0 — strictly no GPL/AGPL or non-commercial weights), logged in `benchmarks/PROVENANCE.md` and `docs/adr/0001-dataset-physics-and-baselines.md`.
