# Repository instructions — rgbd-motion-distill-lab

## Source of truth

- Read [`docs/roadmap.md`](docs/roadmap.md) and [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) before planning or implementing work.
- First gate specification: [`docs/specs/r0-dataset-physics-and-baselines.md`](docs/specs/r0-dataset-physics-and-baselines.md).
- Create or update a focused specification in `docs/specs/` before implementing any non-trivial gate or subsystem.
- Record architecture-changing decisions (RGB-D dataset & split pin, sensor motion-physics model, teacher & student architecture pin, distillation & motion-augmentation recipe, quantization/ONNX/Triton optimization strategy) in `docs/adr/`.
- Append every non-trivial decision, deviation, silicon finding, or open question to the `## Decision log` section of the active spec or `docs/IMPLEMENTATION_PLAN.md` when it happens:
  `- YYYY-MM-DD decision|deviation|finding|question: … (why)`
- Never silently weaken accepted gates, frozen scene splits, physics parameters, metrics, or thresholds. If empirical evidence disproves a premise (for example, a pure depth baseline beats a student on simple scenes, or motion blur breaks a model below the 3.0 mm target), report it honestly as a finding or `missed` target with full evidence, or log a formal ADR before pivoting.

## Self-contained public repository rules

- This repository is standalone and intended to be public. Never copy, quote, or reference private HQ workspace files, commercial plans, employment details, or NDA-protected data.
- Keep all code self-contained under `src/`: the repository must install, test, and run from a fresh clone with no imports or path dependencies on sibling checkouts.

## Specification-driven workflow & agent autonomy

This plan is written as a **high-leverage engineering brief with crisp invariants and falsifiable hypotheses**, not a rigid line-by-line script. Strong autonomous engineering agents (e.g., Gemini Neon, Claude Opus 5.5, or GPT 6.2 Sol) are expected to use engineering judgment and adapt dataset tooling, teacher/student architectures, distillation losses, and GPU kernels to what live Colab silicon and physical stress tests reveal.

**The agent may decide and adapt autonomously:**
- Internal package layout, CLI design, Colab runner scripts, dataset loaders, artifact schemas, and test organization under `src/`, `benchmarks/`, `profiling/`, `tests/`.
- **Public RGB-D Clutter Dataset Pin (Gate `R0`, recorded in `ADR-0001`):** selecting the cleanest **strictly permissive** real RGB-D cluttered-object dataset(s) with calibrated camera intrinsics, metric depth, and ground-truth instance masks / 3D poses — e.g., **BOP datasets** (`YCB-Video`, `HOPE`, `T-LESS`, `LM-O` via `bop-benchmark` on Hugging Face), **OCID** (Object Clutter Indoor Dataset), or **OSD** — ensuring **scene-disjoint** splits (`train_distill` / `val_tune` / `test_eval`) with zero frame/scene leakage.
- **Sensor Motion & Rolling-Shutter Physics Simulator (Gate `R0`–`R1`, recorded in `ADR-0001` / `ADR-0002`):** implementing a mathematically faithful, differentiable/deterministic forward & inverse motion-warping model matching a top-down active-stereo RGB-D camera over a moving conveyor (`z_w ≈ 0.50 m`, Global-Shutter Depth vs. Rolling-Shutter RGB readout time `T_ro ∈ [20, 30] ms`, depth-vs-colour offset `τ_dc ∈ [0, 33.3] ms`, belt speeds `v ∈ {0, 0.10, 0.15, 0.20, 0.25} m/s`, exposure motion blur, and realistic stereo depth noise/edge dropout).
- **Teacher & Student Architecture Pin (Gate `R0` & `R2`, recorded in `ADR-0001` & `ADR-0003`):**
  - *Teacher:* strictly permissive open-vocabulary / promptable segmentation & 3D oracle stack (e.g., **SAM 2 / SAM 2.1** Apache-2.0, paired with ground-truth / depth-assisted prompts or permissive VLM supervision).
  - *Student:* strictly permissive, **edge-deployable (clean ONNX → TensorRT 10.3 path, NO AGPL Ultralytics YOLO!)** architecture — e.g., **EfficientViT-SAM (L0/L1)**, **RF-DETR-Seg (Nano/Small)**, or a custom compact **4-channel RGB-D / dual-encoder instance-mask + 3D centroid student** (ConvNeXt/MobileOne/ResNet backbone, Apache-2.0/MIT). Comparing ≥ 2 student families or fusion designs on the same frozen splits is encouraged!
- **Distillation, Quantization, ONNX & Triton Kernels (Gate `R2`–`R3`, recorded in `ADR-0003` & `ADR-0004`):** designing motion-aware distillation recipes on `colab_a100_sm80`, benchmarking `BF16`/`FP16` vs. native `L4` `FP8` and `INT8` (PTQ/QAT) + `torch.compile` + ONNX export parity + a profiler-justified **fused OpenAI Triton kernel** (e.g., fused rolling-shutter unwarp + depth-to-conveyor height projection + RGB-D normalization).

**Hard invariants the agent must NEVER violate:**
1. **ZERO local RTX 3090 GPU usage (hard workstation rule).** The local workstation's RTX 3090 is reserved for a concurrent flagship project. **Never run GPU training, inference, distillation, or profiling on the local workstation GPU** (`CUDA_VISIBLE_DEVICES=""` for local CPU work). Local machine usage is restricted strictly to editing code, running fast CPU-only tests (`ruff`, `mypy`, `pytest`), building plots/reports from JSON evidence, and orchestrating Google Colab via `colab --auth=adc`.
2. **Google Colab guardrails (`colab --auth=adc`):**
   - Always isolate CLI session state with `--config /tmp/rgbd-motion-distill-lab.json` so parallel sessions never collide with other concurrent Colab projects.
   - Check live balance with `colab --auth=adc usage` before any `A100` run or any job expected to exceed 15 CCUs, and log actual CCU delta in the decision log and artifact provenance.
   - Prefer `colab --auth=adc run` (auto-teardown). Every `colab new` MUST have a matching `colab stop` and verified `Active assignments: 0` (for this project's session — do NOT kill sessions owned by other projects!) before ending a turn or gate.
   - Respect the per-gate CCU caps in `docs/IMPLEMENTATION_PLAN.md` (`R0 ≤ 50 CCU`, cumulative hard cap `≤ 330 CCU`); **stop and ask the owner** before exceeding any gate cap (the owner is willing to expand CCU balance when progress justifies it).
3. **Zero scene/object leakage across splits (anti-slop invariant).** Freeze exact `train_distill`, `val_tune`, and `test_eval` manifests with SHA-256 checksums in `benchmarks/frozen/` **before** any distillation or tuning. Every scene/sequence ID must belong to strictly one split, enforced by automated CPU unit tests. Never train, tune thresholds, or select checkpoints on `test_eval`.
4. **Physical units & real 3D geometry (no fake 2D-only proxies).** Report 3D centroid error in **millimetres (`mm`)** in the camera/conveyor 3D metric frame (`p50`, `p95` with bootstrap 95% upper confidence bound, `p99`, `max`), alongside 2D instance mask quality (`mAP`, `F1@0.5`, `IoU`) and per-regime breakdowns (isolated vs. cluttered/touching vs. thin/flat objects; static vs. `0.10` / `0.15` / `0.20` / `0.25 m/s`).
5. **Strict permissive licence policy.** Every third-party dataset, model checkpoint, weight file, and library must be under a permissive open licence (**Apache-2.0, MIT, BSD, CC-BY, CC0**). **No copyleft (GPL/AGPL — explicitly NO Ultralytics YOLO code or weights!) and no non-commercial/research-only weights.** Verify the licence of the **exact checkpoint and dataset** from its canonical card/page and log it in `benchmarks/PROVENANCE.md` before downloading.
6. **No fake platform flags & no silent threshold relaxation.** Cloud runs record `"platform": "colab_l4_sm89"` or `"platform": "colab_a100_sm80"` from live `nvidia-smi` / `torch.cuda.get_device_properties(0)`. Never emit `rtx3090_server` or `jetson_edge_verified` from Colab. Never run `sudo` on the local workstation. If a target misses, record it honestly as `missed`.

## Hard measurement rules

1. **Synchronized GPU timing (Rule 1).** Every inference and kernel benchmark runs ≥ 20 warmup iterations and ≥ 200 timed frames with `torch.cuda.Event(enable_timing=True)` or explicit `torch.cuda.synchronize()` at step boundaries. Report **`p50`, `p95`, `p99`, and `max` ms per frame** (batch size 1 for real-time 30 Hz conveyor streaming, plus optional batch comparison), **frame-deadline miss rate vs. 33.3 ms (30 Hz) and 10.0 ms (System 1 headroom budget)**, and **peak VRAM (GiB)**. Unsynchronized wall-clock GPU timing is invalid.
2. **Physics & numerical parity (Rule 2).**
   - The rolling-shutter / temporal-offset simulator must pass closed-form analytic unit tests (known rigid 3D motion at speed `v`, readout `T_ro`, offset `τ_dc` → exact expected pixel skew `Δu` and 3D shift `Δx` to `< 1e-4 mm` without noise, and exact recovery under inverse compensation).
   - Every quantized (`FP8`/`INT8`), ONNX-exported, or custom Triton kernel variant must verify both numerical parity (`max_abs_error`) AND full frozen `test_eval` task metrics (mask F1 + 3D centroid `p95` mm).
3. **Hardware truth (Rule 3).** Every measured artifact records live `platform` (`colab_l4_sm89` or `colab_a100_sm80`), exact GPU model, driver, CUDA, PyTorch, ONNX/quantizer, and Python versions, plus `git_commit`, exact checkpoint + dataset revision SHAs, manifest SHA-256, and Colab CCU spent.
4. **Like-for-like comparisons (Rule 4).** Evaluate the depth-geometric baseline, Teacher oracle, static-distilled Student, motion-aware Student, and quantized/compiled/ONNX Students on the exact same frozen `test_eval` scenes and identical deterministic motion-stress seeds.
5. **Artifact provenance (Rule 5).** Generated JSON files under `artifacts/` are evidence, not hand-edited summaries. Every table and figure in `artifacts/summary/` must be generated programmatically from committed JSON evidence with verifiable source pointers.

## Data and licences

- Repository licence: Apache-2.0.
- Keep large datasets, raw RGB-D archives, checkpoints, ONNX weights, and profiler traces out of git. If any local workstation caches or virtualenvs are needed, place them under `/data/rgbd-motion-distill-lab/` (not on the root disk) and keep the repository itself lean (code, lockfiles, compact JSON evidence, summary plots).

## Quality gates

Workstation development uses Python 3.12 with `uv` (`uv.lock` committed) on **CPU only** (`CUDA_VISIBLE_DEVICES=""`). Ephemeral Colab scripts run under Colab's live Python/PyTorch stack and log exact runtime versions in every artifact.

Before marking any code slice complete, run from repository root (CPU only):

```bash
CUDA_VISIBLE_DEVICES="" uv run ruff format --check .
CUDA_VISIBLE_DEVICES="" uv run ruff check .
CUDA_VISIBLE_DEVICES="" uv run mypy
CUDA_VISIBLE_DEVICES="" uv run pytest
```

Mark Colab-requiring tests with `@pytest.mark.colab` so CPU-only tests (split integrity, zero scene leakage, analytic rolling-shutter & `τ_dc` physics, 3D centroid error & cluster-bootstrap CI math, depth-geometric baseline unit tests, platform guards, summary generator) run cleanly and fast without any GPU.
