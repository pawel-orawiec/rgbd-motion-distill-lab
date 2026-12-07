# Gate R4 evidence

| File | What it is | Made by |
|---|---|---|
| `spot_reference.json` | Values the spot check must reproduce, taken from R3 `val_tune` run 4 before any R4 session, with the tolerances | `uv run python -m rgbd_lab.spot reference --run4 …` |
| `spot_check.json` | Spot check result: F1, drift, p99, the paired Triton vs. PyTorch prep check, and per-stage latency for both runs | `uv run python -m rgbd_lab.spot compare --spot-dir … --run4 …` |
| `spot_workers/` | The two worker records from the L4 session (platform, versions, commit, fingerprint, sweep-file SHA-256) and the attempt log | Colab job `benchmarks/colab/r4_spot_job.sh` |
| `audit.json` | Privacy scan of the tree and history, licence check of the lockfile | `uv run python -m rgbd_lab.audit` |
| `fresh_clone.json` | Fresh clone: `uv sync`, the CPU gates, the generator and an unchanged-output check | `uv run python -m rgbd_lab.fresh_clone --workdir …` |

## Spot check run

| Field | Value |
|---|---|
| Platform | `colab_l4_sm89` (NVIDIA L4, driver 580.82.07, torch 2.14.1+cu130, CUDA 13.0, Python 3.13.16) |
| Date | 2026-12-07, session 14:57–15:05 (one try to allocate) |
| Code | `c49f763` |
| Split | `val_tune` only, all 324 frames, cells `v000/static`, `v200_t33.3/per_row`, `v250_t33.3/per_row` |
| Package list | `pip freeze` byte-identical to R3's (`artifacts/r3/pip_freeze_l4.txt`, SHA-256 `f1d4728f…`) |
| Archive | `r4_spot.tgz`, SHA-256 `f3cf3ed59b51fc15c20d94c5267a59290eac43122748726951e22f043b9f5d1c` (kept outside git) |
| Per-frame files (kept outside git) | `val_tune_fp32_vendor.jsonl` `ac9d92ba90bd17c4dec384248d769c5e7a893c81660a9ee80339295fec025b64`; `val_tune_bf16_compile.jsonl` `6474682b9e9f045da9a5bd3eeae53f6e4bf70aef3135983a03ec8cca23311b77` |
| Colab units | 0.23 (balance 79.35 → 79.12) |

Outcome: accuracy reproduces exactly (F1 identical to four decimals in every cell, drift p95
≤ 0.058 mm) and the paired kernel check passes. Latency does not reproduce within ±10%:
`fp32_vendor` p99 is 10.9% higher. `bf16_compile` p99 is 9.7% higher (10.48 ms), which is
inside the tolerance but above 10 ms. The software is the same, so the change is VM-to-VM
variation, and it shows mostly at the tail (p50 +3%). Committed R3 numbers are not changed.
