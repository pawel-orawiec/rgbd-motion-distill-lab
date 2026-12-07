#!/usr/bin/env bash
# Gate R4 L4 spot reproducibility check (spec R4 §4), val_tune only.
# Re-runs fp32_vendor and bf16_compile exactly as in R3 val_tune run 4, each in its own CUDA
# process; fp32_vendor also scores its PyTorch-prep outputs (paired kernel check). No selection,
# no marker, nothing on test_eval. Needs /content/r3_ckpt.tgz (the frozen checkpoint; r3_edge.py
# checks its SHA-256 against artifacts/r2/val_students.json).
set -euo pipefail
cd /content/repo
OUT=/content/out/r4; RUNS=/content/r2_runs
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
mkdir -p "$OUT" "$RUNS"
[[ -f "$RUNS/student_motion_aware/checkpoint_best_total.pth" ]] || tar -xzf /content/r3_ckpt.tgz -C "$RUNS"
SCENES="$(python3 -c 'import json; l=json.load(open("benchmarks/frozen/rgbd-eval-v1.lock.json")); print(",".join(str(s) for s in l["splits"]["val_tune"]["scenes"]))')"
[[ -f /content/out/fetch_log.json ]] || python3 -u benchmarks/colab/r0_fetch_data.py --scenes "${SCENES}"
python3 -c "import onnxruntime" 2>/dev/null || bash benchmarks/colab/r3_install.sh
python3 -m pip freeze > "$OUT/pip_freeze_l4.txt"
python3 -u benchmarks/colab/r3_edge.py --stage worker --split val_tune --variant fp32_vendor \
  --score-torch-prep --out "$OUT"
python3 -u benchmarks/colab/r3_edge.py --stage worker --split val_tune --variant bf16_compile \
  --out "$OUT"
tar -czf /content/out/r4_spot.tgz -C /content/out r4
echo "R4_SPOT_DONE"
