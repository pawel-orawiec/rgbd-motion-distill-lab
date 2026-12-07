#!/usr/bin/env bash
# Gate R3 roofline on a Colab A100: timing only on val_tune (no accuracy, no test_eval data on
# this VM), the same pre-processing paths and network variants as the L4 roofline. FP8 is
# skipped: SM 8.0 has no native FP8.
set -euo pipefail
cd /content/repo
OUT=/content/out/r3; RUNS=/content/r2_runs
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
mkdir -p "$OUT" "$RUNS"
[[ -f "$RUNS/student_motion_aware/checkpoint_best_total.pth" ]] || tar -xzf /content/r3_ckpt.tgz -C "$RUNS"
SCENES="$(python3 -c 'import json; l=json.load(open("benchmarks/frozen/rgbd-eval-v1.lock.json")); print(",".join(str(s) for s in l["splits"]["val_tune"]["scenes"]))')"
[[ -f /content/out/fetch_log.json ]] || python3 -u benchmarks/colab/r0_fetch_data.py --scenes "${SCENES}"
python3 -c "import onnxruntime" 2>/dev/null || bash benchmarks/colab/r3_install.sh
python3 -m pip freeze > "$OUT/pip_freeze_a100.txt"
# One CUDA process per part: models built together in one process disturb each other
# (spec R3 decision log, 2026-12-06/07).
python3 -u benchmarks/colab/r3_edge.py --stage roofline --variants "" --part prep
for v in fp32_vendor fp32_eager bf16_eager bf16_compile bf16_inductor int8_ptq; do
  python3 -u benchmarks/colab/r3_edge.py --stage roofline --variants "$v" --part "$v" \
    || echo "ROOFLINE_PART_FAILED $v"
done
python3 -u benchmarks/colab/r3_edge.py --stage roofline_merge
tar -czf /content/out/r3_a100.tgz -C /content/out r3
echo "R3_A100_DONE"
