#!/usr/bin/env bash
# Gate R2 Phase 3 on a Colab L4: ONE-TIME test_eval scoring of the frozen students.
# Needs /content/out/r2/val_students.json and /content/r2_checkpoints.tgz uploaded from the
# A100 run. r2_eval.py refuses any checkpoint set other than the frozen one.
set -euo pipefail
cd /content/repo
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
mkdir -p /content/r2_runs /content/out/r2
tar -xzf /content/r2_checkpoints.tgz -C /content/r2_runs
SCENES="$(python3 - <<'PY'
import json
lock = json.load(open("benchmarks/frozen/rgbd-eval-v1.lock.json"))
print(",".join(str(s) for k in ("val_tune", "test_eval") for s in lock["splits"][k]["scenes"]))
PY
)"
[[ -f /content/out/fetch_log.json ]] || python3 -u benchmarks/colab/r0_fetch_data.py --scenes "${SCENES}"
bash benchmarks/colab/r2_install.sh
python3 -m pip freeze > /content/out/r2/pip_freeze_l4.txt
python3 -u benchmarks/colab/r2_eval.py --stage sweep --runs /content/r2_runs --out /content/out/r2
tar -czf /content/out/r2_sweep.tgz -C /content/out r2
echo "R2_L4_DONE"
