#!/usr/bin/env bash
# Gate R3 on a Colab L4. Usage: bash benchmarks/colab/r3_l4_job.sh {val|test}
#   val  : fetch data (all scenes: train_distill for INT8 calibration, val_tune, test_eval),
#          install, and run the val_tune stage (profile, kernel parity, variants, selection).
#   test : the ONE-TIME test_eval record + H4, the L4 roofline timing and the VLM crop test.
# Needs /content/r3_ckpt.tgz (the frozen student_motion_aware checkpoint, SHA-checked by
# r3_edge.py against artifacts/r2/val_students.json).
set -euo pipefail
cd /content/repo
OUT=/content/out/r3; RUNS=/content/r2_runs
# A stage that crashes is rerun (at most 3 attempts); the frame sweeps resume from their jsonl
# files, and every attempt is logged next to the results (spec R3 decision log).
attempt() {
  local name="$1"; shift
  for i in 1 2 3; do
    echo "ATTEMPT ${name} ${i} $(date -Is)" | tee -a "$OUT/attempts.log"
    if python3 -u benchmarks/colab/r3_edge.py "$@"; then
      echo "ATTEMPT_OK ${name} ${i}" | tee -a "$OUT/attempts.log"; return 0
    fi
    echo "ATTEMPT_FAILED ${name} ${i}" | tee -a "$OUT/attempts.log"
  done
  return 1
}
STAGE="${1:?val, test, test2 or order}"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
mkdir -p "$OUT" "$RUNS"
[[ -f "$RUNS/student_motion_aware/checkpoint_best_total.pth" ]] || tar -xzf /content/r3_ckpt.tgz -C "$RUNS"
if [[ "$STAGE" == order ]]; then
  # Build-order diagnostic (val_tune only; see r3_order_check.py and the spec decision log).
  SCENES="$(python3 -c 'import json; l=json.load(open("benchmarks/frozen/rgbd-eval-v1.lock.json")); print(",".join(str(s) for s in l["splits"]["val_tune"]["scenes"]))')"
  [[ -f /content/out/fetch_log.json ]] || python3 -u benchmarks/colab/r0_fetch_data.py --scenes "${SCENES}"
  python3 -c "import onnxruntime" 2>/dev/null || bash benchmarks/colab/r3_install.sh
  python3 -u benchmarks/colab/r3_order_check.py --out /content/out/r3_order
  tar -czf /content/out/r3_order.tgz -C /content/out r3_order
  echo "R3_ORDER_DONE"
elif [[ "$STAGE" == test2 ]]; then
  # The owner-approved second test_eval record (isolated variants), test record only.
  attempt test --stage test --record 2
  tar -czf /content/out/r3_test2.tgz -C /content/out r3
  echo "R3_TEST2_DONE"
elif [[ "$STAGE" == val ]]; then
  SCENES="$(python3 - <<'PY'
import json
lock = json.load(open("benchmarks/frozen/rgbd-eval-v1.lock.json"))
print(",".join(str(s) for k in ("train_distill", "val_tune", "test_eval") for s in lock["splits"][k]["scenes"]))
PY
)"
  [[ -f /content/out/fetch_log.json ]] || python3 -u benchmarks/colab/r0_fetch_data.py --scenes "${SCENES}"
  python3 -c "import onnxruntime" 2>/dev/null || bash benchmarks/colab/r3_install.sh
  python3 -m pip freeze > "$OUT/pip_freeze_l4.txt"
  attempt val --stage val
  tar -czf /content/out/r3_val.tgz -C /content/out r3
  echo "R3_VAL_DONE"
else
  attempt test --stage test
  tar -czf /content/out/r3_test.tgz -C /content/out r3
  attempt roofline --stage roofline \
    --variants fp32_vendor,fp32_eager,bf16_eager,bf16_compile,bf16_inductor,fp8_l4,int8_ptq
  attempt vlm --stage vlm
  tar -czf /content/out/r3_all.tgz -C /content/out r3
  echo "R3_TEST_DONE"
fi
