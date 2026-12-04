#!/usr/bin/env bash
# Gate R1 GPU job (foreground via vm_run_job.py on a Colab L4 VM after vm_setup.sh).
# Writes /content/out/r1/r1_sweep.jsonl (one line per test_eval frame, resumable) and
# sweep_meta.json; the report stage runs on CPU afterwards (locally or here).
set -euo pipefail
cd /content/repo
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
EVAL_SCENES="$(python3 - <<'PY'
import json
lock = json.load(open("benchmarks/frozen/rgbd-eval-v1.lock.json"))
print(",".join(str(s) for k in ("val_tune", "test_eval") for s in lock["splits"][k]["scenes"]))
PY
)"
echo "eval scenes: ${EVAL_SCENES}"
if [[ -f /content/out/fetch_log.json ]]; then
  echo "data already fetched on this VM; skipping download"
else
  python3 -u benchmarks/colab/r0_fetch_data.py --scenes "${EVAL_SCENES}"
fi
if ! python3 -c "import sam2" 2>/dev/null; then
  TORCH_BEFORE="$(python3 -c 'import torch; print(torch.__version__)')"
  SAM2_BUILD_CUDA=0 python3 -m pip install -q --no-deps \
    "SAM-2 @ git+https://github.com/facebookresearch/sam2@2b90b9f5ceec907a1c18123530e92e794ad901a4"
  python3 -m pip install -q hydra-core iopath
  TORCH_AFTER="$(python3 -c 'import torch; print(torch.__version__)')"
  if [[ "${TORCH_BEFORE}" != "${TORCH_AFTER}" ]]; then
    echo "torch changed during install (${TORCH_BEFORE} -> ${TORCH_AFTER})" >&2
    exit 1
  fi
fi
python3 -u benchmarks/colab/r1_stress.py --stage sweep ${R1_ARGS:-}
python3 -u benchmarks/colab/r1_stress.py --stage report ${R1_ARGS:-}
tar -czf /content/out/r1_results.tgz -C /content/out r1
echo "R1_RESULTS_READY"
# Warp-sampling sensitivity check on val_tune (risk response; selects nothing).
python3 -u benchmarks/colab/r1_sampling.py ${SAMPLING_ARGS:-} || echo "R1_SAMPLING_FAILED"
# Phase 3 (edge-candidate screening) on the same VM; the sweep evidence above is already packed,
# so a failure here is reported but never loses it.
bash benchmarks/colab/r1_edge_job.sh || echo "R1_EDGE_FAILED"
