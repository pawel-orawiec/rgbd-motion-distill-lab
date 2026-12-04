#!/usr/bin/env bash
# Gate R0 GPU job (run detached on a Colab L4 VM after vm_setup.sh). Writes /content/out/r0/*.
set -euo pipefail
cd /content/repo
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
EVAL_SCENES="$(python3 - <<'EOF'
import json
lock = json.load(open("benchmarks/frozen/rgbd-eval-v1.lock.json"))
print(",".join(str(s) for k in ("val_tune", "test_eval") for s in lock["splits"][k]["scenes"]))
EOF
)"
echo "eval scenes: ${EVAL_SCENES}"
if [[ -f /content/out/fetch_log.json ]]; then
  echo "data already fetched on this VM; skipping download"
else
  python3 -u benchmarks/colab/r0_fetch_data.py --scenes "${EVAL_SCENES}"
fi
TORCH_BEFORE="$(python3 -c 'import torch; print(torch.__version__)')"
SAM2_BUILD_CUDA=0 python3 -m pip install -q --no-deps \
  "SAM-2 @ git+https://github.com/facebookresearch/sam2@2b90b9f5ceec907a1c18123530e92e794ad901a4"
python3 -m pip install -q hydra-core iopath
TORCH_AFTER="$(python3 -c 'import torch; print(torch.__version__)')"
if [[ "${TORCH_BEFORE}" != "${TORCH_AFTER}" ]]; then
  echo "torch changed during install (${TORCH_BEFORE} -> ${TORCH_AFTER})" >&2
  exit 1
fi
for stage in ${R0_STAGES:-tune depth teacher}; do
  python3 -u benchmarks/colab/r0_baselines.py --stage "${stage}"
done
tar -czf /content/out/r0_results.tgz -C /content/out r0
echo "R0_RESULTS_READY"
