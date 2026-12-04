#!/usr/bin/env bash
# Gate R1 Phase 3: zero-shot edge-candidate screening (Colab L4, after r1_l4_job.sh fetched data).
# Installs the pinned candidate packages without dependencies (Colab's torch stays untouched),
# tunes the RF-DETR-Seg score threshold on val_tune, then screens all candidates on test_eval.
set -euo pipefail
cd /content/repo
TORCH_BEFORE="$(python3 -c 'import torch; print(torch.__version__)')"
python3 -m pip install -q --no-deps \
  "efficientvit @ git+https://github.com/mit-han-lab/efficientvit@de7d7733cc0329f391b33f1f459271562ec27bd5" \
  "segment-anything @ git+https://github.com/facebookresearch/segment-anything@dca509fe793f601edb92606367a655c15ac00fdf" \
  "rfdetr @ git+https://github.com/roboflow/rf-detr@76ec898742bd56e9eee656800fdf2c6f7791d73e"
# Import-time requirements only (found by a CPU dry run); every one is MIT/BSD/Apache-2.0.
python3 -m pip install -q --no-deps omegaconf "antlr4-python3-runtime==4.9.3" timm einops onnx \
  onnxsim pyDeprecate supervision defusedxml
TORCH_AFTER="$(python3 -c 'import torch; print(torch.__version__)')"
if [[ "${TORCH_BEFORE}" != "${TORCH_AFTER}" ]]; then
  echo "torch changed during install (${TORCH_BEFORE} -> ${TORCH_AFTER})" >&2
  exit 1
fi
python3 -m pip freeze | grep -iE "^(efficientvit|segment.anything|rfdetr|supervision|timm|onnx|torch|torchvision)" \
  > /content/out/r1/edge_pip_freeze.txt || true
export RF_HOME=/content/rfdetr_cache
python3 -u benchmarks/colab/r1_edge.py --stage tune ${EDGE_ARGS:-}
python3 -u benchmarks/colab/r1_edge.py --stage screen ${EDGE_ARGS:-}
tar -czf /content/out/r1_edge_results.tgz -C /content/out r1
echo "R1_EDGE_READY"
