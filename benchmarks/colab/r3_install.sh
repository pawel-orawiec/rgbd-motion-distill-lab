#!/usr/bin/env bash
# R3 VM packages on top of r2_install.sh: the ONNX stack for the vendor export and ONNX Runtime
# with the CUDA execution provider. Installed without dependencies so Colab's torch stays
# untouched; triton, torchao and transformers come with the Colab image and are recorded, not
# installed. Licences: benchmarks/PROVENANCE.md ("R3 edge stack", "R3 System 2 VLM").
set -euo pipefail
bash benchmarks/colab/r2_install.sh
TORCH_BEFORE="$(python3 -c 'import torch; print(torch.__version__)')"
python3 -m pip install -q --no-deps "onnx>=1.18" "onnxscript>=0.4" onnx_ir onnxruntime-gpu
python3 -m pip install -q --no-deps flatbuffers
TORCH_AFTER="$(python3 -c 'import torch; print(torch.__version__)')"
if [[ "${TORCH_BEFORE}" != "${TORCH_AFTER}" ]]; then
  echo "torch changed during install (${TORCH_BEFORE} -> ${TORCH_AFTER})" >&2
  exit 1
fi
python3 - <<'PY'
import onnx, onnxruntime as ort, torch, triton
import torchao, transformers
print("r3 install ok", "torch", torch.__version__, "triton", triton.__version__,
      "torchao", torchao.__version__, "transformers", transformers.__version__,
      "onnx", onnx.__version__, "ort", ort.__version__, ort.get_available_providers())
PY
