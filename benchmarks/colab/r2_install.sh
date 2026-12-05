#!/usr/bin/env bash
# R2 VM packages: SAM 2.1 (Teacher, A100 only), RF-DETR at the R1-pinned commit, and the
# training/augment extras. Everything is installed without dependencies so Colab's torch stays
# untouched; licences are recorded in benchmarks/PROVENANCE.md (R2 sections).
# Usage: bash benchmarks/colab/r2_install.sh [sam2]
set -euo pipefail
TORCH_BEFORE="$(python3 -c 'import torch; print(torch.__version__)')"
if [[ "${1:-}" == "sam2" ]] && ! python3 -c "import sam2" 2>/dev/null; then
  SAM2_BUILD_CUDA=0 python3 -m pip install -q --no-deps \
    "SAM-2 @ git+https://github.com/facebookresearch/sam2@2b90b9f5ceec907a1c18123530e92e794ad901a4"
  python3 -m pip install -q hydra-core iopath
fi
python3 -m pip install -q --no-deps \
  "rfdetr @ git+https://github.com/roboflow/rf-detr@76ec898742bd56e9eee656800fdf2c6f7791d73e"
python3 -m pip install -q --no-deps pyDeprecate supervision defusedxml \
  "pytorch_lightning>=2.6,<3,!=2.6.2,!=2.6.3" lightning-utilities "torchmetrics>=1.8.2,<1.9.0" \
  "hotcoco>=1.2.1,<1.3" "faster-coco-eval>=1.7.2" "ultrafast-pycocotools>=0.1.13,<0.2" \
  "vernier>=0.6.0,<0.7" pycocotools "simplejpeg>=1.9,<2" "torch-hungarian>=0.1.0,<0.2.0" \
  "albumentations==2.0.8" "albucore==0.0.24" simsimd stringzilla "pyarrow>=15"
TORCH_AFTER="$(python3 -c 'import torch; print(torch.__version__)')"
if [[ "${TORCH_BEFORE}" != "${TORCH_AFTER}" ]]; then
  echo "torch changed during install (${TORCH_BEFORE} -> ${TORCH_AFTER})" >&2
  exit 1
fi
python3 -c "import rfdetr, pytorch_lightning, albumentations; print('r2 install ok', rfdetr.__file__)"
