#!/usr/bin/env bash
# Run on the Colab VM: unpack the uploaded bundle and install the package (no dependency changes).
set -euo pipefail
rm -rf /content/repo && mkdir -p /content/repo /content/out
tar -xzf /content/bundle.tar.gz -C /content/repo
cd /content/repo
python3 -m pip install -q --no-deps -e .
python3 -c "import rgbd_lab, torch, numpy, scipy; print('setup ok', torch.__version__, numpy.__version__, scipy.__version__)"
