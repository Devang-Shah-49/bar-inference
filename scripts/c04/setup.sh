#!/bin/bash
# Create a separate PyTorch or vLLM environment for the C04 measurements.
set -euo pipefail

C04_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$C04_ROOT"
BACKEND=${1:-torch}
ENV_DIR=${2:-tmp/c04-$BACKEND-env}
BOOTSTRAP="$C04_ROOT/tmp/c04-bootstrap"
PYTHON=${PYTHON:-python3}

"$PYTHON" -m pip install --target "$BOOTSTRAP" virtualenv
PYTHONPATH="$BOOTSTRAP" "$PYTHON" -m virtualenv --no-download "$ENV_DIR"

if [[ "$BACKEND" == "torch" ]]; then
    env -u PYTHONPATH -u PYTHONHOME "$ENV_DIR/bin/python" -I -m pip install \
        --no-cache-dir 'torch==2.11.0+cu129' --index-url https://download.pytorch.org/whl/cu129
    env -u PYTHONPATH -u PYTHONHOME "$ENV_DIR/bin/python" -I -m pip install \
        --no-cache-dir -r scripts/c01/requirements-bar.txt 'wrapt==2.5.2'
elif [[ "$BACKEND" == "vllm" ]]; then
    env -u PYTHONPATH -u PYTHONHOME "$ENV_DIR/bin/python" -I -m pip install \
        --no-cache-dir 'vllm==0.34.0' 'numpy==2.4.6' 'pandas==3.1.2' 'matplotlib==3.11.2' 'psutil==7.2.2' 'wrapt==2.5.2'
else
    echo 'Usage: bash scripts/c04/setup.sh torch|vllm [environment-directory]'
    exit 2
fi

env -u PYTHONPATH -u PYTHONHOME "$ENV_DIR/bin/python" -I -m pip freeze > "$ENV_DIR/packages.txt"
