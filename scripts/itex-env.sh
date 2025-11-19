#!/bin/bash
# Source this script after activating the Python venv to expose Intel GPU support to TensorFlow.

set -euo pipefail

if [[ -z "${VIRTUAL_ENV:-}" ]];
then
    echo "[itex-env] Activate the Python virtual environment first (source .venv/bin/activate)." >&2
    return 1 2>/dev/null || exit 1
fi

# Paths for oneAPI 2024 runtime components providing libsycl.so.7 and MKL SYCL libs.
export LD_LIBRARY_PATH="/opt/intel/oneapi/redist/lib:/opt/intel/oneapi/compiler/2024.0/lib:/opt/intel/oneapi/mkl/2024.0/lib/intel64:/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export ITEX_ENABLE_XPU=1
export TF_ENABLE_ONEDNN_OPTS=1

echo "[itex-env] LD_LIBRARY_PATH set for oneAPI runtimes."
echo "[itex-env] ITEX_ENABLE_XPU=1"
