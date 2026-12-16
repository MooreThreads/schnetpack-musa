#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
# shellcheck disable=SC1091
source /outputs/env.sh
export USER="${USER:-gluon}"
export LOGNAME="${LOGNAME:-gluon}"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/outputs/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/outputs/cache}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PATH="/usr/local/musa/bin:${PATH}"
export LD_LIBRARY_PATH="/artifacts/runtime/lib:/artifacts/runtime/lib/python3.12/site-packages/torch/lib:/artifacts/runtime/lib/python3.12/site-packages/torch_musa/lib:/usr/local/musa/lib:/usr/local/musa/mudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

BUILD_DIR="/outputs/build/schnetpack_musa"
INSTALL_DIR="/outputs/pythonpath/schnetpack_final"
mkdir -p "${BUILD_DIR}" "${INSTALL_DIR}" /outputs/logs

# Use the maintained setuptools build target. MUSA compilation is explicit;
# an ordinary pip install without this flag remains CPU/CUDA-only.
export SCHNETPACK_BUILD_MUSA=1
export SCHNETPACK_MUSA_BUILD_DIR="${BUILD_DIR}"
export SCHNETPACK_BUILD_BASE="/outputs/build/schnetpack_musa_package"
export MUSA_MCC="/usr/local/musa/bin/mcc"

LOG="/outputs/logs/schnetpack_musa_build.log"
{
  echo "build_root=${ROOT}"
  echo "build_dir=${BUILD_DIR}"
  echo "install_dir=${INSTALL_DIR}"
  echo "SCHNETPACK_BUILD_MUSA=${SCHNETPACK_BUILD_MUSA}"
  echo "MUSA_MCC=${MUSA_MCC}"
  "${PYTHON_PREBUILT:-/artifacts/runtime/bin/python}" -m pip install \
    --no-build-isolation --no-deps --upgrade --target "${INSTALL_DIR}" "${ROOT}"
  sha256sum "${ROOT}/musa_backend.mu" "${ROOT}/musa_backend.h" \
    "${BUILD_DIR}/musa_backend.o" "${BUILD_DIR}/libschnetpack_musa_backend.so"
  find "${INSTALL_DIR}/schnetpack/nn/_musa" -maxdepth 1 -type f -print -exec sha256sum {} \;
} >"${LOG}" 2>&1

tail -n 20 "${LOG}"
