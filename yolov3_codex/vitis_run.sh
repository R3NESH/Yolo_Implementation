#!/usr/bin/env bash
# Run a command inside the Vitis AI PyTorch container, scoped to this clone.
#
#   ./vitis_run.sh python inspect_model_AB1.py
#   ./vitis_run.sh bash                        # interactive shell
#
# Only this repository is mounted (at /workspace), so nothing else on the host
# is visible to the container. `vitis_compat/` supplies the offline
# `ultralytics` shim and seaborn, which the Vitis AI image does not ship.
set -euo pipefail

CODEX_MODEL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLONE_ROOT="$(cd "${CODEX_MODEL_ROOT}/.." && pwd)"
IMAGE="${VITIS_IMAGE:-xilinx/vitis-ai-pytorch-cpu:latest}"
COMPAT="/workspace/yolov3_codex/vitis_compat"
DATA_FLAGS=()
if [ -n "${DATA_ROOT:-}" ]; then
  DATA_FLAGS=(--mount "type=bind,src=${DATA_ROOT},dst=${DATA_ROOT},readonly")
fi
if [ -n "${ANNOTATIONS_ROOT:-}" ]; then
  DATA_FLAGS+=(--mount "type=bind,src=${ANNOTATIONS_ROOT},dst=${ANNOTATIONS_ROOT},readonly")
fi

TTY_FLAGS=()
[ -t 0 ] && TTY_FLAGS=(-it)

exec docker run --rm "${TTY_FLAGS[@]}" \
  --network none --shm-size=1g \
  -u "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e PYTHONDONTWRITEBYTECODE=1 -e MPLCONFIGDIR=/tmp/codex-mpl \
  -e PYTHONPATH="${COMPAT}:${COMPAT}/site" \
  -v "${CODEX_MODEL_ROOT}:/workspace/yolov3_codex" \
  -v "${CLONE_ROOT}/host_vck190:/workspace/host_vck190:ro" \
  "${DATA_FLAGS[@]}" \
  -w /workspace/yolov3_codex \
  "${IMAGE}" \
  bash -lc '
    source /opt/vitis_ai/conda/etc/profile.d/conda.sh
    conda activate vitis-ai-pytorch
    exec "$@"
  ' _ "$@"
