#!/usr/bin/env bash
# Run on one CUDA GPU after preparing public data and locking board/latency settings.
set -euo pipefail
if [ "${GPU_TRAINING_APPROVED:-no}" != yes ]; then
  echo 'Ask the user before GPU training; set GPU_TRAINING_APPROVED=yes only after explicit approval.' >&2
  exit 2
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PUBLIC_MANIFEST="${1:?Usage: run_top3.sh /absolute/public_manifest.json [output_directory]}"
OUTPUT_DIR="${2:-${SCRIPT_DIR}/runs/tournament}"
EXPERIMENT_PYTHON="${PYTHON_BIN:-python3}"
cd "${REPO_DIR}"
for entry in gradient bayesian evolutionary; do
  "${EXPERIMENT_PYTHON}" "${SCRIPT_DIR}/tournament.py" \
    --entry "${entry}" --gpu-hours 24 --gpu-id "${GPU_ID:-0}" --gpu-authorized \
    --manifest "${PUBLIC_MANIFEST}" \
    --weights "${SCRIPT_DIR}/../weights/codex_yolov3_baseline_fp16.pt" \
    --judge-command "${SCRIPT_DIR}/configs/judge_command.json" \
    --out "${OUTPUT_DIR}/${entry}"
done
