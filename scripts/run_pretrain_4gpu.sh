#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

MASTER_PORT="${MASTER_PORT:-29501}"
NPROC="${NPROC:-4}"
CONFIG="${CONFIG:-configs/s.yaml}"
MAX_STEPS="${MAX_STEPS:-}"

EXTRA=()
if [[ -n "${MAX_STEPS}" ]]; then
  EXTRA+=(--max_steps "${MAX_STEPS}")
fi

torchrun \
  --standalone \
  --nproc_per_node="${NPROC}" \
  --master_port="${MASTER_PORT}" \
  train/pretrain.py \
  --config "${CONFIG}" \
  "${EXTRA[@]}" \
  "$@"
