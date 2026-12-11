#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"

python train/pretrain.py \
  --config configs/s_smoke.yaml \
  --max_steps 20 \
  --micro_batch_size 2 \
  --output_dir outputs/smoke
