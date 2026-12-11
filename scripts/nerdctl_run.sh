#!/usr/bin/env bash
# Launch an interactive or one-shot training container on GPU nodes with nerdctl.
set -euo pipefail

IMAGE="${IMAGE:-hunyuan-s-pretrain:cu128}"
NAME="${NAME:-hunyuan-s-dev}"
GPUS="${GPUS:-\"device=0,1,2,3\"}"
SHM="${SHM:-32g}"
HOST_DIR="${HOST_DIR:-/nvme/yedc/training-demo}"

nerdctl rm -f "${NAME}" 2>/dev/null || true

nerdctl run --rm -it --net=host \
  --gpus "${GPUS}" \
  --shm-size="${SHM}" \
  -v "${HOST_DIR}:/nvme/yedc/training-demo" \
  -w /nvme/yedc/training-demo \
  --name "${NAME}" \
  "${IMAGE}" \
  bash
