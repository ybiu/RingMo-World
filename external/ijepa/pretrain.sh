#!/usr/bin/env bash
set -euo pipefail

GPUS="${GPUS:-8}"
CONFIG="${CONFIG:-configs/ringmoworld_stage1_8gpu.yaml}"
MASTER_PORT="${MASTER_PORT:-26006}"

torchrun --nproc_per_node="${GPUS}" \
  --master_addr="${MASTER_ADDR:-127.0.0.1}" \
  --master_port="${MASTER_PORT}" \
  launch.py --fname "${CONFIG}"
