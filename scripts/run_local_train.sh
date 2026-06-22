#!/usr/bin/env bash
# Run training locally on this machine's GPUs (no Kubernetes).
# Usage: GPUS=2 STRATEGY=fsdp ./scripts/run_local_train.sh
set -euo pipefail
GPUS="${GPUS:-2}"
STRATEGY="${STRATEGY:-fsdp}"
torchrun --standalone --nproc_per_node="${GPUS}" \
    training/train_fsdp.py --config training/config.yaml --strategy "${STRATEGY}"
