#!/usr/bin/env bash
set -Eeuo pipefail

config_path="${1:?Usage: bash scripts/pretraining/pretrain.sh CONFIG_PATH [ARGS...]}"
shift
gpu_ids="${GPU_IDS:-0,1,2,3,4,5,6,7}"
deepspeed_bin="${DEEPSPEED_BIN:-deepspeed}"
unset WANDB_SERVICE _WANDB_SERVICE

exec "${deepspeed_bin}" \
  --include "localhost:${gpu_ids}" \
  --no_local_rank \
  --module ehr_state.training.pretrain \
  --config "${config_path}" \
  "$@"
