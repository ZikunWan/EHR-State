#!/usr/bin/env bash
set -Eeuo pipefail

config_path="${1:?Usage: bash scripts/evaluate.sh CONFIG_PATH [ARGS...]}"
shift
gpu_ids="${GPU_IDS:-0}"

exec "${DEEPSPEED_BIN:-deepspeed}" \
  --include "localhost:${gpu_ids}" \
  --module --no_local_rank ehr_state.training.evaluate \
  --config "${config_path}" "$@"
