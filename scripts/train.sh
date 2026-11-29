#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/train.sh STAGE [OPTIONS]

  prepare-pretraining    Build pretraining caches with --config and --device overrides.
  prepare-post-training  Build post-training caches with --config and --device overrides.
  prepare-encoder-assets Assemble the local encoder assets from both standard-code caches.
  pretraining            Run pretraining with DeepSpeed.
  post-training          Run post-training with DeepSpeed.

NUM_GPUS sets the GPU count for single-node training. Default: 8.
EOF
}

stage="${1:-}"
if (( $# )); then
    shift
fi

case "$stage" in
    prepare-pretraining)
        python -m ehr_state.training.prepare_cache joint-standard-codes "$@"
        python -m ehr_state.training.prepare_cache value-ranking "$@"
        exec python -m ehr_state.training.prepare_cache value-unit "$@"
        ;;
    prepare-post-training)
        python -m ehr_state.training.prepare_cache joint-windows "$@"
        python -m ehr_state.training.prepare_cache mimic-standard-codes "$@"
        exec python -m ehr_state.training.prepare_supervision "$@"
        ;;
    prepare-encoder-assets)
        exec python -m ehr_state.training.prepare_cache encoder-assets "$@"
        ;;
    pretraining)
        module=ehr_state.training.pretraining.train
        ;;
    post-training)
        module=ehr_state.training.post_training
        ;;
    -h|--help)
        usage
        exit 0
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac

exec deepspeed --num_nodes 1 --num_gpus "${NUM_GPUS:-8}" --no_local_rank --module "$module" "$@"
