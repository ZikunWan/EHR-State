#!/usr/bin/env bash
set -Eeuo pipefail

exec python -m ehr_state.evaluation.linear_probe "$@"
