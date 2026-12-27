#!/usr/bin/env bash
# Preserve the positional four-GPU interface for existing SIMPLE runs.
set -euo pipefail
cfg="${1:?Missing SIMPLE training YAML}"
shift
exec bash "$(dirname "$0")/train_simple.sh" --config "$cfg" --nproc-per-node 4 "$@"
