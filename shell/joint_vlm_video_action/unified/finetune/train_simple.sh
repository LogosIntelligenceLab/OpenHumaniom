#!/usr/bin/env bash
# Launch a SIMPLE fine-tune on a single node.
set -euo pipefail
root="$(cd "$(dirname "$0")/../../../.." && pwd)"
cfg=""
gpus=""
dry=false
overrides=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --config) cfg="$(realpath "${2:?Missing training YAML}")"; shift 2 ;;
        --nproc-per-node) gpus="${2:?Missing GPU count}"; shift 2 ;;
        --dry-run) dry=true; shift ;;
        --set) overrides+=("${2:?Missing key=value}"); shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
if [[ ! -f "$cfg" || ! "$gpus" =~ ^(4|8)$ ]]; then
    echo "Usage: train_simple.sh --config FILE --nproc-per-node 4|8 [--set KEY=VALUE] [--dry-run]" >&2
    exit 2
fi
cd "$root"
export GPUS_PER_NODE="$gpus" NNODES=1 NRANK=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HUMANIOM_LAUNCH_CONTROL_ROOT="$root/runs/simple/launch-control"
export HUMANIOM_RUN_ATTEMPT_ID="${HUMANIOM_RUN_ATTEMPT_ID:-simple-$(date +%s)-$$}"
args=(-m humaniom.training.entrypoint --config "$cfg")
for override in "${overrides[@]}"; do
    args+=(--set "$override")
done
if [[ "$dry" == true ]]; then
    exec python "${args[@]}" --dry-run --world-size "$gpus" --local-world-size "$gpus" --nnodes 1 --print-projection
fi
exec python -m torch.distributed.run --standalone --nproc_per_node="$gpus" "${args[@]}"
