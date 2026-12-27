#!/usr/bin/env bash
set -euo pipefail

config="$(realpath "${1:?Pass the prepared training.yaml}")"
shift
cd "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."
args=(-m humaniom.training.entrypoint --config "$config")
dry=0
while (($#)); do
    case "$1" in
        --dry-run) dry=1; shift ;;
        --set) args+=(--set "${2:?Pass key=value}"); shift 2 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
if ((dry)); then
    exec python "${args[@]}" --dry-run --world-size 32 --local-world-size 8 --nnodes 4 --print-projection
fi
: "${MASTER_ADDR:?Set the rank-zero host}" "${MASTER_PORT:?Set the shared rendezvous port}"
: "${HUMANIOM_RUN_ATTEMPT_ID:?Set a fresh shared attempt ID}"
: "${HUMANIOM_LAUNCH_CONTROL_ROOT:?Set a directory shared across all nodes}"
[[ "${NODE_RANK:-}" =~ ^[0-3]$ ]] || { echo "Set NODE_RANK to 0, 1, 2 or 3" >&2; exit 2; }
exec python -m torch.distributed.run --nnodes=4 --nproc_per_node=8 --node_rank="$NODE_RANK" \
    --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" "${args[@]}"
