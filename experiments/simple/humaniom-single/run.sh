#!/usr/bin/env bash
# One task per command. All outputs stay under the selected experiment root.
set -euo pipefail
if [[ $# == 0 || "$1" == -h || "$1" == --help ]]; then
    echo 'Usage: run.sh prepare|train|eval-prepare|eval|summary TASK [options]'
    echo 'Set RUN for all commands and RESET_ROOT for the first evaluation.'
    echo 'Use CHECKPOINT to select a 10k policy outside RUN/weights.'
    echo 'Tasks:'
    sed -n 's/^  \([a-z-]*\):$/  \1/p' "$(dirname "$0")/tasks.yaml"
    exit 0
fi
op="$1"
task="${2:?Missing task key from tasks.yaml}"
shift 2
root="$(cd "$(dirname "$0")/../../.." && pwd)"
run="$(realpath -m "${RUN:?Set RUN to your experiment directory}")"
cd "$root"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
if [[ -n "${MODEL_PY:-}" ]]; then
    export PATH="$(dirname "$MODEL_PY"):$PATH"
fi
if [[ "$op" != prepare || "$task" != all ]]; then
    python - "$task" <<'PY'
import sys
import yaml
with open("experiments/simple/humaniom-single/tasks.yaml") as stream:
    keys = yaml.safe_load(stream)["tasks"]
if sys.argv[1] not in keys:
    raise SystemExit("Choose a task from " + ", ".join(keys))
PY
fi
eval_dir="$run/eval/$task"
prepare_evaluation() {
    local weights="$run/weights/humaniom-simple-${task}/checkpoint-10000"
    local simple="${SIMPLE_REPO:-../SIMPLE}"
    python -m tools.evaluation.simple.single prepare --task "$task" --run "$eval_dir" \
        --checkpoint "${CHECKPOINT:-$weights}" --simple-root "$simple" \
        --data-root "${RESET_ROOT:?Set RESET_ROOT to the SIMPLE evaluation data directory}" \
        --simulator-python "${SIM_PY:-$simple/.venv/bin/python}" "$@"
}
case "$op" in
    prepare)
        python -m tools.data.sources.simple.single --task "$task" --output "$run" \
            --data-root "${DATA:?}" --pretrained "${HUMANIOM:?}" "$@" ;;
    train)
        exec bash shell/joint_vlm_video_action/unified/finetune/train_simple_humaniom_single.sh \
            "$run/$task/train.yaml" "$@" ;;
    eval-prepare)
        prepare_evaluation "$@" ;;
    eval)
        if [[ ! -f "$eval_dir/manifest.json" ]]; then
            prepare_evaluation
        fi
        python -m tools.evaluation.simple.single run --run "$eval_dir" \
            ${CHECKPOINT:+--checkpoint "$CHECKPOINT"} ${SIMPLE_REPO:+--simple-root "$SIMPLE_REPO"} "$@" ;;
    summary)
        python -m tools.evaluation.simple.single summary --run "$eval_dir" "$@" ;;
    *) echo "Unknown operation: $op" >&2; exit 2 ;;
esac
