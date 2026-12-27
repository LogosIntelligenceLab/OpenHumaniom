# HUMANO

## Choose a workflow

[HUMANO](https://github.com/Symbiosis-Robotics/HUMANO) evaluates whole-body locomotion and manipulation on a Unitree G1 with Dex3 hands. The Joint protocol uses **one policy for all 100 tasks**.

| Goal | Required inputs | Output |
| --- | --- | --- |
| [Prepare training](#prepare-the-training-pool) | Base package and all 100 training tasks | A local recipe, two normalization files and a CPU batch report |
| [Fine-tune](#joint-fine-tuning-on-32-gpus) | Shared preparation directory on four eight-GPU nodes | Joint checkpoint under `$RUN/training/` |
| [Evaluate](#closed-loop-evaluation) | Trained Joint policy, HUMANO simulator, assets, SONIC and evaluation resets | Per-suite reports and aggregate scores |

To evaluate [OpenHumaniom-HUMANO-Joint](https://huggingface.co/jasonzhango/OpenHumaniom-HUMANO-Joint), set up the [environment and evaluation data](#environment-and-data), then [download the policy and start the service](#start-the-policy-service). You can skip training and the base checkpoint download.

## Joint results

Humaniom achieved **49.36% on HUMANO ID** and **37.34% on HUMANO-Plus OOD**. The scores come from the original local evaluation. We checked the exported policy on one observation and have not rerun the full benchmark with it.

See the official HUMANO Joint leaderboards for [ID by suite](https://symbiosis-robotics.github.io/HUMANO/benchmark.html?protocol=joint&split=id) and [OOD by condition](https://symbiosis-robotics.github.io/HUMANO/benchmark.html?protocol=joint&split=ood).

### HUMANO · Joint ID

| Rank | Method | Contributor | Task ↑ | Suite | Basic | Advanced | Spatial | Object | Movement | Goal | Long | Conditional |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| — | **Humaniom** | Local evaluation | **49.4** | **51.8** | 70.0 | **64.4** | **54.4** | **64.4** | 56.4 | **36.0** | **24.8** | **44.0** |
| 1 | λ₀ | Alibaba | 38.1 | 41.3 | **71.2** | 53.2 | 35.0 | 50.4 | **71.2** | 12.0 | 15.2 | 22.4 |
| 2 | HEX | X-Humanoid | 36.5 | 38.6 | 70.8 | 46.8 | 38.8 | 61.6 | 48.0 | 21.2 | 17.8 | 3.6 |
| 3 | Flow Matching | Symbiosis Robotics | 24.6 | 27.3 | 59.2 | 35.2 | 23.8 | 38.8 | 37.2 | 6.8 | 3.8 | 13.2 |
| 4 | GR00T N1.7 | Symbiosis Robotics | 19.5 | 21.8 | 55.6 | 21.2 | 18.8 | 27.6 | 32.8 | 3.2 | 2.0 | 13.2 |
| 5 | ACT | Symbiosis Robotics | 14.2 | 16.3 | 43.6 | 16.4 | 10.0 | 24.8 | 24.4 | 2.0 | 2.4 | 6.4 |
| 6 | X-VLA | Symbiosis Robotics | 4.2 | 4.5 | 12.4 | 6.8 | 5.8 | 1.2 | 5.6 | 1.2 | 0.0 | 2.8 |

### HUMANO-Plus · Joint OOD

| Rank | Method | Contributor | OOD ↑ | Distractor | Lighting | Background | Camera | Language | Sensor | Robot Init. |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| — | **Humaniom** | Local evaluation | **37.3** | **51.6** | **39.7** | **55.6** | 0.2 | **56.3** | 0.1 | **58.0** |
| 1 | λ₀ | Alibaba | 22.6 | 28.9 | 31.7 | 33.1 | **21.2** | 9.0 | 3.6 | 31.0 |
| 2 | HEX | X-Humanoid | 18.7 | 23.6 | 23.7 | 29.0 | 0.2 | 25.4 | 0.7 | 28.3 |
| 3 | GR00T N1.7 | Symbiosis Robotics | 14.1 | 15.5 | 17.3 | 19.9 | 6.1 | 16.0 | **9.6** | 14.4 |
| 4 | Flow Matching | Symbiosis Robotics | 12.4 | 11.0 | 13.0 | 18.9 | 1.1 | 18.5 | 1.9 | 22.7 |
| 5 | ACT | Symbiosis Robotics | 6.7 | 6.5 | 4.7 | 9.0 | 1.5 | 14.2 | 0.0 | 10.8 |
| 6 | X-VLA | Symbiosis Robotics | 3.8 | 3.5 | 2.8 | 3.7 | 4.2 | 4.4 | 4.2 | 3.6 |

## Environment and data

Run the commands from the Humaniom repository root in the [Humaniom environment](../../README.md#installation). For closed-loop evaluation, install the [official simulator](https://github.com/Symbiosis-Robotics/HUMANO/blob/main/docs/install.md) in a separate checkout with its own `.venv`. The integration was checked against HUMANO revision `564d5e5a5801f59a162524949b479d732cceeeb6`.

Set the preparation directory in each training terminal. If you already have the extracted dataset, check the paths in the table below.

```bash
mkdir -p datasets/humano checkpoints
RUN="$PWD/work_dirs/humano"
```

For a fresh installation, download the [100 task archives](https://huggingface.co/datasets/Symbiosis-Robotics/HUMANO/tree/9a5e0ab7c8d85c742c64693fc08838c996d3c750/data) (26.8 GB before extraction). Each ZIP contains demonstrations, evaluation resets and their bindings. The following commands need `unzip` and preserve existing files. Use a new directory to avoid mixing releases.

```bash
hf download Symbiosis-Robotics/HUMANO --repo-type dataset \
  --revision 9a5e0ab7c8d85c742c64693fc08838c996d3c750 \
  --include "data/*/*.zip" --local-dir datasets/humano/archives &&
(
  set -e
  for archive in datasets/humano/archives/data/*/*.zip; do
    unzip -qn "$archive" -d datasets/humano
  done
)
```

Keep the suite directory even when two suites share a task name. For evaluation, also install the [simulation assets](https://github.com/Symbiosis-Robotics/HUMANO/blob/main/docs/data/resources.md) and native SONIC controller files in the simulator checkout.

| Directory under `datasets/humano/` | Contents | Use |
| --- | --- | --- |
| `train/<suite>/<task>/` | 50 demonstrations per task, 5,000 total | Training and normalization |
| `eval/id/<suite>/<task>/` | 25 resets per task, 2,500 total | In-distribution evaluation |
| `eval/ood/<condition>/<suite>/<task>/` | Seven conditions, 17,500 resets total | HUMANO-Plus evaluation |
| `cache/bindings/eval/` | Frozen scene bindings shipped with the tasks | Evaluation |

## Post-training

### Prepare the training pool

Use the [download command](../../README.md#model-checkpoints) to place the full [OpenHumaniom-base](https://huggingface.co/jasonzhango/OpenHumaniom-base) snapshot in `checkpoints/humaniom-base/`. All four nodes need the same absolute paths for the repository, data, checkpoint and output directory. Run preparation once on a shared filesystem.

The recipe expects a locally generated `work_dirs/humano/data-humano.yaml`. If you choose another shared directory for `RUN`, use its generated `training.yaml` so the manifest, normalization files and cache paths stay together.

```bash
read -rp "Optimizer updates for this run: " TRAIN_STEPS
OMP_NUM_THREADS=1 python -m tools.data.sources.humano prepare --all --max-steps "$TRAIN_STEPS" \
  --data-root datasets/humano/train \
  --checkpoint checkpoints/humaniom-base --output "$RUN"
```

The [preparation tool](../../tools/data/sources/humano.py) checks [task metadata](../../experiments/humano/tasks.yaml) and referenced files. It writes `training.yaml` and `data-humano.yaml` under `$RUN`. The recipe reads the [camera mapping](../../experiments/humano/camera_info.yaml) from this repository. The normalization stage writes `norms/action78.json` and `norms/state46.json` under `$RUN`. Use a fresh directory for new inputs.

The generated recipe records absolute paths, including `model.initialization.path`. If a preview reports a missing checkpoint after moving machines, check that path and the manifest roots. For a new run, prepare again in a fresh directory using the correct shared paths.

Check `preparation.json` for 5,000 episodes. The CPU verifier samples the first rank-zero microbatch, compares the normalized inputs, targets and padding masks against Parquet, and writes `cpu-batch.json`. Check for `cpu_batch_passed: true`, 100 buckets, `hierarchical_iid` sampling and the optimizer budget you selected. To run these steps separately, omit `--all`, then run `norm --config "$RUN/training.yaml"` and `verify --config "$RUN/training.yaml"` with the same module. For an already prepared pool, rerun only the CPU check with

```bash
OMP_NUM_THREADS=1 python -m tools.data.sources.humano verify --config "$RUN/training.yaml"
```

### Model inputs and targets

The [reader](../../humaniom/data/sources/lerobot/plugins/humano.py) uses the original episode instruction and every training frame. The current RGB frame and 16 future frames use a 10 Hz video grid. The 360 × 640 ego image is resized to 270 × 480 and padded with nine black rows on each side vertically. Both towers use this 288 × 480 view. The `humano` source selects first-person view 64. The camera mapping places the head camera in `first_view_camera_keys` and enables `reasoner_first_view_fallback` for the vision-language encoder.

| Tensor | Column order | Clock |
| --- | --- | --- |
| State, 46 values | 43 observed joints followed by projected gravity | Current frame |
| Action, 78 values | 64 published SONIC values, seven left and seven right Dex3 joint commands in radians | 80 steps at 50 Hz, starting at the current frame |

The action targets retain their original order, including zero-valued hand commands. The reader masks padded tails. The training-only mean and standard deviation cover 3,664,860 current states and 277,388,800 valid action rows across overlapping windows.

### Joint fine-tuning on 32 GPUs

The [HUMANO-Joint recipe](../../configs/training/joint_vlm_video_action/finetune/humano_humaniom_joint.yaml) uses four nodes with eight GPUs each, eight samples per GPU and one accumulation step, for a global batch of 256. A fresh run keeps the `humaniom-base` backbone and both experts. It initializes one `unitree_g1_dex3` embedding, separate hand and body projections and the state projection. Training uses BF16, FlashAttention 2 and ZeRO-2. The Reasoner and VAE stay frozen.

The sampler selects a task, an episode within that task and a starting frame within the episode. Each draw is uniform with replacement. The recipe is a starting point for a new run. Evaluate the resulting policy separately.


```bash
TRAIN=shell/joint_vlm_video_action/unified/finetune/train_humano_joint.sh
bash "$TRAIN" "$RUN/training.yaml" --dry-run
```

The preview checks the 32-rank configuration without starting distributed workers. For a real run, set the same reachable rank-zero address, port, shared control directory and fresh attempt ID on every node. Set `NODE_RANK` to 0, 1, 2 or 3 on the respective nodes. In each terminal activate Humaniom and define `RUN` and `TRAIN` as above. The launcher inherits the caller's GPU visibility. Run the following on each node, replacing the example values.

```bash
export MASTER_ADDR=node0 MASTER_PORT=29500 NODE_RANK=0
export HUMANIOM_RUN_ATTEMPT_ID=humano-joint-001
export HUMANIOM_LAUNCH_CONTROL_ROOT="$RUN/launch-control"
bash "$TRAIN" "$RUN/training.yaml"
```

Use a fresh training output directory for each run. The trainer saves the model every 2,000 updates and at completion, keeping the latest model package. The prepared dataset can be reused.

## Closed-loop evaluation

### Start the policy service

The evaluation wrapper reads `datasets/humano/eval/` by default. To use another location, pass `--data-root` with the directory containing `id/` and `ood/`.

Use a complete Joint checkpoint with its processor, training settings, geometry and both normalization artifacts. In the first Humaniom terminal, choose **one** checkpoint.

For a local run, set the path to the checkpoint you want to evaluate.

```bash
read -erp "Local checkpoint directory: " CHECKPOINT
```

For the published Joint policy, download the full [OpenHumaniom-HUMANO-Joint snapshot](https://huggingface.co/jasonzhango/OpenHumaniom-HUMANO-Joint) into a fresh directory. The weights alone require 11.1 GB. No Hugging Face login or separate base weights are required.

```bash
CHECKPOINT="$PWD/checkpoints/humaniom-humano-joint"
REVISION="$(python -c 'from huggingface_hub import model_info; print(model_info("jasonzhango/OpenHumaniom-HUMANO-Joint").sha)')" &&
hf download jasonzhango/OpenHumaniom-HUMANO-Joint \
  --revision "$REVISION" --local-dir "$CHECKPOINT" &&
hf cache verify jasonzhango/OpenHumaniom-HUMANO-Joint \
  --revision "$REVISION" --local-dir "$CHECKPOINT" \
  --fail-on-missing-files
```

Verify the downloaded files before loading. Keep both normalization files and the processor with the weights.

Check the weight file against its published SHA-256 digest.

```bash
printf '%s  %s\n' '48a02874429856ec6456cfea2153bf199a4e942d2c05e04aaea217ced7fbcf70' "$CHECKPOINT/model.safetensors" | sha256sum --check
```

After selecting either checkpoint, point `HUMANO_REPO` at the simulator checkout, run the metadata check and start the server in the same terminal.

```bash
HUMANO_REPO="${HUMANO_REPO:-$(realpath ../HUMANO)}"
python - "$CHECKPOINT" <<'PY' &&
import sys
from humaniom.serve.loaders.humano_sonic import inspect_checkpoint

metadata = inspect_checkpoint(sys.argv[1])
print(metadata["model_horizon"], metadata["response_horizon"], metadata["action_fps"])
PY
PYTHONPATH="$PWD:$HUMANO_REPO/src" python -m humano.policy.server \
  --adapter humaniom.serve.loaders.humano_sonic:load_policy \
  --checkpoint "$CHECKPOINT" --host 127.0.0.1 --port 22085
```

The metadata check prints `80 40 50` before the server loads the weights. Joint packages include the [serving profile](../../configs/inference/humano/unified_training_checkpoint.yaml). Check that both `artifact_status.json` and [`model_status.json`](../model/architecture.md#save-a-transformers-package) report `complete`. For a local prediction, load the checkpoint with `humaniom.serve.policy.Policy.from_pretrained(checkpoint, device="cuda:0")` and pass the same HUMANO observation to `policy.predict(observation)`. The simulator uses the HTTP server above.

Copy the entire checkpoint directory. The loader checks the saved camera geometry in `artifacts/data/data_module_summary.json` against both model and training settings. The 360 × 640 input is resized to 270 × 480 and padded to 288 × 480 (height × width). Keep the action and state statistics listed in `artifacts/norm/manifest.json` together with that checkpoint.

### Run the official suites

Keep the policy service running. In a second terminal, run the [evaluation wrapper](../../tools/evaluation/humano.py) from the repository root.

```bash
source .venv/bin/activate
HUMANO_REPO="${HUMANO_REPO:-$(realpath ../HUMANO)}"
EVAL_DATA="${EVAL_DATA:-$PWD/datasets/humano/eval}"
OUT="$PWD/runs/humano/eval-id"
python -m tools.evaluation.humano --repo "$HUMANO_REPO" --data-root "$EVAL_DATA" --output "$OUT"
python -m tools.evaluation.humano --repo "$HUMANO_REPO" --output "$OUT" --summarize
```

The default command evaluates all eight ID suites. To include HUMANO-Plus, add `--condition all` to both commands and use a fresh output directory.
