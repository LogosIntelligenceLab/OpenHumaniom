# Real-robot fine-tuning

For a quick check without weights or GPUs, [debug one public episode](#debug-one-public-episode).

Follow steps 1–5 to fine-tune ACone or UR-Sharpa from LeRobot v2.1 recordings. Steps 1–4 run on CPU. Step 5 launches training on one eight-GPU node.

If you collected new demonstrations on either robot, [add a dataset](#add-a-new-dataset) in step 2. For a different robot, follow the [16-channel example](#adding-a-new-robot). For Unitree G1, [use LeRobot v2.1 directly or select an indexed Household25 bundle](#unitree-g1).

## Training environment

Complete the [Humaniom installation](../../README.md#installation) once. All three robots use the same environment for fine-tuning and inference. In a new terminal, activate it from the repository root.

```bash
source .venv/bin/activate
```

Check the [environment and preview](../README.md#first-run) before moving any data. The model uses Transformers `5.15.1` from `uv.lock`. If model validation reports `Unknown native force_accelerate_hooks wrapper`, check the active interpreter and restore the locked version before retrying.

The installation includes FlashAttention 2 and `fla-core==0.6.0`. All three robot recipes use `fla_fp32` for the reasoner during training. Inference uses the native PyTorch GatedDelta rule.

## Debug one public episode

[OpenHumaniom_Data](https://huggingface.co/datasets/zbzzbz/OpenHumaniom_Data/tree/main) contains LeRobot v2.1 examples at 30 Hz for inspecting data layouts and debugging readers. Each folder declares only a training split. The examples provide no held-out benchmark or evidence of policy performance.

| Example | Episodes | State / action width | Views |
| --- | ---: | --- | --- |
| [ACone](https://huggingface.co/datasets/zbzzbz/OpenHumaniom_Data/tree/main/acone) | 136 | 14 / 14 | Head and both wrists |
| [UR-Sharpa](https://huggingface.co/datasets/zbzzbz/OpenHumaniom_Data/tree/main/sharpa) | 309 | 56 / 56 | Top and both wrists |
| [UR30](https://huggingface.co/datasets/zbzzbz/OpenHumaniom_Data/tree/main/ur30) | 700 | 14 / 14 | Top and both wrists |
| [G1 head](https://huggingface.co/datasets/zbzzbz/OpenHumaniom_Data/tree/main/g1/head) | 459 | 44 / 48 | Left eye |
| [G1 head and left wrist](https://huggingface.co/datasets/zbzzbz/OpenHumaniom_Data/tree/main/g1/head_left_wrist) | 13 | 44 / 48 | Left eye and left wrist |
| [G1 head and both wrists](https://huggingface.co/datasets/zbzzbz/OpenHumaniom_Data/tree/main/g1/head_both_wrists) | 530 | 44 / 48 | Left eye and both wrists |

**Download only episode 0 of ACone** and its metadata (seven files, about 45 MB). Use the Humaniom environment at the repository root. The command pins the [example revision](https://huggingface.co/datasets/zbzzbz/OpenHumaniom_Data/tree/a1ad680d327d2dcd550879f0445a8408c43f1f27) and keeps the sample separate from training data.

```bash
hf download zbzzbz/OpenHumaniom_Data --repo-type dataset \
  --revision a1ad680d327d2dcd550879f0445a8408c43f1f27 \
  acone/meta/info.json acone/meta/episodes.jsonl acone/meta/tasks.jsonl \
  acone/data/chunk-000/episode_000000.parquet \
  acone/videos/chunk-000/observation.images.head/episode_000000.mp4 \
  acone/videos/chunk-000/observation.images.wrist_l/episode_000000.mp4 \
  acone/videos/chunk-000/observation.images.wrist_r/episode_000000.mp4 \
  --local-dir runs/debug/openhumaniom
```

**Check the episode on CPU.** Read the state and action arrays, resolve the task ID and decode the first, middle and last frame of each camera.

```bash
python - <<'PY'
from pathlib import Path

import numpy as np
from humaniom.data.sources.lerobot.robot_v21 import VideoFrames, task_instruction
from humaniom.data.sources.lerobot.store import LeRobotStore

root = Path("runs/debug/openhumaniom/acone")
store = LeRobotStore(root)
data = store.read_episode(0, ["observation.state", "action", "task_index"])
n = store.record(0)["length"]
for key in ("observation.state", "action"):
    values = data[key]
    assert values.shape == (n, 14) and np.isfinite(values).all()
    print(key, values.shape)

task_id = int(data["task_index"].reshape(-1)[0])
print(task_instruction(store.tasks, task_id))
video = VideoFrames(root)
for camera in ("head", "wrist_l", "wrist_r"):
    path, _ = store.video_request(0, "observation.images." + camera, [0])
    frames = video.frames(path.relative_to(root), [0, n // 2, n - 1])
    print(camera, tuple(frames.shape))
PY
```

Expect two `(1702, 14)` arrays, the instruction “Push the balls on the conveyor belt into the box.” and three `(3, 3, 480, 640)` tensors in frame, channel, height, width order. **Stop here for the reader check.** The metadata still lists all 136 episodes. Running normalization on this partial download will fail on missing episodes.

### Using the examples with other tools

- **ACone and UR-Sharpa** store each instruction as a JSON string containing `global_task`. The [dual-arm reader](../../humaniom/data/sources/lerobot/plugins/dual_arm.py) extracts the text once. Use the original files unchanged. Training formats one JSON object per instruction. For [serving](deployment.md#task-instructions), ACone expects the plain text and UR-Sharpa expects the serialized JSON string. The public UR-Sharpa task keys are `erase_whiteboard`, `pnp_fruits` and `split_cups`.
- **UR30** shares the 14-column width with ACone but has a different robot identity and scene camera. In 55 episodes the task changes during the recording. Read `task_index` per frame to select the instruction. This release has no UR30 training or deployment profile.
- **G1** folders have separate episode and task indices. Use `observation.camera_valid` and `action.valid` to distinguish missing inputs or targets. Some frames have invalid camera or action entries. Treat a long run of identical targets as a reason to inspect the recording, even when the validity flags are set. The [G1 LeRobot recipe](#g1-lerobot-v21) reads these folders directly.

<details>
<summary>Check G1 validity masks and repeated targets on CPU</summary>

This example downloads three Parquet files without video. A zero in a mask marks an unavailable camera or action component even if the stored value is finite. Inspect camera columns in the order listed in `meta/info.json` under `features["observation.camera_valid"]["names"]`. Preserve per-component masks when using a window. A missing wrist view alone does not invalidate a body target.

```bash
python - <<'PY'
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

for folder, episode in [("head", 250), ("head", 258), ("head_both_wrists", 0)]:
    path = hf_hub_download(
        "zbzzbz/OpenHumaniom_Data",
        f"g1/{folder}/data/chunk-000/episode_{episode:06d}.parquet",
        repo_type="dataset", revision="a1ad680d327d2dcd550879f0445a8408c43f1f27",
        local_dir="runs/debug/openhumaniom",
    )
    table = pq.read_table(path)
    action = np.stack(table["action"].to_pylist())
    valid = np.stack(table["action.valid"].to_pylist()).astype(bool)
    camera = np.asarray(table["observation.camera_valid"].to_pylist()).reshape(len(table), -1)
    print(folder, episode, "invalid camera entries per view", (camera == 0).sum(axis=0))
    print("frames with invalid action channels", np.flatnonzero(~valid.all(axis=1)))

    changed = np.any(action[1:] != action[:-1], axis=1)
    edges = np.r_[0, np.flatnonzero(changed) + 1, len(action)]
    for start, stop in zip(edges[:-1], edges[1:]):
        if stop - start >= 30:
            print("identical targets", start, stop - 1, "all valid", valid[start:stop].all())
PY
```

Frame numbers are zero-based and inclusive. Head-only episode 250 has invalid action targets at frames 376 and 743. Episode 258 has one invalid camera entry. In three-view episode 0 the invalid counts are 0 for the head, 348 for the left wrist and 4 for the right wrist. Targets repeat from frame 1683 through 2904 with all action flags set. The one-second threshold is for inspection only. This check keeps every frame and does not alter labels or masks.

</details>

## Step 1. Place the dataset and base model

1. [Download and verify the OpenHumaniom-base snapshot](../../README.md#model-checkpoints) under `checkpoints/humaniom-base/`. You can [test Transformers loading on CPU](../model/architecture.md#load-the-base-with-transformers). The launcher reads the model architecture from `config.json`. The [shared robot preset](../../configs/presets/training/joint_vlm_video_action/real_robot.yaml) and the selected recipe supply the training settings.
2. Place ACone recordings in `datasets/acone/` or UR-Sharpa recordings in `datasets/sharpa/`. For a different folder such as `datasets/pick_cup/`, follow [Add a new dataset](#add-a-new-dataset).

If your files are elsewhere on disk, set `data.root` to the **parent** of the recording folder and `model.initialization.path` to the base package itself. For example, with `/mnt/data/acone/meta/info.json`, pass `--set data.root=/mnt/data` in step 3 and set `root: /mnt/data` under `data` in step 4. Keep the manifest's `root: acone`.

### Check a complete public example on CPU

To try steps 2–4 without your own recordings, download **one complete folder** into a separate debug directory. Choose `acone` (6.7 GB) or `sharpa` (7.9 GB). The command below also completes a partial download from [the reader check](#debug-one-public-episode).

```bash
ROBOT=acone
hf download zbzzbz/OpenHumaniom_Data --repo-type dataset \
  --revision a1ad680d327d2dcd550879f0445a8408c43f1f27 \
  --include "$ROBOT/*" --local-dir runs/debug/openhumaniom
```

In the same Bash shell, run normalization with the LeRobot reader. Choose a new output filename if you repeat the check.

```bash
ARGS=(--config "configs/training/joint_vlm_video_action/finetune/$ROBOT.yaml"
      --set "data.manifest=experiments/real_robot/data-$ROBOT-lerobot.yaml"
      --set data.root=runs/debug/openhumaniom)
python -m tools.data.norm.robot "${ARGS[@]}" --output "runs/debug/$ROBOT-norm.json"
```

Check the printed counts against the selected folder.

| Folder | Training episodes | Training frames | `max_steps` |
| --- | ---: | ---: | ---: |
| `acone` | 136 | 251,959 | 4,925 |
| `sharpa` | 309 | 290,226 | 5,670 |

Set `STEPS` to the printed `max_steps` (shown here for ACone). The second command needs the [base snapshot](../../README.md#model-checkpoints).

```bash
STEPS=4925
python -m humaniom.training.entrypoint "${ARGS[@]}" --set "training.max_steps=$STEPS" --dry-run &&
python -m humaniom.training.entrypoint "${ARGS[@]}" --set "training.max_steps=$STEPS" --check-model
```

Expect `lerobot_v21`, the selected step count and [the matching expert widths](#check-the-base-weights). **Stop here for public examples.** They have no held-out split. For a training run, use your own recordings and recompute the statistics and schedule.

### LeRobot v2.1

Each episode needs one Parquet file and one synchronized MP4 per camera. Check that `meta/info.json` is directly inside the dataset folder.

```text
datasets/acone/
├── meta/
│   ├── info.json
│   ├── episodes.jsonl
│   └── tasks.jsonl
├── data/chunk-000/episode_000000.parquet
└── videos/chunk-000/<video_key>/episode_000000.mp4
```

The dual-arm reader expects `codebase_version: v2.1` and `fps: 30` in `meta/info.json`. Check that `data_path` and `video_path` match your files. Each video must start at zero and contain one frame per Parquet row.

## Step 2. Prepare the dataset

Choose a **training YAML** for the model and schedule and a **data manifest** for the recordings. The training YAMLs default to prepared bundles. To read Parquet and MP4 files directly, use the matching LeRobot manifest in **both steps 3 and 4**.

| Robot | Training YAML | LeRobot manifest | Channel order for state and action |
| --- | --- | --- | --- |
| ACone | `acone.yaml` | `data-acone-lerobot.yaml` | Left tool pose (6), right tool pose (6), two grippers (2) |
| UR-Sharpa | `sharpa.yaml` | `data-sharpa-lerobot.yaml` | Left tool pose (6), left fingers (22), right tool pose (6), right fingers (22) |

**Already have a prepared bundle?** The default [ACone](../../experiments/real_robot/data-acone.yaml) and [UR-Sharpa](../../experiments/real_robot/data-ur-sharpa.yaml) manifests inherit [shared file paths](../../experiments/real_robot/data-recorded.yaml). Point `data.root` at the folder containing `data/`, `fullnorm.json` and the matching `ACone.index` or `Sharpa.index`. Keep the bundle schedule and skip step 3. In step 4, inherit the robot recipe, set a fresh output directory and omit the LeRobot manifest and step-count overrides.

### Map the training inputs

For ACone, compare `experiments/real_robot/data-acone-lerobot.yaml` with the features in `meta/info.json`.

```yaml
task: ACone
reader: lerobot_v21
root: acone
layout: acone_tcp14
shape: {height: 256, width: 320, state: 14, action: 14}
state_key: observation.state
action_key: action
video_keys:
  - observation.images.head
  - observation.images.wrist_l
  - observation.images.wrist_r
```

- List the cameras in **scene, left wrist, right wrist** order. UR-Sharpa uses `observation.images.top` for the scene.
- Store measured state in `observation.state` and absolute targets in `action`. Each tool center point (TCP) pose is XYZ followed by a rotation vector in radians. Use the same coordinate frame, units and channel order for both vectors.
- Include `episode_index`, `frame_index`, `timestamp` and `task_index` in each row. In `meta/tasks.jsonl`, use plain text such as `{"task_index":0,"task":"Pick up the cup."}` or a serialized object such as `{"task_index":0,"task":"{\"global_task\":\"Pick up the cup.\"}"}`. A structured task must contain only one nonempty `global_task` string. Nested objects and extra fields are rejected. Task ID changes delimit training windows.
- Set `splits.train` in `meta/info.json`. For example, `"0:80"` selects episodes 0–79. Keep all clips from one recording in the same split and exclude training episodes from evaluation.

## Step 3. Compute normalization statistics

Run **one** of the following commands. Use a new output filename each time. The command reads the recordings and needs no model weights.

**ACone**

```bash
python -m tools.data.norm.robot \
  --config configs/training/joint_vlm_video_action/finetune/acone.yaml \
  --set data.manifest=experiments/real_robot/data-acone-lerobot.yaml \
  --output runs/norm/acone.json
```

**UR-Sharpa**

```bash
python -m tools.data.norm.robot \
  --config configs/training/joint_vlm_video_action/finetune/sharpa.yaml \
  --set data.manifest=experiments/real_robot/data-sharpa-lerobot.yaml \
  --output runs/norm/sharpa.json
```

Check `train_episodes` against your split and use the following fields in step 4.

| Field | How to use it |
| --- | --- |
| `train_frames` | Check the frame count against your training split. |
| `train_anchors` | Count of eligible window starts. For ACone and UR-Sharpa, every training frame starts a window, so this equals `train_frames`. |
| `max_steps` | Set `training.max_steps` to this exact value. The launcher checks it against `epochs × ceil(train_anchors / global_batch)` for these single-folder datasets. |
| `warmup_steps` | This is the configured value, 25 for ACone or 500 for UR-Sharpa. If it exceeds `max_steps`, choose a shorter warmup in step 4. |

Statistics cover the training split only. Each 48-step window contributes its valid targets, with TCP poses relative to the observed pose and gripper or finger targets kept absolute. The JSON is for inspection. Training recomputes the statistics at launch and saves `fullnorm.json` in each checkpoint.

## Step 4. Configure and preview training

### Write a training config

Save **one** example as `configs/dual_arm.yaml`. Choose a new output directory outside the dataset and base package. The launcher creates this directory and refuses to reuse an existing one for a fresh run. The recipe inherits `datasets/` and `checkpoints/humaniom-base/` as independent paths from the repository root.

**Replace the example `max_steps` with the value printed in step 3.** The examples use the full public folders above, a global batch of 256 and five epochs. With your own recordings the counts can differ.

**ACone**

```yaml
include: configs/training/joint_vlm_video_action/finetune/acone.yaml

experiment:
  output_dir: runs/dual_arm
data:
  manifest: experiments/real_robot/data-acone-lerobot.yaml
training:
  max_steps: 4925
```

**UR-Sharpa**

```yaml
include: configs/training/joint_vlm_video_action/finetune/sharpa.yaml

experiment:
  output_dir: runs/dual_arm
data:
  manifest: experiments/real_robot/data-sharpa-lerobot.yaml
training:
  max_steps: 5670
```

Omit `optimizer` to inherit the selected robot's warmup. For a short run, add a top-level override such as `optimizer: {warmup_steps: 1}` if the inherited value exceeds the total updates.

If you change the global batch size or epoch count, repeat step 3 with `--config configs/dual_arm.yaml` and a fresh output filename. Omit `--set data.manifest=...` because the YAML already selects the manifest. Update `max_steps` again.

### Preview the configuration

```bash
python -m humaniom.training.entrypoint --config configs/dual_arm.yaml --dry-run
```

A dry run resolves the configuration without reading the recordings or loading weights. Check the printed fields before continuing.

| Field | LeRobot v2.1 | Prepared bundle |
| --- | --- | --- |
| `data.reader` | `lerobot_v21` | `recorded` |
| `data.root` | `acone`, `sharpa` or your manifest's folder | `.` |
| `steps` | The count from step 3 | 4,925 for ACone or 11,670 for UR-Sharpa with the supplied schedules |

In both cases, `root` is the parent directory from the training YAML. Check `checkpoint` (default `checkpoints/humaniom-base`), `layout` (`acone_tcp14` or `sharpa_tcp56`), `output` and `warmup`. If the reader differs from your selection, check the manifest path before proceeding.

### Check the base weights

```bash
python -m humaniom.training.entrypoint --config configs/dual_arm.yaml --check-model
```

This CPU check reads the full checkpoint, validates the source tensors and verifies the target layout and processor. It uses a model on the meta device to plan the transfer, so the log shows zero copied tensors. For ACone, expect `experts [14, 0]`. For UR-Sharpa, expect `experts [56, 0]`. Missing weights or invalid values fail the check. This check does not validate the LeRobot split or recompute `max_steps`. For the indexed Household25 recipe this command also reads the bundle configuration and projection. It does not decode the dataset or run the teacher.

### RTC prefixes

The [shared robot preset](../../configs/presets/training/joint_vlm_video_action/real_robot.yaml) sets `training.rtc.enabled` to `true`. During real-time chunking (RTC), the policy keeps the first few committed actions and predicts the rest. Eligible windows sample a prefix with probability 0.6 (`training.rtc_prefix_probability`). The `training.rtc_prefix_steps` ranges are 6–12 for ACone, 8–16 for UR-Sharpa and 15–25 for G1. Only valid steps after the prefix contribute to the action loss.

For a new run without RTC, add the following setting to your recipe's existing `training` block.

```yaml
training:
  rtc:
    enabled: false
```

You can also append `--set training.rtc.enabled=false` to both the preview and training commands. Check that the preview shows `rtc_enabled` as `false`, `rtc` as `[0, 0]` and `rtc_probability` as `0.0`. All valid action steps then contribute to the loss. Use a fresh output directory when changing this switch. The RTC deployment profiles reject checkpoints trained with RTC disabled.

## Step 5. Launch training

Run this command once on a node with eight RTX 4090 GPUs (48 GB each). The launcher starts all eight workers. Do not wrap it in `torchrun`.

```bash
python -m humaniom.training.entrypoint --config configs/dual_arm.yaml
```

Check `runs/dual_arm/logs/startup_summary.txt` and follow `runs/dual_arm/metrics.jsonl`. When training finishes, read the `checkpoint` field in `runs/dual_arm/finished.json`. It names the final checkpoint directory relative to the run directory.

### Model checkpoints

The default recipe saves every 500 updates and at the final step. It keeps the latest verified model package. Keep its weights, configuration, processor, normalization files, inference code and receipts together. You can load a finished model directly without the base checkpoint or training dataset.

The public robot launcher always starts a new run. Choose a new output directory after an interruption. Its model packages omit optimizer, scheduler, sampler and random-number state. Use the same release for normalization, training and deployment.

When integrating the Trainer with a separate full-state checkpoint workflow, keep `rtc_training_contract.json` alongside `config.json` and the Trainer state. An explicit Transformers resume restores the prefix batch count only if both records agree with the restored step and the current RTC settings. Fresh training starts the count at zero.

**After a successful run**, resolve the final directory from the launcher's receipt. Run this in Bash from the repository root. For G1, set `RUN` to `work_dirs/g1_lerobot` for public recordings, `work_dirs/g1` for indexed Household25, or your chosen output directory.

```bash
RUN=runs/dual_arm
CHECKPOINT="$(python - "$RUN" <<'PY'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
done = json.loads((run / "finished.json").read_text())
checkpoint = run / done["checkpoint"]
verified = json.loads((checkpoint / "verified.json").read_text())
if any(done[k] != verified[k] for k in ("step", "contract")):
    raise SystemExit("Training and checkpoint receipts disagree")
print(checkpoint.resolve(strict=True))
PY
)" && printf '%s\n' "$CHECKPOINT"
```

Use the printed directory for [dual-arm serving](deployment.md#policy-server) or, for a three-view G1 policy, [G1 packaging](unitree_g1.md#3-model-checkpoint). If `finished.json` is missing, inspect the training logs before deploying. A directory named `checkpoint-N` alone does not prove that training finished.

## Add a new dataset

For a new task on the same robot, keep the robot identity and action layout. If only the directory, column names or camera keys changed, you need just one new manifest.

1. Put the recordings in `datasets/pick_cup/` and check the split, instructions and channel order in [step 2](#map-the-training-inputs).
2. Create `data-pick-cup.yaml` in `experiments/real_robot/` next to the original manifest. This example uses ACone with renamed camera keys.

```yaml
include: data-acone-lerobot.yaml
root: pick_cup
video_keys:
  - observation.images.front
  - observation.images.left
  - observation.images.right
```

3. Omit `video_keys` if the names match. Override `state_key` or `action_key` if the Parquet columns have different names. The reader joins `data.root` and `root` to find `datasets/pick_cup/`.
4. In [step 3](#step-3-compute-normalization-statistics) and step 4, replace `data-acone-lerobot.yaml` with `data-pick-cup.yaml`. Keep `acone.yaml` and use fresh paths for the norm file and training output. Check the preview for `data.root: pick_cup` before step 5.

Changing a key only renames an input. If the values use different units, frames or rotations, convert them to the expected representation before computing statistics. For a different camera setup or action layout, see [Adding a new robot](#adding-a-new-robot).

## Adding a new robot

**Developer example.** The repository has no ready-to-run Pair recipe. This section describes source changes for a hypothetical dual-arm robot called `Pair`. Skip it when training the supported robots. You will create the `pair_tcp16` layout and its two YAML files. Start with the base from step 1 and put your LeRobot v2.1 recordings in `datasets/pair/`.

**Check that the reader fits first.** The dual-arm plugin expects 30 Hz data, three synchronized cameras and equal-width state and action vectors with the same channel order. Both arms use absolute TCP poses. Joint targets, unequal state and action widths or a different sampling rate require changes beyond registering a layout.

### 1. Define the robot and its channels

Pair uses a 16-value observation at inference and the same order for measured state and absolute targets in the dataset. The reader packs both vectors into 58 internal slots. Only the active slots reach the model, in ascending order.

| Channels in the 16D vector | Meaning | Internal slots |
| --- | --- | --- |
| 0–5 | Left TCP, XYZ and rotation vector | 0–5 |
| 6–11 | Right TCP, XYZ and rotation vector | 28–33 |
| 12–15 | Four absolute gripper values | 34–37 |

Add `"Pair": "pair_dual_arm"` to `HUMANIOM_ROBOTS` in [robot_identity.py](../../humaniom/contracts/robot_identity.py). Use `Pair` for the manifest's `task`, the training YAML's `data.robot` and the adapter's `dataset_mlp_names`. Use `pair_dual_arm` for the adapter's `robot_names` to match the checkpoint identity.

### 2. Adapt the reader

Define the profile before `ROBOT_INPUTS` in [humaniom_robot_state.py](../../humaniom/contracts/humaniom_robot_state.py).

```python
PAIR = RobotInputs(
    cameras=("head", "wrist_l", "wrist_r"),
    raw_width=16,
    slots=(*range(6), *range(28, 38)),
)
```

Add `"pair_tcp16": PAIR` to `ROBOT_INPUTS` and `"Pair": "pair_tcp16"` to the task-to-layout dictionary in [dual_arm.py](../../humaniom/data/sources/lerobot/plugins/dual_arm.py) inside `validate_mapping`. Keep the existing entries.

`raw_width` describes the live observation. The number of slots describes the model input. These happen to match for Pair. ACone, for example, converts 30 raw values into 14 policy inputs.

If your source uses different units or rotations, convert them before `prepare` packs the data. Keep TCP targets absolute at this point. Both statistics and training windows call `relative_targets`. For other action representations, add a source plugin under `humaniom/data/sources/lerobot/plugins/` and adapt the [window builder](../../humaniom/tasks/joint_vlm_video_action/humaniom/recorded.py) and normalization together.

### 3. Map cameras and recordings

Create `data-pair.yaml` in `experiments/real_robot/`. List the dataset's video keys in scene, left wrist and right wrist order. The corresponding inference keys are `head`, `wrist_l` and `wrist_r`.

```yaml
task: Pair
reader: lerobot_v21
root: pair
layout: pair_tcp16
shape: {height: 256, width: 320, state: 16, action: 16}
state_key: observation.state
action_key: action
video_keys:
  - observation.images.head
  - observation.images.wrist_l
  - observation.images.wrist_r
```

If the camera count or roles change, define view IDs and the Reasoner image order per layout in both training and inference. Match the training augmentations to those roles. Changing the shared `VIEW_IDS`, `reasoner_images` or `Recorded.augmentation_roles` affects ACone and UR-Sharpa too.

### 4. Register the action layout

Add `"pair_tcp16": (16, tuple(range(16))),` **inside** the existing `SHARED_MOTION_LAYOUTS` dictionary in [motion_layout.py](../../humaniom/models/families/ltx/action/motion_layout.py). The first value is the action width. The tuple lists the manipulation channels. The motion expert receives the remaining channels.

#### Action experts

The training YAML lists the two widths in `expert_channels`, manipulation first. A zero motion width disables that expert.

| Robot | Manipulation channels | Motion channels | `expert_channels` |
| --- | --- | --- | --- |
| ACone | 0–13 | Disabled | `[14, 0]` |
| UR-Sharpa | 0–55 | Disabled | `[56, 0]` |
| Pair | 0–15 | Disabled | `[16, 0]` |
| Unitree G1 | 22–47, arms and hands | 0–21, root pose, legs and waist | `[26, 22]` |

### 5. Register the observation adapter before training

The Trainer calls the adapter on a synthetic observation when it saves a checkpoint. Without a registered profile, checkpoint verification fails because `humaniom_inference.json` is missing. A successful `--dry-run` or `--check-model` does not exercise this path.

In [humaniom_observation.py](../../humaniom/models/families/unified/components/humaniom_observation.py), add `PAIR` to the existing import from `humaniom.contracts.humaniom_robot_state` and define `prepare_pair`. Pair already sends a compact state in model order.

<details>
<summary>Observation adapter for Pair</summary>

```python
def prepare_pair(obs, prompt, processor, mean, std):
    state = np.asarray(obs["state"], dtype=np.float32)
    if state.shape != (PAIR.raw_width,) or not np.isfinite(state).all() or obs["prompt"] != prompt:
        raise ValueError("Invalid Pair observation")

    images = [torch.from_numpy(np.array(obs["images"][key], copy=True)).permute(2, 0, 1)
              for key in PAIR.cameras]
    frames = torch.cat([F.interpolate(image[None].float(), size=(256, 320), mode="bilinear",
                                      align_corners=False, antialias=True) for image in images])
    video = frames.transpose(0, 1)[None].div_(127.5).sub_(1.0)
    tokens = processor.prepare_policy_inputs(
        images=reasoner_images(images),
        instruction=PAIR.processor_instruction(prompt),
        image_config={"height": 256, "width": 256, "resize_mode": "stretch"},
    )
    inputs = {f"reasoner_{key}": value for key, value in tokens.items()}
    inputs.update(
        robot_names=["pair_dual_arm"], dataset_mlp_names=["Pair"],
        action_fps=30.0, video_fps=10.0,
        action_dim_mask=torch.ones((1, 16), dtype=torch.bool),
        state=torch.from_numpy(((state - mean[0]) / std[0])[None, None]),
        state_dim_mask=torch.ones((1, 1, 16), dtype=torch.bool),
        has_state=torch.ones(1, dtype=torch.bool),
        state_token_mask=torch.ones((1, 1), dtype=torch.bool),
    )
    return state, video, inputs
```

</details>

In [inference.py](../../humaniom/models/families/unified/inference.py), import `prepare_pair` alongside `prepare_acone` and add `"pair_tcp16": (ROBOT_INPUTS["pair_tcp16"], prepare_pair)` inside `PROFILES`.

### 6. Configure training before computing statistics

Save this as `configs/pair_tcp16.yaml`. **Replace `<manifest>` with `data-pair.yaml`** from section 3 above. The config inherits the ACone schedule and base path. Override the robot, manifest and dimensions together so the norm tool and Trainer resolve the same layout.

```yaml
include: configs/training/joint_vlm_video_action/finetune/acone.yaml
experiment:
  output_dir: runs/pair_tcp16
data:
  robot: Pair
  manifest: experiments/real_robot/<manifest>
model:
  vla:
    motion_action_layout: pair_tcp16
  action_head:
    max_dim: 16
    expert_channels: [16, 0]
  state_input:
    max_dim: 16
```

Use this config directly. Omit the `--set data.manifest=...` argument from the ACone command because it would override the Pair manifest.

```bash
python -m tools.data.norm.robot \
  --config configs/pair_tcp16.yaml \
  --output runs/norm/pair_tcp16.json
```

Add a top-level `training` block with `max_steps` set to the printed value. Pair inherits 25 warmup steps and an RTC prefix range of 6–12. If the total is below 25, also reduce `optimizer.warmup_steps`. Confirm the preview shows `Pair`, `pair_tcp16`, `[16, 0]` and your calculated step count.

```bash
python -m humaniom.training.entrypoint --config configs/pair_tcp16.yaml --dry-run
python -m humaniom.training.entrypoint --config configs/pair_tcp16.yaml --check-model
```

### 7. Validate the adapter and train

Before launching the eight workers, test the adapter with the base processor and check that the checkpoint writer can package its Python dependencies.

<details>
<summary>Run the adapter check on CPU</summary>

```bash
python - <<'PY'
import json
from pathlib import Path
import numpy as np

from humaniom.contracts.humaniom_robot_state import normalization
from humaniom.models.families.unified.checkpointing.export import checkpoint_sources
from humaniom.models.families.unified.inference import PROFILES
from humaniom.models.families.unified.processing_unified import load_unified_processor

layout = "pair_tcp16"
profile, prepare = PROFILES[layout]
stats = json.loads(Path("runs/norm/pair_tcp16.json").read_text())["Pair"]
mean, std = normalization(layout, stats)
processor = load_unified_processor("checkpoints/humaniom-base")
images = {k: np.zeros((256, 320, 3), dtype=np.uint8) for k in profile.cameras}
obs = dict(state=profile.example_state(), images=images, prompt="Pick up the cup.")
_, video, inputs = prepare(obs, obs["prompt"], processor, mean, std)
assert video.shape == (1, 3, 3, 256, 320)
assert inputs["state"].shape == (1, 1, 16)
assert inputs["robot_names"] == ["pair_dual_arm"] and inputs["dataset_mlp_names"] == ["Pair"]
checkpoint_sources(base=False, profile=layout, generator={"motion_action_layout": layout})
print("Pair observation and checkpoint source checks passed.")
PY
```

</details>

#### Verify a batch

In a debugger, pause just after `data = Dataset(data_root, manifest, reader)` in the [training data loader](../../humaniom/tasks/joint_vlm_video_action/humaniom/batches.py). Run `sample = data[(0, 42, True)]` to inspect the first window with a fixed augmentation seed. For Pair, expect `state` shaped `[1, 16]` and `future_actions` shaped `[48, 16]`.

- **Images.** Compare the raw frames with the source at the same timestamp. The Reasoner receives left wrist, scene, right wrist. Training shuffles the augmented video views. Use `current_view_indices` to identify scene (0), left wrist (64) and right wrist (65).
- **State and actions.** Use the compact `mean` and `std` from the adapter check. Recover the measured state with `state * std[0] + mean[0]`. For each action where `future_action_is_pad` is false, compute `action * std[1] + mean[1]`. Compare gripper values directly with the recording.
- **TCP poses.** Each target is relative to the measured pose at the **start** of the window. For each arm, recover `p_target = p_start + R_start @ p_relative` and `R_target = R_start @ R_relative`. Convert rotation vectors to rotation matrices before composition. Compare the recovered absolute poses against the recording.
- **Task boundaries.** If the task changes at frame 60, a window starting at frame 55 has five valid targets and 43 padded steps.

#### Launch and verify the checkpoint

```bash
python -m humaniom.training.entrypoint --config configs/pair_tcp16.yaml
```

Open the checkpoint named in `runs/pair_tcp16/finished.json`. Check that `verified.json` records the final step, `humaniom_inference.json` specifies `pair_tcp16` and `example.npz` contains a 16-value state and three images.

**Deployment scope.** The adapter supports offline Transformers inference. The existing [policy server](deployment.md#policy-server) accepts ACone and UR-Sharpa. Serving Pair also requires a server profile, a matching loader and checkpoint validation in [deployment/runtime/checkpoint.py](../../deployment/runtime/checkpoint.py). A controller that expects absolute poses must decode the relative TCP targets.

## Unitree G1

Use the [base snapshot](../../README.md#model-checkpoints) and select **one** input format. Both recipes keep spatial supervision, RTC and the two action experts. Both default to the same 320 × 480 canvas. Their sampling plans differ.

| Input | Training YAML | Reader | Canvas (H × W) | Output |
| --- | --- | --- | --- | --- |
| [Public LeRobot folders](#g1-lerobot-v21) | [g1_lerobot.yaml](../../configs/training/joint_vlm_video_action/finetune/g1_lerobot.yaml) | `lerobot_v21` | 320 × 480 | `work_dirs/g1_lerobot` |
| [Prepared Household25](#bundle-checks) | [g1.yaml](../../configs/training/joint_vlm_video_action/finetune/g1.yaml) | `indexed` | 320 × 480 | `work_dirs/g1` |

### G1 LeRobot v2.1

Run from the repository root. Preview the recipe first. For a small check without videos, inspect the [public validity masks](#using-the-examples-with-other-tools). The full [G1 download](https://huggingface.co/datasets/zbzzbz/OpenHumaniom_Data/tree/a1ad680d327d2dcd550879f0445a8408c43f1f27/g1) is about **126 GB**. Skip the download if all three folders are already available.

```bash
G1_CONFIG=configs/training/joint_vlm_video_action/finetune/g1_lerobot.yaml
python -m humaniom.training.entrypoint --config "$G1_CONFIG" --dry-run
```

```bash
hf download zbzzbz/OpenHumaniom_Data --repo-type dataset \
  --revision a1ad680d327d2dcd550879f0445a8408c43f1f27 \
  --include "g1/*" --local-dir datasets
```

Each folder under `datasets/g1/` has its own `meta/`, `data/` and `videos/`. For another parent directory, pass `--set data.root=/path/to/datasets` to the statistics, preview, model check and training commands. Keep the [manifest](../../experiments/real_robot/data-g1-lerobot.yaml) root at `g1`.

```bash
python -m tools.data.norm.robot --config "$G1_CONFIG" --output runs/norm/g1.json
```

This CPU command uses the same reader as training. It checks the training Parquet rows and video headers and writes a new inspection file. Expect **1,002 episodes**, **1,334,767 frames**, **1,334,763 eligible training anchors** and **26,080 updates** for the pinned data. No indexed bundle or external projection file is needed.

| Source folder | Model cameras | Training frames | Global batches per epoch |
| --- | --- | ---: | ---: |
| `head` | Left head | 456,062 | 1,782 |
| `head_left_wrist` | Left head and left wrist | 31,837 | 125 |
| `head_both_wrists` | Left head and both wrists | 846,868 | 3,309 |

The sampler counts a frame in `train_anchors` when at least one recorded camera is valid and at least one action target remains valid after conversion to relative coordinates. XY alone or an incomplete quaternion cannot establish the reference orientation. A complete quaternion, valid height, or any valid body or finger joint suffices. A missing wrist camera alone does not disqualify a start.

The pinned revision has four head-only starts with no valid camera or action (episode 250 frames 376 and 743, episode 258 frame 1018, episode 260 frame 720). The original rows stay in place. Neighboring windows retain their timing and per-component masks.

Each global batch comes from one folder. For your own recordings, preserve the reviewed train split in each folder, keep each recording in one split, and use the printed `max_steps` in your recipe. Divide each folder's eligible anchor count by 256 and round up separately. Sum the batch counts and multiply by five epochs. Masked batch padding contributes no extra demonstrations. The public data declares only a training split and provides no held-out score.

- **Images** use the recorded views only. The manifest sets `source_scale: [3, 8]`. The reader scales both dimensions by 3/8, centers the content on a black 320 × 480 canvas and masks unavailable camera frames. Head content is 300 × 348 and wrist content is 270 × 480. It never substitutes another camera for a missing wrist.
- **State and actions** require 30 Hz compact State44, physical Pose48, `action.valid` and `observation.camera_valid` in the declared camera order. The reader expresses XY and orientation relative to the first target in each 48-step window. Height, body joints and fingers remain absolute. Invalid components and padded steps do not contribute to action statistics or supervision.
- **Task boundaries** stop both action and video windows. The reader preserves serialized `global_task` prompts and resolves task IDs within each folder.

Training recomputes statistics from the training split, shares a temporary numeric cache across workers and decodes MP4 windows on demand. Checkpoints include `norms/state44_train_only.json`, `norms/action48_train_only.json` and the image geometry in `plan.json`. The [two-machine deployment profile](unitree_g1.md#3-model-checkpoint) requires a training source with the left head and both wrists. It checks the saved geometry against the model and camera dimensions. The public examples contain no held-out set. Validate your policy independently before deployment.

### Bundle checks

For the indexed recipe, set `G1_CONFIG=configs/training/joint_vlm_video_action/finetune/g1.yaml` and skip the LeRobot statistics command. Place the prepared bundle under `datasets/g1/household25/`. Keep the [bundle manifest](../../experiments/real_robot/data-unitree-g1.yaml), `flash_initial.json`, `projection.json`, `cache_manifest.json`, `frozen/` and referenced files together. Check that the 36 body and 12 hand targets and their validity masks refer to the same frames.

For offline validation of segmented G1 recordings, keep the recorded `ControlStatus`, `RobotState` and `HumanMotion` schemas. A derived body-pose view must declare `source_action_preservation` and preserve the complete 103- or 333-component `source.action` and recorded hand metadata. The validator compares these fields to the source recording. This check applies to derived views only. The public LeRobot example above reads the original data directly.

### Spatial supervision

Only G1 training needs [OmniVGGT](https://github.com/Livioni/OmniVGGT-official). Use the official source and [teacher weights](https://huggingface.co/Livioni/OmniVGGT) pinned in the [dependency manifest](../../configs/dependencies/omnivggt_sla.json). The teacher uses RGB only and takes the last layer of the frozen aggregator.

**1. Get the source.** Clone into a new directory next to Humaniom. Keep this checkout in place while training.

```bash
git clone https://github.com/Livioni/OmniVGGT-official.git ../OmniVGGT-official
git -C ../OmniVGGT-official checkout --detach c8cbfc6bcd57a07bf08a1f97804da9827847af8c
```

**2. Add OmniVGGT to Humaniom.** The upstream code imports `evo` and runs directly from the source tree. Register the checkout in `.venv`. Use a clean environment. A separately installed `omnivggt` package can shadow the pinned checkout even after you add its directory. Repeat this step after running `uv sync` or recreating the environment.

```bash
uv pip install --python .venv/bin/python "evo==1.34.3"
.venv/bin/python - <<'PY'
import sysconfig
from pathlib import Path

source = Path("../OmniVGGT-official").resolve(strict=True)
site = Path(sysconfig.get_path("purelib"))
(site / "omnivggt.pth").write_text(f"{source}\n")
PY
.venv/bin/python - <<'PY'
from pathlib import Path
from omnivggt.models import omnivggt_aggregator

actual = Path(omnivggt_aggregator.__file__).resolve()
expected = Path("../OmniVGGT-official/omnivggt/models/omnivggt_aggregator.py").resolve()
if actual != expected:
    raise SystemExit(f"Expected {expected}, imported {actual}")
print(actual)
PY
```

**3. Download the weights.** This places `OmniVGGT.safetensors` in `checkpoints/omnivggt/`. The checkpoint already contains the DINOv2 backbone. Training loads it locally.

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

spec = json.loads(Path("configs/dependencies/omnivggt_sla.json").read_text())
hf_hub_download(
    repo_id=spec["weights_repo"], filename=spec["weights_file"],
    revision=spec["weights_revision"], local_dir="checkpoints/omnivggt",
)
PY
```

To verify the teacher before starting workers, run the following CPU check. It loads the full teacher into host memory and checks all aggregator tensors.

```bash
python - <<'PY'
import torch
from humaniom.models.components.omnivggt import OmniVGGTTeacher

teacher = OmniVGGTTeacher("checkpoints/omnivggt", torch.device("cpu"))
print("OmniVGGT feature width:", teacher.target_dim)  # 2048
PY
```

Use the same teacher revision for the entire run.

### Launch G1 training

The default `humaniom-base-8gpu-v1` recipe uses eight RTX 4090 GPUs (48 GB each). For eight H100 GPUs (80 GB each), append `--set runtime.gpu_profile=H100 --set batch.per_device_train=32 --set training.num_workers=4` to **all three** commands below.

Use the `G1_CONFIG` chosen above in the same Bash shell. Check for `expert_channels: [26, 22]`, the selected reader and output path, and 26,080 steps for public LeRobot or 26,145 for indexed Household25. The model check needs the base snapshot. The indexed recipe also needs the bundle configuration and projection.

```bash
python -m humaniom.training.entrypoint --config "${G1_CONFIG:?Select a G1 recipe}" --dry-run
python -m humaniom.training.entrypoint --config "$G1_CONFIG" --check-model
```

Once the data, teacher and model checks pass, launch once on the training node. Check available GPU and shared host memory before launching.

```bash
python -m humaniom.training.entrypoint --config "${G1_CONFIG:?Select a G1 recipe}"
```

Use the [training receipt](#model-checkpoints) with the selected output directory to locate the finished policy.
