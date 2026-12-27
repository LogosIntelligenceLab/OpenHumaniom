# SIMPLE

## Choose a workflow

| Goal | Training inputs | Hardware and output |
| --- | --- | --- |
| [Train XMove Pick or another single task](#single-task-fine-tuning-on-4-gpus) | [Task demonstrations](#training-demonstrations) and the base package | Four GPUs, one 10,000-step checkpoint per task |
| [Train the joint policy](#joint-fine-tuning-on-8-gpus) | All 16 demonstration datasets and the base package | Eight GPUs, one 40,000-step checkpoint |
| [Evaluate XMove Pick](#closed-loop-evaluation) | Its trained single-task checkpoint, the simulator and the [evaluation resets](#prepare-and-run-xmove-pick) | One GPU, 10 episodes at each of three difficulty levels |

The single-task evaluator requires a completed 10,000-step checkpoint for the selected task.

## Results

Humaniom achieved **93.3%** success across six single-task policies (168/180 episodes) and **82.5%** with one policy trained on 16 tasks (396/480 episodes).

Each task and difficulty level carries equal weight. A dash (—) marks an unreported score. The reference results use task-specific settings and SIMPLE versions. Changes to the simulator can affect success rates.

### Single-task fine-tuning

Each Humaniom policy was fine-tuned for 10,000 steps and evaluated on ten episodes per difficulty level.

| Method | L0 | L1 | L2 | Mean ↑ |
| --- | ---: | ---: | ---: | ---: |
| **Humaniom** | 93.3% | 95.0% | 91.7% | **93.3%** |
| [Σ₀](https://arxiv.org/html/2612.23701v1) | 97.5% | 93.3% | 87.5% | 92.8% |
| [Holo-M](https://arxiv.org/html/2609.35709v1) | 91.7% | 90.0% | 90.0% | 90.6% |
| [λ₀](https://arxiv.org/pdf/2610.18950#page=12) | 90.0% | 93.3% | 86.7% | 90.0% |
| [DiT4DiT](https://arxiv.org/html/2611.04839v1) | 90.0% | 86.7% | 86.7% | 87.8% |
| [StarVLA](https://arxiv.org/pdf/2610.18950#page=12) | 83.3% | 90.0% | 85.0% | 86.1% |
| [Ψ₀](https://arxiv.org/pdf/2606.08278#page=6) | 90.0% | 85.0% | 81.7% | 85.6% |
| [ACT](https://arxiv.org/pdf/2606.08278#page=6) | 85.0% | 85.0% | 78.3% | 82.8% |
| [DreamZero](https://arxiv.org/pdf/2606.08278#page=6) | 66.7% | 66.7% | 63.3% | 65.6% |
| [π₀.₅](https://arxiv.org/pdf/2606.08278#page=6) | 58.3% | 53.3% | 41.7% | 51.1% |
| [GR00T N1.6](https://arxiv.org/pdf/2606.08278#page=6) | 51.7% | 55.0% | 40.0% | 48.9% |

<details>
<summary><strong>Mean success rates by task (%)</strong></summary>

| Method | XMove Pick | Bend Pick | Handover | Mobile P&P | Tabletop Grasp | XMove Bend Pick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Humaniom** | 100.0 | 93.3 | 100.0 | 76.7 | 93.3 | 96.7 |
| Σ₀ | 95.0 | 91.7 | 93.3 | 90.0 | 98.3 | 88.3 |
| Holo-M | 100.0 | 93.3 | 93.3 | 83.3 | 90.0 | 83.3 |
| λ₀ | 93.3 | 100.0 | 96.7 | 76.7 | 90.0 | 83.3 |
| DiT4DiT | 93.3 | 93.3 | 93.3 | 70.0 | 86.7 | 90.0 |
| StarVLA | 93.3 | 76.7 | 86.7 | 83.3 | 86.7 | 90.0 |
| Ψ₀ | 86.7 | 100.0 | 80.0 | 60.0 | 93.3 | 93.3 |
| ACT | 83.3 | 93.3 | 80.0 | 50.0 | 93.3 | 96.7 |
| DreamZero | 100.0 | 86.7 | 80.0 | 36.7 | 86.7 | 3.3 |
| π₀.₅ | 43.3 | 93.3 | 46.7 | 30.0 | 93.3 | 0.0 |
| GR00T N1.6 | 90.0 | 66.7 | 23.3 | 0.0 | 83.3 | 30.0 |

</details>

<details>
<summary><strong>Success rates by task and difficulty (%)</strong></summary>

Each cell lists L0 / L1 / L2.

| Method | XMove Pick | Bend Pick | Handover | Mobile P&P | Tabletop Grasp | XMove Bend Pick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Humaniom** | 100/100/100 | 90/90/100 | 100/100/100 | 70/80/80 | 100/100/80 | 100/100/90 |
| Σ₀ | 100/95/90 | 100/90/85 | 90/90/100 | 100/95/75 | 100/100/95 | 95/90/80 |
| Holo-M | 100/100/100 | 100/100/80 | 100/80/100 | 80/90/80 | 90/90/90 | 80/80/90 |
| λ₀ | 100/100/80 | 100/100/100 | 90/100/100 | 90/70/70 | 100/90/80 | 60/100/90 |
| DiT4DiT | 100/90/90 | 90/90/100 | 90/90/100 | 70/70/70 | 100/90/70 | 90/90/90 |
| StarVLA | 100/90/90 | 70/90/70 | 80/80/100 | 90/80/80 | 90/100/70 | 70/100/100 |
| Ψ₀ | 100/100/60 | 100/100/100 | 70/70/100 | 70/50/60 | 100/100/80 | 100/90/90 |
| ACT | 100/100/50 | 100/90/90 | 70/70/100 | 50/50/50 | 100/100/80 | 90/100/100 |
| DreamZero | 100/100/100 | 90/90/80 | 70/80/90 | 50/30/30 | 90/100/70 | 0/0/10 |
| π₀.₅ | 70/50/10 | 100/100/80 | 50/40/50 | 30/30/30 | 100/100/80 | 0/0/0 |
| GR00T N1.6 | 100/100/70 | 70/70/60 | 10/30/30 | 0/0/0 | 90/90/70 | 40/40/10 |

</details>

<details>
<summary><strong>Galbot and SenseNova reference results (%)</strong></summary>

These evaluations use different protocols or cover only part of the six-task benchmark. Each cell lists L0 / L1 / L2.

| Method | XMove Pick | Bend Pick | Handover | Mobile P&P | Tabletop Grasp | XMove Bend Pick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Galbot · ScaleBFM](https://arxiv.org/html/2609.38537v1#S8.T12) | —/—/90 | —/—/80 | —/—/80 | —/—/70 | —/—/90 | —/—/90 |
| [SenseNova · ICL](https://arxiv.org/html/2610.22471v3#S9.T11) | 100/100/80 | 100/100/80 | 90/90/60 | — | 100/100/90 | — |
| [SenseNova · ZS](https://arxiv.org/html/2610.22471v3#S9.T11) | 90/90/100 | 70/70/50 | 70/40/40 | — | 90/90/50 | 90/90/70 |

Galbot allows prompt updates across episodes and reports **83.3%** on L2 only. SenseNova reports in-context learning (ICL) and zero-shot (ZS) results at the standard step budget. The comparison omits Mobile P&P for both settings because the sample selection and release criteria differ.

</details>

### Joint fine-tuning

Humaniom was fine-tuned for 40,000 steps on all 16 tasks. For Z-sight, GR00T N1.7, and Fast-WAM, the table uses per-task means without a breakdown by difficulty.

| Method | L0 | L1 | L2 | Mean ↑ |
| --- | ---: | ---: | ---: | ---: |
| **Humaniom** | 84.4% | 83.1% | 80.0% | **82.5%** |
| [Z-sight](https://arxiv.org/html/2611.24940v1#A5.T2) | — | — | — | 75.8% |
| [GR00T N1.7](https://arxiv.org/html/2611.24940v1#A5.T2) | — | — | — | 63.0% |
| [Ψ₀](https://arxiv.org/html/2606.08278v2#Sx1.T8) | 64.4% | 59.7% | 48.8% | 57.6% |
| [Fast-WAM](https://arxiv.org/html/2611.24940v1#A5.T2) | — | — | — | 57.2% |
| [DreamZero](https://arxiv.org/html/2606.08278v2#Sx1.T8) | 64.4% | 58.1% | 46.9% | 56.5% |
| [Cosmos3-Nano](https://arxiv.org/html/2606.08278v2#Sx1.T8) | 59.1% | 55.3% | 45.6% | 53.3% |
| [GR00T N1.6](https://arxiv.org/html/2606.08278v2#Sx1.T8) | 60.0% | 55.6% | 42.2% | 52.6% |
| [π₀.₅](https://arxiv.org/html/2606.08278v2#Sx1.T8) | 40.6% | 28.8% | 30.6% | 33.3% |

<details>
<summary><strong>Mean success rates by task (%)</strong></summary>

| Task | **Humaniom** | Z-sight | GR00T N1.7 | Ψ₀ | Fast-WAM | DreamZero | Cosmos3-Nano | GR00T N1.6 | π₀.₅ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bend Handover | 93.3 | 78.9 | 83.3 | 61.7 | 85.6 | 80.0 | 73.3 | 53.3 | 45.0 |
| Bend Pick (Teleop) | 86.7 | 87.8 | 85.6 | 66.7 | 75.6 | 73.3 | 56.7 | 93.3 | 73.3 |
| Close Door | 100.0 | 98.9 | 95.6 | 88.3 | 97.8 | 100.0 | 98.3 | 98.3 | 86.7 |
| Handover | 100.0 | 94.4 | 64.4 | 80.0 | 94.4 | 50.0 | 78.3 | 43.3 | 45.0 |
| Mobile P&P | 66.7 | 84.4 | 53.3 | 60.0 | 70.0 | 36.7 | 46.7 | 38.3 | 23.3 |
| Open Faucet | 86.7 | 71.1 | 58.9 | 18.3 | 10.0 | 3.3 | 10.0 | 0.0 | 1.7 |
| Open Oven | 96.7 | 84.4 | 83.3 | 33.3 | 63.3 | 80.0 | 66.7 | 78.3 | 43.3 |
| Open Trash Can | 86.7 | 84.4 | 76.7 | 41.7 | 72.2 | 13.3 | 15.0 | 63.3 | 5.0 |
| Pick & Bend Place | 90.0 | 26.7 | 56.7 | 38.3 | 0.0 | 66.7 | 78.3 | 83.3 | 41.7 |
| Pick, Place & Hug | 76.7 | 53.3 | 37.8 | 20.0 | 32.2 | 36.7 | 40.0 | 60.0 | 28.3 |
| Push Office Chair | 100.0 | 78.9 | 70.0 | 88.3 | 63.3 | 70.0 | 83.3 | 100.0 | 81.7 |
| Tabletop Grasp | 86.7 | 80.0 | 3.3 | 93.3 | 56.7 | 86.7 | 28.3 | 75.0 | 25.0 |
| Tabletop Handover | 56.7 | 33.3 | 3.3 | 35.0 | 23.3 | 0.0 | 70.0 | 6.7 | 3.3 |
| XMove Pick | 100.0 | 93.3 | 92.2 | 86.7 | 87.8 | 100.0 | 88.3 | 0.0 | 18.3 |
| Bend Pick & Place | 36.7 | 72.2 | 66.7 | 10.0 | 40.0 | 20.0 | 20.0 | 10.0 | 10.0 |
| Bend Pick (MP) | 56.7 | 90.0 | 76.7 | 100.0 | 43.3 | 86.7 | 0.0 | 38.3 | 1.7 |

</details>

<details>
<summary><strong>Success rates by task and difficulty (%)</strong></summary>

Each cell lists L0 / L1 / L2 for methods that report all three levels.

| Task | **Humaniom** | Ψ₀ | DreamZero | Cosmos3-Nano | GR00T N1.6 | π₀.₅ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bend Handover | 100/100/80 | 75/50/60 | 70/80/90 | 80/75/65 | 80/80/0 | 65/40/30 |
| Bend Pick (Teleop) | 90/80/90 | 100/50/50 | 80/80/60 | 70/65/35 | 100/100/80 | 75/75/70 |
| Close Door | 100/100/100 | 95/95/75 | 100/100/100 | 100/100/95 | 100/95/100 | 90/75/95 |
| Handover | 100/100/100 | 70/70/100 | 70/50/30 | 65/100/70 | 65/65/0 | 55/35/45 |
| Mobile P&P | 80/70/50 | 70/50/60 | 50/30/30 | 70/50/20 | 55/50/10 | 35/15/20 |
| Open Faucet | 80/90/90 | 10/10/35 | 10/0/0 | 15/5/10 | 0/0/0 | 5/0/0 |
| Open Oven | 90/100/100 | 65/25/10 | 90/80/70 | 65/60/75 | 85/60/90 | 55/25/50 |
| Open Trash Can | 90/80/90 | 45/55/25 | 20/10/10 | 20/10/15 | 65/50/75 | 5/5/5 |
| Pick & Bend Place | 90/90/90 | 20/55/40 | 80/70/50 | 85/75/75 | 90/75/85 | 60/45/20 |
| Pick, Place & Hug | 90/80/60 | 25/25/10 | 50/50/10 | 40/50/30 | 80/80/20 | 35/15/35 |
| Push Office Chair | 100/100/100 | 100/100/65 | 100/70/40 | 100/90/60 | 100/100/100 | 95/90/60 |
| Tabletop Grasp | 100/100/60 | 100/100/80 | 90/100/70 | 30/30/25 | 75/90/60 | 40/10/25 |
| Tabletop Handover | 40/60/70 | 45/50/10 | 0/0/0 | 95/55/60 | 0/5/15 | 0/5/5 |
| XMove Pick | 100/100/100 | 100/100/60 | 100/100/100 | 95/95/75 | 0/0/0 | 15/15/25 |
| Bend Pick & Place | 50/10/50 | 10/20/0 | 30/20/10 | 15/25/20 | 20/10/0 | 15/10/5 |
| Bend Pick (MP) | 50/70/50 | 100/100/100 | 90/90/80 | 0/0/0 | 45/30/40 | 5/0/0 |

</details>

## Post-training

Choose [single-task fine-tuning](#single-task-fine-tuning-on-4-gpus) to train one policy per task or [joint fine-tuning](#joint-fine-tuning-on-8-gpus) to train one policy across all 16 tasks. Training from demonstrations does not require the simulator. If you already have a single-task checkpoint, skip to [closed-loop evaluation](#closed-loop-evaluation).

Follow the [installation instructions](../../README.md#installation) and run the commands from the Humaniom repository root. Use the [download command](../../README.md#model-checkpoints) to place the full [OpenHumaniom-base](https://huggingface.co/jasonzhango/OpenHumaniom-base) snapshot in `checkpoints/humaniom-base/`. Both recipes load the video generator and VAE from this checkpoint.

New joint runs and generated single-task runs map `observation.images.egocentric` to view ID `0` using the [camera manifest](../../experiments/simple/camera_info.yaml). The head camera belongs to the model's `third_view_camera_keys` group. Keep the original camera manifest with the training inputs.

Both recipes use the [SIMPLE inference profile](../../configs/inference/simple/unified_training_checkpoint.yaml) with a 384 × 224 head camera, 32 state values and 36 action channels. Each prediction covers 16 video frames at 10 Hz and 80 actions at 50 Hz. Keep the checkpoint directory intact, including its processor and normalization files.

The training preview (`--dry-run`) checks the base checkpoint path and the data plan. Generate the plan for a single task as shown below. The joint recipe uses the [included 16-task plan](../../experiments/simple/data-simple16-plan.yaml).

Both recipes use the `simple_36` layout. [Fine-tuning](../../humaniom/models/families/unified/checkpointing/full_warm_start.py) retains the backbone and both experts, and initializes the G1 embedding and the action and state projections. For evaluation, the loader restores these parameters from the fine-tuned checkpoint.

### Training demonstrations

Use the [pinned SIMPLE archives](https://huggingface.co/datasets/USC-PSI-Lab/psi-data/tree/c8258285d134d0da644fdbf1a304988398fc3819/simple) with `hf` and `unzip`. Start with a clean task directory. Mixing releases can leave stale files even if the folder names match. **XMove Pick requires 99 episodes and 20,704 frames.** The 25,654-frame archive fails the training split check.

For [joint training](#joint-fine-tuning-on-8-gpus), skip to the 16-task download below. For the single-task example, download and extract XMove Pick.

```bash
hf download USC-PSI-Lab/psi-data --repo-type dataset \
  --revision c8258285d134d0da644fdbf1a304988398fc3819 \
  --include "simple/G1WholebodyXMovePickTeleop-v0.zip" \
  --local-dir datasets
unzip -n datasets/simple/G1WholebodyXMovePickTeleop-v0.zip \
  -d datasets/simple
test -f datasets/simple/G1WholebodyXMovePickTeleop-v0/meta/info.json
```

For another task, replace the ZIP name and directory with the matching `repo_id` from the [single-task definitions](../../experiments/simple/humaniom-single/tasks.yaml). [XMove Bend Pick](#single-task-fine-tuning-on-4-gpus) uses a separate archive. The reset files in SIMPLE-eval are for evaluation only.

### Single-task fine-tuning on 4 GPUs

The [single-task config](../../configs/training/joint_vlm_video_action/finetune/simple_humaniom_task.yaml) defaults to **XMove Pick**. Place its demonstrations under `datasets/simple/G1WholebodyXMovePickTeleop-v0/`. Prepare the task manifest, camera settings, and normalization statistics once per task.

```bash
python -m tools.data.sources.simple.single \
  --task xmove-pick \
  --data-root datasets \
  --output datasets/simple/prepared
```

Check that `datasets/simple/prepared/xmove-pick/` contains `data.yaml`, `plan.yaml`, `camera.yaml` and `norm/`. Keep the task's statistics with its own manifest. Preparation refuses to replace an existing task directory. With `--task all`, all six tasks must pass validation before the first directory is published. After a validation failure, correct the input and retry the same command.

To recompute only the statistics, run [`python -m tools.data.sources.simple.prepare`](../../tools/data/sources/simple/prepare.py) with `--root` pointing to the directory containing the task folders, `--manifest` pointing to the task’s `data.yaml`, and `--output` pointing to a new directory. Keep the published statistics intact.

The preview reads `plan.yaml` even in dry-run mode. If it reports `DATA_PLAN_MANIFEST_NOT_FOUND`, check that preparation completed for the selected task and that the output directory matches `data.plan` in the resolved config. The preview should show a global batch size of **64** and **10,000** optimizer steps.

```bash
bash shell/joint_vlm_video_action/unified/finetune/train_simple.sh \
  --config configs/training/joint_vlm_video_action/finetune/simple_humaniom_task.yaml \
  --nproc-per-node 4 --dry-run
```

Start training on one node with four visible GPUs.

```bash
bash shell/joint_vlm_video_action/unified/finetune/train_simple.sh \
  --config configs/training/joint_vlm_video_action/finetune/simple_humaniom_task.yaml \
  --nproc-per-node 4
```

The final checkpoint is `runs/simple/single/xmove-pick/checkpoint-10000`.

<details>
<summary><strong>Train another single-task policy</strong></summary>

Use the same [task key](../../experiments/simple/humaniom-single/tasks.yaml) for preparation and training. For example, prepare with `--task bend-pick` and append `--set experiment.dataset_name=bend-pick` to both launcher commands. This selects that task’s manifest, camera settings, statistics, and output directory.

| Task | Task key | Controller |
| --- | --- | --- |
| XMove Pick | `xmove-pick` | SONIC |
| Bend Pick | `bend-pick` | AMO |
| Handover | `handover` | SONIC |
| Mobile Pick and Place | `mobile-pp` | SONIC |
| Tabletop Grasp | `tabletop-grasp` | AMO |
| XMove Bend Pick | `xmove-bend-pick` | SONIC |

For XMove Bend Pick, use [simple-24-v20.zip](https://huggingface.co/datasets/USC-PSI-Lab/psi-data/blob/c8258285d134d0da644fdbf1a304988398fc3819/simple-24-v20.zip) from the same revision. The preparation tool selects task index 20 (100 episodes, 23,664 frames) from `datasets/simple-24-v20/`.

```bash
hf download USC-PSI-Lab/psi-data simple-24-v20.zip --repo-type dataset \
  --revision c8258285d134d0da644fdbf1a304988398fc3819 --local-dir datasets
unzip -n datasets/simple-24-v20.zip -d datasets
```

The other five tasks use `datasets/simple/<repo_id>/`. Preparing with `--task all` creates six independent datasets for single-task training.

</details>

### Joint fine-tuning on 8 GPUs

Download the 16 archives listed in the [joint manifest](../../experiments/simple/data-simple16.yaml) (about 1.7 GB total). This extracts each task under `datasets/simple/<repo_id>/`. Use a fresh dataset directory or reuse only tasks from this revision. The command leaves existing files in place.

```bash
python - <<'PY'
import subprocess
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

sources = yaml.safe_load(Path("experiments/simple/data-simple16.yaml").read_text())["lerobot_datasets"]
archives = [f"simple/{source['repo_id']}.zip" for source in sources]
snapshot_download(
    "USC-PSI-Lab/psi-data", repo_type="dataset",
    revision="c8258285d134d0da644fdbf1a304988398fc3819",
    allow_patterns=archives, local_dir="datasets",
)
for archive in archives:
    subprocess.run(["unzip", "-qn", str(Path("datasets") / archive), "-d", "datasets/simple"], check=True)
PY
```

The [joint config](../../configs/training/joint_vlm_video_action/finetune/simple_humaniom_joint.yaml) uses the [16-task plan](../../experiments/simple/data-simple16-plan.yaml) and the [shared normalization statistics](../../experiments/simple/norm/) included in this repository. Skip the single-task preparation step. To check the shared manifest, run `python -m tools.data source validate --manifest experiments/simple/data-simple16.yaml`.

The SIMPLE statistics files store the 1st and 99th percentiles in `q_low` and `q_high`. Both recipes normalize with `mean` and `std`. The native checkpoint loader uses the same two vectors to decode actions, so a zero prediction maps to the action mean even when quantiles are present. Use `by_robot` for robot-specific statistics and `by_dataset` for dataset-specific state statistics. When merging action statistics, give inactive dimensions a zero `count_per_dim`. A measured zero with a positive count contributes to the merged mean.

Manifest validation checks only the source definitions. To verify the local Parquet files, run the following CPU check once with a fresh output directory. Expect **16 tasks, 1,567 episodes and 572,112 frames**. Compare the action and state means and standard deviations against `experiments/simple/norm/` before reusing the supplied statistics.

```bash
python -m tools.data.sources.simple.prepare \
  --root datasets/simple --manifest experiments/simple/data-simple16.yaml \
  --output runs/check-simple-norm
```

Before starting workers, check that the preview shows a global batch size of **128** and **40,000** optimizer steps.

```bash
bash shell/joint_vlm_video_action/unified/finetune/train_simple.sh \
  --config configs/training/joint_vlm_video_action/finetune/simple_humaniom_joint.yaml \
  --nproc-per-node 8 --dry-run
```

Start training on one node with eight visible GPUs.

```bash
bash shell/joint_vlm_video_action/unified/finetune/train_simple.sh \
  --config configs/training/joint_vlm_video_action/finetune/simple_humaniom_joint.yaml \
  --nproc-per-node 8
```

The final checkpoint is `runs/simple/joint16/checkpoint-40000`. The [closed-loop commands](#closed-loop-evaluation) below accept single-task policies. Keep the joint checkpoint separate.

For joint evaluation, `python -m tools.evaluation.simple plan --data-root <reset-root>` checks the first 10 episodes (indices 0–9) at each of three levels for all 16 tasks. Both `plan` and `run` use the same [configuration](../../configs/evaluation/simple16.yaml), for 480 trials in total. Use `--episodes-per-task-level 20` only with a complete set of 20 resets per task and level.

Use a fresh output directory for each run. To train a second joint model, append `--set experiment.output_dir=runs/simple/joint16-v2` to both the preview and training commands. The trainer rejects output directories that already contain checkpoints.

## Closed-loop evaluation

Humaniom provides the policy server and [evaluation scripts](../../tools/evaluation/simple/). The simulator, controllers and official evaluator come from [SIMPLE](https://github.com/physical-superintelligence-lab/SIMPLE), which you install separately.

The XMove Pick example uses **one GPU** and a **10,000-step XMove Pick checkpoint**. You can skip training if you already have the complete checkpoint directory. The single-task evaluator does not accept the base model or the 40,000-step joint checkpoint.

### Install SIMPLE

Start in the Humaniom repository root with the [Humaniom environment](../../README.md#installation) active. Use Linux with Git LFS, uv, CMake, Python development headers, FFmpeg and GStreamer libav. See the [upstream installation guide](https://github.com/physical-superintelligence-lab/SIMPLE/tree/main#installation) for system packages and troubleshooting.

Install SIMPLE alongside Humaniom. Keep its checkout unchanged while an evaluation is in progress.

```bash
git clone --branch main --depth 1 https://github.com/physical-superintelligence-lab/SIMPLE.git ../SIMPLE
git -C ../SIMPLE lfs install --local
git -C ../SIMPLE -c 'url.https://github.com/.insteadOf=git@github.com:' submodule update --init --recursive
git -C ../SIMPLE lfs pull
```

Create a separate Python 3.10 environment for SIMPLE with MuJoCo 3.3.6, Isaac Sim 4.5.0 and cuRobo. The subshell keeps your terminal in Humaniom.

```bash
(
  set -e
  cd ../SIMPLE
  GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --all-groups
  source .venv/bin/activate
  bash scripts/install_curobo.sh
  .venv/bin/python -c "import simple, mujoco; from importlib.metadata import version; print(simple.__version__, mujoco.__version__, version('isaacsim'))"
)
```

Run the commands below with Humaniom's Python. The launcher starts the simulator with `../SIMPLE/.venv/bin/python`. SIMPLE can download robot and scene assets on first use. For offline evaluation, use its [asset download script](https://github.com/physical-superintelligence-lab/SIMPLE/blob/main/data/_download.sh) on a connected machine first.

The headless `mujoco_isaac` backend requires CUDA and a working Vulkan renderer.

### Prepare and run XMove Pick

Download the three difficulty levels from [SIMPLE-eval](https://huggingface.co/datasets/USC-PSI-Lab/SIMPLE-eval). These files define the initial scene for each episode. The command selects only XMove Pick and pins the revision checked against the task's reset metadata.

```bash
hf download USC-PSI-Lab/SIMPLE-eval \
  --repo-type dataset \
  --revision beed3bedbbed5d2894ca11a97606fe37451ee223 \
  --include "G1WholebodyXMovePickTeleop-v0/*" \
  --local-dir datasets/simple/resets
```

If the evaluation machine cannot reach Hugging Face, copy the [XMove Pick directory](https://huggingface.co/datasets/USC-PSI-Lab/SIMPLE-eval/tree/beed3bedbbed5d2894ca11a97606fe37451ee223/G1WholebodyXMovePickTeleop-v0) from a connected machine into `datasets/simple/resets/`. Preserve the original directory name and metadata files.

Check that `datasets/simple/resets/G1WholebodyXMovePickTeleop-v0/` contains `dr-level-0/`, `dr-level-1/` and `dr-level-2/`. Download the XMove Pick policy from [OpenHumaniom-SIMPLE](https://huggingface.co/Fleurrr/OpenHumaniom-SIMPLE). If you trained your own policy, skip the download and point `--checkpoint` to your 10,000-step checkpoint.

```bash
hf download Fleurrr/OpenHumaniom-SIMPLE \
  --include "humaniom-simple-xmove-pick/checkpoint-10000/*" \
  --local-dir checkpoints/simple

python -m tools.evaluation.simple.single prepare \
  --task xmove-pick \
  --checkpoint checkpoints/simple/humaniom-simple-xmove-pick/checkpoint-10000 \
  --data-root datasets/simple/resets \
  --run runs/simple/eval/xmove-pick
```

The [evaluation CLI](../../tools/evaluation/simple/single.py) reads the controller and execution horizon from the [task configuration](../../experiments/simple/humaniom-single/tasks.yaml). To use a different SIMPLE installation, pass `--simple-root /path/to/SIMPLE` and, if needed, `--simulator-python /path/to/python`.

Run with exactly one visible GPU. The evaluator runs ten episodes per level, for **30 episodes** in total.

```bash
python -m tools.evaluation.simple.single run --run runs/simple/eval/xmove-pick
python -m tools.evaluation.simple.single summary --run runs/simple/eval/xmove-pick
```

Use `summary` to see successes by level. Repeat `run` to resume interrupted episodes. If the checkpoint, reset data or simulator changes, prepare a new run directory.

See the [experiment notes](../../experiments/simple/humaniom-single/README.md) for the controller settings and per-task results.
