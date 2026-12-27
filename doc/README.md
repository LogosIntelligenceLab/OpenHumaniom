# Humaniom documentation

## First run

Follow [Installation](../README.md#installation) from the repository root. Use a Bash shell and activate the environment in each terminal. The following preview needs no recordings, model weights or robot.

```bash
source .venv/bin/activate
python -c 'import sys, torch, transformers; print(sys.executable, torch.__version__, transformers.__version__)'
python -m humaniom.training.entrypoint \
  --config configs/training/joint_vlm_video_action/finetune/acone.yaml \
  --set data.manifest=experiments/real_robot/data-acone-lerobot.yaml --dry-run
```

Expect Transformers `5.15.1`, `layout: acone_tcp14` and `data.reader: lerobot_v21`. If the version differs, run `uv sync --locked` and check that the printed interpreter is under `.venv/`. The preview checks configuration only. Compute the step count from your training split before launching workers.

## Choose a workflow

| What you have | Start here | What to check before continuing |
| --- | --- | --- |
| No model or recordings yet | [Debug one public ACone episode](real_world/finetuning.md#debug-one-public-episode) from [OpenHumaniom_Data](https://huggingface.co/datasets/zbzzbz/OpenHumaniom_Data/tree/main) | Read the state, actions, task and three camera views on CPU |
| Base model and public examples | [Check a full ACone or UR-Sharpa folder on CPU](real_world/finetuning.md#check-a-complete-public-example-on-cpu) | Verify the split, schedule and weight transfer before using your own data |
| ACone or UR-Sharpa recordings and the base model | [Fine-tune on one eight-GPU node](real_world/finetuning.md) | Training split, normalization, step count and base weight check |
| A finished dual-arm run | [Find the final checkpoint](real_world/finetuning.md#model-checkpoints), then [check the server profile](real_world/deployment.md#policy-server) | Robot, task prompt, RTC prefix and sample response shape |
| G1 LeRobot recordings | [Read G1 folders directly](real_world/finetuning.md#g1-lerobot-v21) | Per-folder camera order, validity masks, normalization and step count |
| A G1 Household25 bundle | [Prepare the teacher and fine-tune G1](real_world/finetuning.md#unitree-g1) | Indexed inputs, teacher weights and GPU profile |
| A finished three-view G1 run | [Check controller access and prepare both machines](real_world/unitree_g1.md#1-overview) | LogosDeploy v1.3 source and assets, matching release, preflight and recorded replay |
| A simulation dataset or trained policy | [Choose a benchmark](#simulation-benchmarks) | Training and evaluation use different data and environments |

For fine-tuning, [download the pinned OpenHumaniom-base snapshot](../README.md#model-checkpoints) and [verify the local package](model/architecture.md#load-the-base-with-transformers). For deployment, use a fine-tuned policy with the target robot's projections and normalization.

## Simulation benchmarks

- [SIMPLE](benchmarks/simple.md) — Compare single-task and joint results, fine-tune a policy and run closed-loop evaluation.
- [HUMANO](benchmarks/humano.md) — Review the [Joint results](benchmarks/humano.md#joint-results), prepare training data and evaluate all eight suites.
- [HumanoidArena](benchmarks/humanoid_arena.md) — Fine-tune a joint policy and evaluate it with the SONIC simulator.

## Real-world robots

- [Fine-tune a policy](real_world/finetuning.md) — Map camera keys, compute statistics, configure training and [locate the finished model](real_world/finetuning.md#model-checkpoints).
- [Serve a dual-arm policy](real_world/deployment.md) — Load a checkpoint with Transformers, start a server or [replay an observation](real_world/deployment.md#replay-one-observation).
- [Deploy Unitree G1](real_world/unitree_g1.md) — Build the native libraries, package the workstation and board, and [verify the release](real_world/unitree_g1.md#verify-the-release).

## Model and development

- [Model architecture](model/architecture.md) — Follow an observation through the encoder, generator and action experts. Use the [code map](model/architecture.md#code-map) to find the implementation.
- [Add a dataset](real_world/finetuning.md#add-a-new-dataset) — Map a new folder, camera keys or columns for an existing robot.
- [Add a robot](real_world/finetuning.md#adding-a-new-robot) — Extend the reader, register a layout and check a new observation adapter.
