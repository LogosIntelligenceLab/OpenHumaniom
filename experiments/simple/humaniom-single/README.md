# Humaniom 在 SIMPLE 上的单任务微调与闭环评测

每个任务从 `humaniom-base` 独立微调，单独计算归一化统计量。下载[单任务权重](https://huggingface.co/Fleurrr/OpenHumaniom-SIMPLE)后可直接进行[闭环评测](#31-运行闭环评测)。

使用仓库内 YAML 直接启动单任务或联合微调，见 [SIMPLE 指南](../../../doc/benchmarks/simple.md#post-training)。下文介绍可选的独立实验目录脚本 [run.sh](run.sh)，六套任务配置见 [tasks.yaml](tasks.yaml)。

## 1. 准备路径

在仓库根目录执行。训练环境需要本仓库模型依赖、PyArrow 和 PyYAML。闭环评测还需要[安装 SIMPLE](../../../doc/benchmarks/simple.md#install-simple)。默认使用 `../SIMPLE` 及其中的 `.venv`，可通过 `SIMPLE_REPO` 和 `SIM_PY` 指定其他位置。

```bash
export DATA="$PWD/datasets"
export HUMANIOM="$PWD/checkpoints/humaniom-base"
export MODEL_PY="$PWD/.venv/bin/python"
mkdir -p runs
export RUN="$(mktemp -d "$PWD/runs/simple.XXXXXXXX")"
export ENTRY=experiments/simple/humaniom-single/run.sh
export TASK=xmove-pick
echo "$RUN"
```

每次实验使用独立的 `RUN`。换终端或续跑时复用这个路径。

| 任务 | 任务名 `TASK` | SIMPLE 数据集 ID | 示范数 | 训练帧数 |
|---|---|---|---:|---:|
| XMove Pick | `xmove-pick` | `G1WholebodyXMovePickTeleop-v0` | 99 | 20,704 |
| Bend Pick | `bend-pick` | `G1WholebodyBendPickMP-v0` | 100 | 15,509 |
| Handover | `handover` | `G1WholebodyHandoverTeleop-v0` | 100 | 45,530 |
| Mobile P&P | `mobile-pp` | `G1WholebodyLocomotionPickBetweenTablesTeleop-v0` | 99 | 62,764 |
| Tabletop Grasp | `tabletop-grasp` | `G1WholebodyTabletopGraspMP-v0` | 100 | 12,226 |
| XMove Bend Pick | `xmove-bend-pick` | `G1WholebodyXMoveBendPickTeleop-v0` | 100 | 23,664 |
| **总计** | | | **598** | **180,397** |

前五项直接读取 `$DATA/simple/<数据集 ID>`。XMove Bend Pick 从 `$DATA/simple-24-v20` 提取任务 ID 20 的 100 集，核对环境 UID，重建单任务的 episode、task 和帧索引，视频链接到原文件。原始集号与新集号的映射保存在 `xmove_episode_map.json`。

## 2. 生成六份训练配置和 norm

```bash
bash "$ENTRY" prepare all
```

只准备一项时改用 `bash "$ENTRY" prepare "$TASK"`。已有目录不会被覆盖。[数据准备脚本](../../../tools/data/sources/simple/single.py) 在 `$RUN/$TASK` 下生成 `data.yaml`、`plan.yaml`、`camera.yaml` 和 `train.yaml`。每份配置继承 [四卡微调模板](../../../configs/training/joint_vlm_video_action/finetune/simple_humaniom_single.yaml)，数据清单只包含对应任务。训练集按全部示范取样，闭环场景不参与统计。

[归一化脚本](../../../tools/data/sources/simple/prepare.py) 读取各任务 50 Hz Parquet 的 `action` 和 `states`，检查维度和有限性，按训练帧逐维计算均值与总体标准差，标准差下限为 `1e-6`。训练用 `mean_std`，另外保存最小值、最大值和 1%、99% 分位数。

| 产物 | 训练时读取 | 闭环推理时读取 |
|---|---|---|
| 36 维动作 | `$RUN/$TASK/norm/action.json` | `<checkpoint>/artifacts/norm/action_norm.json` |
| 32 维状态 | `$RUN/$TASK/norm/state.json` | `<checkpoint>/artifacts/norm/state_norm.json` |

## 3. 单机四卡微调

下面以 XMove Pick 为例。先检查解析后的配置，确认模型从 `$HUMANIOM` 初始化，`effective_global=64`、`max_steps=10000`，状态输入与 motion expert 已开启。

```bash
export TASK=xmove-pick
bash "$ENTRY" train "$TASK" --dry-run > "$RUN/$TASK/projection.json"
"$MODEL_PY" - "$RUN/$TASK" "$HUMANIOM" <<'PY'
import json, sys, yaml
from pathlib import Path
task, checkpoint = map(Path, sys.argv[1:])
init = yaml.safe_load((task / "train.yaml").read_text())["model"]["initialization"]
p = json.loads((task / "projection.json").read_text())
v = p["values"]
assert Path(init["path"]) == checkpoint
assert p["batch"]["effective_global"] == 64 and v["max_steps"] == 10000
assert v["state_input_enabled"] and not v["disable_motion_expert"]
print(checkpoint, p["batch"], v["action_layout"])
PY
```

在可见 4 张 GPU 的训练节点上启动。切换任务时更换 `TASK`，复用第 2 节的准备结果。此命令每次启动一个独立训练任务。

```bash
bash "$ENTRY" train "$TASK"
```

| 参数 | 取值 |
|---|---|
| 批量与精度 | 4 卡 × 每卡 16 × 梯度累积 1，BF16，DeepSpeed ZeRO-2 |
| 优化器设置 | 生成器学习率 `5e-5`，bridge 学习率 `1e-4`，预热 1,000 步，`warmup_stable_decay`，梯度范数上限 1 |
| 输入 | 当前头部 RGB，224 × 384，任务指令，当前 32 维状态 |
| 预测 | 视频 16 帧、10 Hz，动作 80 步、50 Hz，布局 `simple_36` |
| 保存与训练内检查 | 每 500 步保存，保留最近 6 个检查点，每 2,000 步做一次训练内检查 |

[SIMPLE 策略初始化](../../../humaniom/models/families/unified/checkpointing/full_warm_start.py)保留预训练主干和两个专家，重新初始化 G1 嵌入、动作投影和状态投影。评测时直接加载微调后的参数。

输出目录为 `$RUN/weights/humaniom-simple-<任务名>`，保留任务名中的连字符。每次训练请使用新的输出目录。训练保存模型和推理所需文件，闭环评测直接加载已保存的策略。

### 3.1 运行闭环评测

按 [XMove Pick 示例](../../../doc/benchmarks/simple.md#prepare-and-run-xmove-pick) 下载初始场景，将任务对应的 `repo_id` 目录放在 `RESET_ROOT` 下。选择任务名后，[评测入口](../../../tools/evaluation/simple/single.py)自动读取控制器、重规划间隔和输入设置。

```bash
export ENTRY=experiments/simple/humaniom-single/run.sh
export TASK=xmove-pick
export RESET_ROOT="$PWD/datasets/simple/resets"
export RUN="${RUN:-$PWD/runs/simple}"
CUDA_VISIBLE_DEVICES=0 bash "$ENTRY" eval "$TASK"
bash "$ENTRY" summary "$TASK"
```

默认加载 `$RUN/weights/humaniom-simple-$TASK/checkpoint-10000`。使用其他目录时，将 `CHECKPOINT` 设为该任务的 10k 权重目录。首次运行会检查权重、归一化统计与初始场景。只做预检可运行 `bash "$ENTRY" eval-prepare "$TASK"`。

中断后重复 `eval` 可继续未完成的集。更换权重或仿真环境时请使用新的 `RUN` 目录。

## 4. 六项闭环评测

每项使用独立的 **10k 微调权重**，L0、L1、L2 各取编号 0–9 的 10 集。各任务的 SIMPLE 版本与控制设置可能不同，仿真版本会影响结果。

策略以 50 Hz 执行动作，每次预测 80 步，执行前 H 步后重新规划。六项均使用 5 步去噪、推理种子 42 和 `mujoco_isaac` 仿真模式。

| 任务 | L0 | L1 | L2 | 总成功率 | 控制器 | H / 时间 |
|---|---:|---:|---:|---:|---|---:|
| XMove Pick | 100% | 100% | 100% | 30/30 · 100% | SONIC | 30 / 0.6 s |
| Bend Pick | 90% | 90% | 100% | 28/30 · 93.33% | AMO | 50 / 1.0 s |
| Handover | 100% | 100% | 100% | 30/30 · 100% | SONIC | 30 / 0.6 s |
| Mobile P&P | 70% | 80% | 80% | 23/30 · 76.67% | SONIC | 40 / 0.8 s |
| Tabletop Grasp | 100% | 100% | 80% | 28/30 · 93.33% | AMO | 30 / 0.6 s |
| XMove Bend Pick | 100% | 100% | 90% | 29/30 · 96.67% | SONIC | 30 / 0.6 s |
| **合计** | **93.33%** | **95%** | **91.67%** | **168/180 · 93.33%** | | |
