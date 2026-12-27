# humaniom 真机微调数据

[训练配方](../../configs/training/joint_vlm_video_action/finetune/)通过 `data.robot` 和 `data.manifest` 绑定本体与清单。在[微调指南](../../doc/real_world/finetuning.md#preview-the-configuration)中选择对应 YAML 并执行 `--dry-run`，即可在没有训练数据和 GPU 的机器上查看展开后的 `data`。

| 任务 | 清单 | 默认数据位置 |
|---|---|---|
| ACone TCP14 | [data-acone.yaml](data-acone.yaml) | `data.root` 下的共享轨迹和 `ACone.index` |
| UR-Sharpa TCP56 | [data-ur-sharpa.yaml](data-ur-sharpa.yaml) | `data.root` 下的共享轨迹和 `Sharpa.index` |
| G1 LeRobot v2.1 | [data-g1-lerobot.yaml](data-g1-lerobot.yaml) | `data.root` 下的 `g1/head/`、`g1/head_left_wrist/` 和 `g1/head_both_wrists/` |
| G1 Household25 | [data-unitree-g1.yaml](data-unitree-g1.yaml) | `data.root` 下的 `g1/household25/` |

双臂也可以通过 [ACone](data-acone-lerobot.yaml) 或 [UR-Sharpa](data-sharpa-lerobot.yaml) 清单直接读取 LeRobot v2.1。用 `--set data.manifest=experiments/real_robot/data-acone-lerobot.yaml` 选择示例。先按[字段说明](../../doc/real_world/finetuning.md#lerobot-v21)核对相机顺序和绝对工具位姿。启动时只为训练划分生成临时索引和归一化统计，无需手动制作数据包。

清单的 `root` 相对于训练配置的 `data.root`，`files` 中的路径相对于清单的 `root`。从仓库根目录运行时，`data.root` 默认为 `datasets/`，`model.initialization.path` 默认为 `checkpoints/humaniom-base/`。两者独立解析，也可分别指定绝对路径。迁移全部数据时只需更改 `data.root`。新训练的输出目录须与基座和数据目录分开。

清单用 `reader` 选择数据读取和采样方式，`shape` 声明单路图像高宽、状态维度和动作维度。启动前会逐项核对训练配置。对于 `indexed`，`sampling` 还声明全局批量、每轮更新步数、训练和评测样本数及分桶数。启动器检查总步数，构建数据时再核对实际计数和采样摘要。

ACone 和 UR-Sharpa 使用 `recorded`，通过 `include` 复用 [data-recorded.yaml](data-recorded.yaml)。`episodes` 与 `trajectories` 按原始偏移配对，训练按本体选取轨迹。`views` 索引供缓存预置使用，`rgb` 所在目录需包含 `entries/` 和 `arrays/`。`norm` 用于训练并随权重导出为 `fullnorm.json`。

[G1 LeRobot 配方](../../doc/real_world/finetuning.md#g1-lerobot-v21) 与双臂共用 `tools.data.norm.robot`、`lerobot_v21` 和训练入口。相机组分别组批，只统计各自 `splits.train`，不依赖预制索引。

G1 Household25 使用 `indexed`，按 Flash 配置和划分构建数据，随权重导出 `norms/`。保留包内的 `cache_manifest.json` 和 `frozen/` 目录结构，教师权重按[空间监督依赖](../../doc/real_world/finetuning.md#spatial-supervision)准备。

真机数据读取器按清单组装批次，交给联合 Trainer。训练启动时会把展开后的清单写入 `plan.json` 和 `logs/startup_summary.txt`。每次微调使用新的输出目录。部署时直接加载训练完成的模型包。
