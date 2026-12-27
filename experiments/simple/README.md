# SIMPLE 微调与评测

[公开训练指南](../../doc/benchmarks/simple.md#post-training)列出了单任务与联合微调的准备、预检和启动命令。

- [单任务](../../configs/training/joint_vlm_video_action/finetune/simple_humaniom_task.yaml)使用四卡。按[任务表](humaniom-single/tasks.yaml)准备每个任务的数据、相机配置和统计量。
- [联合微调](../../configs/training/joint_vlm_video_action/finetune/simple_humaniom_joint.yaml)使用八卡，共用本目录的[数据计划](data-simple16-plan.yaml)、[数据源](data-simple16.yaml)、[相机配置](camera_info.yaml)和[统计量](norm/)。

需要在独立实验目录中准备和评测六个单任务时，参见[单任务实验说明](humaniom-single/README.md)。
