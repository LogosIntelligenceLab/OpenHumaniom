# HumanoidArena

One Unitree G1 policy covers seven [HumanoidArena](https://humanoidarena.github.io/) tasks. It takes a front RGB image, the current 64D observation and a task instruction. Each prediction returns 20 absolute SONIC reference poses at 50 Hz. Each pose contains root translation (3), rotation in 6D (6), joint positions (29) and two hand commands.

## Results

| Task | Success (%) |
| --- | ---: |
| `HOI_football` | 86.67 |
| `HOI_double_desk` | 58.33 |
| `HOI_pp_box` | 75.00 |
| `HSI_open_door` | 96.67 |
| `HSI_sit_sofa` | 91.67 |
| `HSI_boxing` | 86.67 |
| `HSI_vision_navi` | 81.67 |
| **Overall** | **82.38** |

Object interaction (HOI) averages **73.33%** and scene interaction (HSI) averages **89.17%**. The reported fall rate is **6.19%**.

<small>HumanoidArena’s [default batch evaluation](https://github.com/William-wAng618/HumanoidArena/blob/release/open-source-prep/docs/03_evaluation.md#persistent-simulation-persistent_sim) can carry simulator state across episodes. We saw substantial variation even with fixed seeds. For each task, we report the highest success rate across three runs of 60 episodes each.</small>

## Joint policy

Follow the [installation guide](../../README.md#installation) in the Humaniom repository. Download the [joint policy](https://huggingface.co/Fleurrr/OpenHumaniom-HumanoidArena) and keep the processor and normalization files with the weights.

```bash
hf download Fleurrr/OpenHumaniom-HumanoidArena --local-dir checkpoints/arena
export POLICY_DIR=checkpoints/arena/humaniom-humanoidarena-joint
python -m tools.evaluation.humanoid_arena --checkpoint "$POLICY_DIR" --task HOI_football
```

The policy listens on `127.0.0.1:18080`. Select the task that matches the simulator environment. Use one client per server.

## Closed-loop evaluation

Install the [HumanoidArena simulator and SONIC controller](https://github.com/William-wAng618/HumanoidArena/blob/main/docs/04_environment_setup.md) in a separate environment. In the simulator terminal, set `ARENA` to the HumanoidArena checkout. Run the official evaluator from the simulator directory with the policy running on the same host.

```bash
cd "$ARENA/isaaclab_twist2_g1"
export PYTHONPATH="$PWD:$ARENA:${PYTHONPATH:-}"
export ROBOT_USD_OVERRIDE="$PWD/assets/robots/g1-29dof_wholebody_dex3/g1_29dof_with_dex3_rev_1_0_m2.usd"
mkdir -p results
SONIC="$ARENA/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release"
python script/eval_scripts/sonic/sim_eval_vla.py \
  --task Isaac-Move-Football-Single-G129-Dex3-Wholebody \
  --env_config_yaml tasks/common_test_config/base_test/football_single_sonic_test.yaml \
  --sonic_encoder_path "$SONIC/model_encoder.onnx" \
  --sonic_decoder_path "$SONIC/model_decoder.onnx" \
  --lerobot_server_url http://127.0.0.1:18080 --lerobot_server_timeout 120 \
  --device cuda:0 --enable_cameras --headless --seed 0 --result_json results/football.json
```

Use the corresponding task and YAML for each scene. The simulator writes the episode outcome to `--result_json`. See the [upstream evaluation guide](https://github.com/William-wAng618/HumanoidArena/blob/main/docs/03_evaluation.md) for batch execution.

| Policy task | Simulator task | SONIC configuration under `tasks/common_test_config/base_test/` |
| --- | --- | --- |
| `HOI_football` | `Isaac-Move-Football-Single-G129-Dex3-Wholebody` | `football_single_sonic_test.yaml` |
| `HOI_double_desk` | `Isaac-Move-PickPlace-DoubleDesk-G129-Dex3-Wholebody` | `doubledesk_sonic_test.yaml` |
| `HOI_pp_box` | `Isaac-Move-PickPlace-Box-G129-Dex3-Wholedoby` | `pp_box_sonic_test.yaml` |
| `HSI_open_door` | `Isaac-Move-Open-Door-G129-Dex3-Wholebody` | `open_door_sonic_test.yaml` |
| `HSI_sit_sofa` | `Isaac-Move-Sit-Sofa-G129-Dex3-Wholebody` | `sit_sofa_sonic_test.yaml` |
| `HSI_boxing` | `Isaac-Move-Boxing-Bag-G129-Dex3-Wholebody` | `boxing_sonic_test.yaml` |
| `HSI_vision_navi` | `Isaac-Move-SmallWarehouse-VisionNavigation-G129-Dex3-Wholebody` | `vision_navi_sonic_test.yaml` |

## Joint fine-tuning

Download the [base model](../../README.md#model-checkpoints) to `checkpoints/humaniom-base`. Install TorchCodec for the installed PyTorch version. Extract the [HumanoidArena v3.1 demonstrations](https://modelscope.cn/datasets/Twang2026/HumanoidArenaV3.1) from `HumanoidArena_datasets_v3_1.zip`. Set `HUMANIOM_ARENA_ROOT` to the directory containing the seven task directories. The [manifest](../../experiments/humanoidarena/data-sonic.yaml) selects the SONIC subset of each task.

```bash
export HUMANIOM_ARENA_ROOT="$PWD/datasets/HumanoidArena_datasets_v3_1"
test -f "$HUMANIOM_ARENA_ROOT/HOI_football/sonic_refpose_v3_1/meta/info.json"
python -m tools.data source validate --manifest experiments/humanoidarena/data-sonic.yaml
CFG=configs/training/joint_vlm_video_action/finetune/humanoidarena.yaml
read -rp "Optimizer steps for this run: " TRAIN_STEPS
python -m humaniom.training.entrypoint --config "$CFG" --set training.max_steps="$TRAIN_STEPS" --dry-run \
  --world-size 8 --local-world-size 8 --nnodes 1 --print-projection
```

The recipe uses one G1 Dex3 embedding and shared projections across tasks. It initializes the state and action projections for the native interface. The action targets start at the current frame and cover 20 consecutive steps. The auxiliary video target spans 16 future frames at 10 Hz. The [normalization files](../../experiments/humanoidarena/norm/) contain the joint policy’s action and state statistics.

Start a new fine-tune on eight GPUs with a global batch size of 128.

```bash
export GPUS_PER_NODE=8 NNODES=1 NRANK=0
export HUMANIOM_LAUNCH_CONTROL_ROOT="$PWD/runs/humanoidarena/launch-control"
export HUMANIOM_RUN_ATTEMPT_ID="arena-$(date +%s)"
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m humaniom.training.entrypoint --config "$CFG" --set training.max_steps="$TRAIN_STEPS"
```

To evaluate your fine-tune, point `--checkpoint` at a complete checkpoint directory under `runs/humanoidarena/joint/`.
