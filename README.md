<h1 align="center"><img src="doc/assets/readme/openhumaniom.webp" width="100%" alt="OpenHumaniom — A Foundation Model for Humanoids and Beyond · Logos Intelligence Lab"></h1>

<p align="center">
  <a href="#installation"><img src="doc/assets/readme/terminal.svg" alt="" width="19"><strong>Install</strong></a>&ensp;
  <a href="#model-checkpoints"><img src="doc/assets/readme/cube.svg" alt="" width="19">Models</a>&ensp;
  <a href="#simulation-benchmarks"><img src="doc/assets/readme/chart.svg" alt="" width="19">Results</a>&emsp;
  <a href="https://logosintelligence.ai/research/openhumaniom/">Blog</a>&nbsp;·&nbsp;<a href="doc/README.md">Docs</a>&nbsp;·&nbsp;<a href="#bibtex">Cite</a>
</p>

**OpenHumaniom** learns whole-body movement and dexterous manipulation from human and robot demonstrations. Fine-tune the [base model](https://huggingface.co/jasonzhango/OpenHumaniom-base) for your robot or [run a policy in simulation](#simulation-benchmarks).

## <img src="doc/assets/readme/pipeline.svg" alt="" width="30">Model Pipeline

Qwen3.5 encodes the instruction and camera views. The generator uses these features and the current robot state to predict **future video and actions together**.

<p align="center">
  <picture>
    <source media="(max-width: 620px)" srcset="doc/assets/readme/pipeline-mobile.webp">
    <img src="doc/assets/readme/pipeline.webp" width="100%" alt="Qwen3.5 encodes the instruction and camera views. An LTX video stream and two action experts share attention to predict future frames and actions.">
  </picture>
</p>

To load a washer, a humanoid bends as it reaches into the drum. The motion and manipulation experts share attention with the video stream to coordinate the hand, arm and torso.

[Architecture](doc/model/architecture.md) · [Code map](doc/model/architecture.md#code-map) · [Action experts](doc/real_world/finetuning.md#action-experts)

### Pretraining

<p align="center">
  <picture>
    <source media="(max-width: 620px)" srcset="doc/assets/readme/pretraining-mobile.webp">
    <img src="doc/assets/readme/pretraining.webp" width="100%" alt="Four stages of pretraining, from video dynamics to human motion, handheld manipulation and robot control.">
  </picture>
</p>

The model first learns how scenes change in video, then connects those changes to human hand and body motion. The Universal Manipulation Interface (UMI) links human demonstrations to gripper actions. In the final stage, the model learns from humanoids and robotic arms.

## <img src="doc/assets/readme/chart.svg" alt="" width="30">Simulation Benchmarks

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="doc/assets/readme/benchmarks-still.webp">
    <img src="doc/assets/readme/benchmarks.webp" width="100%" alt="Simulated rollouts of a handover in SIMPLE, shelving a box in HumanoidArena and placing fruit in a basket in HUMANO.">
  </picture>
</p>

| Benchmark | Training | Success |
| :--- | :--- | ---: |
| [SIMPLE](doc/benchmarks/simple.md#single-task-fine-tuning) | Single-task · 6 policies | **93.3%** |
| [SIMPLE](doc/benchmarks/simple.md#joint-fine-tuning) | Joint · 16 tasks | **82.5%** |
| [HumanoidArena](doc/benchmarks/humanoid_arena.md#results) | Joint · 7 tasks | **82.38%** |
| [HUMANO](doc/benchmarks/humano.md) | Joint · 100 tasks | **49.36%** |
| [HUMANO-Plus](doc/benchmarks/humano.md) | Joint · 100 tasks | **37.34%** |

## <img src="doc/assets/readme/terminal.svg" alt="" width="30">Installation

Use **Linux** and **Python 3.10** with [uv](https://github.com/astral-sh/uv). The [lockfile](uv.lock) selects PyTorch 2.7.1 with the CUDA 12.6 runtime on Linux x86-64. Building FlashAttention and DeepSpeed from source may require a local CUDA toolkit and a C++ compiler.

From the repository root, create the environment for fine-tuning, inference and policy serving.

```bash
uv sync --locked
source .venv/bin/activate
```

Activate the environment in each new terminal. The [CPU configuration preview](doc/README.md#first-run) checks the setup without downloading data or weights.

For [G1 fine-tuning](doc/real_world/finetuning.md#spatial-supervision), add OmniVGGT to this environment. The [SIMPLE](doc/benchmarks/simple.md#install-simple) and [HUMANO](doc/benchmarks/humano.md#environment-and-data) simulators and the [G1 onboard controller](doc/real_world/unitree_g1.md) run in their own environments.

## <img src="doc/assets/readme/cube.svg" alt="" width="30">Model Checkpoints

[OpenHumaniom-base](https://huggingface.co/jasonzhango/OpenHumaniom-base) is the starting point for fine-tuning. It has no robot-specific inference interface. SIMPLE, HUMANO and HumanoidArena evaluation require their own fine-tuned policies. For deployment, use the [final checkpoint of a matching robot run](doc/real_world/finetuning.md#model-checkpoints).

From the repository root, download the complete snapshot (about 11.2 GB) into a fresh directory. The following commands pin the model code and weights to the same revision and verify all 16 published files.

```bash
mkdir -p datasets checkpoints
REVISION=5205c17b32af4f1ec4f81e38a0ce10ddd3fb183c
hf download jasonzhango/OpenHumaniom-base \
  --revision "$REVISION" --local-dir checkpoints/humaniom-base &&
hf cache verify jasonzhango/OpenHumaniom-base \
  --revision "$REVISION" --local-dir checkpoints/humaniom-base \
  --fail-on-missing-files
```

Check for `checked=16` or the equivalent success message. The CLI may report extra local files under `.cache/huggingface/` after downloading. Investigate any other unexpected files, missing files or checksum failures before loading.

| Hugging Face | What to load |
| :--- | :--- |
| [Base model](https://huggingface.co/jasonzhango/OpenHumaniom-base) | Keep the complete snapshot together and [verify it with Transformers](doc/model/architecture.md#load-the-base-with-transformers). |
| [SIMPLE](https://huggingface.co/Fleurrr/OpenHumaniom-SIMPLE) | Select the [10,000-step checkpoint](doc/benchmarks/simple.md#closed-loop-evaluation) for one of six tasks. |
| [HumanoidArena](https://huggingface.co/Fleurrr/OpenHumaniom-HumanoidArena) | Load the [joint policy](doc/benchmarks/humanoid_arena.md#joint-policy) for all seven SONIC tasks. |
| [HUMANO](https://huggingface.co/jasonzhango/OpenHumaniom-HUMANO-Joint) | [Load the joint policy](doc/benchmarks/humano.md#start-the-policy-service) for all 100 tasks. |

## <img src="doc/assets/readme/tune.svg" alt="" width="30">Post-Training and Evaluation

Use the same [base checkpoint](#model-checkpoints) for each training recipe. To evaluate a released policy, start with the simulator guide.

| Simulator | Fine-tune | Evaluate |
| :--- | :--- | :--- |
| SIMPLE | [Single task · 4 GPUs](doc/benchmarks/simple.md#single-task-fine-tuning-on-4-gpus) · [Joint · 8 GPUs](doc/benchmarks/simple.md#joint-fine-tuning-on-8-gpus) | [Run XMove Pick](doc/benchmarks/simple.md#prepare-and-run-xmove-pick) |
| HumanoidArena | [Joint training](doc/benchmarks/humanoid_arena.md#joint-fine-tuning) | [Connect the SONIC simulator](doc/benchmarks/humanoid_arena.md#closed-loop-evaluation) |
| HUMANO | [Joint training · 32 GPUs](doc/benchmarks/humano.md#joint-fine-tuning-on-32-gpus) | [Start the policy service](doc/benchmarks/humano.md#start-the-policy-service) |

### Real-World Robots

Try [one ACone episode on CPU](doc/real_world/finetuning.md#debug-one-public-episode) from [OpenHumaniom_Data](https://huggingface.co/datasets/zbzzbz/OpenHumaniom_Data/tree/main) to check the data reader and three camera streams. The public examples are for debugging. No weights or robot are required.

- [Data Preparation and Fine-Tuning](doc/real_world/finetuning.md)
- [Unitree G1 LeRobot Fine-Tuning](doc/real_world/finetuning.md#g1-lerobot-v21) reads the three public camera groups directly.
- [Dual-Arm Policy Serving](doc/real_world/deployment.md)
- [Unitree G1 Deployment](doc/real_world/unitree_g1.md) includes the [LogosDeploy v1.3 G1 source and both WBC policies](third_party/README.md). Run [MuJoCo offline](doc/real_world/unitree_g1.md#run-the-g1-body-in-mujoco) on a workstation. Live deployment also requires a finished three-view G1 checkpoint and configured board.

## <img src="doc/assets/readme/play.svg" alt="" width="30">Inference

Load an ACone or UR-Sharpa [post-training checkpoint](doc/real_world/deployment.md#transformers-inference) directly with Transformers. Replace `/path/to/checkpoint-N` with the absolute path from the [training receipt check](doc/real_world/finetuning.md#model-checkpoints). Review its Python files before enabling `trust_remote_code=True`.

```python
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "/path/to/checkpoint-N",
    dtype="auto",
    local_files_only=True,
    trust_remote_code=True,
).to("cuda").eval()

# The bundled example uses blank RGB images and a placeholder state (no batch dimension).
# ACone example, with each RGB frame stored as a uint8 NumPy array of shape (H, W, 3):
# {
#     "images": {"head": head_rgb, "wrist_l": left_wrist_rgb, "wrist_r": right_wrist_rgb},
#     "state": raw_state,  # NumPy array of shape (30,) before normalization
#     "prompt": "Push the balls on the conveyor belt into the box.",  # Example training instruction
# }
# UR-Sharpa uses "top" instead of "head" and a raw state of shape (68,).
observation = model.example_observation()

prediction = model.inference(observation)
print(prediction.actions.shape, prediction.action_fps)
```

Expect 48 steps at 30 Hz with 14 channels for ACone or 56 for UR-Sharpa. The bundled input checks the interface. For a meaningful prediction, use a [synchronized observation](doc/real_world/deployment.md#4-observation-format). **TCP targets are relative to the observed pose.** For absolute targets, use the [policy server](doc/real_world/deployment.md#policy-server) and check its [response layout](doc/real_world/deployment.md#server-response) before integration.

## <img src="doc/assets/readme/book.svg" alt="" width="30">Documentation

- **[Inference](#inference)** — Check the input format and action layout of a fine-tuned policy.
- **[Model Architecture](doc/model/architecture.md)** — Follow an observation through the model and find the relevant modules in the [code map](doc/model/architecture.md#code-map).
- **[Adding a Dataset](doc/real_world/finetuning.md#add-a-new-dataset)** — Define cameras, adapt a plugin and add an action layout.

[Browse all documentation →](doc/README.md)

## <img src="doc/assets/readme/chat.svg" alt="" width="30">Feedback and Contributions

You may encounter bugs when running Humaniom on new hardware or in a different environment. Thank you for your patience. Please open a GitHub issue if something goes wrong. We’ll respond promptly and share fixes here.

Include your task, commit, environment, and the shortest command that reproduces the problem. Describe the expected and actual behavior, and remove private information from logs.

We welcome pull requests. Please describe the change and include a focused test or steps to verify it.

## <img src="doc/assets/readme/license.svg" alt="" width="30">License

The Humaniom code and [OpenHumaniom-base weights](https://huggingface.co/jasonzhango/OpenHumaniom-base) are licensed under [Apache 2.0](LICENSE). Third-party code, datasets, and weights retain their respective licenses.

See [third-party notices](THIRD_PARTY_NOTICES.md) for the WebSocket server and NumPy serialization code.

## <img src="doc/assets/readme/quote.svg" alt="" width="30">BibTeX

If you find OpenHumaniom useful in your research, please cite the technical blog or the relevant papers.

```bibtex
@misc{zhang2026openhumaniom,
  title        = {{OpenHumaniom}: A Foundation Model for Humanoids and Beyond},
  author       = {Zhang, Jiahui and Huang, Ze and Zhang, Bozhou and
                  Zeng, Zixuan and Gu, Chun and Song, Nan and
                  Luo, Kaicheng and Zhou, Yuquan and Zhang, Juntong and
                  Li, Jingyu and Wei, Xiaofei and Huang, Siwei and
                  Chen, Yiming and Zou, Yangang and Wang, Zixiao and
                  Wu, Ruihan and Gao, Zeyu and Xiao, Wei and Zhang, Li},
  year         = {2026},
  howpublished = {Technical blog},
  url          = {https://logosintelligence.ai/research/openhumaniom/}
}
```

<details>
<summary>OpenHumaniom and Humaniom-Motion papers · Coming soon</summary>

```bibtex
@misc{zhangLearningFromBodies,
  title  = {Learning from Bodies, Acting Beyond Them},
  author = {Zhang, Jiahui and Zhang, Bozhou and Huang, Ze and Luo, Kaicheng
            and Zeng, Zixuan and Zhou, Yuquan and Gu, Chun and Zhang, Li}
}
```

```bibtex
@misc{zengUncoveringHumanMotion,
  title  = {Uncovering Human Motion from Egocentric Video for Robot Learning},
  author = {Zeng, Zixuan and Zhang, Jiahui and Huang, Ze and Zhang, Bozhou
            and Gu, Chun and Li, Hongyang and Zhang, Li}
}
```

</details>

[Back to top ↑](#top)
