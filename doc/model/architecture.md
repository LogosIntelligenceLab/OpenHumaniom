# Humaniom model architecture

Humaniom predicts video and robot actions from an instruction, synchronized camera images and the current robot state. The [Unified model](../../humaniom/models/families/unified/modeling_unified.py) connects a vision-language encoder to a video generator and two action experts.

![Humaniom pipeline showing the encoder, conditioning layers and parallel video and action branches](../assets/pipeline.png)

## From observation to prediction

1. **Encode the instruction and images.** The frozen Qwen3.5 encoder processes the current views and instruction once per request. The processor and generator can use different camera orders. Preserve the mapping from each image to its view ID.
2. **Condition the generator.** In the base configuration, 24 trainable projections turn encoder states into attention keys and values for the first 24 generator layers. The last four layers omit this context. The sampler reuses the projected features across denoising steps within the same request.
3. **Predict video and actions.** The [generator](../../humaniom/models/families/ltx/) conditions on the current frame and denoises future frames and actions. In `motion_parallel`, G1 uses both experts in parallel. ACone and UR-Sharpa use the manipulation expert for every action channel. The [motion layout](../../humaniom/models/families/ltx/action/motion_layout.py) determines how to assemble the channels.
4. **Decode the action sequence.** The policy applies the checkpoint's normalization statistics and converts predictions to the target representation. Check the [expert partitions](../real_world/finetuning.md#action-experts) and [server response layouts](../real_world/deployment.md#server-response) before comparing outputs.

## Robot conditioning

A new single-robot fine-tune initializes a trainable embedding of shape `[1, action_hidden_size]`. Every sample shares this vector. The checkpoint records the target robot in `generator_config.robot_identity`. Direct loading restores the learned vector. A policy must match its declared robot and have exactly one embedding row.

The public base uses shared projections and has no robot vocabulary or robot embedding. The [standalone configuration](../../humaniom/models/families/unified/checkpointing/base_configuration.py) defines only the base layout, with 218 manipulation channels, 71 motion channels and a separate 358-dimensional state input. The input layers start fresh and the output layers start at zero. Both input branches carry the shared hidden projection. Fresh fine-tuning initializes the state projection directly from the seeded model initialization sequence.

For a benchmark, declare `data.sources` inline or point `data.plan` to a dataset plan, even for a single source. Each source owns its split. Robot recipes use `data.manifest` to select a recorded dataset and its camera layout. Both feed the [joint Trainer](../../humaniom/tasks/joint_vlm_video_action/trainer.py).

Both benchmark and robot training validate the same 28-layer base before copying weights. Its `generator_config` must declare `shared_axes_v1`, 48 future actions at 30 Hz, 16 future video frames at 10 Hz and a single state prefix. Motion checkpoints must explicitly record whether the motion expert is disabled. Incomplete time settings and unnamed projection rows fail validation. The benchmark recipes explicitly switch to 80 actions at 50 Hz, preserving the 1.6-second window. Robot recipes retain the base time grid.

[Fresh fine-tuning](../../humaniom/models/families/unified/checkpointing/full_warm_start.py) creates the projections for the target layout. SIMPLE and HUMANO reset both experts' input and output projections and the state projection. Robot recipes initialize the target-specific layers and reuse the shared hidden projection.

The [HUMANO inference adapter](../../humaniom/serve/loaders/humano_sonic.py) also accepts the [published Joint policy](../benchmarks/humano.md#joint-results). Its two experts share one fixed `humano` projection. The adapter selects this projection from the validated checkpoint settings. Both HUMANO configurations require one `unitree_g1_dex3` embedding.

The loader checks source keys and shapes against the saved architecture before copying any parameters. It verifies floating-point types and finite values at the target precision, including parameters that will be replaced. The two copies of the shared hidden projection must agree when a robot recipe reuses them. An unknown tensor under a reset module fails validation.

For a new run, inspect `artifacts/model/unified/training_assembly.json` under the output directory. Its `initialization` section lists unchanged names in `restored`, target-to-source mappings in `remapped`, fresh target parameters in `initialized` and unused source names in `ignored`.

## Load the base with Transformers

Download the full [OpenHumaniom-base](https://huggingface.co/jasonzhango/OpenHumaniom-base) snapshot using the [repository setup instructions](../../README.md#model-checkpoints). Keep the six Python modules at the checkpoint root so Transformers can resolve the classes in `auto_map` and their relative imports offline.

```text
checkpoints/humaniom-base/
├── config.json
├── model.safetensors
├── configuration_humaniom.py
├── modeling_humaniom.py
├── modeling_action_expert.py
├── modeling_ltx.py
├── modeling_ltx_vae.py
├── processing_humaniom.py
├── processor_config.json
├── unified_processor.json
└── reasoner_processor/
```

Use this example to check a **base model** on CPU before fine-tuning. It reads all weights into host memory. For a trained robot, follow the [dual-arm inference example](../real_world/deployment.md#transformers-inference) or the [G1 deployment guide](../real_world/unitree_g1.md). The base has no `example_observation()` or robot `inference()` method.

Review the Python files before enabling `trust_remote_code`. With the [model dependencies](../../README.md#installation) installed, this example runs without importing the repository.

```python
from transformers import AutoModel, AutoProcessor

path = "checkpoints/humaniom-base"
options = dict(local_files_only=True, trust_remote_code=True)
processor = AutoProcessor.from_pretrained(path, **options)
model = AutoModel.from_pretrained(path, dtype="auto", **options).eval()
tokens = processor(instruction="Pick up the cup.")
assert tokens["input_ids"][0, -1].item() == model.config.action_token_id
print(type(model).__name__, type(processor).__name__, tokens["input_ids"].shape)
```

Expect `UnifiedQwen35LTXMoEModel`, `HumaniomProcessor` and `torch.Size([1, 18])` for this instruction and the pinned revision. This checks loading and tokenization. To validate the weights against a target robot, run [the transfer check](../real_world/finetuning.md#check-the-base-weights).

The processor accepts an instruction and optional ordered `images` for the Reasoner. A training batch also needs the task's generator inputs and targets. Both benchmark and robot recipes use the `stateless_reasoner` execution profile and select their own target layout. The repository and standalone Transformers modules share validation for the execution profile, layer mapping, geometry, motion layout and RoPE settings. Fresh fine-tuning reads the architecture from the base model's `config.json` and initializes the target action and state projections. The base package contains no downstream layout registry, migration code or Trainer snapshot.

### Save a Transformers package

Save the model and its matching processor together in a new directory. The repository and standalone packages use the same six modules and expose `UnifiedConfig`, `UnifiedQwen35LTXMoEModel` and `HumaniomProcessor` through the three Auto classes.

```python
output = "checkpoints/humaniom-copy"
model.save_pretrained(output)
processor.save_pretrained(output)
```

Keep the source package available until both calls finish. The processor copies referenced action and state normalization files. Dual-arm policies also need `humaniom_inference.json` and `example.npz` for inference and example observations. A base has no robot control interface.

For benchmark inference, copy the complete checkpoint directory, including `training_config.json`, `serving_manifest.json` and `artifacts/`. The loader reads the saved model, processor, profile and normalization files from that directory. It does not search the parent training run for missing files. If the data changes, recompute the training statistics with the relevant benchmark preparation command. Each LeRobot action statistic must have exactly one value per configured action dimension. The loader rejects empty vectors and extra zero-padded dimensions. External normalization compatibility profiles are unsupported.

For [robot deployment](../real_world/deployment.md), keep the full [model checkpoint](../real_world/finetuning.md#model-checkpoints). Its [writer](../../humaniom/training/checkpointing/artifacts/writer.py) includes deployment records and validation files. Check `model_status.json` for `complete` and review `model_manifest.json`. Re-saving the Transformers package alone does not reproduce those records.

Use the repository's [Unified model](../../humaniom/models/families/unified/variants/qwen3_5_ltx_moe/model.py) for training and local development. The exporter assembles `modeling_humaniom.py` from these sources for standalone Transformers loading. Regenerate the package after source changes. Both paths bind the native PyTorch GatedDelta rules to the Reasoner instance. Each motion policy must specify its layout. The package includes only that partition and its registered observation adapter.

Use `humaniom.unified.processor.v1` with `forced_trigger`, `humaniom.rtc_training.v1` for RTC evidence and `humaniom.serving_manifest.v2` for the optional serving manifest. The repository and standalone models reject unknown configuration fields. Saved generator settings must include `rope_mode`, `rope_action_fps` and `video_fps`. Each fine-tuned policy declares one `robot_identity`.

The public Unified recipes use the checkpoint's Qwen processor. They need no precomputed text cache. If a separate data tool requires embeddings, supply an indexed directory containing `meta.json`, `index.jsonl` and `data.bin`. The reader, checkpoint writer and server reject single-file tensor caches.

The serving manifest groups paths under `artifacts.norm`, `artifacts.text_embeddings`, `artifacts.data` and `artifacts.dependencies`. The norm, text and action manifests use `humaniom.norm_manifest.v1`, `humaniom.text_embeddings_manifest.v1` and `humaniom.action_format.v1`. Use the current `humaniom.*` schemas when preparing data. Rebuild older caches and regenerate data manifests with the current tools.

### Benchmark checkpoints and requests

The [repository loaders](../../humaniom/serve/loaders/) instantiate local Unified classes and require an exact weight match. They do not execute Python files downloaded with a checkpoint. The portable loader also checks the three entries in `config.json` under `auto_map` against `model_manifest.json`.

For a native training checkpoint, use `inspect_checkpoint` in the [SIMPLE](../../humaniom/serve/loaders/simple_unified.py) or [HUMANO](../../humaniom/serve/loaders/humano_sonic.py) loader to check the package without loading weights. Normal startup performs the same checks and passes the validated statistics to the policy. Use `Policy.from_pretrained` to run inference. The [shared benchmark checks](../../humaniom/contracts/video_action.py) cover action and state dimensions, timing and expert projections. Each adapter also checks the saved training settings and robot identity.

Both native benchmark profiles require `mean_std`. Their action decoders use only the saved mean and standard deviation, even when the statistics file also contains quantiles. Each vector must have the declared width and finite values. Standard deviations must be nonnegative.

For cameras with a fixed source scale, [image geometry](../../humaniom/contracts/image_geometry.py) and [frame rendering](../../humaniom/data/vision/image_geometry.py) use the same integer size calculation. Each source dimension must be divisible by the scale denominator. The saved canvas, camera order and centered padding must match at inference.

In `serving_manifest.json`, use `loader.key`, `adapter.key`, `inference.defaults` and `server.defaults`. Declare the ordered camera list under `inference.defaults.reasoner.image_keys`, including for a single camera. The exporter reads model dimensions from `generator_config`. To reproduce a training run, keep the original data plan and its grid digest with the resume files. The sampler uses the saved data plan identity to determine sample order.

For the [generic WebSocket runtime](../../humaniom/serve/runtimes/policy_websocket.py), send a MessagePack object with `type="infer"`, a `request_id` and a `payload` mapping. Use named RGB images or encoded JPEG bytes. The server returns the action array in `data.actions`. Send `type="reset"` as a separate request.

| Native policy | Camera in the payload | Other fields |
| --- | --- | --- |
| SIMPLE | `images["observation.images.egocentric"]` | `task`, current `state` vector |
| HUMANO | `image["ego_view"]` | `instruction`, named `state` components |

These fields apply to `policy_envelope_v1`. For the dual-arm robot protocol, follow the [dedicated client example](../real_world/deployment.md#minimal-python-example).

## Real-time chunking

Real-time chunking (RTC) lets the policy plan a new suffix while the controller executes actions it has already committed to. Training keeps the prefix clean and computes action loss on valid suffix steps. At inference, the policy re-encodes committed targets relative to the latest observation when the layout requires it. After decoding, the committed rows must remain unchanged.

Use the [trained prefix range](../real_world/finetuning.md#rtc-prefixes) and the checkpoint's action frequency to interpret the time budget. A denoising step, a video frame and a robot action step represent different operations.

## Code map

| To trace | Start here |
| --- | --- |
| Real-robot LeRobot v2.1 | [Shared reader and split checks](../../humaniom/data/sources/lerobot/robot_v21.py), [G1 action and camera windows](../../humaniom/data/sources/lerobot/plugins/unitree_g1_v21.py) and [statistics CLI](../../tools/data/norm/robot.py) |
| Dual-arm training inputs | [LeRobot v2.1 reader](../../humaniom/data/sources/lerobot/plugins/dual_arm.py) and [action windows](../../humaniom/tasks/joint_vlm_video_action/humaniom/recorded.py) |
| Image processing, state and prompt formatting | [Observation preparation](../../humaniom/models/families/unified/components/humaniom_observation.py) |
| Model construction and attention backends | [Configuration](../../humaniom/models/families/unified/configuration_unified.py), [shared assembly](../../humaniom/models/families/unified/training/assembly.py) and [robot recipes](../../humaniom/models/families/unified/training/humaniom.py) |
| Losses and updates | [Joint task](../../humaniom/tasks/joint_vlm_video_action/trainer.py) and [training lifecycle](../../humaniom/training/assembly/lifecycle.py) |
| Transformers inputs and predictions | [Checkpoint writer](../../humaniom/tasks/joint_vlm_video_action/humaniom/policy.py), [RTC evidence and receipt fields](../../humaniom/contracts/artifacts.py), [deployment checks](../../humaniom/serve/robot_checkpoint.py) and [inference](../../humaniom/models/families/unified/inference.py) |
| Action decoding and transport | [Policy loaders](../../humaniom/serve/loaders/) and [WebSocket server](../../deployment/model_server/unified.py) |
| G1 State44 and Pose48 deployment | [Observation and action contracts](../../humaniom/serve/g1_contract.py), [G1 policy](../../humaniom/serve/loaders/g1_policy.py) and [split launcher](../../deployment/robots/unitree_g1/demo_split.py) |
| G1 whole-body control | [Bundled LogosDeploy v1.3 source](../../third_party/README.md), [source and asset checks](../../humaniom/serve/wbc/g1_wbc_common.py) and [native adapters](../../humaniom/serve/wbc/logos_native/) |
| Shared Unified inference acceleration | [Sampler graph](../../humaniom/serve/unified_sampler_graph.py) and [joint graph](../../humaniom/serve/unified_joint_graph.py) |

The real-robot guide covers [training configuration](../real_world/finetuning.md#write-a-training-config) and [adding a dataset](../real_world/finetuning.md#add-a-new-dataset).
