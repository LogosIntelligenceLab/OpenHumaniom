# Real-Robot Deployment

Use Transformers to inspect a dual-arm policy locally, or connect to a WebSocket server for absolute targets. **Never send raw model outputs directly to hardware.** Your client owns synchronized capture, calibration, scheduling, reset and hardware safety checks. The server has no robot SDK or motor control loop. For Unitree G1, see the [separate deployment guide](unitree_g1.md).

| Goal | Start with | Expected result |
| --- | --- | --- |
| Inspect a policy locally on a CUDA machine | [Transformers example](#transformers-inference) | Relative TCP targets from a synthetic observation |
| Validate a deployment without starting a server | [Profile check](#policy-server) | A JSON summary of the checkpoint, task and RTC settings |
| Check client communication without hardware | [Start a server](#policy-server), then [connect a client](#connect-your-own-client) in another terminal | One chunk of absolute targets, then an optional recorded replay |

## 1. Environment Setup

Use the [Humaniom environment](../../README.md#installation) from the repository root. Activate it with `source .venv/bin/activate` in each terminal.

**Select a trained ACone or UR-Sharpa policy first.** Run the [training receipt check](finetuning.md#model-checkpoints) to set `CHECKPOINT` in your Bash shell. For a policy you received separately, set `CHECKPOINT` to its absolute directory. Keep its processor, normalization, inference code and `example.npz` together. If you only have OpenHumaniom-base, [check it on CPU](../model/architecture.md#load-the-base-with-transformers) and [fine-tune a policy](finetuning.md) before continuing.

RTC deployment profiles require `rtc_enabled: true` in `plan.json` and a `rtc_training` record in `config.json` with schema `humaniom.rtc_training.v1` and `rtc_trained: true`. The recorded prefix probability and range must match the training plan. The record must show at least one training batch with a committed prefix and exactly the final number of optimizer steps. The loader also checks the [model time grid](../model/architecture.md) against the 30 Hz robot profile. A plan alone cannot establish that the model trained on an RTC prefix.

Update the client and server together. They use `humaniom.robot.v1` for the handshake, `humaniom.observe.v1` for observation streaming and `humaniom.robot.ping.v1` for heartbeat messages.

Keep the complete checkpoint for deployment, including `config.json`, `model.safetensors`, `plan.json`, `verified.json`, `fullnorm.json`, `humaniom_inference.json`, `example.npz`, the [standalone Python modules and processor files](../model/architecture.md#load-the-base-with-transformers), `model_status.json` and `model_manifest.json`. The server checks the final step and the full training recipe in `verified.json` against `plan.json`. Keep the structured receipt, including the input inventory and training root. The server does not need access to the original training files. Review prompts and paths in these files before sharing.

**ACone server only.** The default installation includes MuJoCo. Supply your own calibrated X5 URDF and [set its path explicitly](#acone). Local Transformers inference and UR-Sharpa serving do not need this file.

The [ACone solver](../../humaniom/serve/loaders/acone_joint58.py) requires six degrees of freedom (`nq = nv = 6`) and a body named `link6`. At zero joint angles its position must match `[0.0952, 0.0010004114, 0.1564999927]` metres. A generic six-axis URDF can have different kinematics even if the joint count matches. Use the calibrated X5 model for your setup.

<a id="transformers-inference"></a>

## 2. Load a Checkpoint with Transformers

This check is optional for server users. Review the checkpoint's Python files before enabling `trust_remote_code=True`. The command uses the default CUDA device and exits after one prediction.

```bash
python - "${CHECKPOINT:?Set CHECKPOINT to the final policy directory}" <<'PY'
import sys
from transformers import AutoModel

model = AutoModel.from_pretrained(
    sys.argv[1],
    dtype="auto",
    local_files_only=True,
    trust_remote_code=True,
).to("cuda").eval()

obs = model.example_observation()
prediction = model.inference(obs)
print(prediction.layout, prediction.actions.shape, prediction.action_fps)
PY
```

Expect `acone_tcp14 torch.Size([48, 14]) 30` or `sharpa_tcp56 torch.Size([48, 56]) 30`. The bundled sample uses blank images, a placeholder state and the first training prompt. It checks the interface. To evaluate a policy, replace `obs` with a [synchronized observation](#4-observation-format). The returned [TCP targets are relative](#model-output).

<a id="policy-server"></a>
<a id="start-a-policy-server"></a>

## 3. Start a Policy Server

Choose one profile, one task and the matching checkpoint. Each server accepts one active client. Both profiles use `unified_native` at 30 Hz with a 48-step horizon, two denoising steps, current-frame VAE encoding, compilation, overlapping vision encoding and CUDA graphs.

| Profile | Default GPU | Port | Required `plan.json` expert channels |
| --- | --- | --- | --- |
| [ACone](../../configs/inference/acone/humaniom.yaml) | 0 | 10785 | `[14, 0]` |
| [UR-Sharpa](../../configs/inference/ur_sharpa/humaniom.yaml) | 1 | 10824 | `[56, 0]` |

Both require `generator_config.disable_motion_expert: true`. In the same Bash shell, inspect the prompts in the selected checkpoint.

```bash
python - "${CHECKPOINT:?Set CHECKPOINT to the final policy directory}" <<'PY'
import json
import sys
from pathlib import Path

policy = json.loads((Path(sys.argv[1]) / "humaniom_inference.json").read_text())
print(policy["layout"])
for prompt in policy["prompts"]:
    print(prompt)
PY
```

Choose the matching block below. The task keys assume the [example prompts](#task-instructions). For your own task, add the exact printed string under `tasks` in a copy of the profile. Use that file and key for the check, server and client.

The `check` command validates the profile, training receipt, checkpoint files, robot identity, normalization and prompt on CPU. For ACone it checks that the URDF exists. The solver checks calibration when the policy loads. This preflight does not load the GPU model or verify every weight value.

### ACone

Replace `/path/to/calibrated/x5.urdf` with the [calibrated X5 URDF](#1-environment-setup). If you set `models.unified_native.acone_tcp_urdf` in a copy of the profile, use that file with `--config` and omit `--urdf` and its value.

```bash
ARGS=(--config configs/inference/acone/humaniom.yaml
      --checkpoint "${CHECKPOINT:?Set CHECKPOINT first}"
      --task humaniom-balls --urdf /path/to/calibrated/x5.urdf)
python -m deployment check unified_native "${ARGS[@]}"
```

### UR-Sharpa

The example uses `erase_whiteboard`, which appears in the [public UR-Sharpa data](finetuning.md#debug-one-public-episode). Use it only when the checkpoint lists that prompt. If your checkpoint was trained on a different task, use its matching key in the check, client and replay commands.

```bash
ARGS=(--config configs/inference/ur_sharpa/humaniom.yaml
      --checkpoint "${CHECKPOINT:?Set CHECKPOINT first}"
      --task erase_whiteboard)
python -m deployment check unified_native "${ARGS[@]}"
```

### Start the checked profile

Check that the printed `checkpoint`, `task`, `gpu`, `port` and `layout` match your selection. Expect `motion: false`, `rtc: true` and `rtc_prefix_steps` of 6 for ACone or 12 for UR-Sharpa. Stop if the check fails. In **the same Bash shell**, reuse the checked arguments.

```bash
python -m deployment server unified_native "${ARGS[@]}"
```

Wait for `READY` after warmup. The server listens on `127.0.0.1` until stopped. For workstation overrides, include `--gpu`, `--host` or `--port` in `ARGS` before checking. Match the client and replay address to the server. For example, UR-Sharpa defaults to GPU 1, so on a machine with only GPU 0, explicitly select `--gpu 0` in `ARGS`. The selected GPU appears as `cuda:0` inside the process. For remote access, use a trusted network or an authenticated tunnel.

## 4. Observation Format

Pass one current observation without a batch dimension or history. The Transformers interface accepts exactly `images`, `state` and `prompt` and rejects extra fields. WebSocket observations also carry the server's `layout`. The [client example](#minimal-python-example) adds it when reading the sample.

### Camera Inputs

Use three synchronized **RGB** NumPy arrays, each with dtype `uint8` and shape `[H, W, 3]`. Each camera may have a different positive height and width. Match the wrist keys to the robot's left and right arms.

| Robot | Scene | Left wrist | Right wrist |
| --- | --- | --- | --- |
| ACone | `head` | `wrist_l` | `wrist_r` |
| UR-Sharpa | `top` | `wrist_l` | `wrist_r` |

The server and exported Transformers checkpoints resize mixed-resolution views independently.

### State Layout

Supply a flat, finite `float32` vector of measured values **before normalization**. Both paths use the same [state mapping](../../humaniom/contracts/humaniom_robot_state.py) and [observation processor](../../humaniom/models/families/unified/components/humaniom_observation.py). Send the full vector even for channels omitted from the model. The compact training vectors in the [fine-tuning guide](finetuning.md#map-the-training-inputs) have different layouts.

Indices below are zero-based and inclusive. Use metres for TCP positions and radians for arm joints and rotation vectors. Match the training coordinate frames, gripper calibration and finger joint order.

#### ACone · 30 values

| State index | Measurement | Model input index |
| --- | --- | --- |
| 0–2 | Left TCP XYZ | 0–2 |
| 3–6 | Left unit quaternion WXYZ | 3–5 after conversion to a rotation vector |
| 7 | Left gripper | 12 |
| 8–10 | Right TCP XYZ | 6–8 |
| 11–14 | Right unit quaternion WXYZ | 9–11 after conversion to a rotation vector |
| 15 | Right gripper | 13 |
| 16–21 | Left arm joints 1–6 | Omitted, used by server IK |
| 22 | Left gripper, same as 7 | Omitted |
| 23–28 | Right arm joints 1–6 | Omitted, used by server IK |
| 29 | Right gripper, same as 15 | Omitted |

For each arm, report the `link6` position relative to its zero-joint position. Keep the quaternion scalar first. The model uses 14 values. The server uses the measured joints to initialize inverse kinematics (IK) when there is no committed prefix.

#### UR-Sharpa · 68 values

| State index | Measurement | Model input index |
| --- | --- | --- |
| 0–2 | Left TCP XYZ | 0–2 |
| 3–5 | Left TCP rotation vector | 3–5 |
| 6–8 | Right TCP XYZ | 28–30 |
| 9–11 | Right TCP rotation vector | 31–33 |
| 12–17 | Left arm joints 1–6 | Omitted |
| 18–39 | Left hand, 22 joint positions | 6–27 |
| 40–45 | Right arm joints 1–6 | Omitted |
| 46–67 | Right hand, 22 joint positions | 34–55 |

The model selects `state[0:6]`, `state[18:40]`, `state[6:12]` and `state[46:68]` in that order. Both sets of arm joints stay outside the 56 model inputs.

### Task Instructions

`--task` selects a YAML key. Send its **exact string value** as `prompt`. It must appear in the checkpoint's `humaniom_inference.json` under `prompts`. Transformers accepts any listed prompt. The server accepts only the one selected at startup.

| Robot | Task key | Prompt string |
| --- | --- | --- |
| ACone | `humaniom-balls` | `Push the balls on the conveyor belt into the box.` |
| UR-Sharpa | `erase_whiteboard` | `{"global_task":"Pick up the eraser and wipe the marks off the whiteboard."}` |

UR-Sharpa expects serialized JSON as a string. Preserve its formatting. For a new task, add its key and exact training prompt to a copy of the matching profile.

## 5. Action Format

### Model Output

[`model.inference(obs)`](../../humaniom/models/families/unified/inference.py) returns an `ActionPrediction` with `layout`, `action_fps` (30) and `actions` (a CPU `float32` tensor). The checkpoint has already reversed action normalization. **Every TCP target is still relative to that arm's pose in the input observation.** Gripper and finger targets are absolute.

| Model layout | Shape | Channels in each row |
| --- | --- | --- |
| `acone_tcp14` | `[48, 14]` | 0–5 left TCP, 6–11 right TCP, 12 left gripper, 13 right gripper |
| `sharpa_tcp56` | `[48, 56]` | 0–5 left TCP, 6–27 left hand, 28–33 right TCP, 34–55 right hand |

Each TCP block contains local XYZ displacement followed by a relative rotation vector. Convert the rotation vector to a matrix and compose each row with the **same** observed pose. Do not accumulate deltas across rows.

```text
p_target = p_observed + R_observed @ p_relative
R_target = R_observed @ R_relative
```

### Server Response

The server applies this transform and returns absolute targets as a `float32` array in `reply["actions"]`. Check `reply["layout"]` before interpreting a row.

| WebSocket layout | Shape | Channels in each row |
| --- | --- | --- |
| `acone_raw30_quat_wxyz_absolute` | `[48, 30]` | Same indices as the ACone state table, now containing targets |
| `ur_sharpa_tcp12_hands44_absolute` | `[48, 56]` | 0–5 left TCP, 6–11 right TCP, 12–33 left hand, 34–55 right hand |

- **ACone** converts rotations to WXYZ, solves [X5 inverse kinematics](../../humaniom/serve/loaders/acone_joint58.py) for both arms and repeats each gripper target in both blocks. The server bounds gripper targets to `[0, 3.5]`.
- **UR-Sharpa** uses the [variant C decoder](../../humaniom/serve/loaders/sharpa_compact.py) to group both absolute TCP poses (XYZ and rotation vector) before the hands. The response contains no arm joint targets. **The two 56-column arrays differ in both reference frame and channel order.**

<a id="connect-your-own-client"></a>

## 6. Connect a Client

### Minimal Python Example

Leave the UR-Sharpa server running. In a second terminal on the same workstation, run `source .venv/bin/activate` from the Humaniom root. This example reads the trusted local server's checkpoint sample and requests one chunk. It needs no camera or robot. For ACone, change the two arguments to `load_config` to `"configs/inference/acone/humaniom.yaml"` and `"humaniom-balls"`.

```python
from pathlib import Path

from deployment.model_server.client import RemotePolicy
from deployment.runtime.config import load_config
from deployment.runtime.contracts import LAYOUTS, rtc_settings
from deployment.runtime.sources import saved_observation

config = load_config("configs/inference/ur_sharpa/humaniom.yaml", "erase_whiteboard")
robot = config["robot"]
layout = robot["layout"]
with RemotePolicy("127.0.0.1", config["launch"]["port"], "unified_native", robot) as policy:
    metadata = policy.metadata
    expected = LAYOUTS[layout]
    if (metadata["horizon"] != 48 or metadata["image_color"] != "RGB"
            or any(metadata[k] != expected[k] for k in ("state_dim", "action_dim"))):
        raise ValueError("Unexpected server dimensions or image format")
    rtc_settings(config["workflow"], metadata, robot["execution_steps"])

    checkpoint = Path(metadata["checkpoint"])
    obs = saved_observation(checkpoint / "example.npz", layout)
    # Only the synthetic sample may need its first prompt changed to the selected task.
    obs["prompt"] = robot["warmup_prompt"]
    chunk, elapsed = policy.submit(obs).result(timeout=policy.timeout)
    print(checkpoint, layout, chunk.shape, elapsed)
```

[`RemotePolicy`](../../deployment/model_server/client.py) opens the sockets, reads the greeting and checks protocol, backend, layout, frequency and camera keys. `submit` sends an `infer` request and checks success, request ID, layout, action shape and finite values. Compare the printed checkpoint with the intended server before using predictions. Expect `(48, 56)` for UR-Sharpa or `(48, 30)` for ACone.

For a custom transport, use the [MessagePack/NumPy codec](../../deployment/model_server/protocol.py). Read `metadata` from the first message on `/`, then send `{"op": "infer", "id": 1, "observation": obs}`. Keep only one inference outstanding. Check `ok` before accessing the result and match the response `id` and `layout` to the request.

<a id="replay-one-observation"></a>

### Replay a Recorded Observation

Save one synchronized sample as `observation.npz` with exactly five top-level arrays. Include a `float32` vector named `state`, a scalar Unicode string named `prompt` and the three [RGB camera keys](#camera-inputs). Use the original instruction and select the matching server task. The [archive reader](../../deployment/runtime/sources.py) disables pickle.

Use this helper with a recorded observation dictionary in the [input format](#4-observation-format).

```python
import numpy as np

def save_observation(obs):
    np.savez("observation.npz", state=obs["state"], prompt=obs["prompt"], **obs["images"])
```

For a single request, replace the sample-loading and prompt assignment lines in the client with `obs = saved_observation("observation.npz", layout)`. Keep the recorded prompt unchanged.

For a full protocol check, close the first client and run **one** command against the active server. Use the same profile and task key you checked earlier. Pass `--host` and `--port` if the server address differs from the defaults.

```bash
python -m deployment replay unified_native \
  --config configs/inference/ur_sharpa/humaniom.yaml \
  --task erase_whiteboard --observation-file observation.npz
```

```bash
python -m deployment replay unified_native \
  --config configs/inference/acone/humaniom.yaml \
  --task humaniom-balls --observation-file observation.npz
```

Replay checks the handshake, requests a chunk, uploads the sample again, requests prepared inference with a committed prefix, verifies the returned prefix and resets the session. Expect `actions=(48, 56) rtc_prefix_steps=12 motion=false` or `actions=(48, 30) rtc_prefix_steps=6 motion=false`. This checks communication only.

## 7. Real-Time Chunking (RTC)

Continuous RTC lets a client upload the next observation while a prediction is in progress. The next prediction preserves the rows already committed by the client. Use the **server response layout** for the prefix. These are the shipped profile settings.

| Robot | Committed prefix shape | Maximum observation age |
| --- | --- | --- |
| ACone | `[6, 30]` | 67 ms |
| UR-Sharpa | `[12, 56]` | 250 ms |

### Request Sequence

1. **Attach the observation stream.** Check `rtc`, `rtc_support` and `observation_stream` in the policy greeting. On the same host and port, open `/observations/{token}` with the token from `observation_stream`. Check `ok` and read `generation` from the attachment reply.
2. **Upload a fresh sample.** Send `observe` on the observation socket with `generation`, `observation_id` and `observation`. Use non-negative integer observation IDs that strictly increase within the generation.
3. **Check acceptance.** Require both `ok == true` and `accepted == true`. Match the echoed generation and observation ID to the upload and the current session. Discard rejected or obsolete acknowledgements.
4. **Request a prediction.** Send `infer_prepared` on the policy socket with a new request `id`, the accepted `generation` and `observation_id`, and `rtc={"prefix": committed_rows}`. Validate the response as for `infer` and verify the prefix is unchanged.

For a heartbeat, send `ping` with an integer `id` on the policy socket and require `pong` with the same ID. The Python client handles heartbeats and the second connection automatically. See [`replay`](../../deployment/runtime/sources.py) for the `publish_observation`, `submit_latest` and `reset` calls.

### Expiry and Reset

The [Python publisher](../../deployment/model_server/observation_client.py) tracks age from publication. The [server](../../deployment/model_server/observations.py) measures age from completion of preparation and retains only the latest four entries. Pass `workflow.rtc_max_observation_age_s` to `submit_latest` in seconds.

- **Expired or evicted observation.** If the local sample is stale or the server replies with `code="prepared_observation_expired"`, capture and upload a fresh observation with a higher ID. Wait for acceptance before retrying. With the default profiles, `submit_latest` can raise `ValueError` for a stale local sample and its future can raise `RuntimeError` on server expiry. The client does not recapture data automatically.
- **New episode.** Drain any pending reply, send `{"op": "reset"}` on the policy socket and check `ok`. Use the **new generation** from the reply. Discard all previous observations and prefixes, then start with fresh data.
