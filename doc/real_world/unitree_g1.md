# Unitree G1 Deployment

## 1. Overview

**Before live use, review the [fixed-standing checks](#check-fixed-standing-separately).** In the free-standing simulation the supplied locked posture loses balance. Passing the active WBC trials alone does not qualify the live startup or return to lock.

The [Humaniom route](../../configs/inference/humanoid/g1_demo_split.json) runs on two machines. The workstation predicts motion. The G1 board owns robot I/O and runs the whole-body controller (WBC).

| Machine | Input | Output |
| --- | --- | --- |
| Workstation · `unified_humaniom_g1` on GPU 0 | Three RGB views, measured State44 and a task prompt | 48 Pose48 references at 30 Hz |
| Board · LogosDeploy v1.3 on CPU | Body references, hand references and fresh feedback | 50 Hz body tracking and separate Revo2 commands |

The repository includes the [LogosDeploy v1.3 source](../../third_party/README.md), G1 body model and both WBC policies. A standard clone or source archive is enough to [test the body in MuJoCo](#run-the-g1-body-in-mujoco) after installing the build and simulation dependencies. For image-conditioned inference, supply a [finished three-view G1 policy](#3-model-checkpoint) trained with RTC. OpenHumaniom-base and the public recordings alone cannot run that part of the route.

Use the [split launcher](../../deployment/robots/unitree_g1/demo_split.py) with the `humaniom` route throughout. Run commands from the repository root on the named machine. Keep the workstation terminal open so that `SELECTION` and `RELEASE_DIR` remain available.

1. **Both machines** — [verify the source and weights](#2-environment-setup) and [build the native libraries](#build-the-g1-native-libraries) for each CPU. **Workstation** — [test the WBC in MuJoCo](#run-the-g1-body-in-mujoco) before connecting to a board.
2. **Workstation** — [select the finished policy](#3-model-checkpoint), check [observation and action formats](#4-observation-and-action-formats), then [package and preview](#package-and-preview-the-release).
3. **Board** — install the generated board files under the configured root. **Workstation** — [run preflight](#verify-the-release) and [replay a recorded observation](#replay-a-recorded-observation).
4. **Operator** — review [effective settings and protections](#effective-settings-and-protections) before any live session. `--execute` without `--print-command` enables robot output.

**Upgrading an existing installation** requires rebuilding the workstation and board metadata together if the backend name changed. Keep the original checkpoint. Editing a backend string in an existing bundle invalidates its identity.

## 2. Environment Setup

### Workstation

Follow the [Humaniom installation](../../README.md#installation), then run `source .venv/bin/activate` from the repository root. The launcher uses this checkout's `.venv/bin/python`. OmniVGGT is a training dependency.

On both machines, use the same project release and verify the bundled source from its root. If an older checkout has a nested Git repository under `third_party/logosdeploy`, use a fresh project directory to avoid mixing releases.

```bash
python -m tools.dev.g1_wbc_assets --include-models
```

Expect `{"verified": ["logos_v1_3"], "models": true, "hardware_io": false}`. This checks the source, Sparse model and kinematics, public provenance summary and Velocity model against the [SHA-256 manifest](../../configs/inference/humanoid/wbc_contracts/logos_v1_3.json). Omit `--include-models` for a source-only check. Use a fresh directory when upgrading. Preserve the old release and restore missing or mismatched files from the same revision. Keep the tracked model directories under `work_dirs/` and `ckpts/` when cleaning build outputs or copying the checkout.

### G1 board

Install the matching checkout under the board's absolute deployment path (`split.root`). The [`g1` extra](../../pyproject.toml) supplies `loguru` and `pyzmq`. Provide both Python environments locally. The two policy directories below ship with the checkout.

| Path relative to `split.root` | Purpose |
| --- | --- |
| `.venv/bin/python` | Remote client, recorded inference and camera worker. Install the project runtime dependencies for the board. Live I/O also needs the ROS camera and `robot_interfaces` messages for `logoscpp`. |
| `work_dirs/logos_runtime/bin/python` | Live WBC Python 3.10 environment with CycloneDDS. The launcher loads the included Unitree SDK2 Python transport. |
| `work_dirs/logos_releases/v1_3/checkpoints/wbc-releases/20261108/sparse_d_10k/` | Sparse tracking model, policy and kinematics files, and provenance listed in the [v1.3 contract](../../configs/inference/humanoid/wbc_contracts/logos_v1_3.json) |
| `ckpts/third_party/logosdeploy/velocity/` | Velocity `policy.yaml` and `policy.onnx` |
| `ckpts/third_party/logosdeploy/g1_robot/` | Copy the [bundled body model and meshes](../../third_party/logosdeploy/src/description/models/g1/body/) here on a new board. |

Use the board's approved ROS 2 Humble and CycloneDDS installation. The [robot_interfaces package](../../third_party/logosdeploy/src/interfaces/) supplies the message definitions for `logoscpp`. If needed, build it in a sourced ROS workspace with `colcon build --paths third_party/logosdeploy/src/interfaces --packages-select robot_interfaces` from the project root and source `install/setup.bash` in the board session. Keep camera and hand drivers configured for this board.

For a fresh `work_dirs/logos_runtime`, provide NumPy 2.2.6, SciPy 1.15.3, PyYAML, Pillow, PyAV, msgpack, loguru, pyzmq 27.1.0, huggingface-hub, [mjhub](https://github.com/EGalahad/mjhub/tree/742fb4562803e7e124fcd1ceb73f58c66e382a51) at the linked revision and CycloneDDS Python 0.10.2. Keep existing validated board environments intact. The following check does not initialize the motor SDK.

```bash
work_dirs/logos_runtime/bin/python -B - <<'PY'
from importlib.util import find_spec
from deployment.robots.unitree_g1.logos_imports import install
install("third_party/logosdeploy")
from sim2real.config.robots.g1 import G1_CFG
from sim2real.rl_policy.robot_io.zmq import ZMQRobotIO
assert len(G1_CFG.joint_names) == 29
assert all(find_spec(name) is not None for name in ("cyclonedds", "unitree_sdk2py"))
print("G1 Python dependencies found")
PY
```

On a new board, populate the configured body path from the bundled model only if absent. Stop if an existing copy differs.

```bash
ROBOT_DIR=ckpts/third_party/logosdeploy/g1_robot
if [ ! -e "$ROBOT_DIR" ] && [ ! -L "$ROBOT_DIR" ]; then
  mkdir -p ckpts/third_party/logosdeploy &&
    cp -R third_party/logosdeploy/src/description/models/g1/body "$ROBOT_DIR"
fi
python -m tools.dev.g1_wbc_assets --include-models &&
  diff -qr third_party/logosdeploy/src/description/models/g1/body "$ROBOT_DIR"
```

The workstation simulation reads the verified body directly from the checkout and needs no board copy.

### Build the G1 native libraries

Build [Sparse](../../humaniom/serve/wbc/g1_logos_sparse.py) and [Velocity](../../humaniom/serve/wbc/g1_logos_native.py) separately on each host. The [build](../../humaniom/serve/wbc/logos_native/CMakeLists.txt) needs CMake 3.16+, Python 3.10+, a C++17 compiler, Eigen3, yaml-cpp, OpenSSL development files and ONNX Runtime 1.23.2. On Debian or Ubuntu the development packages include `build-essential cmake libeigen3-dev libyaml-cpp-dev libssl-dev`. With a non-system OpenSSL installation, also pass `-DOPENSSL_ROOT_DIR=/path/to/openssl` to CMake.

For the Linux x86-64 workstation check, use an isolated Python 3.10 environment. Run the following in a separate terminal so that the deployment shell keeps its original environment.

```bash
uv venv --python 3.10 work_dirs/g1_sim
source work_dirs/g1_sim/bin/activate
uv pip install numpy==1.26.4 scipy==1.15.3 PyYAML loguru pyzmq zstandard \
  mujoco==3.14.0 onnxruntime==1.23.2 \
  'mjhub @ git+https://github.com/EGalahad/mjhub.git@742fb4562803e7e124fcd1ceb73f58c66e382a51'
ORT_LIBRARY="$(python -c 'import onnxruntime as ort, pathlib; print(pathlib.Path(ort.__file__).parent / "capi/libonnxruntime.so.1.23.2")')"
```

On the Linux aarch64 board, use the bundled runtime instead. In the board shell set `ORT_LIBRARY="$PWD/third_party/logosdeploy/src/common/vendor/onnxruntime/lib/aarch64/libonnxruntime.so.1.23.2"`.

Then build on the selected host from the repository root. Keep the runtime at that path while using the libraries.

```bash
BUILD_DIR="$(python -c 'from humaniom.serve.wbc.g1_logos_native import BUILD; print(BUILD)')"
cmake -S "humaniom/serve/wbc/logos_native" -B "$BUILD_DIR" \
  -DLOGOS_ROOT="$PWD/third_party/logosdeploy" \
  -DPython3_EXECUTABLE="$(command -v python)" -DORT_LIBRARY="$ORT_LIBRARY" &&
cmake --build "$BUILD_DIR" --parallel &&
test -f "$BUILD_DIR/libhumaniom_logos_sparse.so" &&
test -f "$BUILD_DIR/libhumaniom_logos.so"
```

Both loaders check the library revisions. Rebuild after changing the native sources. Preserve the old build if CMake cached a different checkout.

## 3. Model Checkpoint

Use the same release on the board and workstation. The [RTC checkpoint checks and transport identifiers](deployment.md#1-environment-setup) apply to G1. Stereo geometry uses `humaniom.stereo_geometry_runtime.v1` and `humaniom.source_stereo_jpeg.v1` for the runtime contract and packed source image.

Use the final checkpoint listed in [`finished.json`](finetuning.md#model-checkpoints). Both [G1 LeRobot](finetuning.md#g1-lerobot-v21) and [indexed Household25](finetuning.md#bundle-checks) default to 320 × 480. Both readers must record `data.image_geometry` in `plan.json`. LeRobot checkpoints must also declare a three-camera training source. Send each camera at its recorded resolution. The loader rejects missing geometry and unexpected image sizes. The workstation and board use the same three-view State44 and Pose48 profile. A data summary cannot substitute for the camera geometry in the training plan.

Keep `model.safetensors`, `config.json`, `plan.json`, `verified.json`, `unified_processor.json`, `reasoner_processor/` and all other processor files together. The [loader](../../humaniom/serve/loaders/g1_humaniom.py) requires the checkpoint's own `norms/state44_train_only.json` and `norms/action48_train_only.json`.

On the workstation, run [the training receipt check](finetuning.md#model-checkpoints) with `RUN=work_dirs/g1_lerobot` for LeRobot or `RUN=work_dirs/g1` for indexed Household25. Keep `CHECKPOINT` set in the same Bash shell. If you received a separate finished bundle, set `CHECKPOINT` to its absolute directory. The following command checks the final training step and records the local path in a new selection file. Choose a different filename for each release.

```bash
SELECTION="configs/inference/humanoid/g1_checkpoint.local.yaml"
python -m deployment.runtime.checkpoint g1 \
  --checkpoint "${CHECKPOINT:?Set CHECKPOINT to the final G1 policy directory}" --output "$SELECTION"
```

## 4. Observation and Action Formats

### Camera inputs

For this checkpoint, supply synchronized HWC `uint8` RGB images. Sizes below use height × width. Split the side-by-side head stream once. The right eye is reserved for checkpoints that separately request stereo geometry.

| Runtime key | Source key | Raw | Resized content |
| --- | --- | --- | --- |
| `head` | `observation.images.head_left` | 800 × 928 | 300 × 348 |
| `wrist_l` | `observation.images.left_wrist_rgb` | 720 × 1280 | 270 × 480 |
| `wrist_r` | `observation.images.right_wrist_rgb` | 720 × 1280 | 270 × 480 |

The table shows the default **3/8** scale with centered black padding to 320 × 480. The [checkpoint loader](../../humaniom/serve/loaders/g1_humaniom.py) validates the scale, padding, view order and canvas against the training plan and model. The workstation and board use the same validated geometry. Rebuild both packages when changing checkpoints. The reasoner uses left wrist, head, right wrist at 256 × 256. The loader handles this reordering.

### Measured state

`model_state` is a 44-element `float32` vector. The corresponding `model_state_mask` is boolean, with all 44 entries valid for a complete observation. Use current measurements in physical units. All index ranges in this guide are zero-based and inclusive.

| State44 indices | Measurement |
| --- | --- |
| 0–6 / 7–13 | Left / right arm |
| 14–19 / 20–25 | Left / right leg |
| 26–28 | Waist yaw, roll, pitch |
| 29–30 | Root roll, pitch in radians |
| 31 | Euler yaw rate in rad/s, computed from orientation and body angular velocity |
| 32–37 / 38–43 | Left / right Revo2 hand |

Both state and action use the same [joint order](../../humaniom/contracts/unitree_g1_joints.py) within each limb. Joint angles are in radians.

- **Arm** — shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw.
- **Leg** — hip pitch, roll, yaw, knee, ankle pitch, roll.
- **Hand** — thumb proximal, thumb metacarpal, then index, middle, ring and pinky proximal.

The client also sends `state`, a native 34-element body vector. Slots 7 and 15 are zero. The remaining slots hold State44 entries 0–31 in order. Use [`recorded_fields`](../../deployment/robots/unitree_g1/observations.py) to build both vectors from a recorded 92-channel observation or a compact State44. The [conversion](../../humaniom/data/action/unitree_g1_motion.py) computes the yaw rate. Substituting gyroscope Z changes that input.

### Task instructions

Pass the JSON string in the selected task's `prompt` unchanged. The [task sequence](../../configs/inference/humanoid/g1_demo_split.json) uses source tasks 9 (bedding and pillow), 22 (laundry) and 4 (drink from the fridge), in that order. Keep the stage order and wording used in training.

### Pose48 references

Each policy reply contains `actions` of shape `[48, 48]`. Rows are successive 30 Hz references. Columns follow the checkpoint's [Pose48 layout](../../humaniom/contracts/unitree_g1_pose.py), `unitree_g1_mimiclite36_revo2_12`. This name identifies the training representation. The deployed WBC is LogosDeploy v1.3.

| Pose48 indices | Reference |
| --- | --- |
| 0–1 | Root X, Y in metres relative to the chunk's anchor position and yaw |
| 2 | Absolute root height in metres |
| 3–6 | Unit root quaternion WXYZ relative to the anchor yaw |
| 7–12 / 13–18 | Left / right leg |
| 19–21 | Waist yaw, roll, pitch |
| 22–28 / 29–35 | Left / right arm |
| 36–41 / 42–47 | Left / right Revo2 hand |

The motion expert predicts columns 0–21 and the manipulation expert predicts 22–47. The board aligns the body reference to the execution timeline. The WBC tracks columns 0–35 and produces 29 joint targets. The hand path consumes columns 36–47 independently. **Never send a Pose48 row directly to the motors.**

## 5. Deployment Configuration

Stop all earlier controller sessions before switching releases. Each session takes an interface lock and the configured motor ownership lock. Keep the shared motor lock path unchanged across installations. Different releases may use different interface lock names.

### Network and host

The workstation opens SSH to the board with host-key checking and noninteractive authentication. The client connects to the policy through a reverse tunnel on port 14650. Check the board interface (`eth1`), three compressed ROS image topics, `logoscpp` hand transport and interpreter paths against the [split template](../../configs/inference/humanoid/g1_demo_split.json).

On the workstation, replace the SSH alias and absolute board path below. The packager checks the other `split` fields against the template. The example refuses to overwrite an existing local host file.

```bash
python - <<'PY'
import json
from pathlib import Path

profile = json.loads(Path("configs/inference/humanoid/g1_demo_split.json").read_text())
split = dict(profile["split"], ssh="operator@board", root="/path/to/board-release")
target = Path("configs/inference/humanoid/g1_host.json")
with target.open("x") as stream:
    json.dump({"split": split}, stream, indent=2)
    stream.write("\n")
PY
```

### Package and preview the release

In the same shell, set `RELEASE_DIR` to a new absolute path. The packager requires `--config` with the checkpoint selection from [step 3](#3-model-checkpoint). It checks the final Trainer receipt, normalization files and processor before writing the release. The split template contains no checkpoint path.

```bash
RELEASE_DIR="/path/to/g1-release-N"
python -m tools.dev.g1_demo_release --config "$SELECTION" \
  --host-config "configs/inference/humanoid/g1_host.json" --output "$RELEASE_DIR" &&
python -m deployment.robots.unitree_g1.demo_split humaniom \
  --workstation "$RELEASE_DIR/workstation" --print-command
```

The [packager](../../tools/dev/g1_demo_release.py) writes metadata and model identities. It does not copy weights or transfer files.

- Keep `workstation/` and the checkpoint at their original paths. The generated files contain absolute paths.
- Install the **contents** of `board/` under `split.root` on the board, preserving `configs/robot/demo18820_humaniom.yaml`, `contracts/demo18820_humaniom.json` and `bundle.json`.
- Compare the release identities before starting either side. Stop on a mismatch. Keep the previous matching pair available for recovery.

## 6. Offline Verification

### Run the G1 body in MuJoCo

On Linux x86-64, use the [simulation environment and native build](#build-the-g1-native-libraries) from section 2. From the repository root, run this check before configuring SSH or starting a policy server.

```bash
source work_dirs/g1_sim/bin/activate
python -m tools.dev.g1_wbc_assets --include-models &&
python -m tools.dev.g1_wbc_sim
```

The [headless check](../../tools/dev/g1_wbc_sim.py) loads the same two CPU adapters used on the board. Each trial starts from the default joint posture with the feet just above the floor. It samples Pose48 body references at 30 Hz, runs the WBC at 50 Hz with measured simulation feedback and applies torque-limited PD control at 500 Hz. The simulation includes gravity, contacts, joint armature and friction. It uses no cameras, robot SDK, ROS, DDS or network services.

Expect JSON with `hardware_io=false` and three results. These are regression checks for the supplied model and flat floor. They do not set live protections.

| Trial | Acceptance check |
| --- | --- |
| `standing` | Three seconds of Sparse standing, at most 0.10 m horizontal drift and 10° tilt |
| `shoulder` | A 0.5 rad left shoulder pitch reference produces at least 0.25 rad of lift and returns within 0.15 rad of the starting angle |
| `velocity` | One second idle, two seconds of keyboard forward input and two seconds of halt. Advance at least 0.10 m and drift at most 0.08 m in the final second. |

A missing or mismatched file, numerical error, MuJoCo warning, absent floor contact throughout a trial, root height below 0.35 m or root tilt above 60° fails the check. Review contact ticks, torque clipping and joint limit overshoot even on a successful run.

For an EVAL episode, save one continuous, finite 30 Hz `[T,48]` array per NPZ field. Start at zero XY and yaw. Use the execution timeline to align overlapping model replies before saving `trajectory`. Save the aligned recorded labels as `truth`. Run each independently.

```bash
python -m tools.dev.g1_wbc_sim --reference /path/to/episode.npz --key truth
python -m tools.dev.g1_wbc_sim --reference /path/to/episode.npz --key trajectory
```

Inspect `reference.max_xy_error_m` for accumulated horizontal error and `reference.exceeds_task_tilt` for excursions above the configured 40° task angle. A trajectory can stay upright yet miss its target. Review excursions and task-specific tolerances before proceeding. The live route has [automatic tilt recovery disabled](#effective-settings-and-protections). Body tracking alone cannot validate perception, finger control, object interactions, board timing or physical safety.

### Check fixed standing separately

The live route starts with fixed joint targets and uses them again after `l`. These states have no active balancing policy. Run both diagnostics separately on the workstation.

```bash
python -m tools.dev.g1_wbc_sim --check-lock fixed
python -m tools.dev.g1_wbc_sim --check-lock return
```

Each diagnostic uses the [live mode logic](../../deployment/robots/unitree_g1/wbc_velocity.py) with simulated feedback and no task requests. `fixed` holds the initialized target for eight seconds. `return` starts in zero-speed Velocity and requests lock after three seconds. The test keeps the configured 1.2 s settling and 3 s blend. A balance failure exits nonzero and reports `first_balance_failure_s` from the start of the trial.

**Known limitation.** In the flat-floor, unsupported body simulation with MuJoCo 3.14.0, the fixed trial lost balance at 1.34 s and the return trial at 6.46 s. Both failures occurred without task predictions. These trials omit external support, hand loads and physical initialization. Do not proceed to unsupported live operation on the strength of the active-controller checks. Resolve and revalidate the startup and shutdown conditions for your installation first.

### Verify the release

Choose one mode per invocation. `--print-command` previews any of these commands locally without SSH, model startup or motor access.

| Launcher flags after `--workstation "$RELEASE_DIR/workstation"` | What runs |
| --- | --- |
| No additional flags | SSH preflight, board configuration and asset checks, no policy or motor process |
| `--replay "$REPLAY"` | Real workstation inference and a numerical board WBC step on recorded data, no ROS, DDS or motor transport |
| `--execute` | Live control from an interactive terminal. Mutually exclusive with replay. |

Run the non-actuating preflight from the workstation once the board is provisioned.

```bash
python -m deployment.robots.unitree_g1.demo_split humaniom \
  --workstation "$RELEASE_DIR/workstation"
```

### Replay a recorded observation

The [replay reader](../../deployment/robots/unitree_g1/remote.py) expects one NPZ snapshot with numeric arrays and a scalar Unicode prompt. Use a synchronized held-out frame and matching measured feedback. This helper writes the three-view format from a native recorded row, decoded RGB images keyed by runtime name, a prompt from the task sequence and a feedback dictionary.

```python
import numpy as np

from deployment.robots.unitree_g1.observations import recorded_fields
from humaniom.serve.g1_contract import BACKEND, PROFILES


def save_replay(path, row, images, prompt, feedback):
    obs = recorded_fields(row, PROFILES[BACKEND])
    obs.update(prompt=prompt, head=images["head"],
               wrist_l=images["wrist_l"], wrist_r=images["wrist_r"])
    keys = ("joint_pos", "joint_vel", "root_quat_w", "root_ang_vel_b")
    with open(path, "xb") as stream:
        np.savez(stream, **{"obs_" + k: v for k, v in obs.items()},
                 **{"fb_" + k: feedback[k] for k in keys})
```

`row["observation.state"]` supplies the recorded state. The helper writes `obs_state`, `obs_model_state`, `obs_model_state_mask`, `obs_prompt` and the three `obs_` images. The client stamps each request with a fresh board-local `anchor_s`. Never store pickled objects. Checkpoints that require auxiliary stereo input also need the synchronized sensor pair and its frame identity.

| Feedback arrays | Contents |
| --- | --- |
| `fb_joint_pos`, `fb_joint_vel` | 29 positions and velocities in hardware order (legs, waist, arms), rad and rad/s |
| `fb_root_quat_w` | Unit world-frame quaternion, four values WXYZ |
| `fb_root_ang_vel_b` | Three body-frame angular velocities in rad/s |

Place the NPZ under `split.root`. Set `REPLAY` to its **absolute board path**. Preview first and remove `--print-command` to run the recorded check.

```bash
REPLAY="/path/to/board-release/recordings/frame.npz"
python -m deployment.robots.unitree_g1.demo_split humaniom \
  --workstation "$RELEASE_DIR/workstation" --replay "$REPLAY" --print-command
```

After reviewing the preview, repeat the command without `--print-command` to run recorded inference. Keep `--execute` off.

After warmup, replay makes two measured requests. It checks the clock anchor and exact preservation of the first 19 references on the second request. Inspect `REMOTE_CHECK` for `status="pass"`, `request_count=2`, `rtc_prefix_max_abs_error=0`, `hardware_io=false` and `motor_transport_constructed=false`. The board writes JSON and NPZ under `runtime/inference_results/` with `actions` shaped `[2, 48, 48]` and `joint_target` shaped `[29]`. This snapshot check cannot establish real-time performance or stability.

To inspect the last reply, copy the result NPZ to the simulation workstation and run `python -m tools.dev.g1_wbc_sim --reference /path/to/result.npz --key actions`. The two requests use the same observation. Only the final 48-row chunk is simulated. This short check starts from standing and works best with a standing observation.

### Validate the policy and controller

1. Run the entire held-out split with the checkpoint's processor and normalization. Record per-episode prediction starts, masks, valid coverage, physical errors and missing episodes. Exclude padded targets.
2. Simulate standing, recorded body references and predictions with the same WBC and independent feedback trajectories. Include gravity, contacts and actuator limits. Measure drift, falls, tilt, joint limits and jumps between chunks. With recorded images, only the WBC receives simulated feedback.
3. Compare models using the same fixed world camera and scale. Show world trajectories and cumulative turn angles. Keep single-frame samples in coverage reports without inferring motion.
4. Test [real-time replay](../../deployment/robots/unitree_g1/wbc_online.py) separately. Log accepted chunks, rejected replies, exhausted plans and committed prefixes. Exercise stale observations, server exit, reset, stop and ownership transfer. Report predictions, simulation, replay and hardware results separately.

## 7. Real-Robot Deployment

### Effective settings and protections

Compare both generated configurations, the checkpoint, [controller contract](../../configs/inference/humanoid/wbc_contracts/logos_v1_3.json) and live logs with the intended release. Show the effective settings on the operator display, including the inference page if used. Include enabled flags, thresholds, timeouts, trigger and recovery actions, and differences from the previous verified release.

| Supplied setting | Effect on the live path |
| --- | --- |
| Camera age 0.2 s, state age 0.1 s | Reject stale inputs. Missing fresh camera data can pause the policy. |
| Response age 1 s | Discard expired replies. The RTC preview can reject a reply sooner. |
| Configured timeout 5 s | Applies to connection and control requests. The [live RTC client](../../deployment/robots/unitree_g1/launch.py) sets `inference_timeout=None`. There is no 5 s receive deadline for a pending inference. |
| WBC tick lateness 0.06 s | A late live tick reanchors the clock and pauses VLA while retaining the WBC. Resuming requires an explicit operator input. |
| Bridge watchdog 0.1 s | The [bridge](../../deployment/robots/unitree_g1/wbc_bridge.py) latches damping on command or feedback deadline faults. |
| `native_init_blend=true`, initialization 3 s | Blend from measured joints. The 0.35 rad initial joint-delta rejection applies only when this flag is off. |
| `tilt_recovery_enabled=false` | [Live feedback](../../deployment/robots/unitree_g1/wbc_live.py) records tilt. The configured 0.35 rad base limit, 40° task limit and 0.35 rad tracking limit do **not** trigger `TiltViolation` or automatic tilt recovery on this path. |

### Launch and operator controls

Before connecting to the robot, finish the local MuJoCo checks. Once the board is ready, complete preflight and recorded replay. With output disabled, confirm fresh synchronized views, feedback and hand state on the intended board. Verify the actual network interface, joint order and emergency stop with the operator. Resolve mismatches before enabling motor output.

**`--execute` enables robot output.** Review the [fixed-standing limitation](#check-fixed-standing-separately) and verify controller ownership, the selected release and task, cameras, emergency stop, interactive terminal and reset and exit procedures before enabling control. The supplied session has no automatic time limit or episode count. Video recording is off by default.

Preview the exact live command below. Removing `--print-command` starts the live session.

```bash
python -m deployment.robots.unitree_g1.demo_split humaniom \
  --workstation "$RELEASE_DIR/workstation" --execute --print-command
```

Read the [current mode](../../deployment/robots/unitree_g1/wbc_velocity.py) before using a key. The same keys have different effects in velocity and task modes.

| Mode | Operator input |
| --- | --- |
| Locked after initialization | `m` enters velocity mode at zero requested speed. Task keys are ignored. |
| Velocity | `w` / `s` move forward / back, `a` / `d` strafe, ← / → turn, Space clears motion input. The keyboard clears unrefreshed input after 0.25 s, even though `key_timeout_s` is 0.6 s. |
| Velocity or VLA | `m` switches between the two modes. `l` starts the return to locked standing. |
| VLA | `d` or → starts the sequence, switches directly to the next task, then resets after the final task. `a`, ← or `h` resets the current task and pauses. |
| Session | `q` requests exit. |

### Recovery

After an interruption, inspect the mode, logs, timings and effective configuration. A held reference cannot guarantee a stationary body. Resolve the cause before resuming. End the session before restoring a previous matching release on **both** machines. Recheck identities and repeat preview, preflight and replay. If the required artifacts are unavailable, stop recovery. Never switch controllers during live operation or loosen a watchdog to hide timing failures.

## 8. Advanced Configuration

### Real-time chunking (RTC)

The checkpoint was trained with prefixes of 15–25 steps. The [online controller](../../deployment/robots/unitree_g1/wbc_online.py) uses continuous RTC (`rtc_wait=false`). During normal tracking it requests the next prediction as soon as the previous request clears and a newer valid observation is available. It commits 19 references from the existing timeline. The 12-step `replan_steps` interval applies to `replan` mode. The model must preserve the prefix exactly. The board samples the reference at 50 Hz with no additional blending.

For a normal continuous update, response age plus the 80 ms preview must fit within `(19 - 1) / 30` seconds. A reply over 520 ms old can miss the splice even before the 1 s age limit. The controller discards the late suffix, finishes the committed motion and requests fresh observations from the held endpoint. A reset invalidates in-flight replies.

### Inference and image transport

The [G1 policy](../../humaniom/serve/loaders/g1_policy.py) uses two Flash denoising steps, `compiled_sampler_vae_flex` and `current_frame_vae=false`. Preserve this checkpoint's settings when comparing performance.

- With decoded RGB, `board_half_pad` prepares the checkpoint geometry on the board. `fp32_zstd_shuffle` transports the prepared float32 values losslessly.
- With `source_camera_jpeg=true` and a complete negotiated [ROS JPEG bundle](../../deployment/robots/unitree_g1/jpeg_observation.py), the board forwards the original compressed frames. The workstation decodes and applies the same geometry. JPEG source compression is lossy.

Record the active camera path, link load, and cold-start and steady-state latencies separately. Connection warmup uses throwaway actions for the configured prompts and resets the model before measured inference.
