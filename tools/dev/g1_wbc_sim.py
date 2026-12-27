"""Headless G1 body qualification with the two deployed LogosDeploy controllers."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from deployment.robots.unitree_g1.logos_imports import install
from deployment.robots.unitree_g1.wbc_live import LiveSettings
from deployment.robots.unitree_g1.wbc_timeline import OnlineSettings, RTCReferenceTimeline
from deployment.robots.unitree_g1.wbc_velocity import KeyboardVelocity, VelocityMode, VelocitySettings
from humaniom.data.action.unitree_g1_pose import sample_poses
from humaniom.serve.wbc.g1_logos_native import NativeVelocity
from humaniom.serve.wbc.g1_wbc_catalog import create_wbc
from humaniom.serve.wbc.g1_wbc_common import verify_files
from tools.dev import g1_demo_release as release


def body(repo, names):
    install(repo)
    from sim2real.config.robots.g1 import G1_CFG

    spec = mj.MjSpec.from_file(str(G1_CFG.mjcf_path))
    spec.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, .1])
    for name in names:
        joint = spec.joint(name)
        joint.armature = G1_CFG.joint_armature[name]
        joint.frictionloss = G1_CFG.joint_frictionloss[name]
        limit = G1_CFG.joint_effort_limit[name]
        motor = spec.add_actuator(name=name, target=name)
        motor.trntype = mj.mjtTrn.mjTRN_JOINT
        motor.gear[0] = 1
        motor.forcelimited = motor.ctrllimited = True
        motor.forcerange[:] = motor.ctrlrange[:] = [-limit, limit]
    model = spec.compile()
    model.opt.timestep = .002
    if ((model.nq, model.nv, model.nu) != (36, 35, 29) or model.opt.gravity[2] >= 0
            or tuple(model.joint(i + 1).name for i in range(29)) != names
            or not np.array_equal(model.actuator_trnid[:, 0], np.arange(1, 30))):
        raise ValueError("Expected the free-base G1 with motors in hardware order")
    return model


def initial_state(model, default):
    data = mj.MjData(model)
    data.qpos[7:] = default
    mj.mj_forward(model, data)
    floor = model.geom("floor").id
    feet = [i for i in range(model.ngeom) if model.geom_contype[i]
            and "ankle_roll" in model.body(model.geom_bodyid[i]).name]
    gap = min(mj.mj_geomDistance(model, data, floor, i, 1., None) for i in feet)
    data.qpos[2] += .006 - gap
    mj.mj_forward(model, data)
    return data


def simulate(model, default, ticks, control):
    data = initial_state(model, default)
    trace = []
    clips = contacts = 0
    floor = model.geom("floor").id
    low, high = model.actuator_ctrlrange.T
    for k in range(ticks):
        cmd = control(k, dict(joint_pos=data.qpos[7:], joint_vel=data.qvel[6:],
                              root_quat_w=data.qpos[3:7], root_ang_vel_b=data.qvel[3:6]))
        for _ in range(10):
            torque = cmd["kp"] * (cmd["joint_target"] - data.qpos[7:]) - cmd["kd"] * data.qvel[6:]
            if not np.isfinite(torque).all():
                raise ValueError(f"Nonfinite torque at tick {k}")
            clips += int(np.any((torque < low) | (torque > high)))
            data.ctrl[:] = np.clip(torque, low, high)
            mj.mj_step(model, data)
        contacts += int(any(floor in contact.geom for contact in data.contact))
        trace.append(data.qpos.copy())
    q = np.stack(trace)
    if (not np.isfinite(q).all() or not np.isfinite(data.qvel).all()
            or abs(data.time - ticks / 50) > 1e-6 or any(w.number for w in data.warning)):
        raise RuntimeError("Invalid MuJoCo state, warning or unexpected time reset")
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * np.sum(q[:, 4:6] ** 2, axis=1), -1, 1)))
    lo, hi = model.jnt_range[1:].T
    stats = dict(ticks=ticks, contact_ticks=contacts, torque_clipped_substeps=clips,
                 min_height_m=float(q[:, 2].min()), max_tilt_deg=float(tilt.max()),
                 joint_limit_overshoot_rad=float(max(0, (lo - q[:, 7:]).max(), (q[:, 7:] - hi).max())))
    failed = np.flatnonzero((q[:, 2] < .35) | (tilt > 60))
    if len(failed):
        stats["first_balance_failure_s"] = (int(failed[0]) + 1) / 50
    if not contacts or len(failed):
        raise RuntimeError(f"Ground contact or balance check failed: {stats}")
    return q, stats


def track(model, sparse, poses):
    sparse.reset()
    ticks = (len(poses) * 50 + 29) // 30
    offsets = np.asarray(sparse.reference_steps)
    times = np.arange(offsets.min(), ticks + offsets.max()) / 50
    source = np.arange(len(poses)) / 30
    refs = sample_poses(poses[:, :36], source, times.clip(0, source[-1]))

    def control(k, feedback):
        window = refs[k + offsets - offsets.min()]
        return sparse.step(window, timestamp_s=k / 50, **feedback)

    q, stats = simulate(model, sparse.default, ticks, control)
    target = refs[np.arange(ticks) - offsets.min()]
    stats["max_xy_error_m"] = float(np.linalg.norm(q[:, :2] - target[:, :2], axis=1).max())
    return q, stats


def velocity_trial(model, sparse, timeline, live, velocity, keyboard, lock):
    # No task requests are issued in these modes. Only the timeline needs to settle.
    controller = SimpleNamespace(codec=sparse, timeline=timeline, pause=timeline.settle)
    mode = VelocityMode(controller, live, velocity, keyboard)

    def control(k, feedback):
        event = None
        if k == 0 and lock != "fixed":
            event = "mode"
        elif lock == "return" and k == 150:
            event = "lock"
        elif lock is None:
            event = "forward" if 50 <= k < 150 else "halt"
        cmd = mode.step(k / 50, feedback, None, feedback_stamp_s=k / 50, event=event)
        return {"kp": sparse.kps, "kd": sparse.kds, **cmd}

    q, stats = simulate(model, sparse.default, 400 if lock else 250, control)
    if lock:
        if mode.mode != "locked":
            raise RuntimeError("Fixed standing was not reached")
        return stats
    stats["forward_m"] = float(q[149, 0] - q[49, 0])
    stats["last_second_m"] = float(np.linalg.norm(q[-1, :2] - q[199, :2]))
    if stats["forward_m"] < .1 or stats["last_second_m"] > .08:
        raise RuntimeError(f"Velocity advance or halt failed: {stats}")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    trial = parser.add_mutually_exclusive_group()
    trial.add_argument("--reference", type=Path, help="NPZ with a continuous 30 Hz Pose48 trajectory")
    trial.add_argument("--check-lock", choices=("fixed", "return"),
                       help="Isolate unsupported fixed standing or the transition back from velocity")
    parser.add_argument("--key", default="trajectory", help="NPZ field, or actions for split replay")
    args = parser.parse_args()
    _, cfg = release.render(release.read(release.PROFILE), release.ROOT)
    spec = cfg["wbc"]
    receipt = release.check_logos(spec)
    settings = VelocitySettings.from_config(cfg["velocity"])
    assets = release.ROOT / settings.assets
    verify_files(assets, receipt["velocity"]["files"])
    sparse = create_wbc(spec["name"], spec)
    velocity = NativeVelocity(spec["repo"], assets)
    model = body(spec["repo"], sparse.names)
    timeline = RTCReferenceTimeline(sparse.default, 12, 0., OnlineSettings.from_config(cfg["online"]),
                                    np.zeros(12, np.float32))
    standing = np.tile(timeline.standing, (90, 1))
    _, stand = track(model, sparse, standing)
    if stand["max_xy_error_m"] > .1 or stand["max_tilt_deg"] > 10:
        raise RuntimeError(f"Standing check failed: {stand}")
    # A constant output could pass standing. Request a smooth left-arm lift and return.
    lift = np.tile(timeline.standing, (120, 1))
    shoulder = 7 + sparse.names.index("left_shoulder_pitch_joint")
    lift[30:91, shoulder] -= .5 * np.sin(np.linspace(0, np.pi, 61)) ** 2
    q, arm = track(model, sparse, lift)
    arm["lift_rad"] = float(q[49, shoulder] - q[99, shoulder])
    arm["return_error_rad"] = float(abs(q[-1, shoulder] - q[49, shoulder]))
    if arm["lift_rad"] < .25 or arm["return_error_rad"] > .15:
        raise RuntimeError(f"Sparse shoulder tracking failed: {arm}")
    trial_stats = velocity_trial(model, sparse, timeline, LiveSettings.from_config(cfg["live"]),
                                 velocity, KeyboardVelocity(settings, velocity.config), args.check_lock)
    result = dict(hardware_io=False, standing=stand, shoulder=arm)
    result[args.check_lock or "velocity"] = trial_stats
    if args.reference:
        with np.load(args.reference, allow_pickle=False) as data:
            poses = data[args.key]
        if args.key == "actions" and poses.ndim == 3 and poses.shape[1:] == (48, 48):
            # Replay requests share one observation. They are not consecutive chunks.
            poses = poses[-1]
        if (poses.ndim != 2 or poses.shape[1] != 48 or len(poses) < 2
                or not np.isfinite(poses).all()):
            raise ValueError("Expected finite [T,48] at 30 Hz with at least two rows")
        _, stats = track(model, sparse, poses)
        stats["exceeds_task_tilt"] = stats["max_tilt_deg"] > np.degrees(cfg["live"]["max_task_tilt_rad"]).item()
        result["reference"] = stats
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
