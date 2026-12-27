"""Explicit workstation VLA and robot-local WBC ownership over an SSH tunnel."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

from humaniom.contracts.artifacts import artifact_digest


def identity(backend, checkpoint, profile, config, *, digest_cache=None):
    """Bind the client's layout to actual server weights and checkpoint artifacts."""
    root = Path(checkpoint).resolve()
    spec = config['models'][backend]
    weights = sorted(root.glob('*.safetensors'))
    if not weights:
        raise ValueError('Remote G1 requires explicit native safetensors weights')
    from humaniom.contracts.artifacts import robot_checkpoint_files
    from humaniom.serve.g1_contract import BACKEND, PROFILES
    from humaniom.serve.loaders.g1_humaniom import contract

    if backend != BACKEND or profile != PROFILES[BACKEND] or spec.get('household_humaniom') is not True:
        raise ValueError("Expected the G1 Humaniom deployment profile")
    _, _, _, geometry = contract(root, spec)
    required = [name for name in robot_checkpoint_files(root, 'G1', published=True)
                if root / name not in weights]

    def read_digest(path):
        key = str(path.resolve())
        if digest_cache is None:
            return artifact_digest(path)
        if key not in digest_cache:
            digest_cache[key] = artifact_digest(path)
        return digest_cache[key]

    value = dict(schema='g1_remote_client_identity_v1', backend=backend,
        checkpoint=str(root), profile=json.loads(json.dumps(asdict(profile))),
        prompt=config['prompt'], wbc=spec['wbc'],
        denoise_steps=spec['denoise_steps'], rtc_trained=spec['rtc_trained'],
        weights={str(p.relative_to(root)): read_digest(p) for p in weights},
        artifacts={name: read_digest(root / name) for name in required})
    if config.get('task_sequence') is not None:
        value['task_sequence'] = config['task_sequence']
    if 'control_mode' in config.get('wbc', {}):
        value['wbc_control_mode'] = config['wbc']['control_mode']
    prefix_steps = config.get('online', {}).get('rtc_prefix_steps', 0)
    if prefix_steps:
        value['rtc_prefix_steps'] = prefix_steps
        value['rtc_schedule'] = config['online']['chunk_mode']
        if config['online'].get('rtc_wait', False):
            value['rtc_wait'] = True
        if config['online'].get('rtc_execution_steps') is not None:
            value['rtc_execution_steps'] = config['online']['rtc_execution_steps']
    if config.get('image_transport') == 'board_half_pad':
        if geometry is None:
            raise ValueError('Board half-pad requires checkpoint-native image geometry')
        value['image_transport'] = dict(preprocessing='board_half_pad', image_geometry=geometry,
            keep_sensor_pair=(root / 'stereo_geometry_runtime.json').exists())
        if config.get('image_wire_encoding') is not None:
            value['image_transport']['wire_encoding'] = config['image_wire_encoding']
    value['identity_sha256'] = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    return value


def read_contract(args):
    """A client contract contains metadata only; it never supplies model weights."""
    value = json.loads(Path(args.client_contract).read_text())
    expected = value.get('identity_sha256')
    unhashed = {key: item for key, item in value.items() if key != 'identity_sha256'}
    actual = hashlib.sha256(json.dumps(unhashed, sort_keys=True).encode()).hexdigest()
    if (value.get('schema') != 'g1_remote_client_identity_v1'
            or value.get('backend') != args.backend or expected != actual):
        raise ValueError('Remote client contract identity is invalid')
    if value['wbc'] != args.wbc:
        raise ValueError('Client contract belongs to another WBC')
    return value


def configure_client(args, config):
    from humaniom.serve.g1_contract import PROFILES

    value = read_contract(args)
    profile = PROFILES[args.backend]
    if value['profile'] != json.loads(json.dumps(asdict(profile))) or config['prompt'] != value['prompt']:
        raise ValueError('Robot configuration and remote model contract differ')
    if config.get('wbc', {}).get('control_mode') != value.get('wbc_control_mode'):
        raise ValueError('Robot and server WBC control modes differ')
    if config.get('task_sequence') != value.get('task_sequence'):
        raise ValueError('Robot and server task sequences differ')
    if config.get('online', {}).get('rtc_wait', False) != value.get('rtc_wait', False):
        raise ValueError('Robot and server RTC wait schedules differ')
    if config.get('online', {}).get('rtc_execution_steps') != value.get('rtc_execution_steps'):
        raise ValueError('Robot and server RTC execution windows differ')
    if (config.get('image_transport') == 'board_half_pad') != ('image_transport' in value):
        raise ValueError('Robot and server image preprocessing locations differ')
    if config.get('image_wire_encoding') != value.get('image_transport', {}).get('wire_encoding'):
        raise ValueError('Robot and server lossless image wire encodings differ')
    return config


def selected_checkpoint(args, spec):
    """Only the explicit external-client path may omit local VLA weights."""
    if getattr(args, 'client_contract', None):
        return Path(read_contract(args)['checkpoint'])
    from .application import resolve_checkpoint

    return resolve_checkpoint(spec)


@contextmanager
def external_policy(args, config, timeout):
    """Compare actual server identity before the caller may construct motor IO."""
    from deployment.model_server.native_service import NativeClient

    expected = read_contract(args)
    options = {}
    compression = 'deflate'
    if 'image_transport' in expected:
        from functools import partial
        from humaniom.serve.g1_images import board_half_observation
        transport = expected['image_transport']
        options['prepare_observation'] = partial(board_half_observation,
            geometry=transport['image_geometry'], keep_sensor_pair=transport['keep_sensor_pair'])
        options['image_encoding'] = transport.get('wire_encoding')
        # The board/workstation link is faster without ARM deflate for FP32 pixels.
        compression = None
    with ExitStack() as stack:
        image_executor = None
        if options.get('image_encoding') == 'fp32_zstd_shuffle' and len(transport['image_geometry']['cameras']) == 3:
            # One request worker plus at most two image workers. The control tick stays separate.
            image_executor = stack.enter_context(ThreadPoolExecutor(max_workers=2, thread_name_prefix='g1-image'))
        client = stack.enter_context(NativeClient(
            '127.0.0.1', args.port, timeout=timeout, compression=compression,
            image_executor=image_executor, **options))
        if client.metadata.get('identity') != expected:
            raise ValueError('Remote VLA identity differs from the pinned robot client contract')
        if 'prepare_observation' in options:
            capability = client.metadata.get('geometry_input') or {}
            use_jpeg = (transport['keep_sensor_pair']
                        and capability.get('sensor_pair_encoding') == 'source_jpeg_rgb_sha256_v1')
            client.prepare_observation = partial(board_half_observation,
                geometry=transport['image_geometry'], keep_sensor_pair=transport['keep_sensor_pair'],
                source_jpeg=use_jpeg, image_executor=image_executor)
            args.source_camera_jpeg = (getattr(args, 'camera_source', None) == 'ros'
                                       and client.metadata.get('source_camera_jpeg_v1') is True)
            if args.source_camera_jpeg:
                from .jpeg_observation import prepare_request
                client.prepare_observation = partial(prepare_request, fallback=client.prepare_observation,
                    geometry=transport['image_geometry'])
            import numpy as np
            from humaniom.contracts.unitree_g1_camera import CAMERAS
            # Cold tensor imports can hold the GIL even on the request worker.
            # Exercise the pinned pixel path before the caller constructs motor IO.
            started = time.monotonic()
            client.prepare_observation({CAMERAS[camera['source_key']][0]:
                np.zeros((*camera['source_hw'], 3), dtype=np.uint8)
                for camera in transport['image_geometry']['cameras']})
            print('G1_BOARD_IMAGE_WARMUP ' + json.dumps(dict(
                seconds=time.monotonic()-started, hardware_io=False,
                compression=compression, source_stereo_jpeg=use_jpeg)), flush=True)
            sequence = config.get('task_sequence')
            prompts = ([task['prompt'] for task in sequence['tasks']] if sequence is not None else
                       [expected['prompt']])
            if (config.get('operator_task') or sequence is not None
                    or transport['keep_sensor_pair'] and capability.get('mode') == 'points'):
                from humaniom.serve.g1_contract import PROFILES, warmup_observation
                # CUDA/stereo setup in the serving connection must finish before motor IO.
                # Reset the model RNG afterward; no warmup action reaches a controller.
                original_timeout = client.inference_timeout
                started = time.monotonic()
                prefix_steps = expected.get('rtc_prefix_steps') or 0
                requests = 0
                try:
                    client.inference_timeout = None
                    for prompt in dict.fromkeys(prompts):
                        warm = warmup_observation(PROFILES[args.backend], prompt,
                            image_geometry=transport['image_geometry'])
                        if transport['keep_sensor_pair'] and capability.get('mode') == 'points':
                            warm['head_right'] = np.zeros((*capability['sensor_hw'], 3), dtype=np.uint8)
                            warm['geometry_frame_ids'] = {'left': 'connection-warmup', 'right': 'connection-warmup'}
                        warm_response = client.submit(warm).result()
                        requests += 1
                        if prefix_steps:
                            client.submit(warm, {'prefix': np.asarray(
                                warm_response['actions'])[:prefix_steps].copy()}).result()
                            requests += 1
                    client.reset()
                finally:
                    client.inference_timeout = original_timeout
                client.timing_samples.clear()
                client.capture_latencies.clear()
                print('G1_MODEL_CONNECTION_WARMUP ' + json.dumps(dict(
                    seconds=time.monotonic()-started, hardware_io=False,
                    discarded_actions=True, model_rng_reset=True,
                    requests=requests, tasks=len(set(prompts)), rtc_prefix_steps=prefix_steps)), flush=True)
        yield client


def robot_command(args, execute=False):
    """Quote one fixed robot-side CLI; every control tick remains on the robot."""
    if not args.robot_root or not args.robot_config or not args.robot_contract:
        raise ValueError('Select robot root, configuration and client contract explicitly')
    root = Path(args.robot_root)
    if not root.is_absolute() or '..' in root.parts:
        raise ValueError('Robot root must be an explicit absolute directory')
    for path in (Path(args.robot_config), Path(args.robot_contract)):
        if not path.is_absolute() or not path.is_relative_to(root):
            raise ValueError('Robot configuration and contract must stay inside the deployment root')
    python = root / args.robot_python
    if '..' in python.parts or not python.is_relative_to(root):
        raise ValueError('Robot Python must stay inside the deployment root')
    if not args.nic or args.head_layout not in {'left', 'stereo-left', 'stereo'}:
        raise ValueError('Select the robot interface and actual head layout explicitly')
    command = [str(python), '-B', '-m', 'deployment', 'g1', 'launch',
        args.backend, '--wbc', args.wbc, '--config', args.robot_config,
        '--client-contract', args.robot_contract, '--port', str(args.port),
        '--nic', args.nic, '--camera-source', args.camera_source,
        '--camera-python', str(python),
        '--head-layout', args.head_layout, '--image-topic', args.image_topic,
        '--hand-transport', args.hand_transport, '--video-dir', str(root / 'videos' / args.backend)]
    for name in ('left_wrist_topic', 'right_wrist_topic'):
        topic = getattr(args, name, None)
        if topic:
            command += ['--' + name.replace('_', '-'), topic]
    if getattr(args, 'body_only', False):
        command.append('--body-only')
    if getattr(args, 'native_init_blend', False):
        command.append('--native-init-blend')
    command.append('--no-video' if args.no_video else '--record-video')
    if args.seconds is not None:
        command += ['--seconds', str(args.seconds)]
    if args.episodes is not None:
        command += ['--episodes', str(args.episodes)]
    if execute:
        command.append('--execute')
    # Source camera and hand settings only in the remote shell.
    setup = root / 'runtime' / 'camera_environment.sh'
    shell = 'set -e; cd ' + shlex.quote(str(root)) + '; '
    shell += 'if [ -f ' + shlex.quote(str(setup)) + ' ]; then . ' + shlex.quote(str(setup)) + '; fi; '
    shell += 'exec ' + shlex.join(command)
    return shell


def ssh_command(args, execute=False):
    if not args.robot_ssh or args.robot_ssh.startswith('-') or any(c.isspace() for c in args.robot_ssh):
        raise ValueError('Select a single reviewed SSH host alias')
    command = ['ssh', '-tt' if execute else '-T', '-o', 'BatchMode=yes',
        '-o', 'StrictHostKeyChecking=yes', '-o', 'ExitOnForwardFailure=yes',
        '-o', 'ServerAliveInterval=2', '-o', 'ServerAliveCountMax=2']
    if execute:
        command += ['-R', f'127.0.0.1:{args.port}:127.0.0.1:{args.port}']
    return command + [args.robot_ssh, robot_command(args, execute)]


def launch(args):
    """Preflight remotely first, then own only our VLA child and SSH connection."""
    if args.mode not in {'launch', 'remote-replay'} or args.client_contract:
        raise ValueError('Robot SSH orchestration requires workstation launch or remote-replay')
    from .additional_wbc_application import configuration
    config = configuration(args)
    if args.mode == 'remote-replay':
        return replay(args, config)
    preflight = subprocess.run(ssh_command(args), check=False)
    if preflight.returncode:
        raise RuntimeError('Robot preflight rejected startup; no VLA or motor process was started')
    if not args.execute:
        print('REMOTE_PREFLIGHT_ONLY: VLA remains on workstation; WBC stays on robot; no motors started.', flush=True)
        return
    if not sys.stdin.isatty():
        raise RuntimeError('Remote --execute requires an interactive operator terminal')
    from .launch import owned_model_process
    with owned_model_process(args, config):
        # The robot client performs the exact model-identity handshake before motor IO.
        result = subprocess.run(ssh_command(args, execute=True), check=False)
        if result.returncode:
            raise RuntimeError('Robot-side session exited with status ' + str(result.returncode))


def replay_input(root, path):
    source = Path(path)
    if '..' in source.parts or not source.is_absolute() or not source.is_relative_to(root):
        raise ValueError('Recorded robot input must stay inside the deployment root')
    return source


def replay_command(args):
    """Build recorded inference only; never create ROS, DDS or motor transports."""
    if args.execute:
        raise ValueError('remote-replay never accepts --execute')
    if not args.input or not 1 <= args.requests <= 100:
        raise ValueError('remote-replay needs recorded robot input and 1-100 requests')
    # Reuse path/SSH validation; the resulting live command is never executed.
    command = ssh_command(args, execute=False)
    root = Path(args.robot_root)
    source = replay_input(root, args.input)
    report = root / 'runtime/inference_results' / (args.backend + '-' + str(time.time_ns()) + '.json')
    remote = [str(root / args.robot_python), '-B', '-m', 'deployment', 'g1', 'remote-check',
              args.backend, '--wbc', args.wbc, '--config', args.robot_config,
              '--client-contract', args.robot_contract, '--input', str(source),
              '--report', str(report), '--port', str(args.port),
              '--requests', str(args.requests), '--timeout', str(args.timeout)]
    shell = 'cd ' + shlex.quote(str(root)) + ' && exec ' + shlex.join(remote)
    return command[:-2] + ['-R', f'127.0.0.1:{args.port}:127.0.0.1:{args.port}', args.robot_ssh, shell]


def replay(args, config):
    """Own the GPU VLA and a robot-side numerical WBC client for recorded input."""
    command = replay_command(args)
    if args.report and Path(args.report).exists():
        raise FileExistsError(args.report)
    from .launch import owned_model_process
    print('REMOTE_REPLAY_START: real model inference; recorded val input; no ROS/DDS/motor IO.', flush=True)
    with owned_model_process(args, config):
        result = subprocess.run(command, check=False, capture_output=True, text=True,
                                timeout=args.requests * (args.timeout + 30) + 180)
        print(result.stdout, end='', flush=True)
        if result.returncode:
            raise RuntimeError('Recorded remote inference failed: ' + result.stderr[-4000:])
        reports = [line[len('REMOTE_CHECK '):] for line in result.stdout.splitlines()
                   if line.startswith('REMOTE_CHECK ')]
        if len(reports) != 1:
            raise ValueError('Robot did not return exactly one inference report')
        report = json.loads(reports[0])
        if report.get('status') != 'pass' or report.get('motor_transport_constructed') is not False:
            raise ValueError('Invalid recorded inference result')
        report.update(workstation_device=args.device, robot_host=args.robot_ssh,
                      inference_mode='recorded_val_vla_and_native_wbc_no_actuation')
        if args.report:
            path = Path(args.report); path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x') as stream:
                json.dump(report, stream, indent=2)
    print('REMOTE_REPLAY_COMPLETE: model and SSH children stopped; no motor commands sent.', flush=True)
    return report


def probe(args):
    """Receive real VLA outputs and evaluate a WBC without any motor transport."""
    if args.execute or not args.client_contract or not args.input or not args.report:
        raise ValueError('remote-check requires input/contract/report and never accepts --execute')
    if not 1 <= args.requests <= 100:
        raise ValueError('remote-check requires 1-100 requests')
    path = Path(args.report)
    array_path = path.with_suffix('.npz')
    if path.exists() or array_path.exists():
        raise FileExistsError(path)
    import numpy as np
    from humaniom.serve.g1_contract import PROFILES
    from .application import absolute
    from humaniom.config.structured import load_structured_config

    value = read_contract(args)
    config = load_structured_config(absolute(args.config), args.set, strict_overrides=True)
    configure_client(args, config)
    profile = PROFILES[args.backend]
    with np.load(args.input, allow_pickle=False) as data:
        observation = {key[4:]: data[key].copy() for key in data.files if key.startswith('obs_')}
        observation['prompt'] = str(observation['prompt'])
        feedback = {key[3:]: data[key].copy() for key in data.files if key.startswith('fb_')}
    durations, outputs, prefix_errors = [], [], []
    prefix_steps = value.get('rtc_prefix_steps', 0)
    prefix = None
    with external_policy(args, config, args.timeout) as client:
        for _ in range(args.requests):
            observation['anchor_s'] = time.monotonic()
            started = time.monotonic()
            context = {'prefix': prefix.copy()} if prefix is not None else None
            reply = client.submit(observation, context).result(timeout=args.timeout + 1)
            actions = profile.validate(reply['actions'])
            if prefix is not None:
                if not np.array_equal(actions[:prefix_steps], prefix):
                    raise ValueError('Remote model changed the committed physical prefix')
                prefix_errors.append(float(np.max(np.abs(actions[:prefix_steps] - prefix))))
            if prefix_steps:
                prefix = actions[:prefix_steps].copy()
            if reply['anchor_s'] != observation['anchor_s']:
                raise ValueError('Server changed the robot-local observation clock anchor')
            durations.append(time.monotonic() - started)
            outputs.append(actions.copy())
            client.reset()
    target = offline_target(args, actions, feedback, profile)
    report = dict(status='pass', hardware_io=False, motor_transport_constructed=False,
        backend=args.backend, wbc=args.wbc, identity_sha256=value['identity_sha256'],
        action_shape=list(actions.shape), target_shape=list(np.asarray(target).shape),
        request_count=len(durations), inference_roundtrip_s=durations, reset_ack_verified=True,
        output_npz=str(array_path), report_path=str(path),
        feedback='recorded_val_with_explicit_offline_history_bootstrap',
        lossless_transport_compression=('none' if 'image_transport' in value else 'websocket_deflate'),
        realtime_qualified=False,
        rtc_prefix_steps=prefix_steps, rtc_request_count=len(prefix_errors),
        rtc_prefix_max_abs_error=max(prefix_errors) if prefix_errors else None)
    path.parent.mkdir(parents=True, exist_ok=True)
    with array_path.open('xb') as stream:
        np.savez_compressed(stream, actions=np.stack(outputs), joint_target=target)
    with path.open('x') as stream:
        stream.write(json.dumps(report, indent=2) + '\n')
    print('REMOTE_CHECK ' + json.dumps(report), flush=True)


def offline_target(args, actions, feedback, profile):
    """Numerical native WBC evaluation, with no SDK, bridge or motor imports."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    actions = profile.validate(actions)
    from .additional_wbc_application import configuration
    from humaniom.serve.wbc.g1_wbc_catalog import create_wbc
    from humaniom.data.action.unitree_g1_pose import world_reference, sample_poses
    config = configuration(args)
    codec = create_wbc(args.wbc, config['wbc'])
    yaw = Rotation.from_quat(feedback['root_quat_w'][[1, 2, 3, 0]]).as_euler('xyz')[2]
    reference = world_reference(actions, np.zeros(2), yaw)
    window = sample_poses(reference[:, :36], np.arange(len(actions)) / 30,
                          np.maximum(0, np.asarray(codec.reference_steps) / 50))
    target = codec.step(window, timestamp_s=0., **feedback)['joint_target']
    if np.asarray(target).shape != (29,) or not np.isfinite(target).all():
        raise ValueError('Native WBC returned invalid targets')
    return target
