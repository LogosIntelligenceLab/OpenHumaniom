"""Expand G1 humaniom launch arguments without opening hardware."""

from pathlib import Path


def launch_arguments(route, host, gpu, root, execute=False, *, record_video=None):
    """Build launch arguments without loading policies, SDKs or transports."""
    root = Path(root)
    if "split_config" in route:
        raise ValueError("Unexpected split_config override in humaniom release")
    selected = host["split"]
    robot = Path(selected["root"])
    arguments = ['launch', route['backend'], '--wbc', route['wbc'],
        '--config', str(root / route['config']), '--gpu', str(gpu),
        '--port', str(route['ports']['split']), '--nic', selected['nic'],
        '--camera-source', 'ros', '--head-layout', route['head_layout'],
        '--image-topic', selected['image_topic'], '--hand-transport', selected['hand_transport'],
        '--camera-python', str(root / selected['camera_python']),
        '--video-dir', str(root / 'runs/inference/unitree_g1/videos' / route['id'])]
    if record_video is not None:
        arguments.append('--record-video' if record_video else '--no-video')
    for name in ('left_wrist_topic', 'right_wrist_topic'):
        if selected.get(name):
            arguments += ['--' + name.replace('_', '-'), selected[name]]
    if route.get('body_only'):
        arguments.append('--body-only')
    if route.get('native_init_blend'):
        arguments.append('--native-init-blend')
    arguments += ['--robot-ssh', selected['ssh'], '--robot-root', str(robot),
        '--robot-python', selected['python'],
        '--robot-config', str(robot / 'configs/robot' / (route['id'] + '.yaml')),
        '--robot-contract', str(robot / 'contracts' / (route['id'] + '.json'))]
    if execute:
        arguments.append('--execute')
    return arguments
