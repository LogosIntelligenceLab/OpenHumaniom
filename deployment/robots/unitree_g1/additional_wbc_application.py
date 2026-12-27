"""Wired or explicit split-host pose48 execution with selected additional WBCs."""

from dataclasses import replace
import json
import os
import sys

from humaniom.config.structured import load_structured_config
from humaniom.serve.g1_contract import BACKEND, PROFILES, STATE_LAYOUT
from humaniom.serve.wbc.g1_wbc_catalog import create_wbc, validate_wbc_assets
from humaniom.serve.wbc.g1_wbc_common import verify_files


def configuration(args):
    from .application import absolute
    config = load_structured_config(absolute(args.config), args.set, strict_overrides=True)
    if config.get('version') != 1 or config.get('kind') != 'g1_additional_wbc':
        raise ValueError('Expected an explicit additional-WBC configuration')
    if args.backend != BACKEND or args.wbc != 'logos_v1_3' or config['wbc']['name'] != args.wbc:
        raise ValueError('Additional WBC route must match its pose48 model configuration')
    from .wbc_timeline import OnlineSettings
    online = OnlineSettings.from_config(config['online'])
    if online.chunk_mode not in {'sequential', 'rtc'} or online.blend_s != 0:
        raise ValueError('Additional WBCs require explicit sequential or RTC scheduling without blending')
    spec = config['models'][args.backend]
    if spec.get('household_humaniom') is not True:
        raise ValueError('G1 requires the humaniom model configuration')
    if bool(spec['rtc_trained']) != (online.chunk_mode == 'rtc') or spec['wbc'] != args.wbc:
        raise ValueError('Unexpected high-level action contract')
    if args.checkpoint:
        spec['checkpoint'] = str(absolute(args.checkpoint))
    from humaniom.contracts.unitree_g1_camera import CAMERAS, model_camera_order
    source_views = tuple(spec.get('source_views', ('observation.images.head_left',)))
    if model_camera_order(list(source_views)) != list(source_views):
        raise ValueError('Select checkpoint camera identities in their model order')
    state_layout = spec.get('state_layout', 'unitree_g1_wbc_34')
    state_dimensions = {'unitree_g1_wbc_34': 34, STATE_LAYOUT: 44}
    if state_layout not in state_dimensions:
        raise ValueError(f'Unsupported G1 measured state layout: {state_layout}')
    PROFILES[args.backend] = replace(PROFILES[args.backend], kind='pose36', horizon=48,
        model_state_dim=state_dimensions[state_layout], hand_dim=12,
        views=tuple(CAMERAS[key][0] for key in source_views),
        source_views=source_views, task_contract=None)
    for key in ('repo', 'assets', 'contract', 'bridge_repo', 'motor_owner_lock', 'python'):
        config['wbc'][key] = str(absolute(config['wbc'][key]))
    if getattr(args, 'client_contract', None):
        from .remote import configure_client
        configure_client(args, config)
    return config


def runtime_environment(spec, gpu):
    """Keep the sourced camera/hand ROS paths across the WBC interpreter change."""
    from .application import client_environment
    environment = client_environment([spec['repo']], gpu)
    environment.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    return environment


def run(args):
    from .application import absolute, ROOT, model_server, native_worker, same_python_environment
    config = configuration(args)
    if args.mode == '_camera':
        from .ros_camera import camera_worker
        return camera_worker(args)
    if args.mode == '_hands':
        from .revo2_bridge import worker
        return worker(args)
    if args.mode in {'server', '_server'}:
        return model_server(args, config)
    if args.mode == '_native':
        return native_worker(args, config)
    if args.mode not in {'check', 'launch'}:
        raise ValueError('Additional WBCs support check and launch modes')
    if args.execute and args.mode != 'launch':
        raise ValueError('Only an explicit launch owns robot output')
    python = absolute(config['wbc']['python'])
    if not same_python_environment(python):
        environment = runtime_environment(config['wbc'], args.gpu)
        os.chdir(ROOT)
        os.execve(str(python), [str(python), '-B', '-m', 'deployment', *sys.argv[1:]], environment)
    receipt = validate_wbc_assets(args.wbc, config['wbc'])
    if 'velocity' in config:
        verify_files(absolute(config['velocity']['assets']), receipt['velocity']['files'])
    from .wbc_live import live, preflight
    if args.mode == 'check':
        _, _, result = preflight(args, config)
        codec = create_wbc(args.wbc, config['wbc'])
        result.update(wbc=args.wbc, source_revision=receipt['source']['revision'],
            reference_steps=list(codec.reference_steps), input_action_layout='pose48',
            wbc_body_joints=29, model_precision='float32', hardware_io=False)
    else:
        result = live(args, config, codec_factory=lambda: create_wbc(args.wbc, config['wbc']))
    if args.report:
        report = absolute(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        if report.exists():
            raise FileExistsError(report)
        report.write_text(json.dumps(result, indent=2) + '\n')
    print('G1_ADDITIONAL_WBC_RESULT ' + json.dumps(result), flush=True)
