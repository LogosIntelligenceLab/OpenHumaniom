"""Launch a G1 demo via the standard split terminal, or run non-actuating checks."""
import argparse
import json
import os
from pathlib import Path
import shlex
from deployment.robots.unitree_g1.routes import launch_arguments
from deployment.robots.unitree_g1.operator_console import TEXT
from humaniom.serve.g1_contract import BACKEND

ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(path.read_bytes())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('key', choices=['humaniom'])
    parser.add_argument('--workstation', type=Path, required=True, help='Workstation directory from the split release')
    parser.add_argument('--print-command', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--replay', type=Path, metavar='BOARD_NPZ',
                      help='Absolute path to a recording under the robot deployment root')
    parser.add_argument('--record-video', action='store_true')
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args(argv)
    base = args.workstation.resolve()
    host = read(base / 'host.json')
    route = read(base / 'routes.json')[args.key]
    if route['backend'] != BACKEND:
        raise ValueError('Incompatible G1 backend. Rebuild the workstation and board release together.')
    if route['id'] != 'demo18820_humaniom' or route['wbc'] != 'logos_v1_3':
        raise ValueError('Expected the G1 humaniom LogosDeploy v1.3 route')
    cfg = read(ROOT / route['config'])
    spec = cfg['models'][route['backend']]
    if not spec.get('household_humaniom') or spec['checkpoint'] != route['checkpoint']:
        raise ValueError('Expected the pinned G1 humaniom model')
    live = cfg['live']
    argv = launch_arguments(route, host, args.gpu, ROOT, args.execute,
                            record_video=args.record_video if args.execute else None)
    seq = cfg['task_sequence']
    if args.replay:
        argv[0] = 'remote-replay'
        from deployment.robots.unitree_g1.remote import replay_input

        source = replay_input(host['split']['root'], args.replay)
        argv.extend(['--input', str(source), '--requests', '2'])
    py = str(ROOT/'.venv/bin/python')
    command = [py, '-B', '-m', 'deployment', 'g1', *argv]
    label = ' → '.join(f"#{t['source_number']} {t['label']}" for t in seq['tasks'])
    if args.execute:
        display = [py, '-B', '-m', 'deployment.runtime.terminal_log', '--no-persist']
        command = [*display, '--', *command]
    if args.print_command:
        print(shlex.join(command))
        return
    print(f"{args.key} | {label} | {spec['checkpoint']}", flush=True)
    print(f"split {host['split']['ssh']} | GPU {args.gpu} | {route['wbc']} {cfg['wbc']['provider']} "
          f"mode={cfg['wbc'].get('control_mode','-')} | steps={spec['denoise_steps']} | "
          f"{cfg['online']['chunk_mode']} P{cfg['online']['rtc_prefix_steps']} | 30 Hz -> 50 Hz | "
          f"watchdog={live['bridge_watchdog_s']}s | tick={cfg['online']['max_tick_lateness_s']}s", flush=True)
    if args.execute:
        print('LIVE | manual session, no time limit | ' + ('record' if args.record_video else 'no video'), flush=True)
        print(TEXT['launch'].format(label=label, steps=spec['denoise_steps'],
                                    prefix=cfg['online']['rtc_prefix_steps']), flush=True)
    os.environ['TORCHINDUCTOR_COALESCE_TILING_ANALYSIS'] = '0'
    os.chdir(ROOT)
    os.execv(py, command)


if __name__ == '__main__':
    main()
