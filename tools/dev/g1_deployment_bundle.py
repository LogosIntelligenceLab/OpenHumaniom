"""Generate metadata-only robot configurations from the canonical G1 catalog.

No robot connection or hardware library is opened. Model weights stay on the
server. The output directory contains the files to sync with the robot.
"""

import copy
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace


def configured_route(route):
    if route["wbc"] != "logos_v1_3" or route["id"] != "demo18820_humaniom":
        raise ValueError("Expected the G1 humaniom LogosDeploy v1.3 route")
    args = SimpleNamespace(backend=route["backend"], wbc=route["wbc"], config=route["config"],
                           set=[], task=None, checkpoint=None, client_contract=None)
    from deployment.robots.unitree_g1.additional_wbc_application import configuration
    return configuration(args)


def client_config(config, root, robot_root, backend, overrides):
    """Flatten includes and relocate client-owned paths; preserve model metadata."""
    result = copy.deepcopy(config)
    def relocated(value):
        value = Path(value)
        if value.is_absolute():
            value = value.relative_to(root)
        if '..' in value.parts:
            raise ValueError('Deployment paths must stay in the selected repository')
        return str(robot_root / value)
    for key in ('repo', 'assets', 'mjcf', 'python', 'contract', 'bridge_repo', 'motor_owner_lock'):
        if key in result.get('wbc', {}):
            result['wbc'][key] = relocated(result['wbc'][key])
    if 'velocity' in result:
        result['velocity']['assets'] = relocated(result['velocity']['assets'])
    # Only the server model process uses these paths. Client identity retains
    # the server's immutable checkpoint location and native model profile.
    for spec in result['models'].values():
        spec['python'] = str(robot_root / '.venv/bin/python')
        spec['repo'] = str(robot_root)
        spec['source_paths'] = []
    for dotted, value in overrides.items():
        parts = dotted.split('.')
        node = result
        for part in parts[:-1]:
            node = node[part]
        if parts[-1] not in node:
            raise ValueError('Unknown deployment override: ' + dotted)
        node[parts[-1]] = value
    return result


def prepare(catalog, robot_root, output, overrides=None):
    from deployment.robots.unitree_g1.application import ROOT, resolve_checkpoint
    from deployment.robots.unitree_g1.remote import identity
    from humaniom.serve.g1_contract import PROFILES
    if output.exists():
        raise FileExistsError(output)
    if not robot_root.is_absolute() or '..' in robot_root.parts:
        raise ValueError('Choose an absolute robot deployment root')
    output.mkdir(parents=True)
    originals = copy.deepcopy(PROFILES)
    cache, records = {}, []
    try:
        for route in catalog['routes']:
            PROFILES.clear(); PROFILES.update(copy.deepcopy(originals))
            config = configured_route(route)
            profile = PROFILES[route['backend']]
            spec = config['models'][route['backend']]
            checkpoint = resolve_checkpoint(spec)
            if checkpoint != (ROOT / route['checkpoint']).resolve():
                raise ValueError('Catalog and selected checkpoint differ: ' + route['id'])
            contract = identity(route['backend'], checkpoint, profile, config, digest_cache=cache)
            client = client_config(config, ROOT, robot_root, route['backend'],
                (overrides or {}).get(route['wbc'], {}))
            # This check runs before any bundle is eligible for deployment.
            if client['prompt'] != contract['prompt']:
                raise ValueError('Client/server task text differs')
            for relative, value in [('configs/robot/'+route['id']+'.yaml', client),
                                    ('contracts/'+route['id']+'.json', contract)]:
                target = output / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(value, indent=2)+'\n')
            records.append(dict(route=route['id'], wbc=route['wbc'], profile=asdict(profile),
                prompt=config['prompt'], checkpoint=str(checkpoint), identity=contract['identity_sha256']))
    finally:
        PROFILES.clear(); PROFILES.update(originals)
    report = dict(schema='g1_robot_bundle_metadata_v1', hardware_io=False, routes=records,
        robot_root=str(robot_root), weight_files_copied=False, hashed_files=len(cache))
    (output/'bundle.json').write_text(json.dumps(report, indent=2)+'\n')
    return report
