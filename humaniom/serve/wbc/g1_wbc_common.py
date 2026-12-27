"""Verify G1 body controller assets before loading them."""

import hashlib
import json
from pathlib import Path

from humaniom.contracts.artifacts import artifact_digest


REVISION = '754692f6232b16554af2e6567c9b1a097ee0e424'
CONTRACT = Path(__file__).resolve().parents[3] / 'configs/inference/humanoid/wbc_contracts/logos_v1_3.json'
SOURCE_SHA256 = '341a991f5bd01a8e37bed475334d7d9f15fb43be8da27beadccd1a8b8c4f7a56'


def verify_source(repo, contract=CONTRACT):
    """Check the bundled v1.3 source independently of the enclosing Git checkout."""
    receipt = json.loads(Path(contract).read_bytes())
    source = receipt['source']
    digest = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    if (receipt['wbc'] != 'logos_v1_3' or receipt['robot'] != 'unitree_g1_body29'
            or source['revision'] != REVISION or digest != SOURCE_SHA256):
        raise ValueError('Expected the pinned LogosDeploy v1.3 G1 source manifest')
    repo = Path(repo).resolve()
    files = source['files']
    verify_files(repo, files)
    # An extra module or header can shadow a verified import or include.
    for path in (repo / 'src').rglob('*'):
        relative = path.relative_to(repo).as_posix()
        if path.is_symlink() or (path.is_file() and relative not in files
                                and not (path.parent.name == '__pycache__' and path.suffix == '.pyc')):
            raise ValueError(f'Unexpected LogosDeploy source entry: {relative}')
    return receipt


def verify_files(root, files):
    """Require exact identities before executing public policy code or weights."""
    root = Path(root).resolve()
    for relative, expected in files.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f'Missing or out-of-root WBC asset: {relative}')
        if artifact_digest(path) != expected:
            raise ValueError(f'WBC asset identity mismatch: {relative}')
