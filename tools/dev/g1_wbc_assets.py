"""Verify humaniom LogosDeploy v1.3 and optionally install its pinned WBC model files."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

from humaniom.contracts.artifacts import artifact_digest
from humaniom.serve.wbc.g1_wbc_common import verify_files
from tools.dev import g1_demo_release as release


def install(root, destination, files, source_root=None):
    """Publish only exact manifest files, preserving existing matching payloads."""
    relative=Path(destination)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Asset destinations must be repository-relative')
    target=root/relative
    if source_root is None:
        verify_files(target,files)
        return
    source=source_root/relative
    verify_files(source,files)
    if target.exists() and not target.resolve().is_relative_to(root.resolve()):
        # Existing shared immutable packages may be verified, never overwritten.
        verify_files(target,files)
        return
    for name,expected in files.items():
        rel=Path(name)
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Invalid manifest member')
        dst=target/rel
        if dst.exists():
            if artifact_digest(dst)!=expected:
                raise ValueError('Existing asset differs; preserve it for review: '+str(dst))
            continue
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.parent.resolve().is_relative_to(root.resolve()):
            raise ValueError('Asset parent escapes the selected repository')
        with tempfile.NamedTemporaryFile(dir=dst.parent,prefix='.g1-asset-',delete=False) as stream:
            temporary=Path(stream.name)
            with (source/rel).open('rb') as incoming:
                shutil.copyfileobj(incoming,stream,8*1024*1024)
        try:
            if artifact_digest(temporary)!=expected:
                raise ValueError('Asset changed during installation')
            shutil.copymode(source/rel,temporary)
            os.replace(temporary,dst)
        finally:
            temporary.unlink(missing_ok=True)
    verify_files(target,files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, help='Source checkout containing the same relative model directory.')
    parser.add_argument('--include-models', action='store_true', help='Also verify WBC models, copying missing files only with --source-root.')
    args = parser.parse_args(argv)
    if args.source_root is not None and not args.include_models:
        parser.error('--source-root requires --include-models.')

    _, cfg = release.render(release.read(release.PROFILE), release.ROOT)
    wbc = cfg['wbc']
    receipt = release.check_logos(wbc)
    if args.include_models:
        relative = Path(wbc['assets']).relative_to(release.ROOT)
        install(release.ROOT, relative, receipt['model']['files'], args.source_root)
        install(release.ROOT, cfg['velocity']['assets'], receipt['velocity']['files'], args.source_root)
    print(json.dumps(dict(verified=[wbc['name']], models=args.include_models, hardware_io=False)))


if __name__ == '__main__':
    main()
