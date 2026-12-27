"""Numeric WBC plugins; all robot transports remain in deployment/."""

import importlib

from .g1_wbc_common import verify_files, verify_source


WBC_PLUGINS = {
    'logos_v1_3': ('g1_logos_sparse', 'LogosSparseWbc', 'logos_v1_3'),
}


def validate_wbc_assets(name, spec):
    if name not in WBC_PLUGINS:
        raise ValueError(f'Unknown WBC: {name}')
    receipt = verify_source(spec['repo'], spec['contract'])
    verify_files(spec['assets'], receipt['model']['files'])
    return receipt


def create_wbc(name, spec):
    validate_wbc_assets(name, spec)
    module, class_name, variant = WBC_PLUGINS[name]
    implementation = getattr(importlib.import_module('.' + module, __package__), class_name)
    return implementation(spec['repo'], spec['assets'], variant=variant, provider=spec.get('provider', 'cpu'))
