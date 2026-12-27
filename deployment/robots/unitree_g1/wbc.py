"""G1 humaniom whole-body controller selection."""

from importlib import import_module

from humaniom.serve.wbc.g1_wbc_catalog import WBC_PLUGINS


WBC_APPLICATIONS = {name: ".additional_wbc_application" for name in WBC_PLUGINS}


def dispatch_wbc(args):
    module = WBC_APPLICATIONS[args.wbc]
    from humaniom.serve.g1_contract import PROFILES
    profiles = PROFILES.copy()
    try:
        import_module(module, package=__package__).run(args)
    finally:
        PROFILES.clear()
        PROFILES.update(profiles)
    return True
