"""Load the LogosDeploy G1 runtime without importing other robot registries."""

import importlib
from importlib.machinery import ModuleSpec
from pathlib import Path
import sys
from types import ModuleType

from humaniom.serve.wbc.g1_wbc_common import verify_source


def python_root(repo):
    """Resolve the fixed v1.3 source for the G1 Python runtime."""
    repo = Path(repo).resolve()
    verify_source(repo)
    return repo / 'src/wbc/python'


def install(repo):
    """Expose only the verified G1 and base modules to the live process."""
    repo = python_root(repo)
    directory = repo / 'sim2real/config/robots'
    if not (directory / 'g1.py').is_file():
        raise FileNotFoundError(directory / 'g1.py')
    name = 'sim2real.config.robots'
    if name in sys.modules:
        if getattr(sys.modules[name], '_g1_registry_root', None) == str(repo):
            return
        raise RuntimeError('Install G1-only imports before importing the robot registry')
    sys.path.insert(0, str(repo))
    parent = importlib.import_module('sim2real.config')
    package = ModuleType(name)
    package.__path__ = [str(directory)]
    package.__package__ = name
    package.__file__ = str(directory / '__init__.py')
    package.__spec__ = ModuleSpec(name, loader=None, is_package=True)
    package._g1_registry_root = str(repo)

    def get_robot_cfg(robot_name):
        if str(robot_name).strip().lower() != 'g1':
            raise ValueError('This isolated runtime supports only the G1 robot')
        return importlib.import_module(name + '.g1').G1_CFG

    def attribute(key):
        if key == 'G1_CFG':
            return get_robot_cfg('g1')
        if key == 'RobotCfg':
            return importlib.import_module(name + '.base').RobotCfg
        raise AttributeError(key)

    package.get_robot_cfg = get_robot_cfg
    package.__getattr__ = attribute
    sys.modules[name] = package
    parent.robots = package
