"""Family-provided specification for generic portable checkpoint packaging."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping


@dataclass(frozen=True)
class PortablePackageSpec:
    """Complete model-family inputs required by the generic code packager."""

    family: str
    variant: str
    model_type: str
    source_builder: Callable[[], dict[str, str]]
    original_modules: tuple[Path, ...]
    config_module: str
    config_class: str
    model_module: str
    model_class: str
    processor_module: str
    processor_class: str
    required_artifacts: tuple[str, ...]
    checkpoint_required_artifacts: tuple[str, ...] = ()
    checkpoint_any_of_artifacts: tuple[tuple[str, ...], ...] = ()
    config_overrides: Mapping[str, object] = field(default_factory=dict)
    processor_profile: str = "video_action_v1"
    inference_api: str = "generate_actions"
    prepare_config: Callable[[Path, dict], tuple[str, ...]] | None = None


__all__ = ["PortablePackageSpec"]
