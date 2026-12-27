"""Structured training configuration for tools and tests."""

from humaniom.training.config.training import (
    default_run_name,
    derive_batch,
    load_config,
    normalize_config,
    resolved_config_digest,
    validate_config,
    validate_expected_topology,
)
from humaniom.training.config.projection import (
    TrainingProjection,
    build_training_projection,
    instantiate_training_arguments,
)


__all__ = [
    "TrainingProjection",
    "build_training_projection",
    "default_run_name",
    "derive_batch",
    "instantiate_training_arguments",
    "load_config",
    "normalize_config",
    "resolved_config_digest",
    "validate_config",
    "validate_expected_topology",
]
