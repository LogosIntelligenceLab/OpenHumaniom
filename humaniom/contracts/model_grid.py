"""Dependency-light model grid contract consumed by data planning."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields
from typing import Any, Mapping


@dataclass(frozen=True)
class ModelGridContract:
    """Describe raw-video to model-token geometry without exposing family config."""

    schema_version: int
    family: str
    variant: str
    spatial_downsample: int | None
    temporal_downsample: int | None
    patch_size_t: int | None
    patch_size_h: int | None
    patch_size_w: int | None
    height_multiple: int | None
    width_multiple: int | None
    raw_frame_rule: str
    dynamic_spatial: bool | None

    @property
    def status(self) -> str:
        return (
            "resolved"
            if self.height_multiple and self.width_multiple
            else "unresolved"
        )

    @property
    def digest(self) -> str:
        encoded = json.dumps(
            self._identity_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        return "blake2s:" + hashlib.blake2s(encoded).hexdigest()

    def _identity_payload(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "family": self.family,
            "variant": self.variant,
            "spatial_downsample": self.spatial_downsample,
            "temporal_downsample": self.temporal_downsample,
            "patch_size_t": self.patch_size_t,
            "patch_size_h": self.patch_size_h,
            "patch_size_w": self.patch_size_w,
            "height_multiple": self.height_multiple,
            "width_multiple": self.width_multiple,
            "raw_frame_rule": self.raw_frame_rule,
            "dynamic_spatial": self.dynamic_spatial,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self._identity_payload(), "digest": self.digest, "status": self.status}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ModelGridContract":
        names = {field.name for field in fields(cls)}
        missing = names.difference(value)
        if missing:
            raise ValueError(f"Missing model grid fields: {sorted(missing)}")
        grid = cls(**{name: value[name] for name in names})
        if type(grid.schema_version) is not int or grid.schema_version != 1:
            raise ValueError("Unsupported model grid schema_version")
        for name in ("family", "variant", "raw_frame_rule"):
            if not isinstance(value[name], str):
                raise ValueError(f"Invalid model grid {name}")
        for name in ("spatial_downsample", "temporal_downsample", "patch_size_t",
                     "patch_size_h", "patch_size_w", "height_multiple", "width_multiple"):
            size = value[name]
            if size is not None and (type(size) is not int or size <= 0):
                raise ValueError(f"Invalid model grid {name}")
        if grid.dynamic_spatial is not None and not isinstance(grid.dynamic_spatial, bool):
            raise ValueError("Invalid model grid dynamic_spatial")
        if value.get("digest") != grid.digest:
            raise ValueError("Model grid digest mismatch")
        if value.get("status") != grid.status:
            raise ValueError("Model grid status mismatch")
        return grid


__all__ = ["ModelGridContract"]
