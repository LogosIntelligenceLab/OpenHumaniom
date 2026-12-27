"""Strict tensor access for LTX video-action warm-start migrations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import torch

from humaniom.models.families.ltx.checkpointing.projection_reset import (
    PROJECTION_CONFIG_FIELDS,
)


_INDEX_NAMES = (
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)

_STRUCTURAL_CONFIG_FIELDS = (
    "vla_model_variant",
    "ltx_variant",
    "latent_channels",
    "transformer_in_channels",
    "transformer_out_channels",
    "transformer_num_layers",
    "transformer_num_attention_heads",
    "transformer_attention_head_dim",
    "transformer_cross_attention_dim",
    "transformer_caption_channels",
    "transformer_patch_size",
    "transformer_patch_size_t",
    "use_view_embedding",
    "concat_view_embedding",
    "view_embedding_dim",
    "max_view_embeddings",
    "use_cross_view_attention",
    "cross_view_attention_layers",
    "action_dim",
    "action_hidden_size",
    "action_num_heads",
    "action_num_layers",
    "action_mlp_ratio",
    "action_pos_emb_max_t",
    "dataset_specific_mlp_enabled",
    "state_input_enabled",
    "state_conditioning_mode",
    "rope_mode",
    "state_dim",
    "state_horizon",
    "robot_embed_enabled",
    "future_video_num_frames",
    "video_fps",
)


def load_checkpoint_tensors(
    checkpoint_path: str | Path,
    *,
    prefixes: Iterable[str],
) -> dict[str, torch.Tensor]:
    """Load selected HF checkpoint tensors without constructing a source model."""

    root = Path(checkpoint_path)
    normalized_prefixes = tuple(str(prefix) for prefix in prefixes)
    if not normalized_prefixes:
        raise ValueError("LTX warm-start tensor prefixes must not be empty")

    def selected(name: str) -> bool:
        return str(name).startswith(normalized_prefixes)

    safetensors_path = root / "model.safetensors"
    if safetensors_path.is_file():
        return _load_safetensors_file(safetensors_path, selected=selected)

    bin_path = root / "pytorch_model.bin"
    if bin_path.is_file():
        return _load_bin_file(bin_path, selected=selected)

    for index_name in _INDEX_NAMES:
        index_path = root / index_name
        if not index_path.is_file():
            continue
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Invalid LTX warm-start checkpoint index {index_path}: {exc}"
            ) from exc
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError(
                f"LTX warm-start checkpoint index has no weight_map: {index_path}"
            )
        selected_names = {
            str(name): str(filename)
            for name, filename in weight_map.items()
            if selected(str(name))
        }
        tensors: dict[str, torch.Tensor] = {}
        for filename in sorted(set(selected_names.values())):
            shard_path = root / filename
            if not shard_path.is_file():
                raise FileNotFoundError(
                    f"LTX warm-start checkpoint shard is missing: {shard_path}"
                )
            shard_selected = lambda name, current=filename: (
                selected_names.get(str(name)) == current
            )
            if shard_path.suffix == ".safetensors":
                tensors.update(
                    _load_safetensors_file(
                        shard_path,
                        selected=shard_selected,
                    )
                )
            else:
                tensors.update(
                    _load_bin_file(
                        shard_path,
                        selected=shard_selected,
                    )
                )
        missing = sorted(set(selected_names) - set(tensors))
        if missing:
            raise ValueError(
                "LTX warm-start checkpoint index references tensors that "
                f"could not be loaded: {missing}"
            )
        return tensors

    raise FileNotFoundError(
        "LTX warm-start checkpoint contains no supported HF weight file: "
        f"{root}"
    )


def _load_safetensors_file(path: Path, *, selected) -> dict[str, torch.Tensor]:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError(
            f"Reading LTX safetensors checkpoint requires safetensors: {path}"
        ) from exc
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            return {
                str(name): handle.get_tensor(name)
                for name in handle.keys()
                if selected(str(name))
            }
    except Exception as exc:
        raise ValueError(
            f"Could not read LTX warm-start safetensors file {path}: {exc}"
        ) from exc


def _load_bin_file(path: Path, *, selected) -> dict[str, torch.Tensor]:
    try:
        try:
            payload = torch.load(
                str(path),
                map_location="cpu",
                weights_only=True,
            )
        except TypeError:
            payload = torch.load(str(path), map_location="cpu")
    except Exception as exc:
        raise ValueError(
            f"Could not read LTX warm-start PyTorch weights {path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError(
            f"LTX warm-start PyTorch weights must be a state dict: {path}"
        )
    state_dict = payload.get("state_dict", payload)
    if not isinstance(state_dict, dict):
        raise ValueError(
            f"LTX warm-start checkpoint state_dict is invalid: {path}"
        )
    return {
        str(name): value
        for name, value in state_dict.items()
        if selected(str(name)) and isinstance(value, torch.Tensor)
    }


def _validate_structural_config(
    checkpoint_config: Any,
    target_config: Any,
    *,
    reset_projections: bool = False,
) -> None:
    conflicts = []
    for field in _STRUCTURAL_CONFIG_FIELDS:
        if field == "state_conditioning_mode" and not (
            checkpoint_config.state_input_enabled or target_config.state_input_enabled
        ):
            continue
        if reset_projections and field in PROJECTION_CONFIG_FIELDS:
            continue
        source_value = getattr(checkpoint_config, field, None)
        target_value = getattr(target_config, field, None)
        if source_value != target_value:
            conflicts.append(
                f"{field}: checkpoint={source_value!r}, target={target_value!r}"
            )
    if conflicts:
        raise ValueError(
            "LTX warm-start requires the same structural model contract; "
            + "; ".join(conflicts)
        )


__all__ = [
    "load_checkpoint_tensors",
]
