from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from humaniom.contracts.action import HAND_JOINT_ACTION_LAYOUT, HAND_JOINT_STATE_DIM
from humaniom.contracts.human_motion import STATE_DIM
from humaniom.contracts.video_action import STATE_ANCHOR_CURRENT, normalize_state_anchor, parse_bool
from humaniom.data.action.humaniom_extension import insert_hand_joint_slots


def state_for_action_layout(canonical: dict[str, Any], action_layout: str) -> dict[str, Any]:
    """Project an observed State before normalization, retaining its source binding."""
    if action_layout != HAND_JOINT_ACTION_LAYOUT:
        return canonical
    values = torch.as_tensor(canonical["values"], dtype=torch.float32)
    mask = torch.as_tensor(canonical["dim_mask"], dtype=torch.bool, device=values.device)
    layout = canonical.get("layout")
    if values.ndim not in (1, 2) or mask.shape != values.shape or not layout:
        raise ValueError("Hand joint State requires a layout and matching State values and masks")
    if values.shape[-1] == HAND_JOINT_STATE_DIM:
        return canonical
    if values.shape[-1] != STATE_DIM:
        raise ValueError(f"Expected {STATE_DIM}D source State for hand joint expansion, got {values.shape[-1]}")
    return {
        **canonical,
        "values": insert_hand_joint_slots(values),
        "dim_mask": insert_hand_joint_slots(mask),
        "layout": f"{layout}_hand_joints_{HAND_JOINT_STATE_DIM}",
    }


def load_state_norm(path: str | None) -> dict | None:
    if not path:
        return None
    norm_path = Path(str(path))
    if not norm_path.exists():
        raise FileNotFoundError(f"State norm file not found: {norm_path}")
    return json.loads(norm_path.read_text(encoding="utf-8"))


def state_input_keys_from_config(config: Any) -> list[str]:
    keys = list(getattr(config, "state_input_keys", None) or [])
    if keys:
        return keys
    if parse_bool(getattr(config, "use_state_input", False)):
        return list(getattr(config, "select_state_keys", None) or [])
    return []


def resolve_item_state_keys(item: dict[str, Any], state_input_keys: list[str]) -> list[str]:
    return [key for key in state_input_keys if key in item]


def _state_stat_from_norm(state_norm: dict | None, *, robot_name: str | None = None,
                          repo_id: str | None = None, source_yaml: str | None = None) -> dict | None:
    if not state_norm:
        return None
    from humaniom.data.action.norm_groups import scoped_robot_statistics

    scoped = scoped_robot_statistics(state_norm, robot_name=robot_name, source_yaml=source_yaml)
    if scoped is not None:
        return scoped[1]
    by_robot = state_norm.get("by_robot")
    if isinstance(by_robot, dict):
        if robot_name and isinstance(by_robot.get(str(robot_name)), dict):
            return by_robot[str(robot_name)]
    by_dataset = state_norm.get("by_dataset")
    if isinstance(by_dataset, dict) and repo_id and isinstance(by_dataset.get(str(repo_id)), dict):
        return by_dataset[str(repo_id)]
    stat = state_norm.get("state", state_norm)
    return stat if isinstance(stat, dict) else None


def normalize_state_tensor(
    state: torch.Tensor,
    state_dim_mask: torch.Tensor,
    state_norm: dict | None,
    *,
    robot_name: str | None = None,
    repo_id: str | None = None,
    source_yaml: str | None = None,
) -> torch.Tensor:
    stat = _state_stat_from_norm(state_norm, robot_name=robot_name, repo_id=repo_id, source_yaml=source_yaml)
    if not stat:
        return state
    mean = stat.get("mean")
    std = stat.get("std")
    if mean is None or std is None:
        return state
    mean_t = torch.as_tensor(mean, dtype=state.dtype, device=state.device).reshape(-1)
    std_t = torch.as_tensor(std, dtype=state.dtype, device=state.device).reshape(-1).clamp_min(1e-6)
    dim = int(state.shape[-1])
    if int(mean_t.numel()) < dim:
        mean_t = torch.cat([mean_t, torch.zeros(dim - int(mean_t.numel()), dtype=state.dtype, device=state.device)], dim=0)
    if int(std_t.numel()) < dim:
        std_t = torch.cat([std_t, torch.ones(dim - int(std_t.numel()), dtype=state.dtype, device=state.device)], dim=0)
    mean_t = mean_t[:dim]
    std_t = std_t[:dim]
    out = (state - mean_t) / std_t
    return out * state_dim_mask.to(dtype=out.dtype)


def build_state_tensors(
    item: dict[str, Any],
    *,
    state_input_keys: list[str],
    max_state_dim: int,
    state_horizon: int = 1,
    state_anchor: str = STATE_ANCHOR_CURRENT,
    state_norm: dict | None = None,
    require_state: bool = False,
) -> dict[str, torch.Tensor]:
    if int(state_horizon) != 1:
        raise ValueError("state_horizon > 1 is not supported yet.")
    max_state_dim = int(max_state_dim)
    if max_state_dim <= 0:
        raise ValueError(f"max_state_dim must be positive, got {max_state_dim}")

    configured_keys = list(state_input_keys or [])
    present_keys = resolve_item_state_keys(item, configured_keys)
    missing_keys = [key for key in configured_keys if key not in present_keys]
    if missing_keys:
        if require_state:
            raise KeyError(f"State input required but missing keys: {missing_keys}; present keys={present_keys}")
        return {
            "state": torch.zeros((1, max_state_dim), dtype=torch.float32),
            "state_dim_mask": torch.zeros((1, max_state_dim), dtype=torch.bool),
            "state_token_mask": torch.zeros((1,), dtype=torch.bool),
            "has_state": torch.tensor(False, dtype=torch.bool),
        }
    if not present_keys:
        if require_state:
            raise KeyError(f"State input required but none of keys exist: {state_input_keys}")
        return {
            "state": torch.zeros((1, max_state_dim), dtype=torch.float32),
            "state_dim_mask": torch.zeros((1, max_state_dim), dtype=torch.bool),
            "state_token_mask": torch.zeros((1,), dtype=torch.bool),
            "has_state": torch.tensor(False, dtype=torch.bool),
        }

    state_anchor = normalize_state_anchor(state_anchor)

    canonical = item.get("_canonical_state")
    if canonical is not None:
        raw = torch.as_tensor(canonical["values"], dtype=torch.float32)
        mask = torch.as_tensor(canonical["dim_mask"], dtype=torch.bool)
        if raw.ndim != 1 or mask.shape != raw.shape or not canonical.get("layout"):
            raise ValueError("Canonical state requires a layout and matching one-dimensional values/mask")
        if raw.numel() > max_state_dim:
            raise ValueError(f"Canonical state dimension {raw.numel()} exceeds capacity {max_state_dim}")
        if not bool(torch.isfinite(raw[mask]).all()):
            raise ValueError("Canonical state has non-finite active values")
        if state_norm:
            stat = _state_stat_from_norm(state_norm, robot_name=item.get("robot_name"), repo_id=item.get("repo_id"),
                                         source_yaml=item.get('_norm_source_yaml'))
            metadata = state_norm.get("meta", {})
            binding = canonical.get("source_binding")
            if binding:
                if not any(isinstance(entry, dict) and all(entry.get(key) == value for key, value in binding.items())
                           for entry in metadata.get("source_metadata", metadata).values()):
                    raise ValueError("[state_norm_contract] Canonical state norm source binding does not match the source calibration")
            if not stat or any(len(stat.get(key, [])) != raw.numel() for key in ("mean", "std")):
                raise ValueError("[state_norm_contract] Canonical state norm dimension must match the source state layout")
            layouts = metadata.get("canonical_state_layout_counts", {})
            layout = canonical['layout']
            extension = (binding or {}).get('native_hand_joint_action') or {}
            # Both saved names describe the same explicitly bound humaniom slot projection.
            if (layout.endswith('_humaniom_hand_joints_358')
                    and extension.get('layout') == HAND_JOINT_ACTION_LAYOUT):
                archive_layout = layout.removesuffix('_humaniom_hand_joints_358') + '_hand_joints_358'
            else:
                archive_layout = layout
            if layouts and layout not in layouts and archive_layout not in layouts:
                raise ValueError("[state_norm_contract] Canonical state norm layout does not match the source state layout")
        state = torch.zeros(max_state_dim, dtype=torch.float32)
        state_dim_mask = torch.zeros(max_state_dim, dtype=torch.bool)
        state[:raw.numel()] = raw.masked_fill(~mask, 0)
        state_dim_mask[:mask.numel()] = mask
        state = normalize_state_tensor(
            state, state_dim_mask, state_norm,
            robot_name=item.get("robot_name"), repo_id=item.get("repo_id"),
            source_yaml=item.get('_norm_source_yaml'),
        ).masked_fill(~state_dim_mask, 0)
        return {
            "state": state.unsqueeze(0), "state_dim_mask": state_dim_mask.unsqueeze(0),
            "state_token_mask": torch.tensor([bool(mask.any())]),
            "has_state": torch.tensor(bool(mask.any())),
        }

    parts: list[torch.Tensor] = []
    for key in present_keys:
        value = item[key]
        if not torch.is_tensor(value):
            value = torch.as_tensor(value)
        value = value.detach().to(dtype=torch.float32)
        if value.ndim >= 2:
            # Temporal chunks in the LeRobot adapters are forward-aligned from
            # the current observation.  The first row is the current state; the
            # later rows can be future states used only to derive actions.
            value = value[0]
        parts.append(value.reshape(-1))

    raw = torch.cat(parts, dim=-1) if parts else torch.zeros((0,), dtype=torch.float32)
    state = torch.zeros((max_state_dim,), dtype=torch.float32)
    dim = min(int(raw.numel()), max_state_dim)
    if dim > 0:
        state[:dim] = raw[:dim]
    state_dim_mask = torch.zeros((max_state_dim,), dtype=torch.bool)
    state_dim_mask[:dim] = True
    state = normalize_state_tensor(
        state,
        state_dim_mask,
        state_norm,
        robot_name=item.get("robot_name"),
        source_yaml=item.get('_norm_source_yaml'),
        repo_id=item.get("repo_id"),
    )
    return {
        "state": state.unsqueeze(0),
        "state_dim_mask": state_dim_mask.unsqueeze(0),
        "state_token_mask": torch.ones((1,), dtype=torch.bool),
        "has_state": torch.tensor(True, dtype=torch.bool),
    }
