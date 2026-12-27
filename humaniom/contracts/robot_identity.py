from __future__ import annotations

# These names identify the current task inputs.
HUMANIOM_ROBOTS = {
    "G1": "unitree_g1",
    "ACone": "arx_ac_one_dual_arm_lift_platform-soft_parallel_gripper",
    "Sharpa": "dual_ur5e-sharpa_wave",
}
_ROBOT_NAMES = (*HUMANIOM_ROBOTS.values(), "ur_sharpa", "unitree_g1_dex3")
_CANONICAL_LOWER_TO_NAME = {name.lower(): name for name in _ROBOT_NAMES}


def single_robot_identity(config: dict) -> str | None:
    """Read a single policy identity without guessing from an embedding shape."""
    generator = config.get("generator_config", config)
    name = generator.get("robot_identity")
    if name is None and not generator.get("robot_embed_enabled") and config.get("robot_identity") is None:
        return None
    if (not isinstance(name, str) or not name or name.strip() != name
            or generator.get("robot_embed_enabled") is not True
            or config.get("robot_identity", name) != name):
        raise ValueError("Invalid single robot identity")
    return name


def supports_robot(config: dict, expected: str) -> bool:
    return single_robot_identity(config) == expected


def is_known_robot_name(name: str | None) -> bool:
    return _resolve_known_robot_name(name) is not None


def require_robot_embedding_name(name: str) -> str:
    """Validate an explicit model identity independently of the reader identity."""
    canonical = _resolve_known_robot_name(name)
    if canonical is None:
        raise ValueError(f"Unregistered robot_embedding_name: {name!r}")
    return canonical


def _norm(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _resolve_known_robot_name(value: str | None) -> str | None:
    return _CANONICAL_LOWER_TO_NAME.get((_norm(value) or "").lower())


def canonicalize_identity(
    raw_robot_name: str | None = None,
    tag: str | None = None,
    repo_id: str | None = None,
    source_yaml: str | None = None,
    source_type: str | None = None,
) -> str | None:
    """Resolve explicit identities without guessing from source paths or prefixes."""
    raw = _norm(raw_robot_name)
    if raw is not None:
        return _resolve_known_robot_name(raw) or raw
    for candidate in (tag, repo_id, source_type):
        known = _resolve_known_robot_name(candidate)
        if known is not None:
            return known
    return _norm(tag) or _norm(source_type) or _norm(repo_id)


def format_unknown_robot_error(
    *,
    raw_robot_name: str | None,
    canonical_name: str | None,
    tag: str | None = None,
    repo_id: str | None = None,
    source_yaml: str | None = None,
    source_type: str | None = None,
) -> str:
    return (
        "Unknown robot identity encountered. "
        f"raw_robot_name={raw_robot_name!r}, canonical_name={canonical_name!r}, "
        f"tag={tag!r}, repo_id={repo_id!r}, source_yaml={source_yaml!r}, source_type={source_type!r}"
    )
