"""Ordered lazy registry for LeRobot source plugins."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from typing import TYPE_CHECKING, Any

from humaniom.contracts import unitree_g1_pose
from humaniom.data.config.source import LeRobotSourceConfig, validate_source_metadata
from humaniom.data.sources.lerobot.plugin import LeRobotSourcePlugin

if TYPE_CHECKING:
    from humaniom.data.sources.lerobot.context import SourceBuildContext
else:
    SourceBuildContext = Any


Matcher = Callable[[LeRobotSourceConfig], bool]


@dataclass(frozen=True)
class LoaderRule:
    name: str
    match: Matcher
    plugin_path: str
    normalization_contract_path: str | None = None
    allow_media_pts_rounding: bool = False
    semantic_keys: tuple[str, ...] = ()
    layout_contract: Callable[[str], dict[str, Any]] | None = None


@lru_cache(maxsize=None)
def _resolve_plugin(plugin_path: str) -> LeRobotSourcePlugin:
    module_name, separator, attribute_name = plugin_path.partition(":")
    if not separator or not module_name or not attribute_name:
        raise ValueError(
            f"Invalid LeRobot plugin path {plugin_path!r}; "
            "expected 'module:attribute'."
        )
    plugin = getattr(import_module(module_name), attribute_name)
    if not isinstance(plugin, LeRobotSourcePlugin):
        raise TypeError(
            f"LeRobot plugin {plugin_path!r} must be LeRobotSourcePlugin, "
            f"got {type(plugin).__name__}."
        )
    return plugin


def tag_equals(value: str) -> Matcher:
    return lambda config: config.tag == value


def tag_startswith(prefix: str | tuple[str, ...]) -> Matcher:
    return lambda config: config.tag is not None and str(config.tag).startswith(
        prefix
    )


def always_match(config: LeRobotSourceConfig) -> bool:
    del config
    return True


LOADER_RULES: tuple[LoaderRule, ...] = (
    LoaderRule(
        "unitree_g1_mimiclite", tag_equals("unitree_g1_mimiclite"),
        "humaniom.data.sources.lerobot.plugins.unitree_g1_mimiclite:PLUGIN",
        semantic_keys=("unitree_g1_mimiclite",),
        layout_contract=unitree_g1_pose.normalization_contract,
    ),
    LoaderRule(
        "humano", tag_equals("humano"),
        "humaniom.data.sources.lerobot.plugins.humano:PLUGIN",
        "humaniom.contracts.humano:normalization_contract",
        semantic_keys=("humano",),
    ),
    LoaderRule(
        "arena_refpose", tag_equals("arena_refpose"),
        "humaniom.data.sources.lerobot.plugins.arena_refpose:PLUGIN",
        "humaniom.data.sources.lerobot.plugins.arena_refpose:normalization_contract",
        semantic_keys=("arena_refpose",),
    ),
    LoaderRule(
        "simple",
        tag_startswith("simple.amo"),
        "humaniom.data.sources.lerobot.plugins.simple:PLUGIN",
    ),
    LoaderRule(
        "default",
        always_match,
        "humaniom.data.sources.lerobot.plugins.default:PLUGIN",
    ),
)


_RULES_BY_NAME = {rule.name: rule for rule in LOADER_RULES}
_DEFAULT_RULE = _RULES_BY_NAME["default"]


def validate_source_root(root) -> None:
    """Apply format guards even when a manifest selects the default plugin."""
    from humaniom.data.preprocessing.unitree_g1_recordings import require_training_boundaries

    require_training_boundaries(root)


def select_loader_rule(config: LeRobotSourceConfig) -> LoaderRule:
    validate_source_metadata(config.repo_id, config.meta)
    if config.flip_aug:
        raise ValueError("Mirrored action sources are unsupported")
    if (
        str(config.tag or "").lower().startswith(("node_nav", "point_nav", "obj_nav", "vln", "navigation"))
        or str(config.dataset_mlp_name or "").strip().lower() == "navigation"
        or str(config.robot_name or "").strip().lower() == "vln"
        or any((config.meta or {}).get(key) for key in (
            "use_goal_point", "use_goal_reference_frame", "draw_goal_on_current", "mask_action_to_goal"
        ))
    ):
        raise ValueError("Navigation sources are not supported")
    for key in ("hand_action_representation", "hand_action_anchor_validity"):
        if (config.meta or {}).get(key) is not None:
            raise ValueError(f"Unsupported hand rotation metadata: {key}")
    explicit = str(config.plugin or "").strip()
    if not explicit and (str(config.tag).startswith("arx_local") or config.tag in (
        "ur_sharpa", "ur_sharpa_native", "unitree_g1_sonic",
        "unitree_g1_human_motion", "unitree_g1_wbc",
    )):
        raise ValueError(f"SOURCE_PLUGIN_UNKNOWN: retired tag={config.tag!r}")
    if explicit:
        try:
            return _RULES_BY_NAME[explicit]
        except KeyError as exc:
            supported = ", ".join(rule.name for rule in LOADER_RULES)
            raise ValueError(
                "SOURCE_PLUGIN_UNKNOWN: "
                f"plugin={explicit!r} supported=[{supported}]"
            ) from exc

    matches = [
        rule
        for rule in LOADER_RULES
        if rule.name != "default" and rule.match(config)
    ]
    if len(matches) > 1:
        raise ValueError(
            "SOURCE_PLUGIN_AMBIGUOUS: "
            f"repo_id={config.repo_id!r} tag={config.tag!r} "
            f"matches={[rule.name for rule in matches]}"
        )
    return matches[0] if matches else _DEFAULT_RULE


_LAYOUT_REPRESENTATIONS = {
    unitree_g1_pose.LAYOUT: unitree_g1_pose.normalization_representation,
    unitree_g1_pose.HANDS_LAYOUT: unitree_g1_pose.normalization_representation,
}


def resolve_normalization_representation(layout: str) -> dict[str, str]:
    resolve = _LAYOUT_REPRESENTATIONS.get(layout)
    return resolve(layout) if resolve else {}


def resolve_normalization_contract(
    config: LeRobotSourceConfig, *, action_layout: str | None = None,
) -> dict[str, Any] | None:
    """Load source semantics without importing its dataset implementation."""
    rule = select_loader_rule(config)
    path = rule.normalization_contract_path
    metadata = dict(config.meta or {})
    binding = metadata.get("hand_joint_action")
    if path is None:
        if binding is None:
            # Source-store fingerprints do not include the training layout.
            if action_layout is not None and rule.layout_contract is not None:
                return rule.layout_contract(action_layout)
            return None
        contract = {}
    else:
        module, separator, name = path.partition(":")
        if not separator or not module or not name:
            raise ValueError(f"Invalid source normalization contract path: {path!r}")
        contract = getattr(import_module(module), name)(metadata)
        if not isinstance(contract, dict):
            raise TypeError("Source normalization contract must return a mapping")
    if binding is not None:
        from humaniom.data.action.hand_joints import hand_joint_normalization_contract

        contract = {**contract, **hand_joint_normalization_contract(config)}
    return contract


def resolve_lerobot_plugin(
    config: LeRobotSourceConfig,
) -> LeRobotSourcePlugin:
    rule = select_loader_rule(config)
    plugin = _resolve_plugin(rule.plugin_path)
    if plugin.name != rule.name:
        raise ValueError(
            "SOURCE_PLUGIN_NAME_MISMATCH: "
            f"rule={rule.name!r} plugin={plugin.name!r}"
        )

    plugin.validate(config)
    return plugin


def dispatch_lerobot_loader(ctx: SourceBuildContext) -> Any:
    plugin = resolve_lerobot_plugin(ctx.data_config)
    print(
        f"{ctx.rank_prefix}[loader] repo_id={ctx.data_config.repo_id} "
        f"tag={ctx.data_config.tag} loader={plugin.name}"
    )
    from humaniom.data.action.hand_joints import hand_joint_source_context

    source_ctx = hand_joint_source_context(ctx)
    dataset = plugin.load_dataset(source_ctx)
    profile = ctx.data_config.action_mask_profile
    if profile:
        from humaniom.data.action.masking import (
            wrap_action_transform_mask_profile,
        )

        action_transform = getattr(dataset, "action_transform", None)
        if action_transform is None:
            raise ValueError(
                f"action_mask_profile={profile!r} requires an action_transform "
                f"for repo_id={ctx.data_config.repo_id!r}"
            )
        dataset.action_transform = wrap_action_transform_mask_profile(
            action_transform,
            profile=profile,
            action_layout=source_ctx.action_layout,
        )
    if source_ctx is not ctx:
        from humaniom.data.action.hand_joints import configure_hand_joint_action

        dataset = configure_hand_joint_action(
            dataset, config=ctx.data_config, target_fps=ctx.action_fps, layout=ctx.action_layout,
        )
    return dataset
