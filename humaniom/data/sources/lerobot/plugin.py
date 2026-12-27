"""LeRobot source plugin contract."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from humaniom.data.config.source import LeRobotSourceConfig

if TYPE_CHECKING:
    from humaniom.data.sources.lerobot.context import SourceBuildContext
else:
    SourceBuildContext = Any


SourceLoader = Callable[[SourceBuildContext], Any]
LocalEpisodeIdResolver = Callable[
    [LeRobotSourceConfig, Path, set[int] | None],
    set[int] | None,
]
StaticPromptResolver = Callable[
    [LeRobotSourceConfig, Path, set[int], str],
    set[str] | None,
]


@dataclass(frozen=True)
class LeRobotSourcePlugin:
    """Validated source-owned loader entry point."""

    name: str
    load_dataset: SourceLoader
    version: int = 1
    build_action_transform: Callable[..., Any] | None = None
    resolve_local_episode_ids: LocalEpisodeIdResolver | None = None
    resolve_static_prompts: StaticPromptResolver | None = None
    local_metadata_glob: str = "{repo_id}/meta/info.json"
    virtual_feature_groups: tuple[str, ...] = ()
    indexed_runtime_class: Callable[[], type] | None = None
    strict_sample_errors: bool = False
    supports_indexed: bool = True
    build_bound_action_transform: Callable[..., Any] | None = None
    build_hand_joint_binding: Callable[..., dict[str, Any]] | None = None

    @staticmethod
    def extend_humaniom_packet(packet: dict[str, Any]) -> dict[str, Any]:
        """Opt in to masked hand slots without altering the normal loader output."""
        from humaniom.data.action.humaniom_extension import extend_masked_hand_joint_packet

        return extend_masked_hand_joint_packet(packet)

    def validate(self, config: LeRobotSourceConfig) -> None:
        if not str(config.repo_id or "").strip():
            raise ValueError(
                "SOURCE_REPO_ID_REQUIRED: LeRobot source repo_id must be non-empty"
            )
        if config.plugin and str(config.plugin) != self.name:
            raise ValueError(
                "SOURCE_PLUGIN_CONFLICT: "
                f"config plugin={config.plugin!r}, resolved plugin={self.name!r}"
            )
        if not 0.0 < float(config.selection.sample_fraction) <= 1.0:
            raise ValueError(
                "SOURCE_SAMPLE_FRACTION_INVALID: "
                f"repo_id={config.repo_id!r} "
                f"sample_fraction={config.selection.sample_fraction}"
            )
        if config.selection.weight is not None and float(config.selection.weight) <= 0:
            raise ValueError(
                "SOURCE_WEIGHT_INVALID: "
                f"repo_id={config.repo_id!r} weight={config.selection.weight}"
            )
        for name in (
            "select_video_keys",
            "select_action_keys",
            "select_state_keys",
        ):
            value = getattr(config, name)
            if value is not None and (
                not isinstance(value, list)
                or not all(isinstance(item, str) and item for item in value)
            ):
                raise ValueError(
                    "SOURCE_KEY_LIST_INVALID: "
                    f"repo_id={config.repo_id!r} field={name}"
                )

    def inspect(self, config: LeRobotSourceConfig) -> dict[str, Any]:
        return {
            "plugin": self.name,
            "plugin_version": self.version,
            "strict_sample_errors": self.strict_sample_errors,
            "supports_indexed": self.supports_indexed,
            "repo_id": config.repo_id,
            "tag": config.tag,
            "root": config.root,
            "robot_name": config.robot_name,
            "dataset_mlp_name": config.dataset_mlp_name,
            "video_keys": list(config.select_video_keys or []),
            "action_keys": list(config.select_action_keys or []),
            "state_keys": list(config.select_state_keys or []),
            "local_storage": {
                "metadata_glob": self.local_metadata_glob.format(
                    repo_id=config.repo_id
                ),
                "virtual_feature_groups": list(self.virtual_feature_groups),
            },
            "selection": {
                "episodes": list(config.selection.episodes or []),
                "weight": config.selection.weight,
                "sample_fraction": config.selection.sample_fraction,
                "sample_seed": config.selection.sample_seed,
            },
        }


def requires_strict_sample_errors(config: Any) -> bool:
    """Resolve source-owned error policy without running its dataset loader."""
    from humaniom.data.sources.lerobot.loaders.registry import resolve_lerobot_plugin

    explicit = getattr(config, "plugin", None)
    tag = getattr(config, "tag", None)
    if not explicit and not tag:
        return False
    probe = LeRobotSourceConfig(repo_id=str(getattr(config, "repo_id", None) or "runtime"), plugin=explicit, tag=tag)
    return bool(resolve_lerobot_plugin(probe).strict_sample_errors)


def require_indexed_source_support(config: Any) -> None:
    """Reject sources whose semantics cannot be restored from an index record."""
    from humaniom.data.sources.lerobot.loaders.registry import resolve_lerobot_plugin

    explicit = getattr(config, "plugin", None)
    tag = getattr(config, "tag", None)
    if not explicit and not tag:
        return
    probe = LeRobotSourceConfig(repo_id=str(getattr(config, "repo_id", None) or "runtime"), plugin=explicit, tag=tag)
    plugin = resolve_lerobot_plugin(probe)
    if not plugin.supports_indexed:
        raise ValueError(f"Source plugin {plugin.name!r} does not support indexed loading; implement and verify its indexed restoration before indexed sampling")
