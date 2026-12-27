"""Native HumanoidArena v3.1 SONIC reference poses."""

import json

import torch

from humaniom.data.action.transforms import _annotate_action_transform
from humaniom.data.sources.lerobot.plugin import LeRobotSourcePlugin


def normalization_contract(meta):
    return dict(control_profile=meta["control_profile"], action_layout="arena_refpose_40",
                target_action_fps=50, action_frame_offset=0)


def make_arena_transform():
    def transform(item):
        action = torch.as_tensor(item["action"], dtype=torch.float32)
        state = torch.as_tensor(item["observation.state"], dtype=torch.float32)
        if action.shape != (20, 40) or state.shape[-1] != 64:
            raise ValueError("Expected 20 reference poses of width 40 and a 64D state")
        if not torch.isfinite(action).all() or not torch.isfinite(state).all():
            raise ValueError("Nonfinite HumanoidArena observation or action")
        item.update(action=action, action_dim_mask=torch.ones(40, dtype=torch.bool),
                    action_format="arena_refpose_v31", action_delta_reference="absolute")
        return item

    transform = _annotate_action_transform(
        transform, resamples_to_target_fps=True, required_state_keys=("observation.state",),
        action_frame_offset=0,
    )
    transform._humaniom_compiled_factory_recipe = {
        "module": __name__, "factory": "make_arena_transform", "kwargs": {},
    }
    return transform


def load_dataset(ctx):
    from humaniom.data.sources.lerobot.lazy import LazyLeRobotDataset
    from humaniom.data.sources.lerobot.store import LeRobotStore

    cfg = ctx.data_config
    info = json.loads((ctx.data_path / "meta/info.json").read_text())
    if (ctx.action_layout != "arena_refpose_40" or info["fps"] != 50 or ctx.action_fps != 50
            or info["robot_type"] != "unitree_g1_refpose_v3_1"
            or (cfg.meta or {}).get("control_profile") != "arena_refpose_v31"):
        raise ValueError("Expected HumanoidArena v3.1 SONIC reference poses at 50 Hz")
    dataset = LazyLeRobotDataset(
        source_store=LeRobotStore(ctx.data_path), repo_id=cfg.repo_id, root=ctx.data_path,
        episodes=cfg.selection.episodes, image_transforms=ctx.image_transforms,
        chunk_size=ctx.chunk_size, action_chunk_extra=0, select_video_keys=cfg.select_video_keys,
        select_state_keys=["observation.state"], select_action_keys=["action"], split=ctx.split,
        weight=cfg.selection.weight, target_image_size=ctx.target_image_size, video_backend="torchcodec",
        action_transform=make_arena_transform(),
        keep_steps_path=ctx.keep_steps_path,
    )
    dataset._source_store_contract = normalization_contract(cfg.meta)
    if set(dataset._tasks) != {0} or not dataset._tasks[0].strip() or dataset._tasks[0].startswith("Isaac-"):
        raise ValueError("Expected one natural language instruction per HumanoidArena task")
    for episode in dataset._ep_to_task:
        dataset._ep_to_task[episode] = dataset._tasks[0]
        dataset._ep_to_task_index[episode] = 0
    return dataset


PLUGIN = LeRobotSourcePlugin(name="arena_refpose", load_dataset=load_dataset,
                             build_action_transform=make_arena_transform)
