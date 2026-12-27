# Copyright 2025 Humaniom Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lazy reader for standard LeRobot manifests."""

from humaniom.data.sources.lerobot.context import SourceBuildContext
from humaniom.data.sources.lerobot.plugin import LeRobotSourcePlugin


def load_default_dataset(ctx: SourceBuildContext):
    from humaniom.data.sources.lerobot.lazy import LazyLeRobotDataset

    if not ctx.lazy:
        raise ValueError("Standard LeRobot sources require lazy loading")
    data_config = ctx.data_config
    return LazyLeRobotDataset(
        repo_id=data_config.repo_id,
        root=ctx.data_path,
        episodes=data_config.selection.episodes,
        image_transforms=ctx.image_transforms,
        chunk_size=ctx.chunk_size,
        select_video_keys=data_config.select_video_keys,
        select_state_keys=data_config.select_state_keys,
        select_action_keys=data_config.select_action_keys,
        split=ctx.split,
        weight=data_config.selection.weight,
        target_image_size=ctx.target_image_size,
        multi_text_training=bool(getattr(data_config, "multi_text_training", False)),
    )


PLUGIN = LeRobotSourcePlugin(
    name="default",
    load_dataset=load_default_dataset,
)
