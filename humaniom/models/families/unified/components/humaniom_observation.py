"""Native humaniom observation processing, independent of control and serving code."""

import numpy as np
import torch
import torch.nn.functional as F

from humaniom.contracts.humaniom_robot_state import (
    ACONE, SHARPA, TCP_FEEDBACK, pack, raw_state_vector, reasoner_images,
)


ACONE_ROBOT = "arx_ac_one_dual_arm_lift_platform-soft_parallel_gripper"
SHARPA_ROBOT = "dual_ur5e-sharpa_wave"


def _prepare_views(obs, prompt, processor, profile, *, batch_resize):
    if obs.get("prompt") != prompt:
        raise ValueError("Observation prompt must exactly match the selected task's prompt in the server YAML")
    images = [torch.from_numpy(np.array(obs["images"][k], copy=True)).permute(2, 0, 1)
              for k in profile.cameras]
    resize = dict(size=(256, 320), mode="bilinear", align_corners=False, antialias=True)
    if batch_resize and all(x.shape == images[0].shape for x in images):
        frames = F.interpolate(torch.stack(images).float(), **resize)
    else:
        frames = torch.cat([F.interpolate(x[None].float(), **resize) for x in images])
    video = frames.transpose(0, 1)[None].div_(127.5).sub_(1.)
    tokens = processor.prepare_policy_inputs(
        images=reasoner_images(images),
        instruction=profile.processor_instruction(prompt),
        image_config={"width": 256, "height": 256, "resize_mode": "stretch"})
    return video, {f"reasoner_{k}": v for k, v in tokens.items()}


def prepare_acone(obs, prompt, processor, mean, std):
    state = raw_state_vector(obs.get("state"), ACONE.raw_width)
    compact = pack(state)[:, ACONE.slots]
    video, inputs = _prepare_views(obs, prompt, processor, ACONE, batch_resize=True)
    inputs.update(robot_names=[ACONE_ROBOT], dataset_mlp_names=["ACone"],
                  action_dim_mask=torch.ones((1, len(ACONE.slots)), dtype=torch.bool), action_fps=30., video_fps=10.,
                  state=torch.from_numpy(((compact - mean[0]) / std[0])[None]),
                  state_dim_mask=torch.ones((1, 1, len(ACONE.slots)), dtype=torch.bool),
                  has_state=torch.ones(1, dtype=torch.bool), state_token_mask=torch.ones((1, 1), dtype=torch.bool))
    return state.copy(), video, inputs


def prepare_sharpa(obs, prompt, processor, mean, std):
    raw = raw_state_vector(obs.get("state"), SHARPA.raw_width)
    state = raw[TCP_FEEDBACK]
    video, inputs = _prepare_views(obs, prompt, processor, SHARPA, batch_resize=False)
    inputs.update(robot_names=[SHARPA_ROBOT], dataset_mlp_names=["Sharpa"],
                  action_dim_mask=torch.ones((1, len(SHARPA.slots)), dtype=torch.bool), action_fps=30., video_fps=10.,
                  state=torch.from_numpy(((state - mean[0]) / std[0])[None, None]),
                  state_dim_mask=torch.ones((1, 1, len(SHARPA.slots)), dtype=torch.bool),
                  has_state=torch.ones(1, dtype=torch.bool), state_token_mask=torch.ones((1, 1), dtype=torch.bool))
    return state, video, inputs
