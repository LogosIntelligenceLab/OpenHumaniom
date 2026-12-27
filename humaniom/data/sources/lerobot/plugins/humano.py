"""Native-clock HUMANO SONIC/Dex3 targets through the shared LeRobot reader."""

from __future__ import annotations

import json

import numpy as np
import torch

from humaniom.contracts.humano import (
    ACTION_DIM, ACTION_KEYS, CAMERA, FPS, LAYOUT, PROFILE, SOURCE_HW, STATE_KEYS, IMAGE_PREPROCESSING,
    normalization_contract, validate_info,
)
from humaniom.contracts.image_geometry import (
    source_image_geometry,
)
from humaniom.data.action.transforms import _annotate_action_transform
from humaniom.data.sources.lerobot.lazy import LazyLeRobotDataset
from humaniom.data.sources.lerobot.plugin import LeRobotSourcePlugin


def make_humano_action_transform():
    """Concatenate absolute control targets without changing their time origin."""
    def transform(item):
        values = [torch.as_tensor(item[key], dtype=torch.float32) for key in ACTION_KEYS]
        if any(value.ndim != 2 or value.shape[1] != width
               for value, width in zip(values, (64, 7, 7), strict=True)):
            raise ValueError("HUMANO requires native [T,64], [T,7], [T,7] actions")
        raw = torch.cat(values, dim=-1)
        if not len(raw):
            raise ValueError("HUMANO action window is empty")
        pads = [torch.as_tensor(item[key + "_is_pad"], dtype=torch.bool, device=raw.device)
                for key in ACTION_KEYS]
        pad = pads[0]
        if (pad.shape != (len(raw),) or any(not torch.equal(pad, other) for other in pads[1:])
                or bool(pad.all()) or bool((pad[:-1] & ~pad[1:]).any())):
            raise ValueError("HUMANO action padding must be aligned and suffix-only")
        valid = (~pad[:, None]).expand_as(raw)
        if not bool(torch.isfinite(raw[valid]).all()):
            raise ValueError("HUMANO valid actions must be finite")
        item.update(action=raw.masked_fill(~valid, 0), action_is_pad=pad,
                    action_component_mask=valid, action_dim_mask=torch.ones(ACTION_DIM, dtype=torch.bool),
                    action_format=PROFILE, action_delta_reference="absolute",
                    action_reference_scope="published_humano_native_control")
        return item

    transform = _annotate_action_transform(transform, resamples_to_target_fps=False,
        required_state_keys=STATE_KEYS, action_frame_offset=0)
    transform._humaniom_compiled_factory_recipe = {
        "module": __name__, "factory": "make_humano_action_transform", "kwargs": {},
    }
    return transform


class HumanoDataset(LazyLeRobotDataset):
    """Keep source geometry and strict failures in ordinary and indexed reads."""

    strict_sample_errors = True
    _MAX_RETRIES = 0
    image_geometry = source_image_geometry(
        [{"source_key": CAMERA, "output_hw": list(SOURCE_HW)}], scale_numerator=3, scale_denominator=4)
    image_preprocessing = IMAGE_PREPROCESSING

    def export_indexed_state(self):
        return {"image_geometry": self.image_geometry}

    @classmethod
    def validate_indexed_config(cls, payload, config):
        if ((config.meta or {}).get("image_preprocessing") != IMAGE_PREPROCESSING
                or payload.get("image_geometry") != cls.image_geometry):
            raise ValueError("HUMANO indexed image geometry changed, rebuild the index")

    @classmethod
    def restore_indexed_state(cls, payload):
        if payload.get("image_geometry") != cls.image_geometry:
            raise ValueError("HUMANO requires its trained ego camera geometry")
        return {"image_geometry": cls.image_geometry, "image_preprocessing": IMAGE_PREPROCESSING}

    def get_view_id(self, episode_index, key=None):
        if key not in (None, CAMERA):
            raise ValueError('Unknown native control camera')
        return 64

    def _read_episode_arrays(self, ep_idx, columns):
        arrays = super()._read_episode_arrays(ep_idx, columns)
        for key, width in zip(STATE_KEYS, (43, 3), strict=True):
            if key in arrays and (arrays[key].ndim != 2 or arrays[key].shape[1] != width
                                  or not np.isfinite(arrays[key]).all()):
                raise ValueError(f"HUMANO current state must be finite with width {width}: {key}")
        return arrays

    def iter_canonical_state_batches(self, batch_size=4096):
        """Project all selected current observations without decoding images."""
        if batch_size < 1:
            raise ValueError("HUMANO state batch size must be positive")
        for episode, length in self._ep_to_length.items():
            arrays = self._read_episode_arrays(episode, list(STATE_KEYS))
            values = np.concatenate([arrays[key] for key in STATE_KEYS], axis=-1)
            if values.shape != (length, 46):
                raise ValueError("HUMANO state rows differ from episode metadata")
            for start in range(0, length, batch_size):
                batch = values[start:start + batch_size]
                yield {"values": batch, "dim_mask": np.ones_like(batch, dtype=bool),
                       "layout": "humano_state43_gravity3_v1"}


def indexed_runtime_class():
    return HumanoDataset


def load_humano_dataset(ctx):
    """Validate source semantics before exposing any training sample."""
    cfg = ctx.data_config
    normalization_contract(dict(cfg.meta or {}))
    info = json.loads((ctx.data_path / "meta/info.json").read_text())
    validate_info(info)
    if ctx.action_layout != LAYOUT or ctx.action_fps != FPS or ctx.action_dim != ACTION_DIM:
        raise ValueError("HUMANO requires its explicit native78 layout at 50 Hz")
    if not ctx.lazy or cfg.flip_aug or cfg.filter_static_steps or ctx.keep_steps_path:
        raise ValueError("HUMANO requires contiguous unflipped native frames")
    if (cfg.select_action_keys != list(ACTION_KEYS) or cfg.select_state_keys != list(STATE_KEYS)
            or cfg.select_video_keys != [CAMERA]):
        raise ValueError("HUMANO requires its native action/state/ego keys and episode task text")
    if cfg.use_state_input and cfg.state_input_keys != list(STATE_KEYS):
        raise ValueError("HUMANO state input requires state43 followed by gravity3")
    if cfg.meta.get("image_preprocessing") != IMAGE_PREPROCESSING:
        raise ValueError("HUMANO-Joint requires the original three-quarter scale")
    geometry = HumanoDataset.image_geometry
    target = tuple(ctx.target_image_size or geometry["canvas_hw"])
    if ctx.image_transforms is not None or target != tuple(geometry["canvas_hw"]):
        raise ValueError("HUMANO image canvas differs from the configured source preprocessing")
    return HumanoDataset(repo_id=cfg.repo_id, root=ctx.data_path,
        episodes=cfg.selection.episodes, image_transforms=None, chunk_size=ctx.chunk_size,
        action_chunk_extra=0, select_video_keys=[CAMERA], select_state_keys=list(STATE_KEYS),
        select_action_keys=list(ACTION_KEYS), split=ctx.split, weight=cfg.selection.weight,
        target_image_size=None,
        multi_text_training=bool(getattr(cfg, "multi_text_training", False)),
        video_backend=ctx.video_backend, action_transform=make_humano_action_transform())


PLUGIN = LeRobotSourcePlugin(name="humano", load_dataset=load_humano_dataset,
    build_action_transform=make_humano_action_transform, indexed_runtime_class=indexed_runtime_class,
    strict_sample_errors=True)
