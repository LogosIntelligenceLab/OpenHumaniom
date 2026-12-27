"""Shared Transformers Processor contract for portable video-action families."""

from __future__ import annotations

import json
import mmap
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers.feature_extraction_utils import BatchFeature
from transformers.processing_utils import ProcessorMixin

from humaniom.models.capabilities.video_action import validate_observation_fields, validate_processor_config
from humaniom.models.capabilities.action_postprocessing import (
    postprocess_checkpoint_actions,
)


@lru_cache(maxsize=64)
def _pillow_bicubic_coefficients(input_size: int, output_size: int) -> torch.Tensor:
    """Return Pillow-compatible bicubic weights for one resize dimension."""

    if input_size <= 0 or output_size <= 0:
        raise ValueError("Image dimensions must be positive")
    scale = float(input_size) / float(output_size)
    filter_scale = max(scale, 1.0)
    support = 2.0 * filter_scale
    coefficients = torch.zeros((output_size, input_size), dtype=torch.float64)

    def _cubic(value: torch.Tensor) -> torch.Tensor:
        distance = value.abs()
        inside_one = ((1.5 * distance - 2.5) * distance) * distance + 1.0
        inside_two = ((-0.5 * distance + 2.5) * distance - 4.0) * distance + 2.0
        return torch.where(
            distance < 1.0,
            inside_one,
            torch.where(distance < 2.0, inside_two, torch.zeros_like(distance)),
        )

    for output_index in range(output_size):
        center = (float(output_index) + 0.5) * scale
        first = max(0, int(center - support + 0.5))
        last = min(input_size, int(center + support + 0.5))
        source = torch.arange(first, last, dtype=torch.float64)
        weights = _cubic((source + 0.5 - center) / filter_scale)
        weights /= weights.sum()
        coefficients[output_index, first:last] = weights
    return coefficients


def _resize_pillow_bicubic_uint8(
    tensor: torch.Tensor,
    *,
    width: int,
    height: int,
) -> torch.Tensor:
    """Resize CHW uint8 input with Pillow's two-pass rounding behavior."""

    channels, input_height, input_width = tensor.shape
    if (input_height, input_width) == (height, width):
        return tensor
    horizontal = _pillow_bicubic_coefficients(input_width, width)
    vertical = _pillow_bicubic_coefficients(input_height, height)
    resized_width = torch.einsum(
        "chw,ow->cho",
        tensor.to(dtype=torch.float64),
        horizontal,
    )
    resized_width = resized_width.round().clamp_(0, 255)
    resized = torch.einsum("oh,chp->cop", vertical, resized_width)
    resized = resized.round().clamp_(0, 255).to(dtype=torch.uint8)
    if tuple(resized.shape) != (channels, height, width):
        raise RuntimeError("Unexpected resized image shape")
    return resized


def _image_tensor(value: Any, *, width: int, height: int,
                  resize_backend: str = "pillow") -> torch.Tensor:
    if torch.is_tensor(value):
        tensor = value.detach().cpu()
    else:
        array = np.asarray(value)
        if not array.flags.writeable:
            array = array.copy()
        tensor = torch.from_numpy(array)
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim == 3 and not (
        int(tensor.shape[0]) in {1, 3, 4}
        and int(tensor.shape[-1]) not in {1, 3, 4}
    ):
        tensor = tensor.permute(2, 0, 1)
    elif tensor.ndim != 3:
        raise ValueError("Each image must be HW, HWC, or CHW")
    if int(tensor.shape[0]) == 1:
        tensor = tensor.expand(3, -1, -1)
    elif int(tensor.shape[0]) == 4:
        tensor = tensor[:3]
    elif int(tensor.shape[0]) != 3:
        raise ValueError(
            f"Each image must contain 1, 3, or 4 channels, got {tuple(tensor.shape)}"
        )
    if tensor.dtype != torch.uint8:
        tensor = tensor.float()
        if tensor.numel() and float(tensor.max().item()) <= 1.0:
            tensor = tensor * 255.0
        tensor = tensor.clamp(0, 255).to(dtype=torch.uint8)
    if resize_backend == "pillow":
        tensor = _resize_pillow_bicubic_uint8(
            tensor.contiguous(), width=int(width), height=int(height),
        )
    elif resize_backend == "ffmpeg":
        import av

        frame = av.VideoFrame.from_ndarray(tensor.permute(1, 2, 0).contiguous().numpy(), format="rgb24")
        frame = frame.reformat(width=int(width), height=int(height), format="rgb24", interpolation="BICUBIC")
        tensor = torch.from_numpy(frame.to_ndarray().copy()).permute(2, 0, 1)
    else:
        raise ValueError(f"Unsupported image resize backend: {resize_backend}")
    return tensor.to(dtype=torch.float32).div_(255.0).mul_(2.0).sub_(1.0)


def _lookup_image(images: dict[str, Any], key: str) -> Any:
    candidates = [key]
    if key.startswith("observation.images."):
        candidates.append(key.removeprefix("observation.images."))
    else:
        candidates.append(f"observation.images.{key}")
    for candidate in candidates:
        if candidate in images:
            return images[candidate]
    raise KeyError(
        f"Missing image {key!r}; available keys: {sorted(str(item) for item in images)}"
    )


def _normalize_text_key(value: str) -> str:
    return " ".join(str(value).strip().split()).casefold()


class VideoActionProcessorBase(ProcessorMixin):
    """Convert raw robot observations to the model-owned generation contract."""

    attributes: list[str] = []
    model_input_names = [
        "video_values",
        "video_view_indices",
        "text_emb",
        "state",
        "state_dim_mask",
        "state_token_mask",
        "has_state",
        "action_dim_mask",
    ]

    def __init__(
        self,
        *,
        checkpoint_dir: str | Path | None = None,
        processor_config: dict[str, Any] | None = None,
        action_norm: dict[str, Any] | None = None,
        state_norm: dict[str, Any] | None = None,
        indexed_text_root: str | Path | None = None,
        indexed_text_entries: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        super().__init__()
        self.checkpoint_dir = None if checkpoint_dir is None else Path(checkpoint_dir)
        self.processor_config = dict(processor_config or {})
        self.action_norm = action_norm
        self.state_norm = state_norm
        self.indexed_text_root = (
            None if indexed_text_root is None else Path(indexed_text_root)
        )
        self.indexed_text_entries = dict(indexed_text_entries or {})
        self._normalized_text_keys = {
            _normalize_text_key(key): key
            for key in self.indexed_text_entries
        }

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        **kwargs,
    ) -> "VideoActionProcessorBase":
        """Load Processor config and artifacts without importing project runtime."""

        del kwargs
        root = Path(pretrained_model_name_or_path)
        config_path = root / "processor_config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Missing portable Processor config: {config_path}")
        config = json.loads(config_path.read_text(encoding="utf-8"))

        def _json_artifact(key: str) -> dict[str, Any] | None:
            relative = config.get("artifacts", {}).get(key)
            if not relative:
                return None
            path = root / str(relative)
            if not path.is_file():
                raise FileNotFoundError(f"Missing Processor artifact {key}: {path}")
            value = json.loads(path.read_text(encoding="utf-8"))
            if key == "action_norm" and isinstance(value.get("action"), dict):
                value = value["action"]
            if key == "state_norm" and isinstance(value.get("state"), dict):
                value = value["state"]
            return value

        indexed_text_root: Path | None = None
        indexed_text_entries: dict[str, dict[str, Any]] = {}
        relative_text = config.get("artifacts", {}).get("text_embeddings")
        if relative_text:
            text_path = root / str(relative_text)
            if text_path.is_dir():
                meta_path = text_path / "meta.json"
                index_path = text_path / "index.jsonl"
                data_path = text_path / "data.bin"
                if (
                    not meta_path.is_file()
                    or not index_path.is_file()
                    or not data_path.is_file()
                ):
                    raise FileNotFoundError(
                        f"Incomplete indexed text embedding cache: {text_path}"
                    )
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if int(meta.get("version", 0) or 0) != 1:
                    raise ValueError(
                        "Unsupported indexed text embedding cache version: "
                        f"{meta.get('version')!r}"
                    )
                data_bytes = int(data_path.stat().st_size)
                for line in index_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    key = str(entry["key"])
                    if key in indexed_text_entries:
                        raise ValueError(f"Duplicate indexed text key: {key!r}")
                    start = int(entry["offset"])
                    stop = start + int(entry["nbytes"])
                    if start < 0 or stop > data_bytes or stop <= start:
                        raise ValueError(
                            f"Invalid indexed text byte range for {key!r}: "
                            f"[{start}, {stop}) of {data_bytes}"
                        )
                    indexed_text_entries[key] = entry
                indexed_text_root = text_path
            else:
                raise ValueError(f"Expected an indexed text embedding directory: {text_path}")
        return cls(
            checkpoint_dir=root,
            processor_config=config,
            action_norm=_json_artifact("action_norm"),
            state_norm=_json_artifact("state_norm"),
            indexed_text_root=indexed_text_root,
            indexed_text_entries=indexed_text_entries,
        )

    def save_pretrained(self, save_directory: str | Path, **kwargs) -> list[str]:
        """Save the Processor metadata used by AutoProcessor."""

        del kwargs
        output_dir = Path(save_directory)
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "processor_config.json"
        path.write_text(
            json.dumps(self.processor_config, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
        return [str(path)]

    def _text_embedding(self, task: str) -> torch.Tensor:
        source_key = (
            task
            if task in self.indexed_text_entries
            else self._normalized_text_keys.get(_normalize_text_key(task))
        )
        if source_key in self.indexed_text_entries:
            if self.indexed_text_root is None:
                raise RuntimeError("Indexed text metadata has no data directory")
            entry = self.indexed_text_entries[source_key]
            dtype_name = str(entry["dtype"]).strip().lower()
            numpy_dtype = {
                "float32": np.float32,
                "fp32": np.float32,
                "float16": np.float16,
                "fp16": np.float16,
                "bfloat16": np.uint16,
                "bf16": np.uint16,
            }.get(dtype_name)
            if numpy_dtype is None:
                raise ValueError(
                    f"Unsupported indexed embedding dtype: {dtype_name}"
                )
            data_path = self.indexed_text_root / "data.bin"
            with data_path.open("rb") as data_file:
                with mmap.mmap(
                    data_file.fileno(),
                    length=0,
                    access=mmap.ACCESS_READ,
                ) as data:
                    start = int(entry["offset"])
                    stop = start + int(entry["nbytes"])
                    array = np.frombuffer(
                        data[start:stop],
                        dtype=numpy_dtype,
                    ).reshape(int(entry["rows"]), int(entry["cols"]))
                    tensor = torch.from_numpy(array.copy())
            if dtype_name in {"bfloat16", "bf16"}:
                tensor = tensor.view(torch.bfloat16)
            return tensor.float()
        available = ", ".join(
            sorted(self.indexed_text_entries)[:8]
        )
        raise KeyError(
            f"Task {task!r} is absent from the checkpoint text cache. "
            f"Available examples: {available}"
        )

    def _state_tensor(
        self,
        observation: dict[str, Any],
        *,
        state_dim: int,
        state_required: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        value = observation.get("state")
        if value is None or self.processor_config.get('state', {}).get('enabled') is False:
            if state_required:
                raise KeyError("This checkpoint requires observation['state']")
            state = torch.zeros((state_dim,), dtype=torch.float32)
            mask = torch.zeros((state_dim,), dtype=torch.bool)
            return state, mask, torch.zeros((1,), dtype=torch.bool), torch.tensor(False)
        state = torch.as_tensor(value, dtype=torch.float32).flatten()
        active = min(int(state.numel()), state_dim)
        padded = torch.zeros((state_dim,), dtype=torch.float32)
        padded[:active] = state[:active]
        mask = torch.zeros((state_dim,), dtype=torch.bool)
        mask[:active] = True
        if self.state_norm is not None:
            mean = torch.as_tensor(
                list(self.state_norm.get("mean", []))[:active],
                dtype=torch.float32,
            )
            std = torch.as_tensor(
                list(self.state_norm.get("std", []))[:active],
                dtype=torch.float32,
            )
            if int(mean.numel()) == active and int(std.numel()) == active:
                padded[:active] = (padded[:active] - mean) / std.abs().clamp_min(1e-6)
        return padded, mask, torch.ones((1,), dtype=torch.bool), torch.tensor(True)

    def __call__(
        self,
        *,
        observations: list[dict[str, Any]] | dict[str, Any],
        padding: bool = True,
        return_tensors: str = "pt",
        **kwargs,
    ) -> BatchFeature:
        """Batch raw observations for `model.generate_actions()`."""

        del kwargs
        if return_tensors != "pt":
            raise ValueError("VideoActionProcessor currently returns PyTorch tensors only")
        if not padding:
            raise ValueError("Batched video-action inputs require padding=True")
        if isinstance(observations, dict):
            observations = [observations]
        if not observations:
            raise ValueError("observations must be non-empty")

        config = self.processor_config
        validate_processor_config(config)
        image_config = config.get("image", {})
        image_order = [str(key) for key in image_config.get("order", [])]
        view_mapping = {
            str(key): int(value)
            for key, value in image_config.get("mapping", {}).items()
        }
        if not image_order:
            raise ValueError("processor_config.image.order must be non-empty")
        width = int(config.get("video", {}).get("width"))
        height = int(config.get("video", {}).get("height"))
        future_frames = int(config.get("video", {}).get("future_frames", 1))
        history_frames = int(config.get("video", {}).get("history_frames", 0))
        state_config = config.get("state", {})
        state_dim = int(state_config.get("dim", 1))
        state_required = bool(state_config.get("required", False))
        action_config = config.get("action", {})
        action_dim = int(action_config.get("dim"))
        text_enabled = bool(config.get("text", {}).get("enabled", True))
        active_action_indices = [
            int(index) for index in action_config.get("active_indices", range(action_dim))
        ]

        image_cache: dict[int, tuple[Any, torch.Tensor]] = {}

        def encode_frame(value: Any) -> torch.Tensor:
            cached = image_cache.get(id(value))
            if cached is None or cached[0] is not value:
                cached = (value, _image_tensor(value, width=width, height=height,
                    resize_backend=config.get("image", {}).get("resize_backend", "pillow")))
                image_cache[id(value)] = cached
            return cached[1]

        videos: list[torch.Tensor] = []
        view_indices: list[torch.Tensor] = []
        texts: list[torch.Tensor] = []
        states: list[torch.Tensor] = []
        state_masks: list[torch.Tensor] = []
        state_token_masks: list[torch.Tensor] = []
        has_states: list[torch.Tensor] = []
        robot_names: list[str | None] = []
        dataset_names: list[str | None] = []

        for observation in observations:
            validate_observation_fields(observation, {
                "images", "history_images", "state", "task", "prompt", "instruction",
                "robot_name", "dataset_mlp_name",
            })
            images = observation.get("images")
            if not isinstance(images, dict):
                raise TypeError("Each observation must contain an 'images' mapping")
            history = observation.get("history_images", {})
            if not isinstance(history, dict) or (history and history_frames == 0):
                raise ValueError("history_images must match the checkpoint history configuration")
            sample_frames: list[torch.Tensor] = []
            sample_views: list[torch.Tensor] = []
            for key in image_order:
                current = _lookup_image(images, key)
                history_values = []
                if history_frames > 0:
                    history_values = list(history.get(key, []))[-history_frames:]
                    seed = history_values[0] if history_values else current
                    history_values = [seed] * (history_frames - len(history_values)) + history_values
                sequence = history_values + [current] + [current] * future_frames
                sample_frames.extend(encode_frame(item) for item in sequence)
                sample_views.append(
                    torch.full(
                        (len(sequence),),
                        int(view_mapping[key]),
                        dtype=torch.long,
                    )
                )
            videos.append(torch.stack(sample_frames, dim=1))
            view_indices.append(torch.cat(sample_views))
            if text_enabled:
                texts.append(self._text_embedding(str(observation["task"])))
            state, state_mask, state_token_mask, has_state = self._state_tensor(
                observation,
                state_dim=state_dim,
                state_required=state_required,
            )
            states.append(state)
            state_masks.append(state_mask)
            state_token_masks.append(state_token_mask)
            has_states.append(has_state)
            robot_names.append(
                observation.get("robot_name")
                or config.get("identity", {}).get("robot_name")
            )
            dataset_names.append(
                observation.get("dataset_mlp_name")
                or config.get("identity", {}).get("dataset_mlp_name")
            )

        if text_enabled:
            text_lengths = {int(value.shape[0]) for value in texts}
            if len(text_lengths) != 1:
                raise ValueError(
                    "Checkpoint text embeddings must have a uniform token length for batching"
                )
        action_mask = torch.zeros((len(observations), action_dim), dtype=torch.bool)
        action_mask[:, active_action_indices] = True
        data: dict[str, Any] = {
            "video_values": videos[0].unsqueeze(0) if len(videos) == 1 else torch.stack(videos),
            "video_view_indices": torch.stack(view_indices),
            "action_dim_mask": action_mask,
            "state": torch.stack(states),
            "state_dim_mask": torch.stack(state_masks),
            "state_token_mask": torch.stack(state_token_masks),
            "has_state": torch.stack(has_states),
        }
        for key, settings in (('video_fps', config.get('video', {})),
                              ('action_fps', action_config)):
            if 'fps' in settings:
                rate = float(settings['fps'])
                if not np.isfinite(rate) or rate <= 0:
                    raise ValueError(key + ' must be finite and positive')
                data[key] = torch.full((len(observations),), rate, dtype=torch.float32)
        if text_enabled:
            data["text_emb"] = torch.stack(texts)
        if "horizon" in state_config:
            if state_config["horizon"] != 1:
                raise ValueError("Observation processing supports only current state horizon 1")
            data["state"] = data["state"].unsqueeze(1)
            data["state_dim_mask"] = data["state_dim_mask"].unsqueeze(1)
        if any(value is not None for value in robot_names):
            if any(value is None for value in robot_names):
                raise ValueError("robot_name must be present for every item in a batch")
            data["robot_names"] = [str(value) for value in robot_names]
        if any(value is not None for value in dataset_names):
            if any(value is None for value in dataset_names):
                raise ValueError(
                    "dataset_mlp_name must be present for every item in a batch"
                )
            data["dataset_mlp_names"] = [str(value) for value in dataset_names]
        return BatchFeature(data=data)

    def post_process_actions(
        self,
        action_values: torch.Tensor | np.ndarray,
        *,
        observations: list[dict[str, Any]] | dict[str, Any],
    ) -> list[np.ndarray]:
        """Decode normalized action tensors into checkpoint-declared outputs."""

        return postprocess_checkpoint_actions(
            action_values,
            observations=observations,
            action_norm=self.action_norm,
            processor_config=self.processor_config,
        )


__all__ = ["VideoActionProcessorBase"]
