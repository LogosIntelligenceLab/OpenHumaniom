"""Checkpoint-owned Qwen3.5 processor contract for Unified-RG."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers.feature_extraction_utils import BatchFeature
from transformers.processing_utils import ProcessorMixin

from humaniom.contracts.video_action import reasoner_image_keys
from humaniom.models.capabilities.video_action import validate_processor_config
from humaniom.models.capabilities.processing_video_action import (
    VideoActionProcessorBase,
    _lookup_image,
)


ACTION_TOKEN = "<exec_action>"
ACTION_SEED_TEXT = "action"
PROCESSOR_MANIFEST = "unified_processor.json"
PROCESSOR_SCHEMA = "humaniom.unified.processor.v1"
TOOL_INVOCATION_MODE = "forced_trigger"
REASONER_PROCESSOR_DIR = "reasoner_processor"


class _ReasonerProcessor(ProcessorMixin):
    """Prepare text and image inputs for Humaniom fine-tuning."""

    tool_invocation_mode = TOOL_INVOCATION_MODE
    attributes: list[str] = []
    model_input_names = ["input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids"]

    @classmethod
    def get_attributes(cls) -> list[str]:
        """Declare that project-owned nested processors are saved explicitly."""

        return []

    def __init__(
        self,
        *,
        source: str,
        processor: Any,
        action_token_id: int,
        semantic_source_token_ids: tuple[int, ...],
        tokenizer_vocab_before: int,
    ) -> None:
        super().__init__()
        self.source = str(source)
        self.processor = processor
        self.action_token_id = int(action_token_id)
        self.semantic_source_token_ids = tuple(
            int(value) for value in semantic_source_token_ids
        )
        self.tokenizer_vocab_before = int(tokenizer_vocab_before)

    @property
    def pad_token_id(self) -> int:
        return int(self.processor.tokenizer.pad_token_id or 0)

    @property
    def processor_config(self) -> dict[str, Any]:
        return {}

    def prepare_text_policy_inputs(self, *, instruction: str) -> dict[str, torch.Tensor]:
        """Tokenize language without invoking the multimodal image processor."""
        if not str(instruction).strip():
            raise ValueError("Text/state motion requires nonempty source language")
        values = self.processor.tokenizer.apply_chat_template(
            [{"role": "user", "content": str(instruction)}],
            add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", enable_thinking=False)
        ids, mask = torch.as_tensor(values["input_ids"]), torch.as_tensor(values["attention_mask"])
        if ids.ndim != 2 or mask.shape != ids.shape or len(ids) != 1 or not bool(mask.all()):
            raise ValueError("Text Reasoner preprocessing requires one unpadded request")
        action = ids.new_full((1, 1), self.action_token_id)
        ids = torch.cat([ids, action], dim=-1)
        return {"input_ids": ids, "attention_mask": torch.cat([mask, mask.new_ones(1, 1)], dim=-1),
                "mm_token_type_ids": torch.zeros_like(ids)}

    def prepare_policy_inputs(
        self,
        *,
        instruction: str,
        images: Sequence[Any],
        image_geometry: dict | None = None,
        image_config: dict[str, Any] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Build one Reasoner request from one or more ordered images."""
        if torch.is_tensor(images) or not isinstance(images, Sequence):
            raise ValueError("images must be a non-empty image sequence")
        normalized_images = tuple(images)
        if not normalized_images:
            raise ValueError("Reasoner requires at least one image")
        if image_config is None:
            image_config = self.processor_config.get("reasoner", {}).get("image")
        processor_kwargs = {}
        if image_config is not None:
            normalized_images = _resize_reasoner_images(normalized_images, image_config)
            image_processor = self.processor.image_processor
            factor = int(image_processor.patch_size) * int(image_processor.merge_size)
            if any(size % factor for size in normalized_images[0].size):
                raise ValueError("Fixed Reasoner image dimensions must align to patch_size * merge_size")
            processor_kwargs["processor_kwargs"] = {"images_kwargs": {"do_resize": False}}
        messages = [
            {
                "role": "user",
                "content": [
                    *(
                        {"type": "image", "image": value}
                        for value in normalized_images
                    ),
                    {"type": "text", "text": str(instruction)},
                ],
            }
        ]
        if image_geometry is not None:
            from humaniom.contracts.image_geometry import SOURCE_SCALE_POLICIES

            image_processor = self.processor.image_processor
            multiple = int(image_processor.patch_size) * int(image_processor.merge_size)
            canvas = image_geometry.get("canvas_hw", [])
            if (image_geometry.get("schema") not in SOURCE_SCALE_POLICIES or len(canvas) != 2
                    or any(int(size) % multiple for size in canvas)):
                raise ValueError("Half image canvas is not aligned to the checkpoint Reasoner patches")
            for value in normalized_images:
                actual = tuple(value.shape[-2:]) if torch.is_tensor(value) else (value.height, value.width)
                if actual != tuple(canvas):
                    raise ValueError("Reasoner image differs from the saved half image canvas")
            processor_kwargs["processor_kwargs"] = {"images_kwargs": {"do_resize": False}}
        values = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
            **processor_kwargs,
        )
        result = {
            key: torch.as_tensor(value)
            for key, value in values.items()
            if key
            in {
                "input_ids",
                "attention_mask",
                "pixel_values",
                "image_grid_thw",
                "mm_token_type_ids",
            }
            and value is not None
        }
        ids = result.get("input_ids")
        mask = result.get("attention_mask")
        if ids is None or mask is None or ids.ndim != 2 or mask.shape != ids.shape:
            raise ValueError("Qwen3.5 processor returned invalid token tensors")
        token_type = result.get("mm_token_type_ids")
        if token_type is None or token_type.shape != ids.shape:
            raise ValueError(
                "Qwen3.5 processor did not return valid mm_token_type_ids"
            )
        pixel_values = result.get("pixel_values")
        if pixel_values is None or pixel_values.ndim != 2:
            raise ValueError("Qwen3.5 processor returned invalid pixel_values")
        image_grid = result.get("image_grid_thw")
        if (
            image_grid is None
            or image_grid.ndim != 2
            or int(image_grid.shape[1]) != 3
            or int(image_grid.shape[0]) != len(normalized_images)
        ):
            actual = None if image_grid is None else tuple(image_grid.shape)
            raise ValueError(
                "Qwen3.5 processor image count/grid mismatch: "
                f"images={len(normalized_images)} grid_shape={actual}"
            )
        action_ids = torch.full(
            (int(ids.shape[0]), 1),
            int(self.action_token_id),
            device=ids.device,
            dtype=ids.dtype,
        )
        result["input_ids"] = torch.cat([ids, action_ids], dim=-1)
        result["attention_mask"] = torch.cat(
            [mask, torch.ones_like(action_ids, dtype=mask.dtype)],
            dim=-1,
        )
        result["mm_token_type_ids"] = torch.cat(
            [token_type, torch.zeros_like(action_ids, dtype=token_type.dtype)],
            dim=-1,
        )
        ids = result["input_ids"]
        mask = result["attention_mask"]
        final_positions = mask.to(dtype=torch.long).sum(dim=-1) - 1
        final_ids = ids.gather(1, final_positions[:, None]).squeeze(1)
        if not bool(torch.all(final_ids == int(self.action_token_id))):
            raise ValueError(
                "<exec_action> must be the final valid Reasoner token"
            )
        return result

    def __call__(self, *, instruction: str, images=None, image_config=None) -> BatchFeature:
        if images is None:
            return BatchFeature(self.prepare_text_policy_inputs(instruction=instruction))
        return BatchFeature(self.prepare_policy_inputs(
            instruction=instruction, images=images, image_config=image_config,
        ))

    def set_image_min_pixels(self, min_pixels: int) -> None:
        """Set the native image minimum and retain it in saved processor metadata."""
        if type(min_pixels) is not int or min_pixels <= 0:
            raise ValueError("Reasoner min_pixels must be a positive integer")
        image_processor = self.processor.image_processor
        size = dict(image_processor.size)
        if min_pixels > int(size["longest_edge"]):
            raise ValueError("Reasoner min_pixels exceeds the processor maximum")
        size["shortest_edge"] = min_pixels
        image_processor.size = type(image_processor.size)(**size)

    def save_pretrained(self, output_dir: str | Path) -> None:
        root = Path(output_dir)
        config = dict(self.processor_config)
        validate_processor_config(config)
        self._save_inputs(root)
        config.update(processor_class="HumaniomProcessor",
                      auto_map={"AutoProcessor": "processing_humaniom.HumaniomProcessor"})
        if self._auto_class and type(self).__module__.endswith(".processing_humaniom"):
            from transformers.dynamic_module_utils import custom_object_save

            custom_object_save(self, root, config=config)
        (root / "processor_config.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8",
        )

    def _save_inputs(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        reasoner_root = root / REASONER_PROCESSOR_DIR
        self.processor.save_pretrained(str(reasoner_root))
        manifest = {
            "schema": PROCESSOR_SCHEMA,
            "variant": "qwen3_5_ltx_moe",
            "action_token": ACTION_TOKEN,
            "action_token_id": int(self.action_token_id),
            "tool_name": "generator",
            "tool_invocation_mode": self.tool_invocation_mode,
            "semantic_source_text": ACTION_SEED_TEXT,
            "semantic_source_token_ids": list(
                self.semantic_source_token_ids
            ),
            "tokenizer_vocab_before": int(self.tokenizer_vocab_before),
            "reasoner_processor": REASONER_PROCESSOR_DIR,
        }
        (root / PROCESSOR_MANIFEST).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, local_files_only=True, **kwargs):
        return cls(**_processor_inputs(pretrained_model_name_or_path, local_files_only=local_files_only))


class HumaniomProcessor(_ReasonerProcessor):
    """Add observation processing and physical action decoding for trained policies."""

    model_input_names = [
        *VideoActionProcessorBase.model_input_names,
        "reasoner_input_ids",
        "reasoner_attention_mask",
        "reasoner_pixel_values",
        "reasoner_image_grid_thw",
        "reasoner_mm_token_type_ids",
    ]

    def __init__(
        self,
        *,
        source: str,
        processor: Any,
        action_token_id: int,
        semantic_source_token_ids: tuple[int, ...],
        tokenizer_vocab_before: int,
        generator_processor: VideoActionProcessorBase | None = None,
    ) -> None:
        super().__init__(source=source, processor=processor, action_token_id=action_token_id,
                         semantic_source_token_ids=semantic_source_token_ids,
                         tokenizer_vocab_before=tokenizer_vocab_before)
        self.generator_processor = generator_processor

    @property
    def processor_config(self) -> dict[str, Any]:
        if self.generator_processor is None:
            return {}
        return self.generator_processor.processor_config

    def __call__(
        self,
        *,
        observations: list[dict[str, Any]] | dict[str, Any] | None = None,
        instruction: str | None = None,
        images=None,
        image_config=None,
        padding: bool = True,
        return_tensors: str = "pt",
        **kwargs,
    ) -> BatchFeature:
        """Prepare LTX inputs and an independently sized current-image Qwen request."""

        if observations is None:
            if instruction is None:
                raise ValueError("Provide an instruction or observations")
            return super().__call__(instruction=instruction, images=images, image_config=image_config)
        if instruction is not None or images is not None or image_config is not None:
            raise ValueError("Pass observations or instruction inputs separately")
        if self.generator_processor is None:
            raise RuntimeError(
                "Raw-observation inference requires a checkpoint-owned "
                "generator Processor contract"
            )
        if isinstance(observations, dict):
            observations = [observations]
        if not observations:
            raise ValueError("observations must be non-empty")
        generator_inputs = self.generator_processor(
            observations=observations,
            padding=padding,
            return_tensors=return_tensors,
            **kwargs,
        )
        state_config = self.processor_config.get("state", {})
        if state_config.get("enabled", False):
            # The shared current-state Processor returns [B,D]; LTX consumes
            # an explicit state-token axis, matching the training collator.
            shape = (len(observations), int(state_config.get("horizon", 1)),
                     int(state_config["dim"]))
            for key in ("state", "state_dim_mask"):
                value = generator_inputs[key]
                if value.ndim == 2 and shape[1] == 1:
                    value = value.unsqueeze(1)
                if tuple(value.shape) != shape:
                    raise ValueError(f"Unified {key} must have shape {shape}, got {tuple(value.shape)}")
                generator_inputs[key] = value
        image_keys = reasoner_image_keys(self.processor_config.get("reasoner"))
        reasoner_image_config = self.processor_config.get("reasoner", {}).get("image")
        reasoner_items = []
        for index, observation in enumerate(observations):
            if reasoner_image_config is not None:
                raw_images = observation.get("images", observation)
                images = tuple(_lookup_image(raw_images, key) for key in image_keys)
            else:
                images = _reasoner_images_from_generator_inputs(
                    generator_inputs,
                    sample_index=index,
                    image_keys=image_keys,
                    processor_config=self.generator_processor.processor_config,
                )
            reasoner_items.append(
                self.prepare_policy_inputs(
                    images=images,
                    instruction=_observation_instruction(observation),
                )
            )
        generator_inputs.data.update(
            _batch_reasoner_inputs(
                reasoner_items,
                pad_token_id=self.pad_token_id,
            )
        )
        return generator_inputs

    def post_process_actions(
        self,
        action_values,
        *,
        observations: list[dict[str, Any]] | dict[str, Any],
    ):
        if self.generator_processor is None:
            raise RuntimeError(
                "Action post-processing requires a checkpoint-owned "
                "generator Processor contract"
            )
        return self.generator_processor.post_process_actions(
            action_values,
            observations=observations,
        )

    def save_pretrained(self, output_dir: str | Path) -> None:
        root = Path(output_dir)
        source = Path(self.source)
        if source.resolve() != root.resolve():
            self._save_policy_inputs(source, root)
        super().save_pretrained(root)

    def _save_policy_inputs(self, source: Path, root: Path) -> None:
        """Copy only the assets used by this processor and its observation adapter."""
        files = []
        config = source / "config.json"
        if config.is_file() and json.loads(config.read_text(encoding="utf-8")).get("humaniom_inference_profile"):
            files.extend(("humaniom_inference.json", "example.npz"))
        artifacts = self.processor_config.get("artifacts", {})
        for key in ("action_norm", "state_norm"):
            if artifacts.get(key):
                relative = Path(artifacts[key])
                if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".json":
                    raise ValueError(f"Invalid normalization file: {relative}")
                files.append(relative)
        for name in files:
            src, dst = source / name, root / name
            if not src.is_file():
                raise FileNotFoundError(f"Missing policy input: {src}")
            if (dst.is_symlink() or not dst.resolve().is_relative_to(root.resolve())
                    or (dst.exists() and dst.stat().st_nlink > 1)):
                raise ValueError(f"Refusing to overwrite linked policy input: {dst}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        *,
        local_files_only: bool = True,
        **kwargs,
    ) -> "HumaniomProcessor":
        del kwargs
        return load_unified_processor(
            pretrained_model_name_or_path,
            local_files_only=local_files_only,
        )


def _processor_inputs(
    pretrained_path: str | Path,
    *,
    local_files_only: bool = True,
) -> dict[str, Any]:
    from humaniom.models.components.qwen_vl.qwen35_dependency import (
        require_qwen35_transformers,
    )

    source = str(pretrained_path).strip()
    if not source:
        raise ValueError("Expected a local Humaniom checkpoint directory")
    source_root = Path(source)
    manifest_path = source_root / PROCESSOR_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("reasoner_processor", REASONER_PROCESSOR_DIR) != REASONER_PROCESSOR_DIR:
        raise ValueError(f"Expected {REASONER_PROCESSOR_DIR} in {manifest_path}")
    config_path = source_root / "processor_config.json"
    if config_path.is_file():
        validate_processor_config(json.loads(config_path.read_text(encoding="utf-8")))
    processor_source = source_root / REASONER_PROCESSOR_DIR
    if not processor_source.is_dir():
        raise FileNotFoundError(f"Missing checkpoint processor: {processor_source}")

    transformers_module = require_qwen35_transformers()
    try:
        processor = transformers_module.Qwen3VLProcessor.from_pretrained(
            str(processor_source),
            local_files_only=local_files_only,
            trust_remote_code=False,
        )
    except (ImportError, KeyError, ValueError) as exc:
        raise RuntimeError(
            f"Cannot load the checkpoint processor from {processor_source}"
        ) from exc
    tokenizer = processor.tokenizer
    token_id = _exact_token_id(tokenizer, ACTION_TOKEN)
    if token_id is None:
        raise ValueError("Tokenizer does not expose atomic <exec_action>")
    encoded = tokenizer.encode(ACTION_TOKEN, add_special_tokens=False)
    if [int(value) for value in encoded] != [int(token_id)]:
        raise ValueError("Unified-RG <exec_action> token must remain atomic")
    _validate_processor_manifest(manifest, token_id=int(token_id))
    semantic_ids = tuple(int(value) for value in manifest["semantic_source_token_ids"])
    return dict(
        source=source,
        processor=processor,
        action_token_id=int(token_id),
        semantic_source_token_ids=semantic_ids,
        tokenizer_vocab_before=int(manifest["tokenizer_vocab_before"]),
    )


def load_unified_processor(
    pretrained_path: str | Path,
    *,
    local_files_only: bool = True,
) -> HumaniomProcessor:
    inputs = _processor_inputs(pretrained_path, local_files_only=local_files_only)
    source_root = Path(inputs["source"])
    config = source_root / "processor_config.json"
    metadata = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
    if metadata.keys() - {"auto_map", "processor_class"}:
        if "reasoner" in metadata:
            reasoner_image_keys(metadata["reasoner"])
        inputs["generator_processor"] = VideoActionProcessorBase.from_pretrained(source_root)
    return HumaniomProcessor(**inputs)


def _batch_reasoner_inputs(
    items: list[dict[str, torch.Tensor]],
    *,
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    batch_size = len(items)
    max_tokens = max(int(item["input_ids"].shape[-1]) for item in items)
    input_ids = torch.full(
        (batch_size, max_tokens),
        int(pad_token_id),
        dtype=items[0]["input_ids"].dtype,
    )
    attention_mask = torch.zeros(
        (batch_size, max_tokens),
        dtype=items[0]["attention_mask"].dtype,
    )
    token_types = torch.zeros(
        (batch_size, max_tokens),
        dtype=items[0]["mm_token_type_ids"].dtype,
    )
    for index, item in enumerate(items):
        length = int(item["input_ids"].shape[-1])
        input_ids[index, :length] = item["input_ids"][0]
        attention_mask[index, :length] = item["attention_mask"][0]
        token_types[index, :length] = item["mm_token_type_ids"][0]
    return {
        "reasoner_input_ids": input_ids,
        "reasoner_attention_mask": attention_mask,
        "reasoner_pixel_values": torch.cat(
            [item["pixel_values"] for item in items],
            dim=0,
        ),
        "reasoner_image_grid_thw": torch.cat(
            [item["image_grid_thw"] for item in items],
            dim=0,
        ),
        "reasoner_mm_token_type_ids": token_types,
    }


def _observation_instruction(observation: dict[str, Any]) -> str:
    fields = {"task", "prompt", "instruction"}.intersection(observation)
    if len(fields) != 1 or "instructions" in observation:
        raise ValueError("Expected one instruction field: task, prompt or instruction")
    value = observation[fields.pop()]
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a non-empty instruction string")
    return value


def _resize_reasoner_images(
    images: Sequence[Any],
    config: dict[str, Any],
) -> tuple[Image.Image, ...]:
    """Resize RGB images directly with Pillow bicubic, without a Generator intermediate."""

    if not isinstance(config, dict) or config.get("resize_mode", "stretch") != "stretch":
        raise ValueError("Reasoner image config requires resize_mode=stretch")
    width, height = config.get("width"), config.get("height")
    if any(type(size) is not int or size <= 0 for size in (width, height)):
        raise ValueError("Reasoner image height and width must be positive integers")
    resized = []
    for value in images:
        if isinstance(value, Image.Image):
            image = value.convert("RGB")
        else:
            tensor = value.detach().cpu() if torch.is_tensor(value) else torch.as_tensor(np.asarray(value).copy())
            if tensor.ndim == 2:
                tensor = tensor.unsqueeze(0)
            elif tensor.ndim == 3 and not (
                int(tensor.shape[0]) in {1, 3, 4} and int(tensor.shape[-1]) not in {1, 3, 4}
            ):
                tensor = tensor.permute(2, 0, 1)
            if tensor.ndim != 3 or int(tensor.shape[0]) not in {1, 3, 4}:
                raise ValueError("Each Reasoner image must be HW, HWC, or CHW with 1, 3, or 4 channels")
            if tensor.dtype != torch.uint8:
                tensor = tensor.float()
                if tensor.numel() and float(tensor.max()) <= 1.0:
                    tensor = tensor * 255.0
                tensor = tensor.round().clamp(0, 255).to(torch.uint8)
            if int(tensor.shape[0]) == 1:
                tensor = tensor.expand(3, -1, -1)
            image = Image.fromarray(tensor[:3].permute(1, 2, 0).contiguous().numpy())
        resized.append(image.resize((width, height), resample=Image.Resampling.BICUBIC))
    return tuple(resized)


def _reasoner_images_from_generator_inputs(
    generator_inputs: BatchFeature,
    *,
    sample_index: int,
    image_keys: Sequence[str],
    processor_config: dict[str, Any],
) -> tuple[torch.Tensor, ...]:
    order = [
        str(value) for value in processor_config.get("image", {}).get("order", [])
    ]
    canonical_order = [
        value.removeprefix("observation.images.") for value in order
    ]
    video_config = processor_config.get("video", {})
    history_frames = int(video_config.get("history_frames", 0))
    future_frames = int(video_config.get("future_frames", 1))
    frames_per_view = history_frames + 1 + future_frames
    video_values = generator_inputs.get("video_values")
    if not torch.is_tensor(video_values) or video_values.ndim != 5:
        raise ValueError("Generator Processor returned invalid video_values")
    images = []
    for image_key in image_keys:
        canonical_key = str(image_key).removeprefix("observation.images.")
        try:
            view_index = canonical_order.index(canonical_key)
        except ValueError as exc:
            raise ValueError(
                f"Reasoner image key {image_key!r} is absent from LTX image.order"
            ) from exc
        frame_index = view_index * frames_per_view + history_frames
        if frame_index >= int(video_values.shape[2]):
            raise ValueError(
                "Generator video layout is shorter than image.order contract"
            )
        frame = video_values[int(sample_index), :, frame_index]
        images.append(
            ((frame.float() + 1.0) * 127.5).clamp(0.0, 255.0)
        )
    return tuple(images)


def _exact_token_id(tokenizer, token: str) -> int | None:
    token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None:
        return None
    token_id = int(token_id)
    if tokenizer.convert_ids_to_tokens(token_id) != token:
        return None
    return token_id


def _validate_processor_manifest(
    manifest: dict[str, Any],
    *,
    token_id: int,
) -> None:
    expected = {
        "schema": PROCESSOR_SCHEMA,
        "variant": "qwen3_5_ltx_moe",
        "action_token": ACTION_TOKEN,
        "action_token_id": int(token_id),
        "tool_name": "generator",
        "tool_invocation_mode": TOOL_INVOCATION_MODE,
    }
    mismatches = {
        key: (value, manifest.get(key))
        for key, value in expected.items()
        if manifest.get(key) != value
    }
    if mismatches:
        raise ValueError(
            "Unified processor manifest does not match its tokenizer: "
            f"{mismatches}"
        )
    semantic_ids = manifest.get("semantic_source_token_ids")
    if not isinstance(semantic_ids, list) or not semantic_ids:
        raise ValueError(
            "Unified processor manifest has no semantic source token ids"
        )


HumaniomProcessor.register_for_auto_class("AutoProcessor")


__all__ = [
    "ACTION_TOKEN",
    "PROCESSOR_MANIFEST",
    "PROCESSOR_SCHEMA",
    "HumaniomProcessor",
    "load_unified_processor",
]
