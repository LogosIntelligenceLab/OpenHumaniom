"""Schema-driven batch collation for humaniom data modules."""

from __future__ import annotations

from typing import Any

import torch

from humaniom.data.contracts import (
    BatchField,
    BatchSchema,
    joint_vlm_video_action_v1_schema,
    video_action_v2_schema,
)
class SchemaCollator:
    """Execute the collation operations declared by a BatchSchema.

    Operations intentionally mirror the historical Wan video-action collator.
    The schema controls key order and dispatch; it does not sample data,
    normalize tensors, or alter sample values.
    """

    _SUPPORTED_OPERATIONS = {
        "action_component_mask",
        "cat",
        "list",
        "optional_list",
        "pad_sequence",
        "pad_text",
        "sample_valid",
        "stack",
    }

    def __init__(self, schema: BatchSchema, *, strict_keys: bool = False):
        self.schema = schema
        self.strict_keys = bool(strict_keys)
        self._fields = {field.key: field for field in schema.fields}
        if len(self._fields) != len(schema.fields):
            raise ValueError(f"Batch schema {schema.name!r} contains duplicate field keys")

        order = schema.collation_order or tuple(field.key for field in schema.fields)
        unknown = [key for key in order if key not in self._fields]
        missing = [key for key in self._fields if key not in order]
        if unknown or missing:
            raise ValueError(
                f"Batch schema {schema.name!r} has invalid collation_order: "
                f"unknown={unknown}, missing={missing}"
            )
        unsupported = sorted(
            {
                field.collate
                for field in schema.fields
                if field.collate not in self._SUPPORTED_OPERATIONS
            }
        )
        if unsupported:
            raise ValueError(f"Batch schema {schema.name!r} has unsupported collate operations: {unsupported}")
        self._order = tuple(order)

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        if not examples:
            raise ValueError(
                f"Cannot collate an empty batch for schema {self.schema.name!r}"
            )
        if self.strict_keys:
            self._validate_known_keys(examples)
        self._validate_stack_shapes(examples)
        batch: dict[str, Any] = {}
        for key in self._order:
            field = self._fields[key]
            value = self._collate_field(examples, field)
            if value is not None:
                batch[key] = value
        return batch

    def _collate_field(self, examples: list[dict[str, Any]], field: BatchField) -> Any:
        present = [field.key in example for example in examples]
        if field.required and not all(present):
            missing = [index for index, has_key in enumerate(present) if not has_key]
            raise KeyError(
                f"Required batch field {field.key!r} is missing from examples {missing} "
                f"for schema {self.schema.name!r}."
            )
        if field.collate not in {
            "action_component_mask",
            "list",
            "optional_list",
        }:
            if not any(present):
                return None
            if not all(present):
                missing = [index for index, has_key in enumerate(present) if not has_key]
                raise ValueError(
                    f"Batch field {field.key!r} has mixed presence across examples; "
                    f"missing from examples {missing}."
                )

        operation = field.collate
        if operation == "action_component_mask":
            if not any(present):
                return None
            masks = []
            for example in examples:
                actions = example["future_actions"]
                mask = example.get(field.key)
                mask = torch.ones_like(actions, dtype=torch.bool) if mask is None else torch.as_tensor(mask, dtype=torch.bool)
                if mask.shape != actions.shape:
                    raise ValueError(f"{field.key} must match future_actions [B,T,D]")
                masks.append(mask)
            return torch.cat(masks, dim=0)
        if operation == "stack":
            return torch.stack([example[field.key] for example in examples], dim=0)
        if operation == "cat":
            return torch.cat([example[field.key] for example in examples], dim=0)
        if operation == "pad_sequence":
            return _pad_sequence_batch(
                examples,
                field.key,
                self.schema.defaults.get("pad_values", {}).get(field.key, 0),
            )
        if operation == "list":
            default = self.schema.defaults.get(field.key)
            return [example.get(field.key, default) for example in examples]
        if operation == "optional_list":
            if not any(present):
                return None
            if not all(present):
                missing = [index for index, has_key in enumerate(present) if not has_key]
                raise ValueError(
                    f"Batch metadata field {field.key!r} has mixed presence across examples; "
                    f"missing from examples {missing}."
                )
            return [example[field.key] for example in examples]
        if operation == "pad_text":
            return _pad_text_embedding_batch(examples, field.key)
        if operation == "sample_valid":
            return torch.as_tensor(
                [bool(torch.as_tensor(example.get(field.key, True)).item()) for example in examples],
                dtype=torch.bool,
            )
        raise AssertionError(f"unreachable collate operation: {operation}")

    def _validate_known_keys(self, examples: list[dict[str, Any]]) -> None:
        known = set(self._fields)
        for index, example in enumerate(examples):
            unknown = sorted(set(example) - known)
            if unknown:
                raise ValueError(
                    f"Unknown sample field(s) for schema {self.schema.name!r} "
                    f"in example {index}: {unknown}"
                )

    def _validate_stack_shapes(self, examples: list[dict[str, Any]]) -> None:
        """Report source/repo/bucket context before a generic torch.stack error."""

        for field in self.schema.fields:
            if field.collate != "stack":
                continue
            shaped = [
                (index, tuple(example[field.key].shape))
                for index, example in enumerate(examples)
                if example.get(field.key) is not None and hasattr(example[field.key], "shape")
            ]
            distinct = sorted({shape for _, shape in shaped})
            if len(distinct) <= 1:
                continue
            details = [
                {
                    "example": index,
                    "source_id": examples[index].get("source_id"),
                    "repo_id": examples[index].get("repo_id"),
                    "shape_bucket_id": examples[index].get("shape_bucket_id"),
                    "shape": shape,
                }
                for index, shape in shaped
            ]
            raise ValueError(
                "Shape-bucket collation mismatch before stack: "
                f"field={field.key!r} examples={details}"
            )


class JointVLMVideoActionDataCollator(SchemaCollator):
    """Encode all current third-person views and collate one G1 batch."""

    def __init__(
        self,
        schema: BatchSchema | None = None,
        *,
        pad_token_id: int = 0,
        processor_bundle: Any | None = None,
        third_view_id_start: int | None = None,
        first_view_id_start: int | None = None,
        first_view_fallback_sources: list[str] | None = None,
        unknown_view_id_start: int = 128,
        reasoner_image_config: dict[str, Any] | None = None,
    ) -> None:
        resolved = schema or joint_vlm_video_action_v1_schema(
            pad_token_id=pad_token_id
        )
        if resolved.name != "joint_vlm_video_action_v1":
            raise ValueError(
                "JointVLMVideoActionDataCollator requires "
                "joint_vlm_video_action_v1"
            )
        super().__init__(resolved, strict_keys=True)
        boundaries = (third_view_id_start, first_view_id_start)
        if processor_bundle is None and any(value is not None for value in boundaries):
            raise ValueError(
                "Joint Reasoner view boundaries require processor_bundle"
            )
        if processor_bundle is not None and any(value is None for value in boundaries):
            raise ValueError(
                "Joint Reasoner encoding requires both third/first view boundaries"
            )
        if (
            third_view_id_start is not None
            and first_view_id_start is not None
            and int(first_view_id_start) <= int(third_view_id_start)
        ):
            raise ValueError("first_view_id_start must exceed third_view_id_start")
        self.processor_bundle = processor_bundle
        self.reasoner_image_config = reasoner_image_config
        self.first_view_fallback_sources = frozenset(first_view_fallback_sources or [])
        self.unknown_view_id_start = int(unknown_view_id_start)
        self.third_view_id_start = (
            None if third_view_id_start is None else int(third_view_id_start)
        )
        self.first_view_id_start = (
            None if first_view_id_start is None else int(first_view_id_start)
        )

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        if self.processor_bundle is not None:
            examples = [self._encode_reasoner_fields(example) for example in examples]
        return super().__call__(examples)

    def _encode_reasoner_fields(self, sample: dict[str, Any]) -> dict[str, Any]:
        # Missing source language stays empty; current images still condition the policy.
        instruction = str(sample.get("task") or "").strip()
        if self.reasoner_image_config is not None and "_reasoner_current_images" not in sample:
            raise ValueError("Fixed Reasoner images require native current-frame payloads from the shared video reader")
        images = _select_joint_current_third_views(
            sample,
            third_view_id_start=int(self.third_view_id_start),
            first_view_id_start=int(self.first_view_id_start),
            allow_first_view_fallback=str(sample.get('source_id', '')) in self.first_view_fallback_sources,
            unknown_view_id_start=self.unknown_view_id_start,
        )
        if self.reasoner_image_config is not None:
            # Selected training frames are already in 0..255 pixel units.
            images = tuple(image.round().clamp(0, 255).to(torch.uint8) for image in images)
        image_kwargs = (
            {"image_config": self.reasoner_image_config}
            if self.reasoner_image_config is not None else {}
        )
        geometry = sample.get("_image_geometry")
        if geometry is not None:
            image_kwargs["image_geometry"] = geometry
        encoded = self.processor_bundle.prepare_policy_inputs(
            images=images,
            instruction=instruction,
            **image_kwargs,
        )
        result = dict(sample)
        result.pop("_reasoner_current_images", None)
        result.pop("_image_geometry", None)
        result.pop("text_emb", None)
        for key, value in encoded.items():
            result[f"reasoner_{key}"] = torch.as_tensor(value)
        required = {
            "reasoner_input_ids",
            "reasoner_attention_mask",
            "reasoner_pixel_values",
            "reasoner_image_grid_thw",
            "reasoner_mm_token_type_ids",
        }
        missing = sorted(required - set(result))
        if missing:
            raise KeyError(f"Reasoner processor omitted fields: {missing}")
        return result


class VideoActionDataCollator(SchemaCollator):
    """SchemaCollator configured for the current Wan video-action batch."""

    def __init__(self, schema: BatchSchema | None = None):
        super().__init__(schema or video_action_v2_schema())


def _pad_text_embedding_batch(examples: list[dict[str, Any]], key: str) -> torch.Tensor:
    max_text_len = max(int(example[key].shape[1]) for example in examples)
    text_batch = []
    for example in examples:
        text_emb = example[key]
        if int(text_emb.shape[1]) < max_text_len:
            pad = torch.zeros(
                (1, max_text_len - int(text_emb.shape[1]), int(text_emb.shape[-1])),
                dtype=text_emb.dtype,
            )
            text_emb = torch.cat([text_emb, pad], dim=1)
        text_batch.append(text_emb)
    return torch.cat(text_batch, dim=0)


def _pad_sequence_batch(
    examples: list[dict[str, Any]],
    key: str,
    pad_value: int | float,
) -> torch.Tensor:
    tensors = [torch.as_tensor(example[key]) for example in examples]
    max_length = max(int(tensor.shape[-1]) for tensor in tensors)
    padded = [
        torch.nn.functional.pad(
            tensor,
            (0, max_length - int(tensor.shape[-1])),
            value=pad_value,
        )
        for tensor in tensors
    ]
    return torch.cat(padded, dim=0)


def _select_joint_current_third_views(
    sample: dict[str, Any],
    *,
    third_view_id_start: int,
    first_view_id_start: int,
    allow_first_view_fallback: bool = False,
    unknown_view_id_start: int = 128,
) -> tuple[torch.Tensor, ...]:
    raw_current = sample.get("_reasoner_current_images")
    if raw_current is not None:
        frames = [torch.as_tensor(row["pixels"]) for row in raw_current]
        if any(frame.ndim != 3 or frame.shape[0] != 3 or frame.dtype != torch.uint8 for frame in frames):
            raise ValueError("Native Reasoner current images must be CHW uint8 RGB")
        indices = torch.tensor([int(row["view_id"]) for row in raw_current])
        padding = torch.tensor([bool(row["is_pad"]) for row in raw_current])
    else:
        video = torch.as_tensor(sample["current_video"])
        indices = torch.as_tensor(sample["current_view_indices"]).flatten()
        padding = torch.as_tensor(
            sample.get("current_video_is_pad", torch.zeros_like(indices)), dtype=torch.bool,
        ).flatten()
        if video.ndim != 4 or int(video.shape[0]) != 3:
            raise ValueError("G1 current_video must be [C,T,H,W]")
        if int(video.shape[1]) != int(indices.numel()):
            raise ValueError("current_video and current_view_indices disagree")
        frames = None
    if int(padding.numel()) != int(indices.numel()):
        raise ValueError("current_video_is_pad and current_view_indices disagree")
    if int(first_view_id_start) <= int(third_view_id_start):
        raise ValueError("first_view_id_start must exceed third_view_id_start")

    position_by_view_id: dict[int, int] = {}
    for position, (view_id, is_pad) in enumerate(
        zip(indices.tolist(), padding.tolist(), strict=True)
    ):
        view_id = int(view_id)
        if bool(is_pad) or not (
            int(third_view_id_start) <= view_id < int(first_view_id_start)
        ):
            continue
        if view_id in position_by_view_id:
            raise ValueError(
                "G1 found duplicate valid current frames for a third-person view; "
                f"view_id={view_id} source={sample.get('source_yaml')!r} "
                f"repo={sample.get('repo_id')!r} "
                f"bucket={sample.get('shape_bucket_id')!r}"
            )
        position_by_view_id[view_id] = int(position)

    if not position_by_view_id and allow_first_view_fallback:
        # Wrist-only datasets keep their first-person camera IDs.
        for position, (view_id, is_pad) in enumerate(zip(indices.tolist(), padding.tolist(), strict=True)):
            if not is_pad and int(first_view_id_start) <= view_id < int(unknown_view_id_start):
                if view_id in position_by_view_id:
                    raise ValueError(f'Duplicate current first-person view: {view_id}')
                position_by_view_id[view_id] = position
    if not position_by_view_id:
        raise ValueError(
            "[missing_reasoner_view] G1 requires at least one valid current scene frame "
            "or an explicitly allowed first-person fallback; "
            f"range=[{int(third_view_id_start)}, {int(first_view_id_start)}) "
            f"view_ids={indices.tolist()} source={sample.get('source_yaml')!r} "
            f"repo={sample.get('repo_id')!r} "
            f"bucket={sample.get('shape_bucket_id')!r}"
        )
    return tuple(
        frames[position_by_view_id[view_id]] if frames is not None else
        ((video[:, position_by_view_id[view_id]].float() + 1.0) * 127.5).clamp(0.0, 255.0)
        for view_id in sorted(position_by_view_id)
    )
