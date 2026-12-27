"""Load portable Transformers checkpoints with built-in model classes."""

from __future__ import annotations

from typing import Any

import torch

from humaniom.serve.config import ResolvedInferenceConfig


def _auto_classes():
    from humaniom.models.families.unified.modeling_unified import UnifiedQwen35LTXMoEModel
    from humaniom.models.families.unified.processing_unified import HumaniomProcessor

    return UnifiedQwen35LTXMoEModel, HumaniomProcessor


def load_exact_model(model_class, checkpoint, *, device, dtype, profile):
    model, info = model_class.from_pretrained(
        checkpoint, local_files_only=True, dtype=dtype, device_map=device, output_loading_info=True,
    )
    failures = {key: info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
                if info.get(key)}
    if failures:
        raise ValueError(f"{profile} checkpoint did not load exactly: {failures}")
    return model


class TransformersAutoPolicy:
    """Adapt the portable AutoModel/AutoProcessor API to the server policy."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        *,
        device: str,
        num_inference_steps: int,
        seed: int | None = None,
    ) -> None:
        self.model = model
        self.processor = processor
        self.device = str(device)
        self.num_inference_steps = int(num_inference_steps)
        self.seed = None if seed is None else int(seed)

    @property
    def image_key_mapping(self) -> dict[str, int]:
        config = dict(getattr(self.processor, "processor_config", {}) or {})
        return {
            str(key): int(value)
            for key, value in dict(
                config.get("image", {}).get("mapping", {}) or {}
            ).items()
        }

    @property
    def image_key_order(self) -> list[str]:
        config = dict(getattr(self.processor, "processor_config", {}) or {})
        return [
            str(value)
            for value in config.get("image", {}).get("order", [])
        ]

    def predict(self, observation: dict[str, Any]) -> dict[str, Any]:
        inputs = self.processor(
            observations=[observation],
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        generator = None
        if self.seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(
                self.seed
            )
        with torch.inference_mode():
            generated = self.model.generate_actions(
                **inputs,
                num_inference_steps=self.num_inference_steps,
                generator=generator,
                return_predicted_video=False,
            )
        actions = self.processor.post_process_actions(
            generated.action_values,
            observations=[observation],
        )
        return {"actions": actions[0]}

    def reset(self) -> None:
        return None


def load_policy(config: ResolvedInferenceConfig) -> tuple[object, dict]:
    """Load the checkpoint and processor using the local Unified implementation."""

    config.package.require_capability("action_prediction", 1)
    config.package.validate_portable_code()
    if config.package.model_config.get("model_type") != "unified":
        raise ValueError("Expected a Unified checkpoint")
    model_class, processor_class = _auto_classes()
    root = str(config.package.root)
    processor = processor_class.from_pretrained(root, local_files_only=True)
    model = load_exact_model(model_class, root, device=config.device, dtype="auto", profile="Unified")
    model.eval()
    performance = dict(config.settings.get("performance", {}) or {})
    prepare_for_inference = getattr(model, "prepare_for_inference", None)
    if callable(prepare_for_inference):
        prepare_for_inference(
            compile_vae_encode=bool(
                performance.get("compile_vae_encode", False)
            )
        )
    policy = TransformersAutoPolicy(
        model,
        processor,
        device=config.device,
        num_inference_steps=int(performance.get("video_denoise_steps", 5)),
        seed=getattr(config, "seed", None),
    )
    metadata = dict(config.settings.get("metadata", {}) or {})
    metadata.update(
        {
            "loader": config.loader_key,
            "adapter": config.adapter_key,
            "model_path": str(config.package.root),
        }
    )
    return policy, metadata
