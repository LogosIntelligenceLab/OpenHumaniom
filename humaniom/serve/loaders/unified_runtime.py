"""Local Unified policies with benchmark-specific data contracts."""

from pathlib import Path


def load_unified_runtime(root: Path, contract: dict, norms: dict, *, device: str,
                         steps: int, seed: int | None, profile: str):
    from humaniom.models.capabilities.processing_video_action import VideoActionProcessorBase
    from humaniom.models.families.unified.modeling_unified import UnifiedQwen35LTXMoEModel
    from humaniom.models.families.unified.processing_unified import HumaniomProcessor
    from humaniom.serve.loaders.transformers_auto import TransformersAutoPolicy, load_exact_model

    processor = HumaniomProcessor.from_pretrained(root, local_files_only=True)
    processor.generator_processor = VideoActionProcessorBase(
        checkpoint_dir=root, processor_config=contract,
        action_norm=norms["action"], state_norm=norms["state"],
    )
    model = load_exact_model(UnifiedQwen35LTXMoEModel, root, device=device, dtype="auto", profile=profile)
    model.eval()
    model.prepare_for_inference(compile_vae_encode=False)
    return TransformersAutoPolicy(model, processor, device=device, num_inference_steps=steps, seed=seed)
