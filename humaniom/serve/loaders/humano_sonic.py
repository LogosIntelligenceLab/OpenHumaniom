"""HUMANO-Joint adapter for the official simulator HTTP policy server."""
import logging
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from humaniom.contracts.humano import (
    ACTION_DIM, CAMERA, DATASET, FPS, HORIZON, IMAGE_PREPROCESSING, LAYOUT, ROBOT, SOURCE_HW,
    STATE_DIM, VIDEO_FPS, validate_generator,
)
from humaniom.contracts.image_geometry import validate_source_image_geometry
from humaniom.contracts.video_action import validate_benchmark_statistics
from humaniom.data.state.input import normalize_state_tensor
from humaniom.data.vision.image_geometry import resize_and_pad_frames
from humaniom.models.capabilities.action_postprocessing import denormalize_actions


@dataclass(frozen=True)
class HumanoNorms:
    """Validate the paired SONIC action and state statistics before loading weights."""
    action: dict
    state: dict

    def __post_init__(self):
        validate_benchmark_statistics(self.action, ACTION_DIM, 'Native SONIC action norm')
        validate_benchmark_statistics(self.state['state'], STATE_DIM, 'Native SONIC state norm')


def inspect_checkpoint(checkpoint):
    """Require saved native labels, timebase, images, norms and robot identity."""
    metadata, norms = _read_checkpoint(checkpoint)
    return dict(metadata, action_norm=norms.action, state_norm=norms.state)


def _read_checkpoint(checkpoint):
    root = Path(checkpoint).resolve(strict=True)

    def read(relative):
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError('Native SONIC checkpoint artifact escapes its package')
        return json.loads(path.read_text())

    config = read('config.json')
    generator = config.get('generator_config', {})
    if config.get('model_type') != 'unified':
        raise ValueError('HUMANO requires a Unified checkpoint')
    validate_generator(generator)
    training = read('training_config.json')
    data = training['data']
    if (data['action']['layout'], data['action']['future_steps'], data['action']['target_fps'],
            data['state']['max_dim'], data['state']['horizon'], data['state']['anchor']) != (
            LAYOUT, HORIZON, FPS, STATE_DIM, 1, 'current'):
        raise ValueError('Native SONIC saved training state/action clock differs')
    if (data['norm']['method'] != 'mean_std' or data['norm']['by_robot']
            or training['training']['rtc']['enabled']
            or training['model']['unified']['t5_text_conditioning_enabled']):
        raise ValueError('Native SONIC requires stateless Qwen-only language and global mean/std norms')
    if any(backend != 'flash_attention_2' for backend in (
            generator.get('attention_backend'), training['model']['ltx']['attention_backend'],
            training['model']['unified']['attention_backend'])):
        raise ValueError('Native SONIC inference requires both trained FA2 backends')
    summary = read('artifacts/data/data_module_summary.json')
    geometries = summary['image_geometries']
    if len(geometries) != 1:
        raise ValueError('Native SONIC requires one checkpoint-owned ego image geometry')
    geometry = validate_source_image_geometry(geometries[0], [dict(source_key=CAMERA, output_hw=list(SOURCE_HW))])
    video = data['video']
    if (geometry['schema'] != IMAGE_PREPROCESSING
            or geometry['canvas_hw'] != [video['height'], video['width']]
            or geometry['canvas_hw'] != [generator['video_height'], generator['video_width']]
            or (video['fps'], video['future_frames'], video['sparse_history_frames']) != (VIDEO_FPS, 16, 0)):
        raise ValueError('Native SONIC checkpoint image or video clock differs from training')
    manifest = read('artifacts/norm/manifest.json')
    if manifest['missing'] or manifest['interface'] != dict(
            action_layout=LAYOUT, action_dim=ACTION_DIM, future_action_steps=HORIZON, target_action_fps=FPS):
        raise ValueError('Native SONIC checkpoint norm manifest differs from the action contract')
    norms = HumanoNorms(action=read(manifest['items']['action']['artifact_path']),
                        state=read(manifest['items']['state']['artifact_path']))
    metadata = dict(checkpoint=str(root), geometry=geometry, training=training,
                    model_horizon=HORIZON, response_horizon=40, action_fps=FPS)
    return metadata, norms


class HumanoSonicPolicy:
    """Keep the HUMANO raw state and Dex3 joint action interface."""
    action_dim, source_hw = ACTION_DIM, SOURCE_HW
    state_parts = (('left_leg', 6), ('right_leg', 6), ('waist', 3), ('left_arm', 7),
                   ('left_hand', 7), ('right_arm', 7), ('right_hand', 7), ('projected_gravity', 3))

    def __init__(self, model, processor, *, device, geometry, norms: HumanoNorms,
                 num_inference_steps=5, seed=42):
        self.model, self.processor = model, processor
        self.device, self.geometry = str(device), geometry
        self.action_norm = {key: norms.action[key] for key in ('mean', 'std')}
        self.state_norm = norms.state
        self.steps, self.seed = int(num_inference_steps), int(seed)
        if self.steps < 1:
            raise ValueError('Native SONIC denoising steps must be positive')
        self.reset()

    def reset(self):
        self.rng = torch.Generator(device=self.device).manual_seed(self.seed)

    def prepare(self, observation):
        image = np.asarray(observation['image']['ego_view'])
        if (image.shape != (*self.source_hw, 3) or not np.isfinite(image).all()
                or image.min() < 0 or image.max() > 255):
            raise ValueError(f'Native SONIC requires finite RGB with shape{self.source_hw}x3')
        frame = resize_and_pad_frames(
            torch.as_tensor(image.copy()).permute(2, 0, 1), source_hw=self.source_hw,
            canvas_hw=self.geometry['canvas_hw'], scale_denominator=self.geometry['scale_denominator'],
            scale_numerator=self.geometry.get('scale_numerator', 1),
        )
        video = frame * 2 - 1
        state = []
        for name, width in self.state_parts:
            values = np.asarray(observation['state'][name], dtype=np.float32)
            if values.shape != (width,) or not np.isfinite(values).all():
                raise ValueError(f'Native SONIC state.{name} requires {width} finite values')
            state.append(values)
        state = torch.from_numpy(np.concatenate(state)).reshape(1, 1, STATE_DIM)
        mask = torch.ones_like(state, dtype=torch.bool)
        state = normalize_state_tensor(state, mask, self.state_norm)
        inputs = dict(video_values=video[None, :, None].expand(1, 3, 17, *video.shape[-2:]),
            video_view_indices=torch.full((1, 17), 64, dtype=torch.long),
            robot_names=[ROBOT], action_dim_mask=torch.ones(1, self.action_dim, dtype=torch.bool),
            state=state, state_dim_mask=mask, state_token_mask=torch.ones(1, 1, dtype=torch.bool),
            has_state=torch.ones(1, dtype=torch.bool))
        if self.model.config.dataset_specific_mlp_enabled:
            inputs['dataset_mlp_names'] = [DATASET]
        reasoner = self.processor.prepare_policy_inputs(instruction=observation['instruction'],
            images=[((video + 1) * 127.5).clamp(0, 255)], image_geometry=self.geometry)
        inputs.update({f'reasoner_{key}': value for key, value in reasoner.items()})
        return inputs

    @torch.inference_mode()
    def predict(self, observation):
        inputs = {key: value.to(self.device) if torch.is_tensor(value) else value
                  for key, value in self.prepare(observation).items()}
        inputs['video_values'] = inputs['video_values'].to(dtype=self.model.dtype)
        rng = self.rng
        if observation.get('inference_seed') is not None:
            rng = torch.Generator(device=self.device).manual_seed(int(observation['inference_seed']))
        generated = self.model.generate_actions(**inputs, num_inference_steps=self.steps,
            generator=rng, return_predicted_video=False)
        values = generated.action_values.detach().float().cpu().numpy()
        if values.shape != (1, HORIZON, self.action_dim) or not np.isfinite(values).all():
            raise ValueError(f'Native SONIC model must produce finite H80x{self.action_dim} predictions')
        result = denormalize_actions(values[0], self.action_norm)[:40]
        if not np.isfinite(result).all():
            raise ValueError('Native SONIC action denormalization produced nonfinite values')
        return np.ascontiguousarray(result, dtype=np.float32)


def load_runtime(metadata, *, device):
    """Load the Unified model with the saved attention and VAE settings."""
    from humaniom.models.families.unified.modeling_unified import UnifiedQwen35LTXMoEModel
    from humaniom.models.families.unified.processing_unified import load_unified_processor

    from humaniom.serve.loaders.transformers_auto import load_exact_model

    checkpoint = metadata['checkpoint']
    processor = load_unified_processor(checkpoint, local_files_only=True)
    model = load_exact_model(UnifiedQwen35LTXMoEModel, checkpoint, device=device,
                             dtype=torch.bfloat16, profile="Native SONIC")
    model.reasoner.set_attn_implementation('flash_attention_2')
    tf32 = bool(metadata['training']['optimizer']['tf32'])
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    model.eval().requires_grad_(False)
    model.prepare_for_inference(compile_vae_encode=metadata['training']['model']['ltx']['compile_vae_encode'])
    return model, processor


def load_policy(checkpoint, *, device='cuda:0', num_inference_steps=5, seed=42):
    """Create the SONIC policy used by humano.policy.server."""
    metadata, norms = _read_checkpoint(checkpoint)
    model, processor = load_runtime(metadata, device=device)
    logging.getLogger(__name__).info('HUMANO checkpoint=%s device=%s FA2/FA2 H80->40 action50Hz steps=%s seed=%s',
                                   checkpoint, device, num_inference_steps, seed)
    return HumanoSonicPolicy(model, processor, device=device, geometry=metadata['geometry'],
        norms=norms,
        num_inference_steps=num_inference_steps, seed=seed)


def load_registered_policy(config):
    """Use the same native observation and action contract through Policy.from_pretrained."""
    if config.adapter_key != LAYOUT:
        raise ValueError(f"HUMANO requires the {LAYOUT} adapter")
    root = config.package.root
    norm = Path(config.settings["artifacts"]["norm"]["resolved_path"])
    packaged = config.package.action_norm_path()
    if packaged is None or norm.resolve() != packaged.resolve():
        raise ValueError("HUMANO requires checkpoint-local normalization")
    steps = int(config.settings.get("performance", {}).get("video_denoise_steps", 5))
    policy = load_policy(root, device=config.device, num_inference_steps=steps, seed=config.seed)
    return policy, {"profile": config.loader_key, "denoising_steps": steps, "seed": config.seed}
