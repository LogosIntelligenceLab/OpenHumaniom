"""Optimizer, dtype, CFG, and scheduler behavior for video training."""

from __future__ import annotations

import torch

from humaniom.data.text.embeddings import build_text_embedding_store


def _floored_cosine(optimizer, warmup_steps, total_steps, floor_lr):
    """Keep the HF cosine and its checkpoint format, clamping only the decay."""
    from transformers import get_cosine_schedule_with_warmup

    bases = [float(group.get("initial_lr", group["lr"])) for group in optimizer.param_groups]
    if not all(0 < floor_lr <= base for base in bases):
        raise ValueError("decay_floor_lr must be positive and at most each parameter group's base LR")
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    def clamp(cosine, ratio):
        def scale(step):
            if step < warmup_steps:
                return cosine(step)
            return max(ratio, cosine(min(step, total_steps)))

        return scale

    scheduler.lr_lambdas = [
        clamp(cosine, floor_lr / base)
        for cosine, base in zip(scheduler.lr_lambdas, bases, strict=True)
    ]
    return scheduler


class TrainerOptimizationMixin:
    def get_decay_parameter_names(self, model) -> list[str]:
        """Honor explicit parameter-level no-weight-decay contracts."""

        decay_names = list(super().get_decay_parameter_names(model))
        explicit_no_decay = {
            name
            for name, parameter in model.named_parameters()
            if bool(getattr(parameter, "_no_weight_decay", False))
        }
        return [name for name in decay_names if name not in explicit_no_decay]

    def _maybe_cast_vae(self) -> None:
        """Cast the frozen VAE on the video submodel or the root model."""
        model_ref = self._unwrap_model(self.model)
        video_model = getattr(model_ref, "video_model", None)
        owner = video_model if hasattr(video_model, "vae") else model_ref
        if not hasattr(owner, "vae") or not getattr(getattr(model_ref, "config", None), "freeze_vae", False):
            return
        target_dtype = self._resolve_requested_dtype("vae_cast_dtype", default="bf16")
        if target_dtype is None:
            return
        try:
            owner.vae.to(dtype=target_dtype)
        except Exception:
            pass

    def _resolve_requested_dtype(self, flag_name: str, default: str = "") -> torch.dtype | None:
        dtype_flag = str(getattr(self.args, flag_name, default) or "").strip().lower()
        if dtype_flag in {"none", "null", "disable", "false", "0"}:
            return None
        if dtype_flag in {"bf16", "bfloat16"}:
            return torch.bfloat16
        if dtype_flag in {"fp16", "float16"}:
            return torch.float16
        if dtype_flag == "":
            if bool(getattr(self.args, "bf16", False)):
                return torch.bfloat16
            if bool(getattr(self.args, "fp16", False)):
                return torch.float16
        return None

    def _iter_video_trainable_modules(self, model_ref):
        if hasattr(model_ref, "video_model"):
            video_model = getattr(model_ref, "video_model", None)
            if video_model is not None:
                model_ref = video_model
        module_names = (
            "transformer",
            "text_proj",
            "view_embeddings",
            "view_embedding_proj",
            "cross_view_blocks",
        )
        for name in module_names:
            module = getattr(model_ref, name, None)
            if module is not None:
                yield name, module

    def _maybe_cast_trainable_modules(self) -> None:
        target_dtype = self._resolve_requested_dtype("transformer_cast_dtype", default="none")
        if target_dtype is None:
            return

        model_ref = self._unwrap_model(self.model)
        for _, module in self._iter_video_trainable_modules(model_ref):
            try:
                module.to(dtype=target_dtype)
            except Exception:
                pass

    def _unwrap_model(self, model):
        if hasattr(self, "accelerator"):
            try:
                return self.accelerator.unwrap_model(model)
            except Exception:
                pass
        return getattr(model, "module", model)

    @staticmethod
    def _is_latent_io_parameter(name: str) -> bool:
        normalized = str(name)
        if normalized.startswith("module."):
            normalized = normalized[len("module.") :]
        return normalized.startswith("transformer.patch_embedding.") or normalized.startswith("transformer.proj_out.")

    def create_optimizer(self):
        opt_model = (
            self.model_wrapped
            if getattr(self, "model_wrapped", None) is not None
            else self.model
        )
        latent_io_lr = getattr(self.args, "latent_io_learning_rate", None)
        if latent_io_lr is None:
            return super().create_optimizer()
        try:
            latent_io_lr = float(latent_io_lr)
        except (TypeError, ValueError, OverflowError):
            return super().create_optimizer()
        if latent_io_lr <= 0:
            return super().create_optimizer()

        if self.optimizer is not None:
            return self.optimizer

        decay_parameters = set(self.get_decay_parameter_names(opt_model))
        base_lr = float(self.args.learning_rate)
        optimizer_grouped_parameters = []
        group_specs = [
            (False, True, base_lr),
            (False, False, base_lr),
            (True, True, latent_io_lr),
            (True, False, latent_io_lr),
        ]
        for is_latent_io, use_decay, group_lr in group_specs:
            params = [
                parameter
                for name, parameter in opt_model.named_parameters()
                if parameter.requires_grad
                and self._is_latent_io_parameter(name) == is_latent_io
                and ((name in decay_parameters) == use_decay)
            ]
            if not params:
                continue
            optimizer_grouped_parameters.append(
                {
                    "params": params,
                    "weight_decay": (
                        float(self.args.weight_decay) if use_decay else 0.0
                    ),
                    "lr": group_lr,
                }
            )

        if self.optimizer_cls_and_kwargs is not None:
            optimizer_cls, optimizer_kwargs = self.optimizer_cls_and_kwargs
        else:
            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)

        if "params" in optimizer_kwargs:
            optimizer_grouped_parameters = optimizer_kwargs.pop("params")
        if "model" in optimizer_kwargs:
            optimizer_grouped_parameters = optimizer_kwargs.pop("model")
        if "optimizer_dict" in optimizer_kwargs:
            optimizer_grouped_parameters = optimizer_kwargs.pop("optimizer_dict")

        self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
        return self.optimizer

    def _reduce_scalar_for_logging(self, value: torch.Tensor) -> float:
        """Local-only scalar extraction. Avoid cross-device gather inside compute_loss
        to prevent blocking DeepSpeed Zero2 overlap_comm pipeline."""
        return float(value.detach().float().item())

    def _reduce_scalars_for_logging(self, values: dict[str, torch.Tensor]) -> dict[str, float]:
        """Copy local FP32 logging scalars together, once per device, without collectives."""
        groups: dict[torch.device, list[tuple[str, torch.Tensor]]] = {}
        for key, value in values.items():
            scalar = value.detach().float().reshape(())
            groups.setdefault(scalar.device, []).append((key, scalar))
        reduced = {}
        for entries in groups.values():
            scalars = torch.stack([value for _, value in entries]).cpu().tolist()
            reduced.update((key, float(value)) for (key, _), value in zip(entries, scalars))
        return {key: reduced[key] for key in values}

    def _get_train_cfg_text_embedding_store(self):
        if self._train_cfg_text_embedding_store is not None:
            return self._train_cfg_text_embedding_store
        cache_path = (
            list(getattr(self.args, "text_embedding_cache_paths", None) or [])
            or getattr(self.args, "text_embedding_cache_path", None)
        )
        if not cache_path:
            return None
        self._train_cfg_text_embedding_store = build_text_embedding_store(
            cache_path,
            cache_format=str(getattr(self.args, "text_embedding_cache_format", "auto") or "auto"),
            indexed_lru_size=int(getattr(self.args, "text_embedding_indexed_lru_size", 1024) or 1024),
        )
        return self._train_cfg_text_embedding_store

    def _encode_train_cfg_unconditional_embedding(
        self,
        model_ref,
        *,
        sequence_length: int,
        hidden_dim: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if not hasattr(model_ref, "_get_t5_prompt_embeds"):
            return None
        prompt = str(getattr(self.args, "train_cfg_unconditional_prompt", "") or "")
        try:
            encoded = model_ref._get_t5_prompt_embeds(
                prompt,
                device=device,
                dtype=torch.float32,
                num_videos_per_prompt=1,
                max_sequence_length=max(int(sequence_length), 1),
            )
        except Exception:
            return None
        if encoded.ndim == 3 and int(encoded.shape[0]) == 1:
            encoded = encoded.squeeze(0)
        if encoded.ndim != 2:
            return None
        if int(encoded.shape[-1]) != int(hidden_dim):
            return None
        return encoded.detach().to(device="cpu", dtype=torch.float32).contiguous()

    def _resolve_train_cfg_unconditional_embedding(self, model_ref, text_emb: torch.Tensor) -> torch.Tensor:
        if text_emb.ndim != 3:
            raise ValueError(f"CFG training expects batched text_emb [B, S, D], got {tuple(text_emb.shape)}")
        sequence_length = int(text_emb.shape[1])
        hidden_dim = int(text_emb.shape[2])

        cached = self._train_cfg_uncond_text_embedding_cpu
        if cached is not None and (int(cached.shape[0]), int(cached.shape[1])) != (sequence_length, hidden_dim):
            cached = None

        if cached is None:
            prompt = str(getattr(self.args, "train_cfg_unconditional_prompt", "") or "")
            store = self._get_train_cfg_text_embedding_store()
            if store is not None:
                cached = store.get(prompt)
                if cached is not None:
                    cached = cached.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if cached is None:
                cached = self._encode_train_cfg_unconditional_embedding(
                    model_ref,
                    sequence_length=sequence_length,
                    hidden_dim=hidden_dim,
                    device=text_emb.device,
                )
            if cached is None:
                cached = torch.zeros((sequence_length, hidden_dim), dtype=torch.float32)
                if not self._train_cfg_warned_zero_fallback and self.is_world_process_zero():
                    print(
                        "[warn][joint_vlm_video_action][train_cfg] unconditional prompt embedding unavailable; "
                        "fallback to zeros for CFG dropout.",
                        flush=True,
                    )
                self._train_cfg_warned_zero_fallback = True
            self._train_cfg_uncond_text_embedding_cpu = cached

        return cached.to(device=text_emb.device, dtype=text_emb.dtype)

    def _apply_train_cfg_text_dropout(self, model_ref, text_emb: torch.Tensor | None) -> tuple[torch.Tensor | None, float]:
        dropout_prob = self._train_cfg_dropout_prob()
        if dropout_prob <= 0.0 or text_emb is None:
            return text_emb, 0.0
        if not isinstance(text_emb, torch.Tensor):
            return text_emb, 0.0
        if text_emb.ndim != 3:
            return text_emb, 0.0

        batch_size = int(text_emb.shape[0])
        if batch_size <= 0:
            return text_emb, 0.0
        drop_mask = torch.rand(batch_size, device=text_emb.device) < dropout_prob
        dropped = int(drop_mask.sum().item())
        if dropped <= 0:
            return text_emb, 0.0

        unconditional_embedding = self._resolve_train_cfg_unconditional_embedding(model_ref, text_emb)
        dropped_text_emb = text_emb.clone()
        dropped_text_emb[drop_mask] = unconditional_embedding.unsqueeze(0).expand(dropped, -1, -1)
        return dropped_text_emb, float(dropped) / float(batch_size)

    def _use_wsd_scheduler(self) -> bool:
        scheduler_type_raw = getattr(self.args, "lr_scheduler_type", "")
        scheduler_type = str(scheduler_type_raw or "").strip().lower()
        scheduler_value = str(getattr(scheduler_type_raw, "value", "") or "").strip().lower()
        if scheduler_type in {"warmup_stable_decay", "wsd", "schedulertype.warmup_stable_decay"}:
            return True
        if scheduler_value in {"warmup_stable_decay", "wsd"}:
            return True
        return bool(getattr(self.args, "wsd_enable", False))

    def create_scheduler(self, num_training_steps: int, optimizer: torch.optim.Optimizer | None = None):
        options = getattr(self.args, "lr_scheduler_kwargs", None) or {}
        if "decay_floor_lr" in options:
            if self.args.lr_scheduler_type != "cosine" or self._use_wsd_scheduler() or len(options) != 1:
                raise ValueError("decay_floor_lr requires plain cosine with no other scheduler options")
            if self.lr_scheduler is None:
                self.lr_scheduler = _floored_cosine(
                    optimizer if optimizer is not None else self.optimizer,
                    self.args.get_warmup_steps(num_training_steps), num_training_steps,
                    float(options["decay_floor_lr"]),
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler
        if not self._use_wsd_scheduler():
            return super().create_scheduler(num_training_steps=num_training_steps, optimizer=optimizer)

        if self.lr_scheduler is not None:
            return self.lr_scheduler

        from torch.optim.lr_scheduler import LambdaLR

        optimizer = optimizer if optimizer is not None else self.optimizer
        if optimizer is None:
            raise RuntimeError("create_scheduler called before optimizer is created.")

        warmup_steps = int(self.args.get_warmup_steps(num_training_steps))
        post_warmup_steps = max(int(num_training_steps) - warmup_steps, 0)

        stable_steps = getattr(self.args, "wsd_stable_steps", None)
        decay_steps = getattr(self.args, "wsd_decay_steps", None)
        decay_ratio = float(getattr(self.args, "wsd_decay_ratio", 0.1) or 0.1)
        min_lr_ratio = float(getattr(self.args, "wsd_decay_min_lr_ratio", 0.0) or 0.0)
        user_specified_half_life = getattr(self.args, "wsd_decay_half_life_steps", None)

        if stable_steps is None and decay_steps is None:
            decay_steps = int(round(post_warmup_steps * decay_ratio))
        if decay_steps is None and stable_steps is not None:
            decay_steps = max(post_warmup_steps - int(stable_steps), 0)
        if stable_steps is None and decay_steps is not None:
            stable_steps = max(post_warmup_steps - int(decay_steps), 0)

        stable_steps = int(stable_steps or 0)
        decay_steps = int(decay_steps or 0)

        if user_specified_half_life is not None:
            half_life_steps = int(user_specified_half_life)
        elif decay_steps > 0:
            half_life_steps = max(1, int(decay_steps / 5))
        else:
            half_life_steps = 1

        if stable_steps + decay_steps > post_warmup_steps:
            raise ValueError(
                f"WSD steps mismatch: warmup={warmup_steps}, stable={stable_steps}, decay={decay_steps}, "
                f"total={num_training_steps} (post_warmup={post_warmup_steps})."
            )

        def lr_lambda(current_step: int) -> float:
            if warmup_steps > 0 and current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))

            after_warmup_step = current_step - warmup_steps
            if after_warmup_step < stable_steps:
                return 1.0

            decay_progress = after_warmup_step - stable_steps
            if decay_steps > 0 and decay_progress < decay_steps:
                factor = 0.5 ** (float(decay_progress) / float(half_life_steps))
            else:
                factor = 0.5 ** (float(decay_steps) / float(half_life_steps)) if decay_steps > 0 else 1.0

            if min_lr_ratio > 0.0:
                return max(min_lr_ratio, factor)
            return factor

        if self.is_world_process_zero():
            print(
                "[joint_vlm_video_action] Using WSD LR scheduler: "
                f"warmup={warmup_steps}, stable={stable_steps}, decay={decay_steps}, "
                f"total={num_training_steps}, half_life={half_life_steps}, min_ratio={min_lr_ratio}",
                flush=True,
            )

        self.lr_scheduler = LambdaLR(optimizer, lr_lambda, last_epoch=-1)
        return self.lr_scheduler
