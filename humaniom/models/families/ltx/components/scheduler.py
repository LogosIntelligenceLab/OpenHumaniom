"""Flow-match Euler scheduler used by LTX generation.

This portable wrapper reproduces the deterministic schedule and Euler update
used by the Diffusers scheduler in Trainer open-loop evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class LTXSchedulerConfig:
    """Serializable scheduler fields required for generation."""

    num_train_timesteps: int = 1000
    base_image_seq_len: int = 1024
    base_shift: float = 0.95
    max_image_seq_len: int = 4096
    max_shift: float = 2.05
    shift_terminal: float = 0.1
    use_dynamic_shifting: bool = True
    shift: float = 1.0
    inference_sigma_endpoint: str = "inverse_num_steps"

    def __post_init__(self) -> None:
        if self.inference_sigma_endpoint not in {
            "inverse_num_steps",
            "training",
        }:
            raise ValueError(
                "inference_sigma_endpoint must be 'inverse_num_steps' or "
                f"'training', got {self.inference_sigma_endpoint!r}"
            )
        if (
            self.inference_sigma_endpoint == "training"
            and self.use_dynamic_shifting
        ):
            raise ValueError(
                "training inference_sigma_endpoint requires "
                "use_dynamic_shifting=False"
            )


def calculate_shift(
    image_seq_len: int,
    *,
    base_image_seq_len: int,
    max_image_seq_len: int,
    base_shift: float,
    max_shift: float,
) -> float:
    """Interpolate the resolution-dependent LTX schedule shift."""

    slope = (float(max_shift) - float(base_shift)) / (
        float(max_image_seq_len) - float(base_image_seq_len)
    )
    intercept = float(base_shift) - slope * float(base_image_seq_len)
    return float(image_seq_len) * slope + intercept


class LTXFlowMatchEulerScheduler:
    """Deterministic LTX flow-match Euler scheduler."""

    order = 1

    def __init__(self, config: LTXSchedulerConfig | None = None) -> None:
        self.config = config or LTXSchedulerConfig()
        self.timesteps = torch.empty(0, dtype=torch.float32)
        self.sigmas = torch.empty(0, dtype=torch.float32)
        self._step_index: int | None = None

    @classmethod
    def from_model_config(cls, config) -> "LTXFlowMatchEulerScheduler":
        """Construct a scheduler from ``LTXVideoActionConfig``."""

        return cls(
            LTXSchedulerConfig(
                num_train_timesteps=int(config.scheduler_num_train_timesteps),
                base_image_seq_len=int(config.scheduler_base_image_seq_len),
                base_shift=float(config.scheduler_base_shift),
                max_image_seq_len=int(config.scheduler_max_image_seq_len),
                max_shift=float(config.scheduler_max_shift),
                shift_terminal=float(config.scheduler_shift_terminal),
                use_dynamic_shifting=bool(
                    config.scheduler_use_dynamic_shifting
                ),
            )
        )

    def set_timesteps(
        self,
        num_inference_steps: int,
        *,
        image_seq_len: int,
        device: torch.device | str,
    ) -> torch.Tensor:
        """Prepare exactly ``num_inference_steps`` LTX Euler updates."""

        steps = int(num_inference_steps)
        if steps <= 0:
            raise ValueError("num_inference_steps must be positive")
        train_steps = int(self.config.num_train_timesteps)
        shift = float(self.config.shift)
        if self.config.inference_sigma_endpoint == "inverse_num_steps":
            sigmas = torch.linspace(
                1.0,
                1.0 / float(steps),
                steps,
                dtype=torch.float32,
            ).numpy()
            sigmas = np.array(sigmas).astype(np.float32)
        else:
            training_timesteps = np.linspace(
                1,
                train_steps,
                train_steps,
                dtype=np.float32,
            )[::-1].copy()
            training_sigmas = torch.from_numpy(training_timesteps)
            training_sigmas = training_sigmas / train_steps
            training_sigmas = (
                shift
                * training_sigmas
                / (1 + (shift - 1) * training_sigmas)
            )
            sigma_min = training_sigmas[-1].item()
            sigma_max = training_sigmas[0].item()
            timesteps = np.linspace(
                sigma_max * train_steps,
                sigma_min * train_steps,
                steps,
            )
            sigmas = timesteps / train_steps

        if self.config.use_dynamic_shifting:
            mu = calculate_shift(
                int(image_seq_len),
                base_image_seq_len=self.config.base_image_seq_len,
                max_image_seq_len=self.config.max_image_seq_len,
                base_shift=self.config.base_shift,
                max_shift=self.config.max_shift,
            )
            sigmas = math.exp(mu) / (
                math.exp(mu) + (1 / sigmas - 1) ** 1.0
            )
        else:
            sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)

        terminal = float(self.config.shift_terminal)
        # A single Euler update starts at full noise and ends at the appended
        # zero sigma. Terminal stretching has zero span in this case.
        if terminal and steps > 1:
            one_minus_sigmas = 1 - sigmas
            scale_factor = one_minus_sigmas[-1] / (1 - terminal)
            sigmas = 1 - one_minus_sigmas / scale_factor

        active_sigmas = torch.from_numpy(sigmas).to(
            dtype=torch.float32,
            device=device,
        )
        self.timesteps = active_sigmas * train_steps
        self.sigmas = torch.cat(
            [
                active_sigmas,
                torch.zeros(
                    1,
                    dtype=torch.float32,
                    device=active_sigmas.device,
                ),
            ]
        )
        self._step_index = None
        return self.timesteps

    def step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        """Apply one Euler update."""

        if self.timesteps.numel() == 0:
            raise RuntimeError("set_timesteps must be called before step")
        if self._step_index is None:
            indices = (
                self.timesteps
                == timestep.to(device=self.timesteps.device)
            ).nonzero(as_tuple=False)
            if not len(indices):
                raise ValueError("timestep is not in the active LTX schedule")
            position = 1 if len(indices) > 1 else 0
            self._step_index = int(indices[position].item())
        sigma = self.sigmas[self._step_index]
        sigma_next = self.sigmas[self._step_index + 1]
        previous = (
            sample.float()
            + (sigma_next - sigma) * model_output.float()
        )
        self._step_index += 1
        return previous
