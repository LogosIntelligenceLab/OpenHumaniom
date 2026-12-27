"""Unified policy facade used by deployment servers and direct callers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from deployment.model_server.base_policy import BasePolicy

from .config import ResolvedInferenceConfig, load_inference_config, resolve_inference_config
from .registry import get_policy_loader


class Policy(BasePolicy):
    """Model-family-neutral policy with a single ``from_pretrained`` entrypoint."""

    def __init__(
        self,
        implementation: object,
        *,
        metadata: dict[str, Any] | None = None,
        resolved_config: ResolvedInferenceConfig,
    ) -> None:
        self._implementation = implementation
        self.metadata = dict(metadata or {})
        self.resolved_config = resolved_config

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path | None = None,
        *,
        config_path: str | Path | None = None,
        overrides: list[str] | None = None,
        checkpoint: str | None = None,
        device: str | None = None,
        host: str | None = None,
        port: int | None = None,
        allow_dangerous_overrides: bool = False,
    ) -> "Policy":
        """Load a policy and all model-specific defaults from its package."""

        config = None
        source_path = None
        if config_path is not None:
            source_path = Path(config_path)
            config = load_inference_config(source_path, overrides)
        elif overrides:
            raise ValueError("Dotlist overrides require config_path")
        resolved = resolve_inference_config(
            model_path=model_path,
            config=config,
            config_path=source_path,
            checkpoint=checkpoint,
            device=device,
            host=host,
            port=port,
            allow_dangerous_overrides=allow_dangerous_overrides,
        )
        return cls.from_resolved_config(resolved)

    @classmethod
    def from_resolved_config(cls, config: ResolvedInferenceConfig) -> "Policy":
        loader = get_policy_loader(config.loader_key)
        implementation, metadata = loader(config)
        return cls(implementation, metadata=metadata, resolved_config=config)

    def predict(self, observation: dict[str, Any]) -> dict[str, Any]:
        """Run one policy request using the implementation's current inference API."""

        return self._implementation.predict(observation)

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Implement the deployment ``BasePolicy`` contract."""

        return self.predict(obs)

    def reset(self) -> None:
        reset = getattr(self._implementation, "reset", None)
        if reset is not None:
            reset()

    def __getattr__(self, name: str) -> Any:
        if name == "_implementation":
            raise AttributeError(name)
        return getattr(self._implementation, name)
