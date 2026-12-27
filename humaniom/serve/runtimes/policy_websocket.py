from __future__ import annotations

import logging
import os
import socket

from humaniom.serve.config import ResolvedInferenceConfig
from humaniom.serve.policy import Policy

from .contracts import (
    HealthCheckResult,
    ServeLaunchPlan,
    ServeRequest,
    ServingRuntimeProtocol,
    ServingRuntimeSupport,
)


class PolicyWebSocketRuntime:
    key = "policy_websocket"

    def support(self) -> ServingRuntimeSupport:
        return ServingRuntimeSupport(supported_keys=(self.key,), default=self.key)

    def prepare(self, request: ServeRequest) -> ServeLaunchPlan:
        del request
        return ServeLaunchPlan(runtime_key=self.key, command=("policy-websocket",))

    def health_check(self, request: ServeRequest) -> HealthCheckResult:
        del request
        return HealthCheckResult(ready=True, message="policy_websocket ready")

    def print_summary(self, config: ResolvedInferenceConfig) -> None:
        print("# resolved serve summary")
        print(f"model={config.package.root}")
        print(
            "model_type="
            f"{config.package.model_config.get('model_type', 'unknown')}"
        )
        print(f"self_describing={str(config.package.is_self_describing).lower()}")
        print(f"runtime={config.runtime_key}")
        if config.loader_key is not None:
            print(f"loader={config.loader_key}")
        if config.adapter_key is not None:
            print(f"adapter={config.adapter_key}")
        print(f"device={config.device}")
        print(f"seed={config.seed}")
        print(f"server={config.server.host}:{config.server.port}")
        print(f"server_protocol={config.server.protocol}")
        print(f"image_decode_mode={config.server.image_decode_mode}")
        print(
            "client_endpoint="
            f"ws://{_advertised_host(config.server.host)}:{config.server.port}"
        )
        artifacts = config.settings.get("artifacts", {})
        norm = artifacts.get("norm", {}).get("resolved_path")
        if norm is not None:
            print(f"norm={norm}")
        text_embeddings = artifacts.get("text_embeddings", {}).get("resolved_path")
        if text_embeddings is not None:
            print(f"text_embeddings={text_embeddings}")
        denoise_steps = (
            config.settings.get("performance", {}).get("video_denoise_steps")
        )
        if denoise_steps is not None:
            print(f"video_denoise_steps={int(denoise_steps)}")
        action_mask = config.settings.get("policy", {}).get("action_mask", {})
        if action_mask.get("resolved_source_id"):
            print(f"action_mask_source={action_mask['resolved_source_id']}")
            print(f"action_mask_profile={action_mask['resolved_profile']}")
            print(
                "action_mask_active="
                f"{action_mask['resolved_active_dimensions_compact']} "
                f"({action_mask['resolved_active_dimension_count']})"
            )
        for warning in config.warnings:
            print(f"warning={warning}")

    def serve_foreground(self, config: ResolvedInferenceConfig) -> None:
        os.environ.update(config.environment)
        logging.basicConfig(level=logging.INFO, force=True)
        policy = Policy.from_resolved_config(config)
        server = _build_websocket_server(policy, config)
        logging.info("Serving on %s:%d", config.server.host, config.server.port)
        logging.info(
            "Client endpoint: ws://%s:%d",
            _advertised_host(config.server.host),
            config.server.port,
        )
        server.serve_forever()


def load_runtime() -> ServingRuntimeProtocol:
    return PolicyWebSocketRuntime()


def _build_websocket_server(policy: Policy, config: ResolvedInferenceConfig):
    from deployment.model_server.tools.websocket_policy_server import (
        WebsocketPolicyServer,
    )

    return WebsocketPolicyServer(
        policy=policy,
        host=config.server.host,
        port=config.server.port,
        metadata=policy.metadata,
        send_initial_metadata=config.server.send_initial_metadata,
        image_decode_mode=config.server.image_decode_mode,
    )


def _advertised_host(bind_host: str) -> str:
    host = str(bind_host or "").strip()
    if host not in {"", "0.0.0.0", "::"}:
        return host
    hostname = socket.gethostname()
    try:
        return socket.gethostbyname(hostname)
    except OSError:
        return hostname
