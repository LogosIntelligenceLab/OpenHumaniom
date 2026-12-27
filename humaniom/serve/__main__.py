"""Serve a self-describing humaniom policy package."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from humaniom.config.structured import ConfigError, safe_dump_yaml

from .artifacts import CheckpointPackageError
from .config import load_inference_config, resolve_inference_config
from .runtimes import get_runtime

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve a self-describing humaniom policy package.",
    )
    parser.add_argument("--model", help="Checkpoint directory or run directory.")
    parser.add_argument("--config", type=Path, help="Optional inference YAML for the selected policy or explicit overrides.")
    parser.add_argument("--checkpoint", help="auto|final|latest|<step>|checkpoint-<step>")
    parser.add_argument(
        "--runtime",
        help="Serving runtime key or auto.",
    )
    parser.add_argument("--device", help="Runtime device, for example cuda or cuda:0.")
    parser.add_argument("--host", help="Websocket bind host.")
    parser.add_argument("--port", type=int, help="Websocket bind port.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve and validate without loading the model.")
    parser.add_argument("--print-resolved", action="store_true", help="Print the resolved inference config.")
    parser.add_argument(
        "--allow-dangerous-overrides",
        action="store_true",
        help="Allow explicit norm, adapter, action-layout, or image-mapping changes.",
    )
    parser.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        default=[],
        help="Override a YAML value with dotted key=value syntax.",
    )
    parser.add_argument("overrides", nargs="*", help="Additional dotted key=value overrides.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    overrides = [*args.set_overrides, *args.overrides]
    try:
        config = None
        if args.config is not None:
            config = load_inference_config(args.config, overrides)
        elif overrides:
            raise ConfigError("Dotlist overrides require --config")
        resolved = resolve_inference_config(
            model_path=args.model,
            config=config,
            config_path=args.config,
            checkpoint=args.checkpoint,
            runtime_key=args.runtime,
            device=args.device,
            host=args.host,
            port=args.port,
            allow_dangerous_overrides=bool(args.allow_dangerous_overrides),
        )
        runtime = get_runtime(resolved.runtime_key)
        runtime.print_summary(resolved)
        if args.print_resolved:
            print(safe_dump_yaml(resolved.to_dict()).rstrip())
        if args.dry_run:
            print("# mode=dry-run; model weights were not loaded")
            return 0

        exit_status = runtime.serve_foreground(resolved)
        return 0 if exit_status is None else int(exit_status)
    except (ConfigError, CheckpointPackageError, FileNotFoundError, KeyError, ValueError) as exc:
        print(f"serve config error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
