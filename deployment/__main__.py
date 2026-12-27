"""Run a standalone Humaniom policy server, replay an observation or launch G1."""

import argparse
import json
import os
from pathlib import Path
import sys

import yaml

from deployment.runtime.config import load_config


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["g1"]:
        from deployment.robots.unitree_g1.application import main as g1_main

        return g1_main(argv[1:])

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "server", "replay"])
    parser.add_argument("backend", choices=["unified_native"])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--task", required=True, help="Prompt key in the server YAML")
    parser.add_argument("--checkpoint", type=Path, help="Final Trainer checkpoint for check/server")
    parser.add_argument("--urdf", type=Path, help="ACone TCP kinematics URDF")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--observation-file", type=Path, help="Recorded NPZ for replay")
    parser.add_argument("--action-trace", type=Path, help="Opt-in numeric server diagnostics")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config, args.task)
        robot, launch, model = config["robot"], config["launch"], config["models"][args.backend]
        port = args.port if args.port is not None else launch["port"]
        gpu = args.gpu if args.gpu is not None else launch["gpu"]
        if gpu < 0 or not 0 < port <= 65535:
            parser.error("Expected a non-negative GPU index and a valid TCP port")
        if args.mode == "replay":
            if not args.observation_file or args.checkpoint or args.urdf or args.gpu is not None or args.action_trace:
                parser.error("Replay requires --observation-file and no model or GPU options")
            from deployment.runtime.sources import replay

            return replay(config, args.host, port, args.observation_file)
        if not args.checkpoint or args.observation_file or (args.mode == "check" and args.action_trace):
            parser.error("Use --checkpoint for check/server and --action-trace only with server")
        if robot["key"] == "acone":
            urdf = args.urdf or model["acone_tcp_urdf"]
            if not urdf or not Path(urdf).expanduser().is_file():
                parser.error("ACone requires --urdf or a valid acone_tcp_urdf file")
            model["acone_tcp_urdf"] = str(Path(urdf).expanduser().resolve(strict=True))
        elif args.urdf:
            parser.error("--urdf only applies to ACone")
        if args.mode == "server":
            # Select the GPU before importing the model or initializing CUDA.
            os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                              TOKENIZERS_PARALLELISM="false", NO_ALBUMENTATIONS_UPDATE="1")
        from deployment.runtime.checkpoint import local_path, validate_arm

        checkpoint = local_path(args.checkpoint)
        validate_arm(checkpoint, robot["key"], model["task_prompt"])
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))

    summary = dict(backend=args.backend, checkpoint=str(checkpoint), robot=robot["key"], task=args.task,
                   gpu=gpu, device="cuda:0", host=args.host, port=port, layout=robot["layout"],
                   fps=robot["fps"], horizon=model["horizon"], denoise_steps=model["denoise_steps"],
                   urdf=model.get("acone_tcp_urdf"), motion=False, **config["workflow"])
    print(json.dumps(summary, indent=2), flush=True)
    if args.mode == "check":
        return

    from deployment.model_server.unified import run_server
    from deployment.recording import action_trace

    if args.action_trace:
        action_trace.configure(args.action_trace, summary)
    try:
        run_server(config, args.backend, checkpoint, "cuda:0", args.host, port)
    finally:
        action_trace.close()


if __name__ == "__main__":
    main()
