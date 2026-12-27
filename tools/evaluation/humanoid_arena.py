"""Serve a HumanoidArena SONIC policy to the simulator's LeRobot HTTP client."""

import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import torch

from humaniom.serve.loaders.arena_sonic import CAMERA, ROBOT, load_policy


INSTRUCTIONS = {
    "HOI_football": "Kick the football into the goal.",
    "HOI_double_desk": "Put the hammer from the right table into the basket on the left table.",
    "HOI_pp_box": "Move the box from the table onto the shelf.",
    "HSI_open_door": "Open the door.",
    "HSI_sit_sofa": "Sit on the sofa.",
    "HSI_boxing": "Strike the green markers on the punching bag.",
    "HSI_vision_navi": "Avoid obstacles and move to the yellow marked area.",
}


def infer(policy, observation: dict, task: str) -> np.ndarray:
    state = np.asarray(observation["state"], dtype=np.float32)
    if state.shape != (64,) or not np.isfinite(state).all():
        raise ValueError("Expected 64 finite state values")
    image = observation["images"]["front"]
    shape = image["shape"]
    if (image["dtype"] != "uint8" or len(shape) != 3 or shape[-1] != 3
            or any(type(n) is not int or n <= 0 for n in shape)):
        raise ValueError("Expected an HWC uint8 front image")
    rgb = np.frombuffer(base64.b64decode(image["data_b64"], validate=True), dtype=np.uint8)
    result = policy.predict({"images": {CAMERA: rgb.reshape(shape).copy()}, "state": state,
                             "task": INSTRUCTIONS[task], "robot_name": ROBOT})
    actions = np.asarray(result["actions"], dtype=np.float32)
    if actions.shape != (20, 40) or not np.isfinite(actions).all():
        raise RuntimeError("Invalid SONIC reference pose chunk")
    return actions


def make_server(policy, task: str, port: int) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                size = int(self.headers["Content-Length"])
                if not 0 <= size <= 16 * 1024**2:
                    return self.send_error(413)
                request = json.loads(self.rfile.read(size))
                if self.path == "/reset":
                    policy.reset()
                    if request.get("seed") is not None:
                        torch.manual_seed(int(request["seed"]))
                    result = {"ok": True}
                elif self.path == "/infer":
                    actions = infer(policy, request["observation"], task)
                    result = {"action_chunk": actions.tolist()}
                else:
                    return self.send_error(404)
            except (KeyError, ValueError, TypeError) as error:
                return self.send_error(400, explain=str(error))
            payload = json.dumps(result, allow_nan=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return HTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", choices=INSTRUCTIONS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args()
    policy = load_policy(args.checkpoint.resolve(), args.device)
    with make_server(policy, args.task, args.port) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
