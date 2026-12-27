"""Input adapter for the two single-task XMove policies."""
import json

import numpy as np

PICK = "G1WholebodyXMovePickTeleop-v0"
BEND = "G1WholebodyXMoveBendPickTeleop-v0"
BAD_PROMPT = "bend to pick up the cracker box"
PICK_PROMPT = "move forward to pick up the cracker box"


def single_task_stats(root, metadata, task):
    artifacts = metadata["processor"]["artifacts"]
    stats = {}
    for name in ("state", "action"):
        path = root / artifacts[name + "_norm"]
        value = json.loads(path.read_text())
        if [s["repo_id"] for s in value["meta"]["sources"]] != [task]:
            raise ValueError(f"Expected a single-task {name} norm for {task}")
        stats[name] = value
    return stats


class XMovePolicy:
    def __init__(self, policy, task, root, metadata):
        self.policy = policy
        self.task = task
        if task not in (PICK, BEND):
            raise ValueError("Expected an XMove single-task checkpoint")
        stats = single_task_stats(root, metadata, task)
        if any(np.any(np.asarray(stats["action"][key])[:7] != 0) for key in ("min", "max")):
            raise ValueError("Training includes left-hand actions")
        state = stats["state"]
        self.mean = np.asarray(state["mean"], dtype=np.float32)
        std = np.asarray(state["std"])
        if self.mean.shape != (32,) or std.shape != (32,) or not np.all(std[:7] < 0.003):
            raise ValueError("Unexpected SIMPLE state statistics")

    def reset(self):
        return self.policy.reset()

    def predict(self, observation):
        # The inactive left fingers have near-zero variance during FT. Feeding
        # their simulator rest pose directly creates a large normalized offset.
        state = np.asarray(observation["state"], dtype=np.float32).copy()
        state[:7] = self.mean[:7]
        text = observation["task"]
        if self.task == PICK and text.strip() == BAD_PROMPT:
            text = PICK_PROMPT
        return self.policy.predict({**observation, "state": state, "task": text})
