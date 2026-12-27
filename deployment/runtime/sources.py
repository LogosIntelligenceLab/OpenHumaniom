"""Read recorded observations without device access."""

import numpy as np


def saved_observation(path, layout):
    """Load an explicitly exported validation observation without pickle or hardware."""
    from .contracts import LAYOUTS, observation
    cameras = LAYOUTS[layout]["cameras"]
    with np.load(path, allow_pickle=False) as source:
        if set(source.files) != {"state", "prompt", *cameras}:
            raise ValueError("Validation observation file fields do not match the selected layout")
        result = {"layout": layout, "state": source["state"], "prompt": str(source["prompt"].item()),
                  "images": {name: source[name] for name in cameras}}
    observation(result, layout)
    return result


def replay(config, host, port, path):
    """Submit a recorded sample twice and verify the committed prefix without actuation."""
    import time

    from deployment.model_server.client import RemotePolicy
    from .contracts import LAYOUTS, rtc_settings

    robot = config["robot"]
    obs = saved_observation(path, robot["layout"])
    if obs["prompt"] != robot["warmup_prompt"]:
        raise ValueError("Recorded prompt differs from the selected task")
    contract = LAYOUTS[robot["layout"]]
    with RemotePolicy(host, port, "unified_native", robot) as policy:
        metadata = policy.metadata
        if (metadata["horizon"] != config["models"]["unified_native"]["horizon"]
                or metadata["image_color"] != "RGB"
                or any(metadata[key] != contract[key] for key in ("state_dim", "action_dim"))):
            raise ValueError("Unexpected policy observation or action contract")
        settings = config["workflow"]
        steps = rtc_settings(settings, metadata, robot["execution_steps"])
        actions, _ = policy.submit(obs).result(timeout=policy.timeout)
        prefix = actions[:steps].copy()
        policy.publish_observation(obs)
        deadline = time.monotonic() + policy.timeout
        while (future := policy.submit_latest(prefix, settings["rtc_max_observation_age_s"])) is None:
            if time.monotonic() >= deadline:
                raise TimeoutError("No fresh prepared observation")
            time.sleep(.001)
        result, _ = future.result(timeout=policy.timeout)
        if not np.array_equal(result[:steps], prefix):
            raise ValueError("Prepared inference changed the committed prefix")
        policy.reset()
        print(f"checkpoint={metadata['checkpoint']} layout={robot['layout']} "
              f"actions={result.shape} rtc_prefix_steps={steps} motion=false")
