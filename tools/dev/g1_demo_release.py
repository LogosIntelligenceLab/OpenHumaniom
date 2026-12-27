"""Stage the G1 humaniom workstation and board metadata without connecting to a robot."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from humaniom.contracts.unitree_g1_pose import HANDS_LAYOUT
from humaniom.serve.g1_contract import BACKEND, STATE_LAYOUT, VIEWS
from humaniom.serve.wbc.g1_wbc_common import REVISION, verify_source
from tools.dev.g1_deployment_bundle import prepare

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "configs/inference/humanoid/g1_demo_split.json"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def localize(value):
    if isinstance(value, dict):
        return {k: localize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [localize(v) for v in value]
    if isinstance(value, str) and value.startswith("@root/"):
        rel = Path(value[len("@root/"):])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("Invalid relative path")
        return str(ROOT / rel)
    return value


def render(profile, base):
    if (profile["version"] != 1 or profile["logos_revision"] != REVISION
            or set(profile["routes"]) != {"humaniom"} or set(profile["groups"]) != {"demo"}):
        raise ValueError("Expected a single humaniom release with LogosDeploy v1.3")
    record = localize(profile["routes"]["humaniom"])
    route, model = record["route"], record["model"]
    cfg = localize(profile["groups"][record["group"]])
    seq, online, wbc = cfg["task_sequence"], cfg["online"], cfg["wbc"]
    if ("split_config" in route or route["id"] != "demo18820_humaniom" or route["backend"] != BACKEND
            or route["wbc"] != "logos_v1_3" or model["wbc"] != route["wbc"]
            or wbc["name"] != route["wbc"] or wbc["provider"] != "cpu"
            or wbc["repo"] != wbc["bridge_repo"] or Path(wbc["repo"]) != ROOT / "third_party/logosdeploy"
            or not model["household_humaniom"] or model["denoise_steps"] != 2
            or model.get("state_layout") != STATE_LAYOUT or model.get("reference_layout") != HANDS_LAYOUT
            or tuple(model["source_views"]) != VIEWS or cfg["image_transport"] != "board_half_pad"
            or "checkpoint" in route or "checkpoint" in model or online["rtc_prefix_steps"] != 19
            or online["chunk_mode"] != "rtc" or seq["switch_mode"] != "continuous"
            or [t["source_number"] for t in seq["tasks"]] != [9, 22, 4]):
        raise ValueError("Incorrect humaniom deployment contract")
    cfg["models"] = {route["backend"]: model}
    route["config"] = str(base / "humaniom.yaml")
    return route, cfg


def check_logos(wbc):
    if wbc["name"] != "logos_v1_3":
        raise ValueError("Expected LogosDeploy v1.3")
    return verify_source(wbc["repo"], wbc["contract"])


def build(output, host_config, *, config):
    from deployment.runtime.checkpoint import selection

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output = output.resolve()
    profile = read(PROFILE)
    host = read(host_config)["split"]
    if any(host.get(k) != v for k, v in profile["split"].items()):
        raise ValueError("Unexpected split camera or device configuration")
    robot = Path(host["root"])
    if not host["ssh"] or not robot.is_absolute() or ".." in robot.parts:
        raise ValueError("Select a split host and an absolute robot deployment directory")
    route, cfg = render(profile, output / "workstation")
    selected = selection(config, "g1")
    model = cfg["models"][route["backend"]]
    route["checkpoint"] = model["checkpoint"] = selected["checkpoint"]
    check_logos(cfg["wbc"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "release"
        base = stage / "workstation"
        base.mkdir(parents=True)
        write(base / "host.json", {"split": host})
        write(base / "routes.json", {"humaniom": route})
        write(base / "humaniom.yaml", cfg)
        # Only the offline reader uses the temporary location.
        staged = dict(route, config=str(base / "humaniom.yaml"))
        board = stage / "board"
        prepare({"routes": [staged]}, robot, board)
        record = read(board / "contracts" / (route["id"] + ".json"))
        if "model.safetensors" not in record["weights"]:
            raise ValueError("Missing G1 model.safetensors")
        identities = {"humaniom": record["identity_sha256"]}
        write(stage / "identities.json", identities)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    return identities


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host-config", type=Path, required=True,
                        help="Local split configuration with the final robot deployment root")
    parser.add_argument("--config", type=Path, required=True, help="Explicit G1 Trainer checkpoint configuration")
    args = parser.parse_args()
    print(json.dumps(build(args.output, args.host_config, config=args.config)))
