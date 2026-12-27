"""Read G1 camera identities and image geometry from prepared datasets."""

import json
from dataclasses import dataclass

from humaniom.contracts.unitree_g1_camera import CAMERAS, model_camera_order


@dataclass(frozen=True)
class CameraViewIds:
    """Picklable producer-owned camera IDs for training and shape contracts."""

    mapping: dict
    base_camera: str

    def __call__(self, episode_index, key=None):
        selected = self.base_camera if key is None else key
        if selected not in self.mapping:
            raise ValueError(f"Camera is absent from the producer contract: {selected}")
        return self.mapping[selected]


def camera_view_ids(path, cameras):
    """Require producer-owned camera order and slot identities."""
    if not path.is_file():
        raise ValueError("G1 manifest requires a producer camera contract")
    report = json.loads(path.read_text())
    schema = "unitree_g1_camera_contract_v1"
    if report.get("schema") != schema:
        raise ValueError("G1 producer camera schema differs")
    expected = {key: slot for key, (_, slot) in CAMERAS.items()}
    records = report.get("cameras", [])
    order = [record.get("key") for record in records]
    if (order != cameras or report.get("order") != cameras or not cameras
            or report.get("base_camera") != cameras[0] or cameras[0] != "observation.images.head_left"):
        raise ValueError("G1 producer camera order/base differs")
    mapping = {record["key"]: record.get("slot_id") for record in records}
    if len(mapping) != len(records) or any(key not in expected or expected[key] != value for key, value in mapping.items()):
        raise ValueError("G1 producer camera slot identity differs")
    return CameraViewIds(mapping, cameras[0])


def camera_image_geometry(ctx, info, cameras):
    """Resolve the recorded left-head policy and required source scaling."""
    metadata, cfg = dict(ctx.data_config.meta or {}), ctx.data_config
    policy = metadata.get("image_preprocessing")
    if policy is None:
        raise ValueError("G1 requires an explicit image_preprocessing policy")
    from humaniom.contracts.image_geometry import SOURCE_SCALE_NUMERATORS, SOURCE_SCALE_POLICIES, source_image_geometry

    selection = metadata.get("camera_selection", "left_head_and_recorded_wrists")
    if selection not in ("left_head_and_recorded_wrists", "head_left_only", "left_head_and_selected_recorded_wrists"):
        raise ValueError("Unknown G1 camera selection policy")
    expected = (["observation.images.head_left"] if selection == "head_left_only"
                else model_camera_order(cameras))
    if selection == "left_head_and_selected_recorded_wrists":
        chosen = list(cfg.select_video_keys or [])
        if not chosen or chosen[0] != "observation.images.head_left":
            raise ValueError("Explicit recorded-wrist selection requires the left head view")
        expected = [key for key in expected if key in chosen]
    if policy not in SOURCE_SCALE_POLICIES or cfg.select_video_keys != expected or not set(expected) <= set(cameras):
        raise ValueError("G1 image inputs differ from the explicit camera selection policy")
    geometry = source_image_geometry(
        [{"source_key": key, "output_hw": info["features"][key]["shape"][:2]} for key in cfg.select_video_keys],
        scale_denominator=SOURCE_SCALE_POLICIES[policy], scale_numerator=SOURCE_SCALE_NUMERATORS.get(policy, 1),
    )
    if tuple(ctx.target_image_size or ()) != tuple(geometry["canvas_hw"]) or ctx.image_transforms is not None:
        raise ValueError("G1 images require the declared canvas and data.video.transform=none")
    return geometry
