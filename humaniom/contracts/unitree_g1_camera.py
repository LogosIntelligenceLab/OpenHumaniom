"""G1 recorded camera keys, runtime names and model view IDs."""

from humaniom.contracts.image_geometry import source_image_geometry

CAMERAS = {
    "observation.images.head_left": ("head", 0),
    "observation.images.head_right": ("head_right", 1),
    "observation.images.left_wrist_rgb": ("wrist_l", 64),
    "observation.images.right_wrist_rgb": ("wrist_r", 65),
}

FLASH_CAMERA_HW = {
    "observation.images.head_left": [800, 928],
    "observation.images.left_wrist_rgb": [720, 1280],
    "observation.images.right_wrist_rgb": [720, 1280],
}


def g1_image_geometry(sizes, scale):
    """Resolve model views in slot order using the explicit source scale."""
    if scale not in ([3, 8], [1, 2]):
        raise ValueError("Expected G1 source_scale [3, 8] or [1, 2]")
    cameras = [{"source_key": k, "output_hw": sizes[k]} for k in CAMERAS if k in sizes]
    return source_image_geometry(cameras, scale_numerator=scale[0], scale_denominator=scale[1])


def flash_geometry():
    """The indexed Household25 reader has a fixed three-view camera profile."""
    return g1_image_geometry(FLASH_CAMERA_HW, [3, 8])


def model_camera_order(recorded_order):
    """Use the real left head plus every recorded wrist; keep source stereo intact."""
    selected = [key for key in recorded_order if key != "observation.images.head_right"]
    if not selected or selected[0] != "observation.images.head_left":
        raise ValueError("Model camera inputs require the left head first")
    if len(set(selected)) != len(selected) or any(key not in CAMERAS for key in selected):
        raise ValueError("Invalid recorded model camera identities")
    return selected
