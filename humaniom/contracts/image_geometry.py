"""Serializable source-scale image geometry, independent of tensor libraries."""

from __future__ import annotations


HALF_CENTER_PAD = "source_half_center_pad_v1"
QUARTER_CENTER_PAD = "source_quarter_center_pad_v1"
THREE_EIGHTHS_CENTER_PAD = "source_three_eighths_center_pad_v1"
THREE_QUARTERS_CENTER_PAD = "source_three_quarters_center_pad_v1"
FIVE_EIGHTHS_CENTER_PAD = "source_five_eighths_center_pad_v1"
SOURCE_SCALE_POLICIES = {HALF_CENTER_PAD: 2, QUARTER_CENTER_PAD: 4, THREE_EIGHTHS_CENTER_PAD: 8,
                         THREE_QUARTERS_CENTER_PAD: 4, FIVE_EIGHTHS_CENTER_PAD: 8}
SOURCE_SCALE_NUMERATORS = {THREE_EIGHTHS_CENTER_PAD: 3, THREE_QUARTERS_CENTER_PAD: 3,
                           FIVE_EIGHTHS_CENTER_PAD: 5}
SCALE_SCHEMAS = {(SOURCE_SCALE_NUMERATORS.get(schema, 1), den): schema
                 for schema, den in SOURCE_SCALE_POLICIES.items()}


def scaled_image_size(source_hw, numerator: int, denominator: int) -> tuple[int, int]:
    """Require exact integer dimensions for every supported source scale."""
    if (type(numerator) is not int or type(denominator) is not int
            or (numerator, denominator) not in SCALE_SCHEMAS):
        raise ValueError("Unsupported source image scale")
    if (not isinstance(source_hw, (list, tuple)) or len(source_hw) != 2
            or any(type(size) is not int or size < denominator or size % denominator for size in source_hw)):
        raise ValueError(f"Source dimensions must be positive multiples of {denominator}")
    height, width = source_hw
    return height * numerator // denominator, width * numerator // denominator


def source_image_geometry(cameras: list[dict], *, alignment: int = 32, scale_denominator: int = 2,
                          scale_numerator: int = 1) -> dict:
    """Center the scaled source images on one aligned canvas."""
    if type(alignment) is not int or alignment < 1 or not cameras:
        raise ValueError("Image geometry requires cameras and positive alignment")
    records = []
    for camera in cameras:
        source = camera["output_hw"]
        content = scaled_image_size(source, scale_numerator, scale_denominator)
        records.append({"source_key": camera["source_key"], "source_hw": list(source),
                        "content_hw": list(content)})
    if len({record["source_key"] for record in records}) != len(records):
        raise ValueError("Image geometry has duplicate camera identities")
    canvas = [((max(record["content_hw"][axis] for record in records) + alignment - 1)
               // alignment) * alignment for axis in (0, 1)]
    for record in records:
        dh, dw = [canvas[axis] - record["content_hw"][axis] for axis in (0, 1)]
        record["padding_tblr"] = [dh // 2, dh - dh // 2, dw // 2, dw - dw // 2]
    return {"schema": SCALE_SCHEMAS[scale_numerator, scale_denominator],
            "scale_numerator": scale_numerator, "scale_denominator": scale_denominator,
            "alignment": alignment, "padding": "center_black", "canvas_hw": canvas,
            "cameras": records}


def validate_source_image_geometry(value: dict, cameras: list[dict]) -> dict:
    """Reject altered geometry rather than infer a different resize at serving."""
    denominator = SOURCE_SCALE_POLICIES.get(value.get("schema"))
    if denominator is None:
        raise ValueError("Unknown source image geometry schema")
    expected = source_image_geometry(cameras, scale_denominator=denominator,
                                     scale_numerator=SOURCE_SCALE_NUMERATORS.get(value["schema"], 1))
    if value != expected:
        raise ValueError("Source image geometry differs from the camera contract")
    return expected
