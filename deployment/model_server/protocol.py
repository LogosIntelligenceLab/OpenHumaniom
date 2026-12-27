"""Bounded MessagePack/NumPy wire protocol; no pickle or model imports."""

import msgpack
import numpy as np

VERSION = "humaniom.robot.v1"
OBSERVATION_STREAM = "humaniom.observe.v1"
HEARTBEAT = "humaniom.robot.ping.v1"
MAX_MESSAGE = 32 * 1024 * 1024
IMAGE_ENCODINGS = (None, "png", "webp_lossless", "fp32_zstd_shuffle", "rgb_zstd_delta")


def _image_array(item, encoding):
    dtype = np.float32 if encoding == "fp32_zstd_shuffle" else np.uint8
    return isinstance(item, np.ndarray) and item.dtype == dtype and item.ndim == 3 and item.shape[-1] == 3


def _encode_rgb_image(item, encoding):
    if encoding == "rgb_zstd_delta":
        import zstandard
        delta = item.copy()
        delta[:, 1:] = item[:, 1:] - item[:, :-1]
        return {"__rgb_zstd_delta__": True, "shape": item.shape,
                "data": zstandard.ZstdCompressor(level=1).compress(delta.tobytes())}
    if encoding == "fp32_zstd_shuffle":
        import zstandard
        raw = np.ascontiguousarray(item).view(np.uint8).reshape(-1, 4)
        shuffled = raw.T.copy().tobytes()
        return {"__rgb_f32_zstd_shuffled__": True, "shape": item.shape,
                "dtype": item.dtype.str, "data": zstandard.ZstdCompressor(level=1).compress(shuffled)}
    import io
    from PIL import Image
    buffer = io.BytesIO()
    if encoding == "png":
        Image.fromarray(item).save(buffer, format="PNG", compress_level=1)
        marker = "__rgb_png__"
    else:
        Image.fromarray(item).save(buffer, format="WEBP", lossless=True, method=1, quality=0, exact=True)
        marker = "__rgb_webp_lossless__"
    return {marker: True, "shape": item.shape, "data": buffer.getvalue()}


def pack(value, *, image_encoding=None, image_executor=None):
    """Optionally compress RGB arrays losslessly; other array encoding is unchanged."""
    if image_encoding not in IMAGE_ENCODINGS:
        raise ValueError("Unsupported lossless image encoding")
    encoded = {}
    if image_encoding is not None and image_executor is not None:
        images = {}
        def collect(item):
            if isinstance(item, np.ndarray):
                if _image_array(item, image_encoding):
                    images.setdefault(id(item), item)
            elif isinstance(item, dict):
                for child in item.values():
                    collect(child)
            elif isinstance(item, (list, tuple)):
                for child in item:
                    collect(child)
        collect(value)
        encoded = dict(zip(images, image_executor.map(lambda item: _encode_rgb_image(item, image_encoding),
                                                     images.values())))
    def encode(item):
        if isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                raise ValueError("Object arrays cannot cross the wire")
            if image_encoding is not None and _image_array(item, image_encoding):
                return encoded[id(item)] if id(item) in encoded else _encode_rgb_image(item, image_encoding)
            return {"__array__": True, "dtype": item.dtype.str, "shape": item.shape,
                    "data": np.ascontiguousarray(item).tobytes()}
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    return msgpack.packb(value, default=encode, use_bin_type=True)


def unpack(value):
    if not isinstance(value, bytes) or len(value) > MAX_MESSAGE:
        raise ValueError("Invalid wire message")
    def decode(item):
        if item.get("__rgb_zstd_delta__") is True:
            import math
            import zstandard
            shape = item["shape"]
            if (not isinstance(shape, (list, tuple)) or len(shape) != 3 or shape[-1] != 3
                    or any(type(n) is not int or n <= 0 for n in shape) or math.prod(shape) > MAX_MESSAGE):
                raise ValueError("Invalid delta RGB shape")
            declared = zstandard.frame_content_size(item["data"])
            if declared not in (zstandard.CONTENTSIZE_UNKNOWN, math.prod(shape)):
                raise ValueError("Delta RGB compressed frame differs from its shape")
            raw = zstandard.ZstdDecompressor().decompress(item["data"], max_output_size=math.prod(shape))
            if len(raw) != math.prod(shape):
                raise ValueError("Delta RGB length differs from its shape")
            return np.cumsum(np.frombuffer(raw,np.uint8).reshape(shape),axis=1,dtype=np.uint8)
        if item.get("__rgb_f32_zstd_shuffled__") is True:
            import math
            import zstandard
            shape, dtype = item["shape"], np.dtype(item["dtype"])
            if (dtype != np.float32 or not isinstance(shape, (list, tuple)) or len(shape) != 3
                    or shape[-1] != 3 or any(type(n) is not int or n <= 0 for n in shape)
                    or math.prod(shape) * 4 > MAX_MESSAGE):
                raise ValueError("Invalid compressed FP32 RGB shape")
            size = math.prod(shape) * 4
            decoded = zstandard.ZstdDecompressor().decompress(item["data"], max_output_size=size)
            if len(decoded) != size:
                raise ValueError("Compressed FP32 RGB length differs from its shape")
            raw = np.frombuffer(decoded, dtype=np.uint8).reshape(4, -1).T.copy()
            return raw.reshape(-1).view(dtype).reshape(shape)
        if item.get("__rgb_png__") is True or item.get("__rgb_webp_lossless__") is True:
            import io
            import math
            from PIL import Image
            shape = item["shape"]
            if (not isinstance(shape, (list, tuple)) or len(shape) != 3 or shape[-1] != 3
                    or any(type(n) is not int or n <= 0 for n in shape) or math.prod(shape) > MAX_MESSAGE):
                raise ValueError("Invalid compressed RGB shape")
            with Image.open(io.BytesIO(item["data"])) as image:
                expected = "PNG" if item.get("__rgb_png__") is True else "WEBP"
                if image.format != expected or image.mode != "RGB" or image.size != (shape[1], shape[0]):
                    raise ValueError("Compressed RGB header does not match its shape")
                return np.asarray(image, dtype=np.uint8).copy()
        if item.get("__array__") is True:
            dtype = np.dtype(item["dtype"])
            if dtype.hasobject or dtype.kind not in "biuf":
                raise ValueError("Unsupported array dtype")
            return np.frombuffer(item["data"], dtype=dtype).reshape(item["shape"]).copy()
        return item
    return msgpack.unpackb(value, object_hook=decode, raw=False, strict_map_key=True)
