"""Errors limited to reading a sample's video, rather than its data contract."""


class VideoDecodeSampleError(RuntimeError):
    """Video media could not be decoded; another sample of this source may be used."""
