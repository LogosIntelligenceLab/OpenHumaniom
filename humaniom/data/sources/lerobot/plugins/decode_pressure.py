"""Classify transient video decoder failures for bounded retries."""

def is_decord_pressure_summary(text: str) -> bool:
    summary = str(text or "").lower()
    pressure_markers = (
        "transientdecordpressureerror",
        "decord node semaphore acquire timed out",
        "semaphore acquire timed out",
    )
    return any(marker in summary for marker in pressure_markers)


def is_decord_pressure_exception(exc: BaseException) -> bool:
    parts: list[str] = []
    seen: set[int] = set()
    cursor: BaseException | None = exc
    while cursor is not None and id(cursor) not in seen:
        seen.add(id(cursor))
        parts.append(f"{type(cursor).__name__}: {cursor}")
        cursor = cursor.__cause__ if cursor.__cause__ is not None else cursor.__context__
    return is_decord_pressure_summary(" | ".join(parts))


def is_decode_timeout_summary(text: str) -> bool:
    summary = str(text or "").lower()
    timeout_markers = (
        "decode subprocess timed out",
        "video decode timed out",
    )
    return any(marker in summary for marker in timeout_markers)


def is_decode_timeout_exception(exc: BaseException) -> bool:
    parts: list[str] = []
    seen: set[int] = set()
    cursor: BaseException | None = exc
    while cursor is not None and id(cursor) not in seen:
        seen.add(id(cursor))
        parts.append(f"{type(cursor).__name__}: {cursor}")
        cursor = cursor.__cause__ if cursor.__cause__ is not None else cursor.__context__
    return is_decode_timeout_summary(" | ".join(parts))
