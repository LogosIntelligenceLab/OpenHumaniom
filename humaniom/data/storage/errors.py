"""Failures scoped to a single published data episode."""
from contextlib import contextmanager
from contextvars import ContextVar


_episode_asset_recovery = ContextVar("episode_asset_recovery", default=False)


class MissingEpisodeAssetError(RuntimeError):
    """An identified episode is missing one of its declared source files."""

    def __init__(self, message: str, *, episode_index: int | None = None):
        super().__init__(message)
        self.episode_index = episode_index


def episode_asset_recovery_enabled() -> bool:
    return _episode_asset_recovery.get()


@contextmanager
def scoped_episode_asset_read():
    """Surface verified episode omissions to the owning indexed training reader."""
    token = _episode_asset_recovery.set(True)
    try:
        yield
    finally:
        _episode_asset_recovery.reset(token)
