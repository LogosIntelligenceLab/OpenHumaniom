"""One controller owner per local G1 interface, shared across checkout paths."""

from contextlib import contextmanager
import os
from pathlib import Path
import tempfile


@contextmanager
def motor_owner(interface):
    import fcntl
    if not interface or Path(interface).name != interface or interface in {'.', '..'}:
        raise ValueError('Motor ownership needs the explicit G1 interface')
    path = Path(tempfile.gettempdir()) / f'humaniom-g1-{os.getuid()}-{interface}.lock'
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'r+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another G1 session already owns interface ' + interface) from error
        yield
