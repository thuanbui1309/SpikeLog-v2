"""Linux process locks; persistent lock files are harmless after process exit."""
import fcntl
import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def file_lock(path, *, blocking=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            raise RuntimeError(f'Already active: {path}') from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def is_locked(path):
    """Inspect Linux /proc/locks without taking a lock away from a starting job."""
    try:
        info = Path(path).stat()
    except FileNotFoundError:
        return False
    target = (os.major(info.st_dev), os.minor(info.st_dev), info.st_ino)
    for line in Path('/proc/locks').read_text().splitlines():
        fields = line.split()
        # Waiters have an extra '->' field and do not own the lock.
        if len(fields) < 6 or fields[1] != 'FLOCK':
            continue
        try:
            major, minor, inode = fields[5].split(':')
            identity = (int(major, 16), int(minor, 16), int(inode))
        except ValueError:
            continue
        if identity == target:
            return True
    return False
