"""Per-run OS locks for non-atomic legacy cache writers shared by workers."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import time


@contextmanager
def run_cache_lock(root, run):
    folder = Path(root)/'analysis_cache'/'locks'
    folder.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256(str(Path(run).resolve()).encode()).hexdigest()[:24]+'.lock'
    with (folder/name).open('a+b') as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b'0'); stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            started = time.monotonic()
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic()-started > 600:
                        raise TimeoutError('Timed out waiting for per-run cache lock: '+str(run))
                    time.sleep(.1)
            try: yield
            finally:
                stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try: yield
            finally: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
