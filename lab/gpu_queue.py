"""Serialize GPU jobs across worktrees of one Git repository."""

import contextlib
import fcntl
from pathlib import Path
import subprocess
import sys


@contextlib.contextmanager
def reserve():
    """Hold a process lock, released automatically on exit."""
    common = subprocess.check_output(
        ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'], text=True)
    with (Path(common.strip()) / 'anime-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


if __name__ == '__main__':
    with reserve():
        raise SystemExit(subprocess.call(sys.argv[1:]))
