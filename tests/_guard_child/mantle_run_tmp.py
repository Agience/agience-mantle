"""One temp folder per test run, named with the run's process id, and the folders of runs whose
process is gone removed when a run starts.

A run removes its own folder when it ends (`atexit`), but a run that is stopped or killed never
gets there, and a CI host keeps its temp directory in memory. So each run, as it starts, removes
every `mantle-tests-<pid>-*` folder whose process no longer runs. A folder from before the pid was
in the name is removed once nothing has written to it for `UNNAMED_AGE` seconds.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
import time
from typing import List, Optional

PREFIX = "mantle-tests-"
#: A folder named with no pid is a finished run's once nothing has written to it for this long.
UNNAMED_AGE = 6 * 3600
_NAMED = re.compile(r"^mantle-tests-(\d+)-")


def alive(pid: int) -> bool:
    """Whether process ``pid`` runs. Asks only; it never signals the process."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            k32.GetExitCodeProcess(handle, ctypes.byref(code))
            return code.value == 259                    # STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)                                 # signal 0: a check, nothing is sent
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _newest_write(path: str) -> float:
    newest = os.path.getmtime(path)
    for top, dirs, files in os.walk(path):
        for name in dirs + files:
            try:
                newest = max(newest, os.lstat(os.path.join(top, name)).st_mtime)
            except OSError:
                pass
    return newest


def sweep(base: str, now: Optional[float] = None) -> List[str]:
    """Remove the run folders in ``base`` whose run is over; the names removed."""
    now = time.time() if now is None else now
    gone = []
    try:
        names = os.listdir(base)
    except OSError:
        return gone
    for name in names:
        if not name.startswith(PREFIX):
            continue
        path = os.path.join(base, name)
        if not os.path.isdir(path) or os.path.islink(path):
            continue
        m = _NAMED.match(name)
        if m:
            if alive(int(m.group(1))):
                continue
        else:
            try:
                if now - _newest_write(path) < UNNAMED_AGE:
                    continue
            except OSError:
                continue
        shutil.rmtree(path, ignore_errors=True)
        gone.append(name)
    return gone


def make(base: Optional[str] = None) -> str:
    """This run's folder in ``base`` (the system temp directory when None), after removing the
    folders of runs that are over."""
    base = base or tempfile.gettempdir()
    sweep(base)
    return tempfile.mkdtemp(prefix=f"{PREFIX}{os.getpid()}-", dir=base)
