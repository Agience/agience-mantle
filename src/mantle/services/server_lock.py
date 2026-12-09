"""The lock Mantle's server holds for as long as it runs (review 32).

A file beside the lattice (`<lattice>.server.lock`), locked exclusively by the server process at
startup and released by the OS when the process ends, however it ends. A pass that must not run
beside a live server (step 21's rotation of charged roots' keys, where a server holding the old
key in its cache could write under it after the rotation commits) asks `held_elsewhere`: it takes
the lock without waiting and lets it go at once, and a lock it cannot take is another process's.

A server that cannot take the lock does not start, on every plane: a second server on one store
writes beside the first, and a key reset under it leaves it writing under the old key.
`MANTLE_SERVER_LOCK=shared` is the one override. `mantle-serve` takes the lock in its own process
before uvicorn starts and names itself in `MANTLE_SERVER_LOCK_PARENT`, so its workers and its
reloaded child start under the lock their parent holds. `MANTLE_SERVER_LOCK_PATH` places the lock
somewhere other than beside the lattice.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

#: The one handle this process holds, so a second `hold` in the same process is a no-op.
_HELD: dict = {}

#: Where the lock is, when not beside the lattice.
PATH_SETTING = "MANTLE_SERVER_LOCK_PATH"

#: `shared` lets a server start without the lock, logged. Anything else, or unset, refuses.
OVERRIDE_SETTING = "MANTLE_SERVER_LOCK"

#: The pid of the process that holds the lock for its children (`mantle-serve`'s own process).
PARENT_SETTING = "MANTLE_SERVER_LOCK_PARENT"


def default_path() -> str:
    placed = (os.getenv(PATH_SETTING) or "").strip()
    if placed:
        return os.path.abspath(os.path.expanduser(placed))
    from mantle.db import lattice_api

    lattice = os.path.abspath(os.path.expanduser(
        os.getenv("MANTLE_LATTICE_PATH", str(lattice_api.DEFAULT_LATTICE_PATH))))
    return lattice + ".server.lock"


def _lock(fh) -> bool:
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(fh) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def _open(path: str):
    """The lock file, opened for append. It sits in the store's directory and may be the first
    thing written there (a key reset asks `held_elsewhere` before it writes its keys), so the
    directory it makes is 0700 and the file 0600, whatever umask the shell started with."""
    os.makedirs(os.path.dirname(path) or ".", mode=0o700, exist_ok=True)
    fh = os.fdopen(os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600), "a+b")
    if os.name != "nt":
        try:
            os.fchmod(fh.fileno(), 0o600)       # one an earlier release left open to the group
        except OSError:
            pass
    if os.path.getsize(path) == 0:
        fh.write(b"\0")
        fh.flush()
    return fh


def hold(path: Optional[str] = None):
    """Take the server's lock for the life of this process. Raises `RuntimeError` when another
    process holds it: a second server on the same store."""
    path = path or default_path()
    if path in _HELD:
        return _HELD[path]
    fh = _open(path)
    if not _lock(fh):
        fh.close()
        raise RuntimeError(f"another Mantle server holds {path}")
    _HELD[path] = fh
    return fh


def take_for_server(path: Optional[str] = None):
    """The server's start (review 33): hold the lock for the life of the process. A lock that
    cannot be taken refuses the start (`RuntimeError`), on every plane, unless this process's
    parent holds it for it (`MANTLE_SERVER_LOCK_PARENT`) or `MANTLE_SERVER_LOCK=shared` says to
    start anyway, which is logged. The lock is an OS file lock, reliable only on a local
    filesystem, so the store lives on one."""
    try:
        return hold(path)
    except Exception as exc:  # noqa: BLE001 — refused unless the parent holds it or overridden
        if (os.getenv(PARENT_SETTING) or "").strip() == str(os.getppid()):
            logger.info("the server lock is held by this server's own parent process")
            return None
        if (os.getenv(OVERRIDE_SETTING) or "").strip().lower() == "shared":
            logger.error("the server lock was not taken (%s); %s=shared starts anyway",
                         exc, OVERRIDE_SETTING)
            return None
        raise RuntimeError(f"Mantle does not start without its server lock: {exc}. Stop the "
                           f"other server, or set {OVERRIDE_SETTING}=shared to start "
                           f"beside it.") from exc


def release(fh) -> None:
    for p, held in list(_HELD.items()):
        if held is fh:
            del _HELD[p]
    _unlock(fh)
    fh.close()


def held_elsewhere(path: Optional[str] = None) -> bool:
    """Does another process hold the server's lock now? This process's own hold is not counted."""
    path = path or default_path()
    if path in _HELD:
        return False
    try:
        fh = _open(path)
    except OSError:
        logger.warning("the server lock %s cannot be opened; counted as held", path)
        return True
    try:
        if not _lock(fh):
            return True
        _unlock(fh)
        return False
    finally:
        fh.close()
