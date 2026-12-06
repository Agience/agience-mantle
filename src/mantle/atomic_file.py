"""Publish a file atomically and durably.

A reader sees the old file or the new one, never a torn one, and once ``write_atomic`` returns the
new file survives a power cut: the bytes are flushed and fsync'd before the rename, and the
directory is fsync'd after it, so the rename itself is on disk. Without the first fsync a crash can
leave the renamed file empty or short; without the second it can leave the old name in place.

Inside the store's write lock (`db.seq.LatticeConn.write`) a write publishes at once and leaves
its two fsyncs to the store, which runs them (`sync_deferred`) as soon as it releases the lock and
before the store call returns. An fsync waits on everything the filesystem has to flush, which on
a busy disk takes seconds or minutes, and the write lock is the store's only one: held across it,
every other write waits on the disk too, and a request's write gives up with a 503. The file is on
disk before the caller is told its write landed, as before; what a crash in between can leave is
the same as for the commit, which the store's WAL (`synchronous=NORMAL`) makes durable at its next
sync.
"""
from __future__ import annotations

import logging
import os
import tempfile
import threading

_log = logging.getLogger(__name__)

#: Per thread: the paths written inside the store's write lock whose fsyncs wait for its release,
#: or None when writes sync themselves.
_deferred = threading.local()


def _sync_dir(directory: str) -> None:
    """fsync a directory so a rename in it is durable. Windows and some network filesystems cannot
    open a directory for this; there the rename's durability is the filesystem's own."""
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _sync_file(path: str) -> None:
    """fsync a published file by its name. One already replaced or removed has nothing to sync."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    except FileNotFoundError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_atomic(path, data: bytes) -> None:
    """Write ``data`` to ``path`` through a temp file in the same directory, fsync it, rename it
    over ``path``, then fsync the directory. On any failure the temp file is removed. Inside
    `defer_syncs` the file is renamed at once and both fsyncs wait for `sync_deferred`."""
    path = os.fspath(path)
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    pending = getattr(_deferred, "paths", None)
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            if pending is None:
                os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    if pending is not None:
        pending.append(path)
        return
    _sync_dir(directory)


def defer_syncs() -> bool:
    """From now on, writes on this thread leave their fsyncs to `sync_deferred`. The store calls it
    as it takes its write lock. False when they already do (a write lock taken inside another):
    then the outer one syncs them all, and its caller does not call `sync_deferred`."""
    if getattr(_deferred, "paths", None) is not None:
        return False
    _deferred.paths = []
    return True


def sync_deferred() -> None:
    """fsync each file written since `defer_syncs`, then each directory they are in, and let
    writes on this thread sync themselves again. The store calls it as it releases its write lock.
    A failed fsync is logged; the write it belongs to has already landed."""
    paths, _deferred.paths = getattr(_deferred, "paths", None), None
    if not paths:
        return
    for p in dict.fromkeys(paths):
        try:
            _sync_file(p)
        except OSError as e:
            _log.error("could not fsync %s after the store write that wrote it: %s", p, e)
    for d in dict.fromkeys(os.path.dirname(p) or "." for p in paths):
        _sync_dir(d)
