"""The core holds a database connection only for a thread that is still alive.

The server runs each request on a worker thread, and its worker threads come and go. A connection
kept for every thread that ever read leaked two file handles a minute until the process had none
left; then the core's key did not read, and every core read failed (B-7078).
"""
from __future__ import annotations

import errno
import os
import threading

import pytest

from mantle.core.seal import Seal, SealError
from mantle.core.service import Core
from mantle.core.store import Store

WORKSPACE = "application/vnd.agience.workspace+json"


def _fds() -> int:
    return len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else -1


def test_two_thousand_requests_on_passing_threads_leave_the_handles_as_they_were(tmp_path):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    desk = core.session("ann").create(content_type=WORKSPACE, context={"title": "Desk"})["id"]
    errors = []

    def request():
        try:
            assert core.session("ann").read(desk)["context"]["title"] == "Desk"
        except Exception as exc:  # noqa: BLE001 — reported below
            errors.append(exc)

    start = _fds()
    for _ in range(2000):
        worker = threading.Thread(target=request)
        worker.start()
        worker.join()
    assert not errors, errors[:1]
    assert core.store.connections() <= 2, "only the live threads' connections stay open"
    if start >= 0:
        assert _fds() - start <= 10, f"{_fds() - start} handles more than at the start"
    core.store.close()


def test_a_key_that_does_not_read_says_why():
    def no_handles() -> bytes:
        raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))

    with pytest.raises(SealError, match=os.strerror(errno.EMFILE)):
        Seal(no_handles).open("root", "node", b"agc1" + b"\0" * 40)
