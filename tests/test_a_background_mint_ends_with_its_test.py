"""A collection's key is minted on a background thread, and that thread ends with the test that
started it, before the test's store is torn down.

A mint thread left running read a store its test had released, and the SQLite statement took the
whole xdist worker down with a segfault ("worker 'gw0' crashed"), failing a run with no assertion
to read. The suite's conftest joins every background mint right after each test's body.
"""
from __future__ import annotations

import contextvars
import threading
import time

from mantle.services import content_crypto


def test_a_mint_still_running_when_the_body_ends_is_joined_before_teardown(request):
    done = threading.Event()

    def slow_mint():
        time.sleep(0.5)
        done.set()

    content_crypto._start_mint("slow-mint-test", contextvars.copy_context(), slow_mint)
    started = [t for t in threading.enumerate() if t.name.startswith("mint-key-slow-min")]
    assert started and not done.is_set(), "the mint runs past the body"

    def ended_before_teardown():
        assert done.is_set() and not any(t.is_alive() for t in started), \
            "a background mint outlived its test's body"

    request.addfinalizer(ended_before_teardown)
