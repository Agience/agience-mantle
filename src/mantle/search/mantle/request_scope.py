"""One request's reads, held for the length of the request: a principal's grants and its seeds are
read once however many keys, candidates and checks ask for them. Standard library only, so the light
cone it serves (`lightcone`, `diamond`) loads nothing an embedding of the store does not install."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Optional

#: The reads held inside one `one_read()` scope, keyed by what was read and for whom.
_ONE_READ: ContextVar[Optional[dict]] = ContextVar("mantle_one_read_grants", default=None)


@contextmanager
def one_read():
    """Read each requester's grants once for the length of one request.

    A page of N encrypted artifacts asks the oracle for 2N keys, and each ask re-reads the
    requester's grants when the TTL memo is off (`ttl_s <= 0`) or was just cleared by a write.
    Inside this scope the first read is held and the rest reuse it. The scope ends with the
    request, so a revocation takes effect on the next request whatever the TTL; `invalidate`
    clears the scope too. Nested scopes share the outer one."""
    if _ONE_READ.get() is not None:
        yield
        return
    token = _ONE_READ.set({})
    try:
        yield
    finally:
        _ONE_READ.reset(token)


def held(key, make):
    """`make()`, made once for the current `one_read()` scope and kept in it under *key*; made on
    every call outside a scope."""
    scope = _ONE_READ.get()
    if scope is None:
        return make()
    got = scope.get(key)
    if got is None:
        got = scope[key] = make()
    return got


def reach_moved() -> None:
    """Drop what the current scope holds: the request has just written a grant or an edge
    (`seq.reach_moved`), so its later checks read the store as the write left it."""
    scope = _ONE_READ.get()
    if scope is not None:
        scope.clear()
