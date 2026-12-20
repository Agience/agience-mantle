"""`GET /content-url` and `GET /content` answer the same question the same way.

The value `content-url` returns is the PATH TO `content`, so a pointer that refuses on a condition
its target does not use is a broken pointer: an artifact whose bytes are in the local CAS with no
`content_key` would answer 404 there and 200 here. Both routes take where the bytes are from
`doc_boundary.content_address`, so they agree by construction; these tests hold them to it.
"""
from __future__ import annotations

import ast
import inspect

from mantle.db.doc_boundary import content_address
from mantle.routers import artifacts_router as ar

#: The context keys that say WHERE an artifact's bytes live.
_LOCATION_KEYS = {"content_key", "content_cas_ref"}


def _reads(fn_name: str) -> tuple:
    """What a handler's source calls `content_address`, and which location keys it reads from
    `ctx` itself."""
    tree = ast.parse(inspect.getsource(getattr(ar, fn_name)).lstrip())
    calls, keys = 0, set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if getattr(f, "id", "") == "content_address":
            calls += 1
        if (isinstance(f, ast.Attribute) and f.attr == "get" and getattr(f.value, "id", "") == "ctx"
                and node.args and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in _LOCATION_KEYS):
            keys.add(node.args[0].value)
    return calls, keys


def test_both_routes_take_the_content_location_from_one_place():
    for fn in ("content_url", "get_artifact_content"):
        calls, keys = _reads(fn)
        assert calls == 1 and not keys, (
            "%s must read where the bytes are only through content_address (calls %d, reads %r "
            "itself)" % (fn, calls, sorted(keys)))


def test_the_cas_only_case_is_a_location():
    """Bytes in the local CAS with no `content_key`: the case a pointer once refused."""
    doc = {"context": {"content_type": "text/plain", "content_cas_ref": "cas/" + "a" * 64}}
    assert content_address(doc, doc["context"]) == (None, "cas/" + "a" * 64)


def test_content_url_still_points_at_the_content_route():
    """The premise the agreement rests on. If this ever returns a presigned object-store URL
    instead, the two conditions are free to differ again — and this test should be revisited rather
    than deleted."""
    src = inspect.getsource(ar.content_url)
    assert "/content" in src and "artifact_id" in src, src[-400:]
