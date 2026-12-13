"""A fork, two edits of one artifact made on two shards apart, is listed and settled through the API
and MCP, and a type that declares a merge rule settles its forks on catch-up with no call.

Two on-disk shards hold one artifact with sealed content. Ann may read and update it on both. The
settle goes through the artifact write path, so the version it writes is sealed as any edit is.
"""
from __future__ import annotations

import asyncio
import json

import pytest
from cryptography.fernet import Fernet

from mantle.db import doc_boundary
from mantle.db import lattice_api as la
from mantle.entities.grant import Grant
from mantle.mesh import sync

ART = "a1"
NOTE = "application/vnd.test.note+json"
TAGGED = "application/vnd.test.tagged+json"


@pytest.fixture(autouse=True)
def _keys(monkeypatch):
    from mantle.services import content_crypto
    monkeypatch.setattr(
        content_crypto, "_default_master_key",
        lambda principal_id, collection_id=None, *, may_create=False, creator_id=None: b"\x01" * 32)
    monkeypatch.setattr(
        content_crypto, "_default_collection_key",
        lambda principal_id, collection_id, *, may_create=False, creator_id=None: b"\x02" * 32)


@pytest.fixture()
def types():
    from mantle.services import type_offers
    type_offers.set_definitions({
        NOTE: {"content_type": NOTE},
        TAGGED: {"content_type": TAGGED, "merge": {"tags": "union"}},
    })
    yield
    type_offers.set_definitions({})


def _opened(store):
    doc = dict(store.artifacts.get_artifact(ART))
    doc_boundary.decrypt_artifact_content(doc)
    return doc


def _write(store, content, tags, base=None):
    doc = dict(base or store.artifacts.get_artifact(ART))
    doc.pop("content_encrypted", None)
    ctx = json.loads(doc["context"]) if isinstance(doc.get("context"), str) else {}
    ctx.pop(doc_boundary.SEALED, None)
    ctx.update({"title": "Plan", "tags": tags})
    doc.update({"content": content, "context": json.dumps(ctx)})
    doc_boundary.encrypt_artifact_content(doc)
    store.artifacts.put_artifact(doc)


def _send(src, dst):
    return sync._apply_artifacts(dst, [dict(src.artifacts.get_artifact(ART))])


def _shards(tmp_path, content_type):
    keys = tmp_path / "keys"
    keys.mkdir(exist_ok=True)
    (keys / "content.key").write_bytes(Fernet.generate_key())
    out = []
    for name in ("shard-a", "shard-b"):
        s = la.open_database(str(tmp_path / ("%s-%s.db" % (name, content_type[-14:]))), origin=name)
        s.keys_dir = keys
        la.create_grant(s, Grant(id="g-" + name, resource_id=ART, grantee_type="user",
                                 grantee_id="ann", granted_by="ann", can_read=True,
                                 can_update=True))
        out.append(s)
    a, b = out
    _write(a, "draft", ["x"], base={"id": ART, "content_type": content_type, "state": "live",
                                    "created_by": "ann", "context": "{}"})
    _send(a, b)
    return a, b


def _fork(a, b):
    """Ann edits the artifact on each shard while they are apart, then they catch up."""
    _write(a, "edited on a", ["x", "a"])
    _write(b, "edited on b", ["x", "b"])
    _send(b, a), _send(a, b)


def _ann():
    from mantle.services.dependencies import AuthContext
    return AuthContext(principal_id="ann", principal_type="user", user_id="ann")


def test_the_api_and_mcp_list_a_fork_and_a_settle_applies_sealed_on_both(tmp_path, types):
    from mantle.routers import artifacts_router, mcp_router
    from mantle.services.acting_principal import acting_as

    a, b = _shards(tmp_path, NOTE)
    _fork(a, b)
    with acting_as("ann", principal_type="user"):
        listed = asyncio.run(artifacts_router.list_forks(artifact_id=ART, auth=_ann(), store_db=a))
        [fork] = listed["forks"]
        assert (fork["origin"], fork["content"], fork["by"]) == ("shard-b", "edited on b", "ann")
        assert fork["parent"] == a.artifacts.get_artifact(ART)["_parent"]
        over_mcp = asyncio.run(mcp_router._call_tool("list_forks", {"artifact_id": ART},
                                                     auth=_ann(), store_db=a, request=None))
        assert over_mcp["forks"] == listed["forks"]

        settled = asyncio.run(mcp_router._call_tool(
            "settle_fork", {"artifact_id": ART, "origin": fork["origin"], "seq": fork["seq"],
                            "content": "edited on a and b"}, auth=_ann(), store_db=a, request=None))
    assert settled["content"] == "edited on a and b"
    stored = a.artifacts.get_artifact(ART)
    assert stored.get("content_encrypted") and "edited on a and b" not in json.dumps(stored), \
        "the settling version is stored unsealed"
    assert sync.forks_of(a, ART) == []

    _send(a, b)
    assert _opened(b)["content"] == "edited on a and b"
    assert sync.forks_of(b, ART) == []


def test_a_settle_of_a_fork_that_is_not_there_is_404(tmp_path, types):
    from fastapi import HTTPException

    from mantle.routers import artifacts_router
    from mantle.services.acting_principal import acting_as

    a, _ = _shards(tmp_path, NOTE)
    with acting_as("ann", principal_type="user"), pytest.raises(HTTPException) as e:
        asyncio.run(artifacts_router.settle_fork_endpoint(
            body=artifacts_router.SettleForkRequest(origin="shard-b", seq=99),
            artifact_id=ART, auth=_ann(), store_db=a))
    assert e.value.status_code == 404


def test_a_type_with_a_merge_rule_settles_its_fork_on_catch_up(tmp_path, types):
    a, b = _shards(tmp_path, TAGGED)
    _write(a, "edited on a", ["x", "a"])
    _write(b, "edited on b", ["x", "b"])
    edited_on_a = dict(a.artifacts.get_artifact(ART))
    # shard-b sorts after shard-a, so it keeps a's edit as a fork and leaves the settle to a.
    sync._apply_artifacts(b, [edited_on_a])
    assert len(sync.forks_of(b, ART)) == 1
    _send(b, a)
    assert sync.forks_of(a, ART) == [], "shard-a did not settle the fork by the type's rule"
    assert json.loads(_opened(a)["context"])["tags"] == ["x", "a", "b"]

    _send(a, b)
    assert sync.forks_of(b, ART) == []
    assert json.loads(_opened(b)["context"])["tags"] == ["x", "a", "b"]
    _send(b, a)
    assert sync.forks_of(a, ART) == [], "the settled version come back settles nothing again"


def test_a_type_without_one_keeps_its_fork_for_a_person(tmp_path, types):
    a, b = _shards(tmp_path, NOTE)
    _fork(a, b)
    assert len(sync.forks_of(a, ART)) == 1 and len(sync.forks_of(b, ART)) == 1
