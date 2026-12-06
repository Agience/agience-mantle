"""An update names the version it was read at, and only one writer at that version wins.

A read returns the artifact's version as an `ETag`; a PATCH that sends it back as `If-Match`
writes only if the artifact is still at that version. The check and the write are one store
transaction (`lattice_api.if_match`), so of two writers holding the same tag exactly one wins;
the other gets 412 with the current `ETag` and the artifact as the winner left it, so it sees the
first change before anything of its own, and nothing of its change is stored. `*` matches any
stored artifact, a tag a compressing proxy rewrote names the version it was read at, and a PATCH
with no `If-Match` is written as before.
"""
from __future__ import annotations

import hashlib

import pytest
from fastapi import HTTPException
from starlette.requests import Request
from starlette.responses import Response

from mantle.db import lattice_api as store
from mantle.routers import artifacts_router as artifacts
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext

VICTIM = "u-claimant"


@pytest.fixture
def db(tmp_path, monkeypatch):
    """A store on a temp file, with indexing, sealing keys and access checks stood in."""
    database = store.LatticeDatabase(str(tmp_path / "claim.db"), origin="claim-test")
    from mantle.services import content_crypto
    real_encrypt, real_decrypt = content_crypto.encrypt_content, content_crypto.decrypt_content

    def _provider(pid: str) -> bytes:
        return hashlib.sha256(("c:" + pid).encode()).digest()

    monkeypatch.setattr(content_crypto, "encrypt_content",
                        lambda pid, pt, **kw: real_encrypt(pid, pt, master_key_provider=_provider, **kw))
    monkeypatch.setattr(content_crypto, "decrypt_content",
                        lambda pid, b, **kw: real_decrypt(pid, b, master_key_provider=_provider, **kw))
    from mantle.search.ingest import pipeline_unified as pu
    monkeypatch.setattr(pu, "index_queue", None)
    monkeypatch.setattr(pu, "_sse_index_artifact", lambda *a, **k: pu.ARM_WRITTEN)
    monkeypatch.setattr(pu, "_mantle_index_artifact", lambda *a, **k: pu.ARM_WRITTEN)
    monkeypatch.setattr(pu, "move_artifact_segments", lambda *a, **k: None)
    monkeypatch.setattr(pu, "_mark_indexed", lambda artifact_id: None)
    from mantle.db import doc_boundary
    _unseal = doc_boundary.unseal_content_fields
    monkeypatch.setattr(doc_boundary, "decrypt_artifact_content", lambda d, **k: (_unseal(d), d)[1])
    monkeypatch.setattr(store, "_decrypt_artifact_content", lambda d, **k: (_unseal(d), d)[1])
    from mantle.db import backend
    monkeypatch.setattr(backend, "_decrypt_artifact_content", lambda d, **k: (_unseal(d), d)[1])
    monkeypatch.setattr(artifacts, "check_access", lambda *a, **k: None)
    return database


def _auth(user: str, ptype: str) -> AuthContext:
    return AuthContext(principal_id=user, principal_type=ptype, user_id=user)


async def _create(db, user, ptype, **body):
    request = Request({"type": "http", "method": "POST", "headers": [], "path": "/artifacts"})
    with acting_as(user, principal_type=ptype):
        return await artifacts.create_artifact(
            request=request, response=Response(),
            body=artifacts.CreateArtifactRequest(**body), auth=_auth(user, ptype), store_db=db)


async def _patch(db, artifact_id, if_match=None, **body):
    response = Response()
    with acting_as(VICTIM, principal_type="user"):
        await artifacts.update_artifact(
            artifact_id=artifact_id, body=artifacts.UpdateArtifactRequest(**body),
            auth=_auth(VICTIM, "user"), store_db=db, response=response, if_match=if_match)
    return response.headers.get("ETag")


def _ref(content: str) -> str:
    """The address a body is stored at; an artifact read, and the 412, carry the body by it."""
    return "cas/" + hashlib.sha256(content.encode()).hexdigest()


async def _new(db):
    a = await _create(db, VICTIM, "user", content="first")
    return a["id"], store.version_tag(db, a["id"])


async def test_two_writers_at_one_version_one_wins(db):
    aid, tag = await _new(db)
    assert tag and tag.startswith('"')
    won = await _patch(db, aid, if_match=tag, content="claimed by a")
    assert won and won != tag, "the winner gets the new version"
    with pytest.raises(HTTPException) as lost:
        await _patch(db, aid, if_match=tag, content="claimed by b")
    assert lost.value.status_code == 412
    assert lost.value.headers["ETag"] == won == store.version_tag(db, aid)
    assert store.version_tag(db, aid) == won, "the loser wrote nothing"
    assert lost.value.detail["current"]["content_ref"] == _ref("claimed by a")


async def test_two_concurrent_editors_first_wins_and_the_second_is_shown_it(db):
    """Two editors read one version and save at once: the first write through the lock is kept,
    and the other is refused with that write in hand, whichever of the two it was."""
    import asyncio
    aid, tag = await _new(db)
    out = await asyncio.gather(_patch(db, aid, if_match=tag, content="from a"),
                               _patch(db, aid, if_match=tag, content="from b"),
                               return_exceptions=True)
    won = [o for o in out if isinstance(o, str)]
    lost = [o for o in out if isinstance(o, HTTPException)]
    assert len(won) == 1 and len(lost) == 1, out
    assert lost[0].status_code == 412 and lost[0].headers["ETag"] == won[0]
    kept = lost[0].detail["current"]["content_ref"]
    assert kept in (_ref("from a"), _ref("from b"))
    assert store.version_tag(db, aid) == won[0]
    assert artifacts._find_artifact(db, aid)["content_ref"] == kept, "the stored write is the one shown"


async def test_the_current_tag_and_star_match(db):
    aid, tag = await _new(db)
    tag = await _patch(db, aid, if_match=tag, content="two")
    tag = await _patch(db, aid, if_match="*", content="three")
    assert store.version_tag(db, aid) == tag


async def test_a_tag_a_compressing_proxy_rewrote_names_the_same_version(db):
    """A proxy that encodes the read weakens its tag or appends the coding; the write it carries
    back holds at that version and fails at any other, as the direct write would."""
    aid, tag = await _new(db)
    v = tag.strip('"')
    tag = await _patch(db, aid, if_match='"%s-gzip"' % v, content="two")
    stale = tag
    tag = await _patch(db, aid, if_match="W/" + tag, content="three")
    for rewritten in ('"%s-gzip"' % stale.strip('"'), "W/" + stale, 'W/"%s-zstd"' % stale.strip('"')):
        with pytest.raises(HTTPException) as lost:
            await _patch(db, aid, if_match=rewritten, content="four")
        assert lost.value.status_code == 412
    assert store.version_tag(db, aid) == tag


async def test_without_if_match_the_later_write_wins(db):
    aid, tag = await _new(db)
    first = await _patch(db, aid, content="a")
    second = await _patch(db, aid, content="b")
    assert len({tag, first, second}) == 3


def test_a_missing_artifact_matches_no_tag(db):
    aid = "00000000-0000-4000-8000-000000000001"
    assert store.version_tag(db, aid) is None
    assert not store.tag_matches("*", None), "star needs a stored artifact"
    with pytest.raises(store.VersionMismatch) as e:
        with store.if_match(db, aid, '"nope"'):
            pass
    assert e.value.current is None


async def test_a_write_inside_a_failed_check_block_is_rolled_back(db, monkeypatch):
    aid, tag = await _new(db)

    def write_then_fail(real):
        def fn(*a, **k):
            real(*a, **k)
            assert store.version_tag(db, aid) != tag, "the write is seen inside its transaction"
            raise RuntimeError("after the write")
        return fn

    for name in ("update_artifact", "update_workspace"):  # a member, a top-level artifact
        monkeypatch.setattr(ws, name, write_then_fail(getattr(ws, name)))
    with pytest.raises(RuntimeError):
        await _patch(db, aid, if_match=tag, content="not kept")
    assert store.version_tag(db, aid) == tag


def test_no_if_match_opens_no_transaction(db):
    """Without `If-Match` the block runs outside any write, so each store call inside it is its
    own outermost write and a change to reach is co-signed with no lock held."""
    with store.if_match(db, "any-id", None):
        assert db.conn._depth() == 0


def test_an_if_match_holds_one_transaction(db):
    """With `If-Match` the check and the writes inside share one transaction."""
    with pytest.raises(store.VersionMismatch):
        with store.if_match(db, "absent-id", '"x"'):
            pass
    with store.if_match(db, "absent-id", None):
        pass
