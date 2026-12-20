"""A credential written before its secret was kept only sealed holds a body: encrypted in its row or
addressed in the content store. No byte path serves or stores a credential's secret, the release step
drops the body, its content address and its blob from every version, and the persona still opens its
sealed copy.

Runs on a real store with real grants and real content encryption.
"""
from __future__ import annotations

import json

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from mantle.db import doc_boundary
from mantle.routers import artifacts_router as artifacts
from mantle.services import artifact_erasure, content_service, workspace_service
from mantle.services.acting_principal import acting_as
from mantle.system import drop_credential_bodies as step

from . import test_a_shared_key_is_used_not_read as base
from .test_a_shared_key_is_used_not_read import (  # noqa: F401 (db, _origin_answers: the shared fixtures)
    CREDENTIAL, LUMEN, TEAMMATE, USER, _as, _grant, _open, _origin_answers, _use, db)


async def _stored_before_sealing(db):  # noqa: F811
    """A shared key, written as a credential was before its body was kept only sealed: its secret
    also in the content store, addressed from its row and its context."""
    from mantle.services.content_crypto import content_key_artifact
    key, conn, _, _ = await base._shared(db)
    raw = db.artifacts.get_artifact(key)
    ctx = _context(raw)
    with acting_as(USER, principal_type="user"), content_key_artifact(key):
        ref = content_service.put_bytes_encrypted(
            f"artifacts/{key}.content", b"sk-team-secret", "text/plain", USER,
            collection_id=doc_boundary.content_key_scope(raw), creator_id=USER)
    ctx.update(content_key=f"artifacts/{key}.content", content_cas_ref=ref)
    raw.update(content_ref=ref,
               context=json.dumps(ctx) if isinstance(raw.get("context"), str) else ctx)
    db.artifacts.put_artifact(raw, snapshot=False)
    return key, conn


def _context(raw):
    ctx = raw.get("context")
    return json.loads(ctx) if isinstance(ctx, str) else (ctx or {})


def _request(method):
    return Request({"type": "http", "method": method, "headers": [], "path": "/content",
                    "query_string": b""})


async def _download(db, user, key):  # noqa: F811
    with acting_as(user, principal_type="user"):
        return await artifacts.get_artifact_content(
            artifact_id=key, request=_request("GET"), disposition="attachment",
            check_source=False, auth=_as(user), store_db=db)


async def test_the_step_drops_a_stored_body_and_the_persona_still_opens_it(db, monkeypatch):  # noqa: F811
    key, conn = await _stored_before_sealing(db)
    before = db.artifacts.get_artifact(key)
    ref = before.get("content_ref")
    assert (before.get("content") or ref) and before.get("persona_sealed"), "a body and a sealed copy"
    assert _context(before).get("content_key"), "an address in the content store"

    assert step.drop_credential_bodies(db, dry_run=True) == {"found": 1, "dropped": 0, "unsealed": 0}
    dropped = []
    monkeypatch.setattr(artifact_erasure, "_drop_blob", dropped.append)
    assert step.drop_credential_bodies(db) == {"found": 1, "dropped": 1, "unsealed": 0}

    after = db.artifacts.get_artifact(key)
    assert not after.get("content") and not after.get("content_ref")
    assert not set(step.ADDRESS_KEYS) & set(_context(after)), "no content address is left"
    assert "sk-team-secret" not in json.dumps(after, default=str)
    assert dropped == ([ref] if ref else []), "its blob, when it has one, is dropped"
    assert step.drop_credential_bodies(db) == {"found": 0, "dropped": 0, "unsealed": 0}
    out = await _use(db, _as(TEAMMATE, **LUMEN), key, conn)
    assert _open(out, key, conn) == "sk-team-secret"


async def test_a_read_holder_downloads_no_secret_before_or_after_the_step(db):  # noqa: F811
    key, _ = await _stored_before_sealing(db)
    _grant(db, key, TEAMMATE, {"read"})
    for _ in ("before the step", "after it"):
        for user in (TEAMMATE, USER):
            with pytest.raises(HTTPException) as e:
                await _download(db, user, key)
            assert e.value.status_code == 404
        step.drop_credential_bodies(db)


async def test_an_overwrite_by_identity_stores_no_bytes_and_seals_the_new_secret(db, monkeypatch):  # noqa: F811
    key, conn = await _stored_before_sealing(db)
    shelf = db.artifacts.get_artifact(key)["collection_id"]
    stored = []
    real_put = content_service.put_bytes_encrypted
    monkeypatch.setattr(content_service, "put_bytes_encrypted",
                        lambda *a, **k: stored.append(a[0]) or real_put(*a, **k))
    with acting_as(USER, principal_type="user"):
        workspace_service.upsert_identity_member(db, USER, shelf, key, content="sk-rotated",
                                                 content_type=CREDENTIAL)
    assert stored == [], "no bytes reach the content store"
    after = db.artifacts.get_artifact(key)
    assert not after.get("content_ref") and not set(step.ADDRESS_KEYS) & set(_context(after))
    assert "sk-rotated" not in json.dumps(after, default=str)
    out = await _use(db, _as(TEAMMATE, **LUMEN), key, conn)
    assert _open(out, key, conn) == "sk-rotated", "the persona opens the new secret"


async def test_the_content_store_and_put_content_refuse_a_credential(db):  # noqa: F811
    key, _, _, _ = await base._shared(db)
    with pytest.raises(ValueError):
        content_service.put_bytes_encrypted("k", b"sk-x", CREDENTIAL + "; charset=utf-8", USER)
    with pytest.raises(HTTPException) as e:
        with acting_as(USER, principal_type="user"):
            await artifacts.put_artifact_content(artifact_id=key, request=_request("PUT"),
                                                 auth=_as(USER), store_db=db)
    assert e.value.status_code == 400
