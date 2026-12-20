"""A credential's secret exists only sealed to the personas that use it (architecture section 53: a
secret is in clear only at the point of use). Its body is stored nowhere, and reading it returns no
material to anyone: a person holding Read on its collection, an agent acting on that person's
delegation, or its owner. The persona still opens the copy sealed to it.

Runs on a real store with real grants, real content encryption and the real access check.
"""
from __future__ import annotations

import json

from mantle.routers import artifacts_router as artifacts
from mantle.services.acting_principal import acting_as

from . import test_a_shared_key_is_used_not_read as base
from .test_a_shared_key_is_used_not_read import (  # noqa: F401 (db, _origin_answers: the shared fixtures)
    LUMEN, TEAMMATE, USER, _as, _grant, _open, _origin_answers, _use, db)

READER = "u-reader"


async def _read(store, key, auth):
    with acting_as(auth.user_id, principal_type="user"):
        return await artifacts.read_artifact(artifact_id=key, auth=auth, store_db=store)


async def test_no_reader_gets_the_secret_and_the_persona_still_opens_it(db):  # noqa: F811
    key, conn, _, _ = await base._shared(db)
    shelf = (await _read_raw(db, key))["collection_id"]
    _grant(db, shelf, READER, {"read"})
    for auth in (_as(READER), _as(READER, actor="agience-server-agent", signer="agent"), _as(USER)):
        got = await _read(db, key, auth)
        body = got if isinstance(got, dict) else json.loads(got.body)
        assert "sk-team-secret" not in json.dumps(body), auth
        assert not body.get("content"), auth
    raw = await _read_raw(db, key)
    assert "sk-team-secret" not in json.dumps(raw) and not raw.get("content_ref"), "stored nowhere"
    assert raw.get("persona_sealed"), "sealed to the personas that use it"
    out = await _use(db, _as(TEAMMATE, **LUMEN), key, conn)
    assert _open(out, key, conn) == "sk-team-secret"


async def _read_raw(store, key):
    from mantle.db import backend
    return backend.get_raw_artifact(store, key)
