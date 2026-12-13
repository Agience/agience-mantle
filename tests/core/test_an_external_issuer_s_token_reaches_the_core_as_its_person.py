"""Pilot A2, on the core: a local shard takes a person's short-lived token from an enterprise OIDC
issuer named in `AGIENCE_TRUSTED_ISSUERS` (keys by JWKS discovery, `aud` checked), and the core
answers that person; a token for another audience is refused.

The token goes through the real auth dependency to the core's own routes: the person writes a node
and reads it back, and the node names them as its maker. No key of the node's mints the token.
"""
from __future__ import annotations

import os
from unittest.mock import MagicMock

import pytest

from mantle.core import router as core_router
from mantle.core.router import get_core
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.main import app
from mantle.services.dependencies import get_auth, get_store_db

from .. import test_a_local_shard_signs_in_with_an_external_issuer as external
from ..test_a_local_shard_signs_in_with_an_external_issuer import AUDIENCE, ISSUER, _sub_id, _token

#: The external issuer and the spy on who each request resolved as, as that file defines them.
issuer = external.issuer
signed_in = external.signed_in


@pytest.fixture
def core(tmp_path, monkeypatch):
    secret = os.urandom(32)
    c = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", c)
    monkeypatch.setattr(core_router, "provisioned", lambda auth: None)
    app.dependency_overrides.pop(get_auth, None)
    app.dependency_overrides[get_core] = lambda: c
    app.dependency_overrides[get_store_db] = lambda: MagicMock()
    yield c
    app.dependency_overrides.pop(get_core, None)
    app.dependency_overrides.pop(get_store_db, None)
    c.store.close()


@pytest.mark.asyncio
async def test_the_issuer_s_token_writes_and_reads_the_core_as_its_person(client, issuer, signed_in, core):
    priv, configure, _ = issuer
    configure()
    bearer = {"Authorization": "Bearer " + _token(priv, ISSUER, AUDIENCE, "idp-key-1", sub="00u-pilot")}
    made = await client.post("/core/nodes", headers=bearer, json={"context": {"title": "Desk"}})
    assert made.status_code == 201, made.text
    person = _sub_id("00u-pilot")
    assert {a.user_id for a in signed_in} == {person}
    got = await client.get(f"/core/nodes/{made.json()['id']}", headers=bearer)
    assert got.status_code == 200, got.text
    assert core.store.held_by(person), "the person holds the node they made"


@pytest.mark.asyncio
async def test_a_token_for_another_audience_reaches_nothing(client, issuer, signed_in, core):
    priv, configure, _ = issuer
    configure()
    bearer = {"Authorization": "Bearer " + _token(priv, ISSUER, "another-app", "idp-key-1")}
    r = await client.post("/core/nodes", headers=bearer, json={"context": {"title": "Desk"}})
    assert r.status_code == 401, r.text
    assert signed_in == []
