"""An inbound challenge works once, and only within its time window.

A key flagged `requires_nonce` (the website's inbound key) presents an `X-Agience-Challenge` that
Origin signed. The signature alone let one challenge be replayed for its whole 30-minute window,
and a challenge stamped in the future never expired. Now a valid challenge is spent in the
store's ledger (`spent_challenge`) the first time it is used, so a second use is refused 403; a
stamp further ahead than `NONCE_SKEW_SECONDS` is refused; and two challenges issued in the same
second (Origin stamps each with a random part) are each good once.

`get_auth` is called directly, as FastAPI calls it, over a real store; resolution is stubbed.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import inspect
import secrets
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from mantle.db import lattice_api
from mantle.routers import artifacts_router
from mantle.services import auth_service
from mantle.services import dependencies as deps
from mantle.services.dependencies import AuthContext

_NONCE_KEY = "inbound-nonce-test-key-32-bytes!"
_KEY = "key-inbound-1"
_TARGET = "contact-collection-uuid"


def _challenge(ts=None, rand=True):
    stamp = str(int(time.time()) if ts is None else ts)
    if rand:
        stamp += "." + secrets.token_hex(8)
    signed = f"{stamp}:{_TARGET}:{_KEY}"
    sig = hmac.new(_NONCE_KEY.encode(), signed.encode(), hashlib.sha256).hexdigest()
    return base64.urlsafe_b64encode(f"{signed}:{sig}".encode()).decode()


def _key_ctx():
    root = SimpleNamespace(id=_KEY, requires_nonce=True, resource_id=_TARGET)
    return AuthContext(principal_id=_KEY, principal_type="grant_key", user_id=None, grants=[],
                       grant_key_id=_KEY, bearer_grant=root, target_artifact_id=_TARGET)


def _request(challenge):
    raw = [(b"x-agience-challenge", challenge.encode())]
    return Request({"type": "http", "method": "POST", "path": "/artifacts",
                    "raw_path": b"", "query_string": b"", "headers": raw})


@pytest.fixture
def store(tmp_path, monkeypatch):
    from mantle import config
    monkeypatch.setattr(config, "INBOUND_NONCE_SECRET", _NONCE_KEY, raising=False)
    monkeypatch.setattr(deps, "resolve_auth", lambda *a, **k: _key_ctx())
    db = lattice_api.LatticeDatabase(str(tmp_path / "store.db"), origin="node-a")
    yield db
    db.close()


def _auth(db, challenge):
    return asyncio.run(deps.get_auth(token=f"{_TARGET}:agk_x", store_db=db,
                                     request=_request(challenge)))


def _refused(db, challenge) -> str:
    with pytest.raises(HTTPException) as refused:
        _auth(db, challenge)
    assert refused.value.status_code == 403
    return refused.value.detail


def test_a_second_use_of_a_challenge_is_refused(store):
    challenge = _challenge()
    assert _auth(store, challenge).grant_key_id == _KEY
    assert _refused(store, challenge) == "Challenge already used"
    # The same challenge re-encoded without its padding is the same challenge.
    assert _refused(store, challenge.rstrip("=")) == "Challenge already used"


def test_two_challenges_issued_in_the_same_second_are_each_good_once(store):
    now = int(time.time())
    first, second = _challenge(now), _challenge(now)
    assert first != second
    assert _auth(store, first).grant_key_id == _KEY
    assert _auth(store, second).grant_key_id == _KEY
    assert _refused(store, second) == "Challenge already used"


def test_a_challenge_stamped_in_the_future_is_refused(store):
    ahead = int(time.time()) + auth_service.NONCE_SKEW_SECONDS + 120
    assert _refused(store, _challenge(ahead)) == "Invalid or expired nonce"
    # Within the skew, a clock a little ahead still works.
    assert _auth(store, _challenge(int(time.time()) + 5)).grant_key_id == _KEY


def test_an_expired_challenge_is_refused(store):
    old = int(time.time()) - auth_service.NONCE_TTL_SECONDS - 1
    assert _refused(store, _challenge(old)) == "Invalid or expired nonce"


def test_a_challenge_stamped_with_the_time_alone_still_works_once(store):
    challenge = _challenge(rand=False)
    assert _auth(store, challenge).grant_key_id == _KEY
    assert _refused(store, challenge) == "Challenge already used"


def test_the_ledger_drops_rows_whose_window_has_closed(store):
    assert lattice_api.spend_challenge(store, "gone", time.time() - 1)
    assert lattice_api.spend_challenge(store, "kept", time.time() + 60)
    lattice_api.spend_challenge(store, "next", time.time() + 60)
    rows = {r[0] for r in store.artifacts.db.read().execute("SELECT digest FROM spent_challenge")}
    assert rows == {"kept", "next"}


def test_with_no_store_to_hold_the_ledger_a_challenge_is_refused(store, monkeypatch):
    with pytest.raises(HTTPException) as refused:
        asyncio.run(deps.get_auth(token=f"{_TARGET}:agk_x", store_db=object(),
                                  request=_request(_challenge())))
    assert refused.value.status_code == 403


def test_the_create_route_does_not_check_the_challenge_a_second_time():
    """`get_auth` checks it for every route; a second check on the create path would refuse every
    create, now that a check spends the challenge."""
    assert "check_inbound_nonce" not in inspect.getsource(artifacts_router.create_artifact)
