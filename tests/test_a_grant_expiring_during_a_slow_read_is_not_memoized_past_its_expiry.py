"""A grant that expires while its holder's grants are being read is not memoized past its expiry.

`LightConeGrantVerifier` caps a memo entry's life at the earliest `expires_at` among the
requester's grants, and reads them for that cap with the same reads the store filters expired
grants from. Each memo reads its cap before what it bounds. Read after, a grant that expired in between
was in the answer and gone from the cap, so the answer was held for the whole TTL: on a loaded
node a slow first read was enough for an expired grant to keep authorizing.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import pytest

from mantle.db import lattice_api as api
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant as GrantEntity
from mantle.search.mantle import lightcone
from mantle.search.mantle.oracle import LightConeGrantVerifier

pytestmark = pytest.mark.usefixtures("content_keys")

ALICE = "user-alice"
COLLECTION = "col-1"
LIFE_S = 0.3


@pytest.fixture()
def db(tmp_path):
    store = api.open_database(str(tmp_path / "mantle-lattice.db"), origin="test-mantle")
    api.create_artifact(store, Artifact(id=COLLECTION, name=COLLECTION))
    return store


@pytest.fixture()
def slow_first_read(monkeypatch):
    """The first read of a principal's grants takes until after the grant has expired."""
    real = lightcone.LightConeResolver._grants_for
    state = {"reads": 0, "until": 0.0}

    def read(self, principal_id, principal_type):
        got = real(self, principal_id, principal_type)
        state["reads"] += 1
        if state["reads"] == 1:
            time.sleep(max(0.0, state["until"] - time.time()))
        return got

    monkeypatch.setattr(lightcone.LightConeResolver, "_grants_for", read)
    return state


def _authorized(verifier) -> bool:
    return verifier.authorized(requester_id=ALICE, requester_type="user",
                               principal_id=COLLECTION, collection_id=None, action="read")


def test_a_grant_that_expires_during_the_first_read_stops_authorizing_at_its_expiry(db, slow_first_read):
    expires = datetime.now(timezone.utc) + timedelta(seconds=LIFE_S)
    api.create_grant(db, GrantEntity(
        id="g-alice", resource_id=COLLECTION, grantee_type=GrantEntity.GRANTEE_USER,
        grantee_id=ALICE, granted_by="user-owner", state=GrantEntity.STATE_ACTIVE,
        can_read=True, expires_at=expires.isoformat()))
    slow_first_read["until"] = expires.timestamp() + 0.05
    verifier = LightConeGrantVerifier(db)  # production default TTL: 30 s

    _authorized(verifier)
    assert slow_first_read["reads"] >= 2, "the clamp did not read the grants"
    now = verifier._clock()
    # An entry read after the expiry holds nothing and may be kept for the whole TTL: it
    # authorizes nothing. Every entry that holds the grant, or reach from it, ends at its expiry.
    for deadline, value in verifier._cache.values():
        if value:
            assert deadline <= now, f"memoized {deadline - now:.1f}s past an expired grant"
    assert not _authorized(verifier), "an expired grant kept authorizing from the memo"
