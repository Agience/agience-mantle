"""`POST /artifacts/batch` decides access before it opens anything.

`_fetch_authorized_docs` keeps the ids the caller may read through the check a page of members
uses (`_readable_members`), then loads only those, together (`_hydrate_batch`). An id the caller
may not read is never decrypted, and the store reads for a batch do not grow with its length.
"""
from __future__ import annotations

import pytest

from mantle.db import backend, lattice_api
from mantle.entities.artifact import Artifact
from mantle.routers import artifacts_router as ar

from .test_grants_are_managed_through_mcp import (  # noqa: F401 (fixtures)
    CONTAINER, OWNER, _user, fresh_claims, store)

pytestmark = pytest.mark.usefixtures("content_keys")

ELSEWHERE, STRANGER, REFUSED = "col-other", "u-stranger", "a-refused"


def _member(db, aid, container=CONTAINER, by=OWNER):
    lattice_api.create_artifact(db, Artifact(
        id=aid, root_id=aid, collection_id=container, name=aid, content="body of " + aid,
        created_by=by, modified_by=by))
    lattice_api.add_artifact_to_collection(db, container, aid)


@pytest.fixture
def world(store):
    for n in range(30):
        _member(store, "m-%02d" % n)
    lattice_api.create_artifact(store, Artifact(
        id=ELSEWHERE, collection_id="", name="theirs", content="", created_by=STRANGER))
    _member(store, REFUSED, ELSEWHERE, STRANGER)
    return store


@pytest.fixture
def spy(monkeypatch):
    """Which artifacts were decrypted, and how many store reads loaded the batch."""
    seen = {"opened": [], "reads": 0}
    opened, raw, roots, find = (backend._decrypt_artifact_content, backend.get_raw_artifacts,
                                backend.find_newest_by_roots, ar._find_artifact)

    def _opened(doc, *a, **k):
        seen["opened"].append(doc.get("root_id") or doc.get("id"))
        return opened(doc, *a, **k)

    def _counted(fn):
        def call(*a, **k):
            seen["reads"] += 1
            return fn(*a, **k)
        return call

    monkeypatch.setattr(backend, "_decrypt_artifact_content", _opened)
    monkeypatch.setattr(backend, "get_raw_artifacts", _counted(raw))
    monkeypatch.setattr(backend, "find_newest_by_roots", _counted(roots))
    monkeypatch.setattr(ar, "_find_artifact", _counted(find))
    return seen


def test_a_refused_id_is_skipped_and_never_decrypted(world, spy):
    got = ar._fetch_authorized_docs(world, _user(OWNER), ["m-00", REFUSED, "m-01"])
    assert [d["id"] for d in got] == ["m-00", "m-01"]
    assert REFUSED not in spy["opened"], "the refused artifact was decrypted"
    assert "body of " + REFUSED not in repr(got)


def test_the_store_reads_stay_flat_as_the_batch_grows(world, spy):
    def reads(n):
        spy["reads"] = 0
        got = ar._fetch_authorized_docs(world, _user(OWNER), ["m-%02d" % i for i in range(n)])
        assert len(got) == n
        return spy["reads"]

    few, many = reads(3), reads(30)
    assert many == few, "3 ids took %d loads, 30 took %d" % (few, many)


def test_a_missing_id_and_a_refused_id_are_answered_alike(world):
    owner = _user(OWNER)
    assert ar._fetch_authorized_docs(world, owner, [REFUSED]) == []
    assert ar._fetch_authorized_docs(world, owner, ["no-such-id"]) == []
