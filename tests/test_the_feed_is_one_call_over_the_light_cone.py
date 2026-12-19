"""The feed (Pharos design/feed.md): one call answers a page of what changed in a person's light
cone, newest first, across every collection they reach. A row they cannot read is never in it, a
revoked grant takes its rows out, and the cursor reads on without repeating a row."""
from __future__ import annotations

import pytest

from mantle.db import lattice_api as la
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant
from mantle.services import feed, grant_key_service

pytestmark = pytest.mark.usefixtures("content_keys")

COLLECTION = "application/vnd.agience.collection+json"
NOTE = "text/markdown"
OWNER, READER = "u-owner", "u-reader"


def _collection(db, cid):
    la.create_artifact(db, Artifact(id=cid, root_id=cid, collection_id="", name=cid,
                                    content_type=COLLECTION, content="",
                                    created_by=OWNER, modified_by=OWNER))


def _note(db, aid, cid):
    la.create_artifact(db, Artifact(id=aid, root_id=aid, collection_id=cid, name=aid,
                                    content_type=NOTE, content="body of " + aid,
                                    created_by=OWNER, modified_by=OWNER))


def _grant(db, resource_id, who=READER):
    g = Grant(resource_id=resource_id, grantee_type="user", grantee_id=who, granted_by=OWNER,
              effect=Grant.EFFECT_ALLOW, can_read=True)
    la.create_grant(db, g)
    return g


@pytest.fixture
def world(tmp_path):
    """Three workspaces READER holds read on, one it does not, a note in each."""
    db = la.LatticeDatabase(str(tmp_path / "feed.db"), origin="node-feed")
    for cid in ("home", "work", "party", "private"):
        _collection(db, cid)
    for cid in ("home", "work", "party"):
        _grant(db, cid)
    for cid in ("home", "work", "party", "private"):
        _note(db, "n-" + cid, cid)
    return db


def _ids(result):
    return [d["id"] for d in result["items"]]


def test_changes_from_three_workspaces_are_one_page_from_one_call(world):
    got = feed.page(world, READER)
    assert {"n-home", "n-work", "n-party"} <= set(_ids(got))
    assert {d["why"] for d in got["items"] if d["id"].startswith("n-")} == {"home", "work", "party"}


def test_a_row_the_person_cannot_read_is_never_in_the_feed(world):
    assert "n-private" not in _ids(feed.page(world, READER))
    assert feed.page(world, "u-stranger")["items"] == []
    assert set(_ids(feed.page(world, READER))) == {"home", "work", "party", "n-home", "n-work",
                                                    "n-party"}


def test_a_revoked_grant_takes_its_rows_out(world, tmp_path):
    db = la.LatticeDatabase(str(tmp_path / "revoke.db"), origin="node-revoke")
    _collection(db, "club")
    g = _grant(db, "club")
    _note(db, "n-club", "club")
    assert "n-club" in _ids(feed.page(db, READER))
    grant_key_service.revoke(db, g, OWNER)
    assert "n-club" not in _ids(feed.page(db, READER))


def test_the_cursor_reads_on_newest_first_without_repeating_a_row(world):
    for i in range(7):
        _note(world, "n-more-%d" % i, "work")
    first = feed.page(world, READER, limit=4)
    assert len(first["items"]) == 4 and first["more"]
    seen = list(_ids(first))
    cursor = first["cursor"]
    while True:
        nxt = feed.page(world, READER, cursor=cursor, limit=4)
        seen += _ids(nxt)
        cursor = nxt["cursor"]
        if not nxt["more"]:
            break
    assert len(seen) == len(set(seen))
    assert {"n-home", "n-work", "n-party"} | {"n-more-%d" % i for i in range(7)} <= set(seen)
    assert seen.index("n-more-6") < seen.index("n-home")


def test_a_small_light_cone_in_a_large_store_reads_a_bounded_slice(world):
    for i in range(30):
        _note(world, "x-%d" % i, "private")
    got = feed.page(world, READER, scan=10)
    assert got["more"] and got["items"] == []


def test_the_visible_route_answers_the_feed_in_one_call_with_names_and_a_cursor(world):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from mantle.routers.artifacts_router import router
    from mantle.services.dependencies import AuthContext, get_auth, get_store_db

    for i in range(5):
        _note(world, "n-more-%d" % i, "party")
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_store_db] = lambda: world
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id=READER, principal_type="user", user_id=READER)
    client = TestClient(app)
    r = client.get("/artifacts/visible", params={"order": "changed", "limit": 3})
    assert r.status_code == 200, r.text
    first = r.json()
    assert len(first["items"]) == 3 and first["has_more"] and first["next_cursor"]
    assert all(d["why"] in ("home", "work", "party") or d["id"] == d["why"] for d in first["items"])
    seen, page = [d["id"] for d in first["items"]], first
    while page["has_more"]:
        page = client.get("/artifacts/visible", params={"order": "changed", "limit": 3,
                                                        "cursor": page["next_cursor"]}).json()
        seen += [d["id"] for d in page["items"]]
    assert len(seen) == len(set(seen)) and "n-private" not in seen
    assert {"n-home", "n-work", "n-party"} | {"n-more-%d" % i for i in range(5)} <= set(seen)
    assert client.get("/artifacts/visible", params={"order": "changed", "cursor": "x"}).status_code == 400
