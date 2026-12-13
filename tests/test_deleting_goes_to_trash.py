"""Delete moves an artifact to Trash; it is restorable there for 30 days and then deleted.

Runs on a real store with the real local index (the stack of `test_there_is_no_promotion_state`);
only key custody and the routes' own access check are stood in for. The check each write runs
itself is real, so the purge tests grant and revoke for real.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api as store
from mantle.entities.grant import Grant
from mantle.routers import artifacts_router as artifacts
from mantle.services import trash
from mantle.services.acting_principal import acting_as

from .test_there_is_no_promotion_state import (
    USER, OTHER, _auth, _container, _recall, _write_workspace_create, real_node,
)


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


@pytest.fixture(autouse=True)
def _allowed(monkeypatch):
    monkeypatch.setattr(artifacts, "check_access", lambda *a, **k: None)


def _note(db, monkeypatch, text="marram dune grass"):
    inbox = _container(db, "Inbox")
    with acting_as(USER, principal_type="user"):
        root = _write_workspace_create(db, inbox, text, monkeypatch)
    return inbox, root


async def _trash(db, root, user=USER):
    with acting_as(user, principal_type="user"):
        return await artifacts.trash_artifact(artifact_id=root, auth=_auth(user), store_db=db)


async def _list_trash(db, user=USER):
    with acting_as(user, principal_type="user"):
        return (await artifacts.list_trash(auth=_auth(user), store_db=db))["items"]


async def _children(db, container, state):
    with acting_as(USER, principal_type="user"):
        request = Request({"type": "http", "method": "GET", "headers": [], "path": "/",
                           "query_string": b""})
        page = await artifacts.list_children(
            artifact_id=container, request=request, state=state, content_type=None, limit=100, offset=0,
            workspace_id=None, auth=_auth(), store_db=db)
    return [c["root_id"] for c in page["items"]]


async def test_a_trashed_artifact_is_archived_marked_and_listed(db, monkeypatch):
    inbox, root = _note(db, monkeypatch)
    body = await _trash(db, root)

    assert body["state"] == "archived"
    assert body["trashed_by"] == USER
    trashed = datetime.fromisoformat(body["trashed_time"])
    assert datetime.fromisoformat(body["purge_after"]) - trashed == timedelta(days=30)

    assert [i["root_id"] for i in await _list_trash(db)] == [root]
    assert root not in _recall(db, "marram"), "a trashed artifact is still found by default"


async def test_trash_is_not_the_containers_archived_view(db, monkeypatch):
    inbox, root = _note(db, monkeypatch)
    _inbox2, kept = _note(db, monkeypatch, "sea holly")
    with acting_as(USER, principal_type="user"):
        await artifacts.update_artifact(artifact_id=kept,
                                        body=artifacts.UpdateArtifactRequest(state="archived"),
                                        auth=_auth(), store_db=db)
    await _trash(db, root)
    assert root not in await _children(db, inbox, "archived")
    assert root not in await _children(db, inbox, "live")


async def test_restore_takes_it_out_of_trash(db, monkeypatch):
    inbox, root = _note(db, monkeypatch)
    await _trash(db, root)
    with acting_as(USER, principal_type="user"):
        restored = await artifacts.update_artifact(
            artifact_id=root, body=artifacts.UpdateArtifactRequest(state="live"),
            auth=_auth(), store_db=db)
    assert restored["state"] == "live"
    assert "trashed_by" not in restored and "trashed_time" not in restored
    assert await _list_trash(db) == []
    assert root in await _children(db, inbox, "live")
    assert root in _recall(db, "marram")


async def test_an_archived_artifact_goes_to_trash_as_it_is(db, monkeypatch):
    _inbox, root = _note(db, monkeypatch)
    with acting_as(USER, principal_type="user"):
        await artifacts.update_artifact(artifact_id=root,
                                        body=artifacts.UpdateArtifactRequest(state="archived"),
                                        auth=_auth(), store_db=db)
    body = await _trash(db, root)
    assert body["state"] == "archived" and body["trashed_by"] == USER


async def _untrash(db, root):
    with acting_as(USER, principal_type="user"):
        return await artifacts.untrash_artifact(artifact_id=root, auth=_auth(), store_db=db)


# 2026-10-23, a tester: an archived artifact deleted and then restored from Trash came back live.
# A restore from Trash undoes the delete and nothing else.
async def test_a_restore_from_trash_returns_an_archived_artifact_archived(db, monkeypatch):
    inbox, root = _note(db, monkeypatch)
    with acting_as(USER, principal_type="user"):
        await artifacts.update_artifact(artifact_id=root,
                                        body=artifacts.UpdateArtifactRequest(state="archived"),
                                        auth=_auth(), store_db=db)
    await _trash(db, root)
    restored = await _untrash(db, root)
    assert restored["state"] == "archived"
    assert "trashed_by" not in restored and "trashed_from" not in restored
    assert await _list_trash(db) == []
    assert root in await _children(db, inbox, "archived")
    assert root not in await _children(db, inbox, "live")


async def test_a_restore_from_trash_returns_a_live_artifact_live(db, monkeypatch):
    inbox, root = _note(db, monkeypatch)
    await _trash(db, root)
    restored = await _untrash(db, root)
    assert restored["state"] == "live" and "trashed_by" not in restored
    assert await _list_trash(db) == []
    assert root in await _children(db, inbox, "live")
    assert root in _recall(db, "marram")


async def test_restoring_what_is_not_in_trash_is_refused(db, monkeypatch):
    _inbox, root = _note(db, monkeypatch)
    with pytest.raises(HTTPException) as refused:
        await _untrash(db, root)
    assert refused.value.status_code == 409


async def test_trash_is_per_person(db, monkeypatch):
    _inbox, root = _note(db, monkeypatch)
    await _trash(db, root)
    assert await _list_trash(db, OTHER) == []


async def test_an_unknown_artifact_is_404(db):
    with pytest.raises(HTTPException) as e:
        await _trash(db, "no-such-artifact")
    assert e.value.status_code == 404


async def test_trash_needs_the_delete_right(db, monkeypatch):
    _inbox, root = _note(db, monkeypatch)

    def _refuse(auth, aid, action, store_db):
        assert action == "delete"
        raise HTTPException(status_code=404, detail="Not found")
    monkeypatch.setattr(artifacts, "check_access", _refuse)
    with pytest.raises(HTTPException):
        await _trash(db, root)
    assert db.artifacts.get_artifact(root)["state"] == "live"


async def test_the_index_follows_trash_and_restore(db, monkeypatch):
    _inbox, root = _note(db, monkeypatch)
    await _trash(db, root)
    assert [d["root_id"] for d in db.artifacts.lookup_by_list_field("trashed_by", USER)] == [root]
    with acting_as(USER, principal_type="user"):
        await artifacts.update_artifact(artifact_id=root,
                                        body=artifacts.UpdateArtifactRequest(state="live"),
                                        auth=_auth(), store_db=db)
    assert list(db.artifacts.lookup_by_list_field("trashed_by", USER)) == []


async def test_a_store_without_the_index_still_lists_trash(db, monkeypatch):
    from mantle.db.vertex import ListIndexUnbuilt
    _inbox, root = _note(db, monkeypatch)
    await _trash(db, root)

    def _unbuilt(*a, **k):
        raise ListIndexUnbuilt("not built")
    monkeypatch.setattr(type(db.artifacts), "lookup_by_list_field", _unbuilt)
    assert [i["root_id"] for i in await _list_trash(db)] == [root]


# ── the purge ────────────────────────────────────────────────────────────────────────────────

def _days_on(days):
    return datetime.now(timezone.utc) + timedelta(days=days)


async def test_nothing_is_purged_before_thirty_days(db, monkeypatch):
    _inbox, root = _note(db, monkeypatch)
    await _trash(db, root)
    assert trash.purge_expired(db, now=_days_on(29)) == {"deleted": 0, "refused": 0, "failed": 0}
    assert db.artifacts.versions_of(root)


async def test_after_thirty_days_it_is_deleted(db, monkeypatch):
    _inbox, root = _note(db, monkeypatch)
    await _trash(db, root)
    assert trash.purge_expired(db, now=_days_on(31))["deleted"] == 1
    assert not db.artifacts.versions_of(root), "a purged artifact left a version behind"
    assert await _list_trash(db) == []


def _grant(db, resource, grantee, actions):
    grant = Grant(id=str(uuid.uuid4()), resource_id=resource, grantee_type="user",
                  grantee_id=grantee, granted_by=USER, effect="allow", state=Grant.STATE_ACTIVE,
                  **{f"can_{a}": a in actions for a in ACTIONS})
    with acting_as(USER, principal_type="user"):
        store.create_grant(db, grant)
    return grant


def _revoke(db, grant):
    grant.state = Grant.STATE_REVOKED
    grant.revoked_by = USER
    with acting_as(USER, principal_type="user"):
        store.update_grant(db, grant)


async def _trashed_by_other(db, monkeypatch):
    """A note in USER's Inbox, which OTHER may read and delete, put in Trash by OTHER."""
    inbox, root = _note(db, monkeypatch)
    reads = _grant(db, inbox, OTHER, {"read"})
    deletes = _grant(db, inbox, OTHER, {"read", "delete"})
    await _trash(db, root, user=OTHER)
    assert db.artifacts.get_artifact(root)["trashed_by"] == OTHER
    return root, reads, deletes


def _still_in_trash(db, root):
    assert db.artifacts.versions_of(root), "a refused purge deleted the artifact"
    kept = db.artifacts.get_artifact(root)
    assert kept["state"] == "archived" and kept["trashed_by"] == OTHER


async def test_the_purge_deletes_as_the_person_who_trashed_it(db, monkeypatch):
    root, _reads, _deletes = await _trashed_by_other(db, monkeypatch)
    assert trash.purge_expired(db, now=_days_on(31)) == {"deleted": 1, "refused": 0, "failed": 0}
    assert not db.artifacts.versions_of(root)


async def test_a_purge_after_the_delete_right_is_revoked_is_refused(db, monkeypatch):
    root, _reads, deletes = await _trashed_by_other(db, monkeypatch)
    _revoke(db, deletes)  # OTHER can still read the Inbox, and no longer delete in it
    assert trash.purge_expired(db, now=_days_on(31)) == {"deleted": 0, "refused": 1, "failed": 0}
    _still_in_trash(db, root)


async def test_a_purge_after_every_grant_is_revoked_is_refused(db, monkeypatch):
    root, reads, deletes = await _trashed_by_other(db, monkeypatch)
    _revoke(db, reads)
    _revoke(db, deletes)
    assert trash.purge_expired(db, now=_days_on(31)) == {"deleted": 0, "refused": 1, "failed": 0}
    _still_in_trash(db, root)


async def test_a_restored_artifact_is_never_purged(db, monkeypatch):
    _inbox, root = _note(db, monkeypatch)
    await _trash(db, root)
    with acting_as(USER, principal_type="user"):
        await artifacts.update_artifact(artifact_id=root,
                                        body=artifacts.UpdateArtifactRequest(state="live"),
                                        auth=_auth(), store_db=db)
    assert trash.purge_expired(db, now=_days_on(31))["deleted"] == 0
    assert db.artifacts.get_artifact(root)["state"] == "live"


def test_the_trash_listing_is_not_taken_for_an_artifact_id():
    """`GET /artifacts/trash` is declared before `GET /artifacts/{artifact_id}`, which would
    otherwise answer it as the artifact named `trash`. Read from the router that declares both:
    newer FastAPI keeps an included router as one entry in `app.routes` rather than its routes."""
    from mantle.routers.artifacts_router import router
    paths = [(r.path, sorted(getattr(r, "methods", []) or [])) for r in router.routes]
    trash_at = paths.index(("/artifacts/trash", ["GET"]))
    one_at = next(i for i, (p, m) in enumerate(paths) if p == "/artifacts/{artifact_id}" and "GET" in m)
    assert trash_at < one_at


async def test_the_inbox_is_trashed_like_any_artifact(db, monkeypatch):
    """Mantle holds no Inbox rule: the workspace type keeps it, and Crystal refuses the op."""
    inbox, _root = _note(db, monkeypatch)
    with acting_as(USER, principal_type="user"):
        assert (await _trash(db, inbox))["state"] == "archived"


async def test_a_trashed_artifact_whose_content_will_not_open_is_still_purged(db, monkeypatch):
    """Deleting reads no content: on prod three trashed artifacts whose content the key service
    would not open failed every purge pass with a traceback. The purge deletes them."""
    _inbox, root = _note(db, monkeypatch)
    await _trash(db, root)
    _sealed(monkeypatch)
    assert trash.purge_expired(db, now=_days_on(31)) == {"deleted": 1, "refused": 0, "failed": 0}
    assert not db.artifacts.versions_of(root)


async def test_a_trashed_workspace_whose_content_will_not_open_is_still_purged(db, monkeypatch):
    """The prod failures were trashed workspaces, deleted with no container above them."""
    space = _container(db, "Old projects")
    await _trash(db, space)
    _sealed(monkeypatch)
    assert trash.purge_expired(db, now=_days_on(31)) == {"deleted": 1, "refused": 0, "failed": 0}
    assert not db.artifacts.versions_of(space)


def _sealed(monkeypatch):
    """Every body reads as one the key service will not open: a strict read raises, as prod's did,
    and a lenient one drops the body."""
    from mantle.db import doc_boundary
    from mantle.services import content_service

    def sealed(raw, *, strict=True):
        if strict:
            raise content_service.ContentDecryptionError("stored object could not be decrypted")
        raw.pop("content", None)
    monkeypatch.setattr(doc_boundary, "decrypt_artifact_content", sealed)
