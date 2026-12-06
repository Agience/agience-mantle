"""An owner's drop of their own artifact on their own collection files it.

The web app sends a drop to Crystal (`POST /artifacts/{collection}/op/drop`), and Crystal adds each
accepted artifact with `POST /artifacts {container_id, source_artifact_id}` on its own server
delegation, which Origin narrowed to Crystal. Origin co-signs a link made on a persona's delegation
only when the link conducts nothing (`_decide_persona` in the trust rules), and refuses any other
with 403. A narrowed delegation's link is written with the empty mask, so it is co-signed and the
artifact is filed; the person's own link keeps its mask.
"""
from __future__ import annotations

import json

import pytest
from fastapi import HTTPException
from types import SimpleNamespace as NS

from mantle.db import lattice_api as la
from mantle.db import reach_journal
from mantle.routers import grants_router
from mantle.services import dependencies as D
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_a_typed_link_names_what_it_links import COLLECTION, _create, _list
from .test_there_is_no_promotion_state import USER, real_node


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


def _crystal(user=USER):
    """Crystal's server delegation, exchanged from the person's delegation narrowed to Crystal."""
    return D.AuthContext(principal_id=user, principal_type="user", user_id=user,
                         actor="agience-server-crystal", delegation_aud="mantle", narrowed=True,
                         scope="persona:crystal")


def _as_origin_decides_a_persona(entry, **_kw):
    """Origin's rule for a persona's delegation: a new link (not a creation edge) is co-signed
    only when it conducts nothing."""
    if entry["kind"] == "edge.add" and not entry["origin"] and entry["propagate"] != []:
        raise reach_journal.ReachChangeRefused(
            "Origin did not co-sign this edge.add change: a persona's delegation does not make "
            "this edge.add change")
    return None


async def _own_world(db):
    """USER's Markdown note in their workspace, and USER's collection."""
    with acting_as(USER, principal_type="user"):
        home = ws.create_container(db, USER, content_type="application/vnd.agience.workspace+json",
                                   name="Home").id
        shelf = ws.create_container(db, USER, content_type=COLLECTION, name="Shelf").id
    note = await _create(db, container_id=home, content_type="text/markdown",
                         context=json.dumps({"title": "my note"}), content="# hello")
    return note, shelf


async def _drop_as_crystal(db, collection, artifact_id):
    """What Crystal's `members.add` sends Mantle for one dropped id, on its own delegation."""
    from fastapi.responses import Response
    from starlette.requests import Request

    from mantle.routers import artifacts_router as artifacts

    auth = _crystal()
    req = Request({"type": "http", "method": "POST", "headers": [], "path": "/artifacts",
                   "query_string": b""})
    response = Response()
    with acting_as(USER, principal_type="user"):
        body = await artifacts.create_artifact(
            request=req, response=response, auth=auth, store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=collection,
                                                 source_artifact_id=artifact_id))
    return body, response


def _reaches(auth, method, path):
    try:
        D.enforce_narrowed_bounds(auth, NS(method=method, url=NS(path=path)))
        return True
    except HTTPException:
        return False


async def test_crystal_reaches_the_routes_a_drop_uses_and_the_owner_may_add(db):
    note, shelf = await _own_world(db)
    auth = _crystal()
    assert _reaches(auth, "GET", f"/artifacts/{shelf}")
    assert _reaches(auth, "GET", "/grants/my-access")
    assert _reaches(auth, "POST", "/artifacts")
    with acting_as(USER, principal_type="user"):
        verdict = await grants_router.my_access_endpoint(resource_id=shelf, action="update",
                                                         auth=auth, store_db=db)
    assert verdict["allowed"] is True, "the collection's `add` op requires update, which the owner holds"


async def test_an_owner_s_drop_files_their_own_artifact_in_their_own_collection(db):
    note, shelf = await _own_world(db)
    prior = reach_journal._authority
    reach_journal.install(_as_origin_decides_a_persona)
    try:
        # The web app drops the version id it shows.
        body, response = await _drop_as_crystal(db, shelf, note["id"])
    finally:
        reach_journal._authority = prior
    assert response.status_code == 200, "a link makes no artifact: 200, not 201"
    root = note.get("root_id") or note["id"]
    assert (body.get("root_id") or body["id"]) == root
    members = {(i.get("root_id") or i.get("id")) for i in (await _list(db, shelf))["items"]}
    assert root in members
    [edge] = [e for e in db.graph.edges_of(root, label="contains", direction="in")
              if e["src"] == shelf]
    assert la._prop_mask(edge) == [], "a narrowed delegation's link conducts nothing"


async def test_the_person_s_own_link_keeps_their_mask(db):
    note, shelf = await _own_world(db)
    await _create(db, container_id=shelf, source_artifact_id=note["id"])
    root = note.get("root_id") or note["id"]
    [edge] = [e for e in db.graph.edges_of(root, label="contains", direction="in")
              if e["src"] == shelf]
    assert la._prop_mask(edge), "the person's own link still shares what they could share"


async def test_link_mask_is_empty_for_a_narrowed_delegation_on_what_the_person_may_share(db):
    note, _shelf = await _own_world(db)
    with acting_as(USER, principal_type="user"):
        assert "share" in D.allowed_actions(_crystal(), note["id"], db)
        assert D.link_mask(_crystal(), note["id"], db) == []


async def test_a_refused_link_says_why_and_answers_403(db):
    """When Origin refuses a link, the answer is 403 with Origin's reason, never a bare status."""
    from mantle.main import _refused_reach_status

    note, shelf = await _own_world(db)
    prior = reach_journal._authority
    reach_journal.install(lambda entry, **kw: (_ for _ in ()).throw(reach_journal.ReachChangeRefused(
        "Origin did not co-sign this edge.add change: no"))
        if entry["kind"] == "edge.add" and not entry["origin"] else None)
    try:
        with pytest.raises(reach_journal.ReachChangeRefused) as refused:
            await _drop_as_crystal(db, shelf, note["id"])
    finally:
        reach_journal._authority = prior
    assert _refused_reach_status(refused.value) == 403
    assert "did not co-sign" in str(refused.value)
