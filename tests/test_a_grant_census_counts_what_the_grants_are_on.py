"""The grant census counts a node's grants by what they are on, read-only.

Run on a copy of a node, it names where the grants come from: a workspace's older members each
carry their creator's grant, which the creator's admin grant on the workspace already covers, so the
census counts those as redundant and names the workspace as their origin container. A grant on an
artifact no longer in the store is an orphan.
"""
from __future__ import annotations

import json

import pytest

from mantle.db import lattice_api as store
from mantle.scripts import grant_census
from mantle.services.acting_principal import acting_as
from mantle.services import workspace_service as ws

from .test_there_is_no_promotion_state import OTHER, USER, real_node

WORKSPACE_CT = "application/vnd.agience.workspace+json"


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


def _census(tmp_path, capsys, *args):
    assert grant_census.main(["--path", str(tmp_path / "live.db"), "--json", *args]) == 0
    return json.loads(capsys.readouterr().out)


def _workspace(db):
    with acting_as(USER, principal_type="user"):
        place = ws.create_container(db, USER, content_type=WORKSPACE_CT, name="Plans").id
        store.upsert_user_collection_grant(db, user_id=OTHER, collection_id=place,
                                           granted_by=USER, can_read=True)
    return place


def _notes(db, place, n):
    """``n`` notes in ``place``, each with the creator's own grant a node's older members carry:
    a create in a workspace writes none (ownership comes from containment), so the census reads
    the grants that came before it."""
    with acting_as(USER, principal_type="user"):
        for i in range(n):
            note = ws.create_workspace_artifact(db, USER, place, context=json.dumps(
                {"content_type": "text/plain"}), content=f"note {i}", content_type="text/plain")
            store.upsert_user_collection_grant(
                db, user_id=USER, collection_id=note.root_id, granted_by=USER, can_create=True,
                can_read=True, can_update=True, can_delete=True, can_evict=True, can_invoke=True,
                can_add=True, can_share=True, can_admin=True)


def _on(c, place):
    return next(([n, m] for src, n, m in c["top_origin_containers"] if src == place[:8]), [0, 0])


def test_member_grants_the_workspace_covers_are_counted_redundant(db, tmp_path, capsys):
    place = _workspace(db)
    _notes(db, place, 1)          # a workspace with members is a container from here on
    before = _census(tmp_path, capsys)
    _notes(db, place, 3)
    after = _census(tmp_path, capsys)
    assert after["on_members"] - before["on_members"] == 3
    assert after["redundant_member_grants"] - before["redundant_member_grants"] == 3
    assert [a - b for a, b in zip(_on(after, place), _on(before, place))] == [3, 3]
    assert after["duplicates"] == {"pairs": 0, "extra_grants": 0}
    assert after["orphans"] == 0
    assert after["active"] - before["active"] == 3


def test_a_grant_on_a_missing_artifact_is_an_orphan(db, tmp_path, capsys):
    _notes(db, _workspace(db), 1)
    store.upsert_user_collection_grant(db, user_id=USER, collection_id="gone-artifact",
                                       granted_by=USER, can_read=True)
    c = _census(tmp_path, capsys)
    assert c["orphans"] == 1


def test_the_census_writes_nothing(db, tmp_path, capsys):
    _notes(db, _workspace(db), 2)
    before = (tmp_path / "live.db").read_bytes()
    _census(tmp_path, capsys)
    grant_census.main(["--path", str(tmp_path / "live.db")])
    assert "redundant member grants" in capsys.readouterr().out
    assert (tmp_path / "live.db").read_bytes() == before
