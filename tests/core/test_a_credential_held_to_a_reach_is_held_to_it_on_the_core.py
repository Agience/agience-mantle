"""A credential held to part of what its person reaches (a Key's reach and actions) is held to it
on the core: it reaches a node only when the person does and the node is at or under one of the
reach's ids along edges that conduct the action, only for the actions the reach conducts, and it
makes nodes inside its reach only. The rule is the current store's (`reach_seeds`)."""
from __future__ import annotations

import os

import pytest

from mantle.core.router import session_of
from mantle.core.service import Core, NotFound
from mantle.core.store import Store
from mantle.services.dependencies import AGENT_SCOPE, AuthContext


@pytest.fixture
def board(tmp_path):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    ann = core.session("ann")
    top = ann.create(content_type="text/markdown", context={"title": "Board"})["id"]
    mine = ann.create(content_type="text/markdown", context={"title": "Mine"}, parent=top)["id"]
    note = ann.create(content_type="text/markdown", context={"title": "Note"}, parent=mine)["id"]
    other = ann.create(content_type="text/markdown", context={"title": "Other"}, parent=top)["id"]
    yield core, {"top": top, "mine": mine, "note": note, "other": other}
    core.store.close()


def _key(reach, actions=frozenset({"read"})):
    return AuthContext(principal_id="ann", principal_type="user", user_id="ann",
                       actor="agent-1", scope=AGENT_SCOPE, job_reach=tuple(reach),
                       reach_actions=actions)


def test_a_key_reads_inside_its_reach_and_nothing_beside_or_above_it(board):
    core, ids = board
    s = session_of(_key([ids["mine"]]), core)
    assert s.read(ids["note"])["context"]["title"] == "Note"
    assert [n["id"] for n in s.list(ids["mine"])["items"]] == [ids["note"]]
    for outside in (ids["top"], ids["other"]):
        with pytest.raises(NotFound):
            s.read(outside)
    assert [n["context"]["title"] for n in s.roots()] == []


def test_a_key_does_only_the_actions_its_reach_conducts(board):
    core, ids = board
    reader = session_of(_key([ids["mine"]]), core)
    with pytest.raises(NotFound):
        reader.update(ids["note"], context={"title": "Changed"})
    with pytest.raises(NotFound):
        reader.create(content_type="text/markdown", context={"title": "New"}, parent=ids["mine"])
    writer = session_of(_key([ids["mine"]], frozenset({"read", "create", "update"})), core)
    writer.update(ids["note"], context={"title": "Changed"})
    made = writer.create(content_type="text/markdown", context={"title": "New"}, parent=ids["mine"])
    assert core.session("ann").read(made["id"])["context"]["title"] == "New"
    with pytest.raises(NotFound):
        writer.trash(ids["note"])                 # a reach never deletes


def test_a_key_makes_no_node_outside_its_reach(board):
    core, ids = board
    writer = session_of(_key([ids["mine"]], frozenset({"read", "create"})), core)
    with pytest.raises(NotFound):
        writer.create(content_type="text/markdown", context={"title": "Loose"})
    with pytest.raises(NotFound):
        writer.create(content_type="text/markdown", context={"title": "Beside"}, parent=ids["other"])


def test_a_key_reaches_no_further_than_its_person(board):
    core, ids = board
    bob_key = AuthContext(principal_id="bob", principal_type="user", user_id="bob",
                          scope=AGENT_SCOPE, job_reach=(ids["mine"],),
                          reach_actions=frozenset({"read"}))
    with pytest.raises(NotFound):
        session_of(bob_key, core).read(ids["note"])


def test_a_person_s_own_sign_in_is_not_bounded(board):
    core, ids = board
    me = session_of(AuthContext(principal_id="ann", principal_type="user", user_id="ann"), core)
    assert me.read(ids["other"])["context"]["title"] == "Other"
