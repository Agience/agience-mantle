"""Each write on the core raises one event at its write boundary, addressed up the core's own
containers, and only a person who reads the node is sent it.

The core is the node's (`router._core`) and announces to the event bus (`router.to_bus`). Each
write the web makes through `/core` (create, update, append, finalise, place and unplace, trash,
archive, delete) publishes one event naming the node; the container walk reaches the containers
above it on the core; and the change feed's check sends it to the node's owner and not to a
person with no grant on it.
"""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from mantle.core import router as core_router
from mantle.core.service import CREATED, DELETED, UPDATED, Core
from mantle.core.store import Store
from mantle.events import containment, event_bus
from mantle.routers import events_router
from mantle.services.dependencies import AuthContext

WORKSPACE = "application/vnd.agience.workspace+json"


@pytest.fixture
def core(tmp_path, monkeypatch):
    secret = os.urandom(32)
    c = Core(Store(str(tmp_path / "core.db")), lambda: secret, on_change=core_router.to_bus)
    monkeypatch.setattr(core_router, "_core", c)
    yield c
    c.store.close()


def _auth(user):
    return AuthContext(principal_id=user, principal_type="user", user_id=user)


def test_each_core_write_raises_one_event_on_its_node(core):
    seen = []
    with patch.object(event_bus, "publish_event_sync", side_effect=seen.append):
        s = core.session("ann")
        space = s.create(content_type=WORKSPACE, context={"title": "Board"})["id"]
        other = s.create(content_type=WORKSPACE, context={"title": "Elsewhere"})["id"]
        mark = len(seen)
        note = s.create(content_type="text/markdown", context={"title": "plan"},
                        content="first", parent=space)["id"]
        s.update(note, content="second")
        s.append(note, "a line")
        s.finalise(note)
        s.place(other, note)
        s.unplace(other, note)
        s.trash(note)
        s.untrash(note)
        s.archive(note)
        s.unarchive(note)
        s.delete(note)
    mine = [(e.name, e.artifact_id) for e in seen[mark:]]
    assert mine == [(CREATED, note)] + [(UPDATED, note)] * 9 + [(DELETED, note)], mine
    assert all(e.container_id for e in seen[mark:])
    assert seen[mark].container_id == space
    assert seen[mark + 4].container_id == other            # place: addressed to where it went
    assert "content" not in seen[mark].payload["artifact"]


def test_an_event_reaches_every_container_above_its_node_on_the_core(core):
    s = core.session("ann")
    board = s.create(content_type=WORKSPACE, context={"title": "Board"})["id"]
    lane = s.create(content_type=WORKSPACE, context={"title": "Lane"}, parent=board)["id"]
    seen = []
    with patch.object(event_bus, "publish_event_sync", side_effect=seen.append):
        note = s.create(content_type="text/markdown", context={"title": "t"}, content="x",
                        parent=lane)["id"]
    lattice = SimpleNamespace(graph=SimpleNamespace(edges_of_many=lambda ids, **k: {}))
    event = next(e for e in seen if e.artifact_id == note)
    assert event.container_id == lane
    assert containment.resolver(lattice)(event) == [board]   # the walk adds what is above it


def test_only_a_reader_of_the_node_is_sent_its_event(core):
    seen = []
    s = core.session("ann")
    with patch.object(event_bus, "publish_event_sync", side_effect=seen.append):
        space = s.create(content_type=WORKSPACE, context={"title": "Board"})["id"]
        note = s.create(content_type="text/markdown", context={"title": "t"}, content="x",
                        parent=space)["id"]
    event = next(e for e in seen if e.artifact_id == note)

    def sent(user):
        session = SimpleNamespace(auth=_auth(user), store_db=None)
        return events_router._event_visible_to(session.auth, event, events_router._Access(session))

    assert sent("ann") is True
    assert sent("mallory") is False
