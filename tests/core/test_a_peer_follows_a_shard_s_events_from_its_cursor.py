"""A peer follows a shard by its events (Pharos design/local-first-shard.md): it reads the node's
event log from its cursor, keeps the events addressed to the shard root, pulls only the rows they
name and moves its cursor (`catch_up`). No digest is compared on that path. A peer cut off catches up from the
cursor it held, and a write whose event the log lost is found by the timed round (`sync_round`).
"""
from __future__ import annotations

import os

import pytest
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from mantle.core import shard
from mantle.core.peer import CorePeer, catch_up, sync_round
from mantle.core.service import Core, NotFound
from mantle.core.store import Store
from mantle.db import lattice_api
from mantle.events import containment, event_bus
from mantle.events.row_feed import KeptLog
from mantle.search.mantle.oracle import FernetMasterKeyStore

WORKSPACE = "application/vnd.agience.workspace+json"
ALICE = "alice"


class _Logged:
    """The node's announcements, addressed up the core's containers and appended to its log, as
    the node's event bus does with each core write."""

    def __init__(self, log, core_of):
        self.log, self.core_of = log, core_of

    def __call__(self, name, node, container, actor):
        event = event_bus.Event(name=name, payload={"artifact": node}, container_id=container,
                                artifact_id=node["id"], content_type=node.get("content_type"),
                                actor_id=actor)
        start = [i for i in (event.artifact_id, event.container_id) if i]
        event.containers = (container,) + tuple(
            c for c in containment.core_ancestors(self.core_of().store, start) if c != container)
        self.log.append(event)


@pytest.fixture
def pair(tmp_path):
    custody = FernetMasterKeyStore(Fernet(Fernet.generate_key()))
    key = Ed25519PrivateKey.generate()
    log = KeptLog(lattice_api.LatticeDatabase(str(tmp_path / "events.db"),
                                          origin="first").conn, "first")
    cores = {}
    one, two = os.urandom(32), os.urandom(32)
    first = Core(Store(str(tmp_path / "first.db")), lambda: one, keyring=custody,
                 on_change=_Logged(log, lambda: cores["first"]))
    cores["first"] = first
    second = Core(Store(str(tmp_path / "second.db")), lambda: two, keyring=custody)
    shard.ensure(first)
    shard.ensure(second)
    a = CorePeer(first.store, signer=key, authority=key.public_key(), log=log)
    b = CorePeer(second.store, authority=key.public_key())
    return first, a, second, b


def _no_digest(peer, monkeypatch):
    def refused(*_a, **_k):
        raise AssertionError("the event path compared a digest")
    monkeypatch.setattr(peer, "digest", refused)
    monkeypatch.setattr(peer, "keys", refused)


def test_a_write_is_read_on_the_peer_by_the_event_path_alone(pair, monkeypatch):
    first, a, second, b = pair
    _no_digest(a, monkeypatch)
    _no_digest(b, monkeypatch)
    s = first.session(ALICE)
    space = s.create(content_type=WORKSPACE, context={"title": "Notes"})["id"]
    note = s.create(content_type="text/markdown", context={"title": "plan"},
                    content="first draft", parent=space)["id"]

    got = catch_up(b, a)

    assert got["applied"] > 0
    assert second.session(ALICE).read(note)["content"] == "first draft"
    assert [e.src for e in second.store.parents(note)] == [space]
    again = catch_up(b, a, got["cursor"])
    assert (again["named"], again["asked"]) == (0, 0), "a cursor past every event reads nothing"


def test_a_peer_cut_off_catches_up_from_its_cursor(pair, monkeypatch):
    first, a, second, b = pair
    _no_digest(a, monkeypatch)
    s = first.session(ALICE)
    space = s.create(content_type=WORKSPACE, context={"title": "Notes"})["id"]
    note = s.create(content_type="text/markdown", context={"title": "plan"},
                    content="first draft", parent=space)["id"]
    held = catch_up(b, a)["cursor"]

    s.update(note, content="second draft")
    later = s.create(content_type="text/markdown", context={"title": "later"},
                     content="written while the peer was away", parent=space)["id"]
    back = catch_up(b, a, held, limit=1)

    r = second.session(ALICE)
    assert r.read(note)["content"] == "second draft"
    assert r.read(later)["content"] == "written while the peer was away"
    assert back["named"] == 2, "only the events after its cursor"


def test_a_write_whose_event_was_lost_is_found_by_the_timed_round(pair):
    first, a, second, b = pair
    s = first.session(ALICE)
    space = s.create(content_type=WORKSPACE, context={"title": "Notes"})["id"]
    cursor = catch_up(b, a)["cursor"]
    announce, first.on_change = first.on_change, None       # this write's event never reaches the log
    lost = s.create(content_type="text/markdown", context={"title": "lost"},
                    content="its event was lost", parent=space)["id"]
    first.on_change = announce

    catch_up(b, a, cursor)
    with pytest.raises(NotFound):
        second.session(ALICE).read(lost)

    sync_round(a, b)
    assert second.session(ALICE).read(lost)["content"] == "its event was lost"
