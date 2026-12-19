"""A store keeps no `event_log`: the change feed reads every write from the rows, and a core
write's event, which has no row here, from the feed's own `kept_event`. A store that held
`event_log` has its core events copied into `kept_event` once, and the table dropped, so a reader
that resumes from its cursor still reads them in order.
"""
from __future__ import annotations

import json

from mantle.db import lattice_api, schema
from mantle.events import event_bus
from mantle.events.row_feed import CORE_ORIGIN, RowFeed

_OLD_LOG = """
CREATE TABLE event_log (
    _origin TEXT NOT NULL, _seq INTEGER NOT NULL, event_id TEXT NOT NULL, name TEXT NOT NULL,
    ts REAL NOT NULL, container_id TEXT, artifact_id TEXT, content_type TEXT, actor_id TEXT,
    containers TEXT, payload TEXT NOT NULL, PRIMARY KEY (_origin, _seq)) WITHOUT ROWID
"""


def _tables(conn):
    return {r[0] for r in conn.read().execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}


def _old_row(cur, origin, seq, artifact):
    cur.execute("INSERT INTO event_log VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (origin, seq, "e-%s-%d" % (origin, seq), "artifact.created", 1.0 + seq, "box",
                 artifact, "text/plain", "alice", json.dumps(["box"]),
                 json.dumps({"artifact": {"id": artifact}})))


def test_a_new_store_has_no_event_log_and_keeps_a_core_event_in_kept_event(tmp_path):
    db = lattice_api.LatticeDatabase(str(tmp_path / "s.db"), origin="node-a")
    feed = RowFeed(db.conn)
    assert "event_log" not in _tables(db.conn)

    at = feed.append(event_bus.Event(name="artifact.created", payload={"artifact": {"id": "n1"}},
                                     artifact_id="n1", container_id="box", origin=CORE_ORIGIN))

    assert at is not None and at.to_dict() == {CORE_ORIGIN: 1}
    got = [e for e in feed.read_since("") if e.origin == CORE_ORIGIN]
    assert [(e.artifact_id, e.seq) for e in got] == [("n1", 1)]


def test_the_step_copies_core_events_into_kept_event_and_drops_event_log(tmp_path):
    db = lattice_api.LatticeDatabase(str(tmp_path / "s.db"), origin="node-a")
    with db.conn.write() as cur:
        cur.execute(_OLD_LOG)
        _old_row(cur, CORE_ORIGIN, 1, "n1")
        _old_row(cur, CORE_ORIGIN, 2, "n2")
        _old_row(cur, "node-a", 7, "a7")       # a row's event: the feed reads it from the row

        schema._event_log_into_kept_event(cur.connection)

    assert "event_log" not in _tables(db.conn)
    feed = RowFeed(db.conn)
    got = [(e.artifact_id, e.seq) for e in feed.read_since("") if e.origin == CORE_ORIGIN]
    assert got == [("n1", 1), ("n2", 2)]
    assert [e.artifact_id for e in feed.read_since({CORE_ORIGIN: 1})
            if e.origin == CORE_ORIGIN] == ["n2"]
    nxt = feed.append(event_bus.Event(name="artifact.created", payload={}, artifact_id="n3",
                                      origin=CORE_ORIGIN))
    assert nxt.to_dict() == {CORE_ORIGIN: 3}


def test_the_step_on_a_store_with_no_event_log_does_nothing(tmp_path):
    db = lattice_api.LatticeDatabase(str(tmp_path / "s.db"), origin="node-a")
    with db.conn.write() as cur:
        schema._event_log_into_kept_event(cur.connection)
    assert "event_log" not in _tables(db.conn)
