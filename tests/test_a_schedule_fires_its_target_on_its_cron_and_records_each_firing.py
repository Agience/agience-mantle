"""A schedule fires its target on its cron expression and records each firing.

A schedule artifact in a collection names a cron expression, a target and a grant key. Each pass
(`schedules.fire_due`, the minute loop's body) fires every schedule due by then once: a pending work
item in the schedule's collection, naming the schedule, the target, the grant key and when it was
due, which a runtime holding the schedule's role takes from the queue. The schedule records its last
firing and its count. Nothing fires before it is due, a disabled schedule never fires, and the times
missed while Mantle was down fire as one.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from mantle.db import lattice_api as store
from mantle.services import schedules as S
from mantle.services import work_queue as wq
from mantle.services.dependencies import AuthContext
from mantle.entities.grant import Grant
from mantle.system import cron

COLL = "coll-ops"
ROLE = "role-nightly"


def _at(h, m=0, day=3):
    return datetime(2026, 12, day, h, m, tzinfo=timezone.utc)


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = store.LatticeDatabase(str(tmp_path / "sched.db"), origin="sched-test")
    from mantle.db import doc_boundary
    monkeypatch.setattr(doc_boundary, "decrypt_artifact_content", lambda d, **k: None)
    from mantle.services import on_create
    monkeypatch.setattr(on_create, "guard_edge", lambda *a, **k: None)
    monkeypatch.setattr(doc_boundary, "emit_artifact_change", lambda entity, name, conn=None: None)
    from mantle.events import event_bus
    monkeypatch.setattr(event_bus, "emit_artifact_event_sync", lambda *a, **k: None)
    monkeypatch.setattr(wq, "_check", lambda auth, artifact_id, action, _db: None)
    database.artifacts.put_artifact({"id": COLL, "content_type": "application/vnd.agience.collection+json",
                                     "state": "live"})
    store.create_grant(database, Grant(COLL, "user", "runner", "owner", can_update=True, name=ROLE))
    yield database
    database.close()


def _schedule(db, sid="sched-1", expr="30 2 * * *", **ctx):
    doc = {"id": sid, "content_type": S.SCHEDULE_CT, "collection_id": COLL, "state": "live",
           "created_time": "2026-12-03T00:00:00Z", "created_by": "alice",
           "context": json.dumps({"content_type": S.SCHEDULE_CT, "cron": expr, "target": "op-backup",
                                  "grant_key": "gk-1", "role": ROLE, **ctx})}
    db.artifacts.put_artifact(doc)
    store.add_artifact_to_collection(db, COLL, sid)


def _head(db, aid):
    return next(d for d in db.artifacts.list_artifacts(content_type=S.SCHEDULE_CT) if d["id"] == aid)


def test_a_schedule_fires_its_target_at_the_set_time_and_records_each_firing(db):
    _schedule(db)
    assert S.fire_due(db, _at(2, 29)) == [], "nothing fires before it is due"
    [item] = S.fire_due(db, _at(2, 30))
    ctx = json.loads(item["context"])
    assert ctx == {"content_type": S.RUN_CT, "title": "Scheduled run", "schedule": "sched-1",
                   "target": "op-backup", "grant_key": "gk-1", "due_at": "2026-12-03T02:30:00Z"}
    assert (item["status"], item["operator"], item["collection_id"]) == ("pending", ROLE, COLL)
    head = _head(db, "sched-1")
    assert (head["last_fired_at"], head["fired"]) == ("2026-12-03T02:30:00Z", 1)
    assert S.fire_due(db, _at(2, 31)) == [], "it fires once per time it is due"

    taken = wq.claim(db, AuthContext(principal_id="runner", principal_type="user", user_id="runner"), COLL)
    assert taken and taken["artifact"]["id"] == item["id"], "a runtime holding the role takes the firing from the queue"

    [again] = S.fire_due(db, _at(2, 30, day=4))
    assert json.loads(again["context"])["due_at"] == "2026-12-04T02:30:00Z"
    assert _head(db, "sched-1")["fired"] == 2


def test_times_missed_while_down_fire_once_and_a_disabled_schedule_never_fires(db):
    _schedule(db, "sched-hourly", "0 * * * *")
    _schedule(db, "sched-off", "* * * * *", enabled=False)
    fired = S.fire_due(db, _at(9))
    assert [json.loads(i["context"])["schedule"] for i in fired] == ["sched-hourly"]
    assert S.fire_due(db, _at(9, 30)) == []


def test_a_malformed_expression_is_skipped_and_others_still_fire(db):
    _schedule(db, "sched-bad", "61 * * * *")
    _schedule(db, "sched-good", "*/15 * * * *")
    assert [json.loads(i["context"])["schedule"] for i in S.fire_due(db, _at(0, 15))] == ["sched-good"]


@pytest.mark.parametrize("expr,after,want", [
    ("30 2 * * *", _at(2, 30), _at(2, 30, day=4)),
    ("*/20 9-10 * * *", _at(9, 41), _at(10, 0)),
    ("0 21 * * 1-5", datetime(2026, 12, 4, 22, tzinfo=timezone.utc), datetime(2026, 12, 7, 21, tzinfo=timezone.utc)),
    ("0 0 1 * *", _at(0), datetime(2027, 1, 1, tzinfo=timezone.utc)),
    ("0 12 13 * 5", _at(0), datetime(2026, 12, 4, 12, tzinfo=timezone.utc)),
])
def test_the_cron_expression_names_the_next_time(expr, after, want):
    assert cron.parse(expr).next_after(after) == want


@pytest.mark.parametrize("expr", ["* * * *", "60 * * * *", "a * * * *", "*/0 * * * *", "0 0 30 2 *"])
def test_a_bad_expression_is_refused(expr):
    with pytest.raises(cron.CronError):
        cron.parse(expr).next_after(_at(0))
