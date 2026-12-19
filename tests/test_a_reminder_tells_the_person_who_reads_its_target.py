"""A reminder is a schedule whose target is the artifact it is about and whose `remind` names whom it
tells: its firing puts one notice in that person's Inbox. Reach is asked again at each firing, so a
person who no longer reads the target is not told, and the firing records `refused`."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from mantle.db import lattice_api as store
from mantle.entities.grant import Grant
from mantle.services import schedules as S

from . import test_a_notice_on_the_store_path_goes_to_a_reader_s_inbox as notices
from . import test_a_schedule_fires_its_target_on_its_cron_and_records_each_firing as base

db = base.db
AT = datetime(2026, 12, 3, 20, 15, tzinfo=timezone.utc)


def _target(db):
    db.artifacts.put_artifact({"id": "todo-1", "content_type": "text/markdown", "collection_id": base.COLL,
                               "state": "live", "context": json.dumps({"title": "Home to-dos"})})
    store.add_artifact_to_collection(db, base.COLL, "todo-1", origin=True)


def _reminder(db, person):
    doc = {"id": "rem-1", "content_type": S.SCHEDULE_CT, "collection_id": base.COLL, "state": "live",
           "created_time": "2026-12-03T00:00:00Z", "created_by": person,
           "context": json.dumps({"content_type": S.SCHEDULE_CT, "title": "Snow pants", "target": "todo-1",
                                  "at": "2026-12-03T15:15:00", "zone": "America/Toronto", "remind": person})}
    db.artifacts.put_artifact(doc)
    store.add_artifact_to_collection(db, base.COLL, "rem-1")


def test_a_reminder_puts_one_notice_in_the_reader_s_inbox_at_its_time(db):
    _target(db)
    store.create_grant(db, Grant(base.COLL, "user", "bo", "viewer"))
    inbox = notices._inbox(db, "bo")
    _reminder(db, "bo")
    assert S.fire_due(db, datetime(2026, 12, 3, 20, 14, tzinfo=timezone.utc)) == []
    [item] = S.fire_due(db, AT)
    assert "refused" not in json.loads(item["context"])
    [notice] = notices._in(db, inbox)
    assert json.loads(notice["context"])["about"] == "todo-1"
    assert json.loads(notice["context"])["title"] == "Snow pants"
    assert json.loads(notice["context"])["state"] == "due"


def test_a_person_who_lost_read_is_not_told_and_the_firing_says_refused(db):
    _target(db)
    inbox = notices._inbox(db, "cy")
    _reminder(db, "cy")
    [item] = S.fire_due(db, AT)
    assert json.loads(item["context"])["refused"]
    assert notices._in(db, inbox) == []
