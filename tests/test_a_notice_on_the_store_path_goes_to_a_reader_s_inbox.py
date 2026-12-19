"""On the store path (`workflow.Items`), a `notify` rule's notice goes in the Inbox of a principal who
reads the artifact, and a principal who does not gets none."""
from __future__ import annotations

import json

from mantle.db import lattice_api as store
from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.entities.grant import Grant
from mantle.services import workflow
from mantle.services.seed_provisioning.user_provisioning import INBOX_NAME, inbox_workspace_id

from . import test_a_schedule_fires_its_target_on_its_cron_and_records_each_firing as base

db = base.db


def _inbox(db, person):
    wid = inbox_workspace_id(person)
    db.artifacts.put_artifact({"id": wid, "content_type": WORKSPACE_CONTENT_TYPE, "state": "live",
                               "created_by": person, "context": json.dumps({"title": INBOX_NAME})})
    store.create_grant(db, Grant(wid, "user", person, "owner", can_update=True))
    return wid


def _in(db, wid):
    return [d for d in db.artifacts.list_artifacts(content_type=workflow.NOTICE_CT) if d.get("collection_id") == wid]


def test_a_reader_gets_one_notice_and_a_stranger_none(db):
    db.artifacts.put_artifact({"id": "req-1", "content_type": "text/plain", "collection_id": base.COLL,
                               "state": "live", "context": json.dumps({"title": "Snow pants"})})
    store.add_artifact_to_collection(db, base.COLL, "req-1", origin=True)
    store.create_grant(db, Grant(base.COLL, "user", "bo", "viewer"))
    bo, cy = _inbox(db, "bo"), _inbox(db, "cy")
    items = workflow.Items(db)
    assert items.notify("bo", "req-1", "Snow pants", "accepted") is True
    assert items.notify("cy", "req-1", "Snow pants", "accepted") is False
    [notice] = _in(db, bo)
    assert json.loads(notice["context"]) == {"content_type": workflow.NOTICE_CT, "title": "Snow pants",
                                             "about": "req-1", "state": "accepted"}
    assert _in(db, cy) == []
