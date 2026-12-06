"""A workflow transition is checked inside the write transaction that makes it.

Two writers move one item with no If-Match: B reads it open and asks open to working; before B's
write takes the store's lock, A commits working and then done. B must be checked against done, the
state its write would replace, and refused 409, since no transition leads from done to working.
The check outside the write decided B on the open it had read and wrote working over done.
Runs on a real node."""
from __future__ import annotations

import copy
import json

import pytest

from mantle.db import backend as store
from mantle.db import lattice_api as la
from mantle.services import type_offers, workflow
from mantle.services.acting_principal import acting_as

from .test_a_type_s_workflow_guards_its_state import _create, _space, _status
from .test_there_is_no_promotion_state import USER, real_node

TICKET = "application/vnd.example.ticket+json"
FLOW = {
    "field": "status",
    "initial": "open",
    "states": {"open": {}, "working": {}, "done": {"closes": True}},
    "transitions": [{"from": "open", "to": "working"}, {"from": "working", "to": "done"}],
}


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions({TICKET: {"content_type": TICKET, "workflow": FLOW}})
    yield database
    type_offers.set_definitions({})


def _moved(entity, status):
    out = copy.deepcopy(entity)
    ctx = json.loads(out.context) if isinstance(out.context, str) else dict(out.context or {})
    ctx["status"] = status
    out.context = json.dumps(ctx) if isinstance(out.context, str) else ctx
    return out


async def test_a_move_decided_on_stale_state_is_refused(db, monkeypatch):
    space = _space(db)
    t = (await _create(db, space))["id"]
    with acting_as(USER, principal_type="user"):
        b = _moved(store.get_artifact(db, t), "working")     # B read it open

    real, real_update, raced = la._announce, la.update_artifact, []

    def announce(db_, entity, event, body):
        # The window between a check made before the write and the write's own transaction:
        # A commits its two moves here, once.
        if not raced and getattr(entity, "id", None) == t:
            raced.append(True)
            for status in ("working", "done"):
                real_update(db, _moved(store.get_artifact(db, t), status))
        return real(db_, entity, event, body)

    monkeypatch.setattr(la, "_announce", announce)
    with acting_as(USER, principal_type="user"), pytest.raises(workflow.TransitionRefused) as e:
        la.update_artifact(db, b)
    assert e.value.status_code == 409 and "'done' to 'working'" in str(e.value.detail), e.value.detail
    assert raced and _status(db, t) == "done", "A's moves stand and B wrote nothing"
