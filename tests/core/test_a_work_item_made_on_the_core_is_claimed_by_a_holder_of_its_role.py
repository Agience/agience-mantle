"""A work item made on the core is claimed, over MCP, by a holder of its role.

A collection the core holds is a queue as a lattice collection is: an item is a member whose context
records `status`, its role is its `operator`, and a caller takes it when it may update the
collection and holds a grant there, allowing update, named for that role. Each move is one
versioned update, so a second claimer finds nothing; a lease that runs out frees the item for the
next claimer; and its holder settles it. No call touches the current store's queue.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from mantle.attenuation import Mask
from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import GrantRow, Store
from mantle.db import lattice_api
from mantle.main import app
from mantle.services import work_queue
from mantle.services.dependencies import AuthContext, get_auth, get_store_db

ROLE = "role-reminders"
RUN = "application/vnd.agience.schedule-run+json"


class _NoQueue:
    """The current store: the core's queue never reads it."""

    def __getattr__(self, name):
        raise AssertionError(f"a claim on the core touched the current store ({name})")


@pytest.fixture
def world(tmp_path, monkeypatch):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    ann = core.session("ann")
    queue = ann.create(content_type="application/vnd.agience.workspace+json",
                       context={"title": "Reminders"})["id"]
    item = ann.create(content_type=RUN, parent=queue,
                      context={"status": "pending", "operator": ROLE, "priority": 0})["id"]
    update = Mask.of(("read", "update")).code
    core.store.put_grant(GrantRow("g-bob", "bob", queue, update, "active"))      # holds the role
    core.store.put_grant(GrantRow("g-cy", "cy", queue, update, "active"))        # holds none
    names = {"g-bob": ROLE, "g-cy": None}
    monkeypatch.setattr(lattice_api, "get_grant_by_id",
                        lambda db, gid: SimpleNamespace(name=names.get(gid)))
    monkeypatch.setattr(core_router, "_core", core)
    who = {}

    def as_(person):
        who["auth"] = AuthContext(principal_id=person, principal_type="user", user_id=person)
    app.dependency_overrides[get_auth] = lambda: who["auth"]
    app.dependency_overrides[get_store_db] = lambda: _NoQueue()
    yield TestClient(app), as_, core, queue, item
    app.dependency_overrides.pop(get_auth, None)
    app.dependency_overrides.pop(get_store_db, None)
    core.store.close()


def _call(client, name, arguments):
    r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                  "params": {"name": name, "arguments": arguments}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "error" not in body, body
    return body["result"]["structuredContent"]


def test_a_holder_of_the_role_claims_it_and_no_one_else_does(world):
    client, as_, core, queue, item = world
    as_("cy")
    assert _call(client, "claim_next", {"collection_id": queue}) == {"claimed": None}
    as_("bob")
    got = _call(client, "claim_next", {"collection_id": queue})
    assert got["artifact"]["id"] == item and got["version"]
    assert got["artifact"]["context"]["status"] == "claimed"
    assert got["lease"]["claimed_by"] == "bob" and got["lease"]["lease_ends"]
    assert _call(client, "claim_next", {"collection_id": queue}) == {"claimed": None}


def test_its_holder_settles_it_done(world):
    client, as_, core, queue, item = world
    as_("bob")
    _call(client, "claim_next", {"collection_id": queue})
    done = _call(client, "settle_claim", {"artifact_id": item, "outcome": "done", "result": "sent"})
    ctx = done["artifact"]["context"]
    assert ctx["status"] == "done" and ctx["result"] == "sent" and "claimed_by" not in ctx
    assert core.session("ann").read(item)["context"]["status"] == "done"
    assert _call(client, "claim_next", {"collection_id": queue}) == {"claimed": None}


def test_a_lease_that_ran_out_frees_the_item(world, monkeypatch):
    client, as_, core, queue, item = world
    as_("bob")
    _call(client, "claim_next", {"collection_id": queue, "runtime": "first"})
    later = datetime.now(timezone.utc) + timedelta(seconds=work_queue.lease_seconds() + 60)
    monkeypatch.setattr(work_queue, "_now", lambda: later)
    again = _call(client, "claim_next", {"collection_id": queue, "runtime": "second"})
    assert again["artifact"]["id"] == item and again["lease"]["claimed_by"] == "bob #second"
