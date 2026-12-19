"""A home node issues its owner a device credential: the owner's own Key, made on the node's core.

Every client on the machine signs in to the node with it. The node checks it from the Key's
stored hash on the core, so it signs in with no network call. It speaks as the owner the node was
enrolled for (its upstream lane's owner), reaches the roots the owner holds on the core and what
they hold, reads and writes over MCP on loopback with Origin unreachable, and is refused once
altered or once its Key is archived. A node not enrolled as a home node, or whose core holds
nothing of its owner's yet, issues none.
"""
from __future__ import annotations

import json
import os

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.main import app
from mantle.mesh import home_lane
from mantle.services import dependencies as D
from mantle.services import type_offers
from mantle.services.dependencies import get_store_db
from mantle.system import device_credential as dc

from .. import test_a_card_shared_alone_opens_for_its_reader as _card
from ..test_there_is_no_promotion_state import USER

db = _card.db

WORKSPACE = "application/vnd.agience.workspace+json"
#: The Key type's token rule, as Crystal publishes it.
RULE = {"stamp": "token", "prefix": "agk_", "hint": "hint", "acts": "agent",
        "reach": "collections", "actions": "actions", "ends": "expires_at"}


@pytest.fixture
def node(db, tmp_path, monkeypatch):
    """A home node with Origin unreachable: its store (where enrolment is recorded), its core,
    and the Key type known."""
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", core)
    type_offers.set_definitions({dc.KEY_CT: {"content_type": dc.KEY_CT,
                                             "fields": {"token_hash": {"on_create": RULE}}}})

    def no_network(*_a, **_k):
        raise AssertionError("the credential made a network call")

    import httpx
    monkeypatch.setattr(httpx.Client, "send", no_network)
    monkeypatch.setattr(httpx.AsyncClient, "send", no_network)
    app.dependency_overrides[get_store_db] = lambda: db
    # The bearer token is resolved as on a running node, not by the suite's test sign-in.
    monkeypatch.delitem(app.dependency_overrides, D.get_auth, raising=False)
    yield db, core
    app.dependency_overrides.pop(get_store_db, None)
    type_offers.set_definitions({})
    core.store.close()


def _owners_world(db, core):
    owner = core.session(USER)
    notes = owner.create(content_type=WORKSPACE, context={"title": "Notes"})["id"]
    note = owner.create(content_type="text/markdown", context={"title": "n"},
                        content="the owner's note", parent=notes)["id"]
    home_lane.register(db, USER, "origin", upstream=True)
    return notes, note


def _call(client, token, name, arguments):
    r = client.post("/mcp", headers={"Authorization": f"Bearer {token}"},
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                          "params": {"name": name, "arguments": arguments}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "error" not in body, body
    assert not body["result"].get("isError"), body["result"]
    return body["result"]["structuredContent"]


def test_the_credential_reads_and_writes_as_the_owner_over_mcp(node):
    db, core = node
    notes, note = _owners_world(db, core)
    token = dc.issue(core, dc.owner_of(db))
    assert token.startswith("agk_")
    auth = D.resolve_auth(token, db)
    assert auth.principal_id == USER and tuple(auth.job_reach) == (notes,)

    client = TestClient(app)
    got = _call(client, token, "get_artifact", {"artifact_id": note})
    assert got["content"] == "the owner's note"
    made = _call(client, token, "create_artifact",
                 {"container_id": notes, "content_type": "text/markdown",
                  "context": json.dumps({"title": "local"}),
                  "content": "written by a local client"})
    read = core.session(USER).read(made["id"])
    assert read["content"] == "written by a local client" and read["created_by"] == USER


def test_an_altered_or_archived_credential_is_refused(node):
    db, core = node
    _owners_world(db, core)
    token = dc.issue(core, dc.owner_of(db))
    altered = token[:-1] + ("A" if token[-1] != "A" else "B")
    with pytest.raises(HTTPException):
        D.resolve_auth(altered, db)
    r = TestClient(app).post("/mcp", headers={"Authorization": f"Bearer {altered}"},
                             json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert r.status_code == 401

    key = D.resolve_auth(token, db).token_artifact
    core.session(USER).archive(key)
    with pytest.raises(HTTPException):
        D.resolve_auth(token, db)


def test_a_node_not_enrolled_or_holding_nothing_issues_none(node):
    db, core = node
    with pytest.raises(dc.CredentialRefused):
        dc.owner_of(db)
    home_lane.register(db, USER, "origin", upstream=True)
    with pytest.raises(dc.CredentialRefused):
        dc.issue(core, dc.owner_of(db))


def test_the_token_file_is_private(tmp_path):
    path = tmp_path / "device.token"
    dc.write_private(str(path), "agk_x.secret")
    assert path.read_text().strip() == "agk_x.secret"
    if os.name == "posix":
        assert (path.stat().st_mode & 0o777) == 0o600
