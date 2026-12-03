"""A content type may name its change events and who hears them, with no subscribe call.

A type's `events` block lists event kinds and paths to principal ids. When an artifact of that
type is written, the principals its paths name get the event on their `/events` socket under the
`@default` subscription, through the same ACL as every other delivery.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute
from starlette.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from mantle.db import doc_boundary  # noqa: E402
from mantle.events import event_bus  # noqa: E402
from mantle.routers import events_router as ev  # noqa: E402
from mantle.services import type_offers  # noqa: E402
from mantle.services.dependencies import AuthContext  # noqa: E402

TICKET = "application/vnd.example.ticket+json"
EVENTS = {"kinds": ["artifact.updated"], "subscribers": ["context.holder", "context.waiters"]}


@pytest.fixture(autouse=True)
def ticket_type():
    type_offers.set_definitions({TICKET: {"content_type": TICKET, "events": EVENTS}})
    yield
    type_offers.set_definitions({})


def _ticket(holder="p-holder", waiters=("p-waiter",)):
    return {"id": "t-1", "collection_id": "board-1", "content_type": TICKET,
            "modified_by": "p-writer", "content": "body",
            "context": json.dumps({"holder": holder, "waiters": list(waiters), "state": "working"})}


# ---------------------------------------------------------------------------
# The type schema
# ---------------------------------------------------------------------------

def test_a_well_formed_events_block_has_no_problems():
    assert type_offers.validate_events(EVENTS) == []
    assert type_offers.validate_events(None) == []


@pytest.mark.parametrize("bad, problem", [
    ("artifact.updated", "events must be an object"),
    ({"kinds": [], "subscribers": ["context.holder"]}, "events.kinds must list event names"),
    ({"kinds": ["artifact.updated"], "subscribers": [""]}, "events.subscribers must list paths"),
    ({"kinds": ["a"], "subscribers": ["b"], "to": ["c"]}, "events has unknown keys to"),
])
def test_a_malformed_events_block_is_refused(bad, problem):
    assert any(p.startswith(problem) for p in type_offers.validate_events(bad))


def test_a_child_type_inherits_its_parent_s_events():
    child = "application/vnd.example.bug+json"
    type_offers.set_definitions({TICKET: {"events": EVENTS},
                                 child: {"inherits": [TICKET]}})
    assert type_offers.events_of(child) == EVENTS


def test_the_subscribers_are_the_principals_its_paths_name():
    assert type_offers.default_subscribers(_ticket(), "artifact.updated") == ("p-holder", "p-waiter")


def test_an_event_kind_the_type_does_not_name_has_no_default_subscribers():
    assert type_offers.default_subscribers(_ticket(), "artifact.created") == ()


def test_a_type_with_no_events_block_has_no_default_subscribers():
    doc = {**_ticket(), "content_type": "text/markdown"}
    assert type_offers.default_subscribers(doc, "artifact.updated") == ()


def test_a_filter_for_a_principal_selects_only_events_that_name_it():
    named = event_bus.Event(name="artifact.updated", payload={}, subscribers=("p-holder",))
    assert event_bus.EventFilter(subscribers=("p-holder",)).matches(named)
    assert not event_bus.EventFilter(subscribers=("p-other",)).matches(named)


def test_the_subscribers_ride_the_back_plane_but_not_the_client_message():
    event = event_bus.Event(name="artifact.updated", payload={}, subscribers=("p-holder",))
    assert event_bus.Event.from_wire(event.to_wire()).subscribers == ("p-holder",)
    sub = ev._Subscription("@default", event_bus.EventFilter(), _FakeLive())
    assert "p-holder" not in json.dumps(ev._event_message(sub, event))


class _FakeLive:
    queue = None


# ---------------------------------------------------------------------------
# Delivery: the holder's socket hears the update with no subscribe call
# ---------------------------------------------------------------------------

@pytest.fixture()
def socket_for(monkeypatch):
    readable = {"p-holder"}

    def _install(principal):
        async def fake_authenticate(ws):
            event_bus.set_event_loop(asyncio.get_running_loop())
            auth = AuthContext(user_id=principal, principal_id=principal, principal_type="user")
            return ev._Session("tok", auth, object())
        monkeypatch.setattr(ev, "_authenticate_ws", fake_authenticate)
        monkeypatch.setattr(ev, "_event_visible_to",
                            lambda auth, event, access=None: auth.principal_id in readable)
        app = Starlette(routes=[WebSocketRoute("/events", ev.events_ws)])
        return TestClient(app)

    return _install


def test_the_holder_hears_an_update_with_no_subscribe_call(socket_for):
    with socket_for("p-holder").websocket_connect("/events") as ws:
        ws.send_json({"op": "ping"})
        assert ws.receive_json() == {"pong": True}
        doc_boundary.emit_artifact_change(_ticket(), doc_boundary.UPDATED)
        message = ws.receive_json()
    assert message["sub_id"] == ev.DEFAULT_SUB_ID
    assert message["event"] == "artifact.updated"
    assert message["payload"]["artifact"]["id"] == "t-1"
    assert "content" not in message["payload"]["artifact"]


def test_a_client_can_drop_its_default_subscription(socket_for):
    with socket_for("p-holder").websocket_connect("/events") as ws:
        ws.send_json({"op": "subscribe", "id": ev.DEFAULT_SUB_ID, "filter": {}})
        assert "already exists" in ws.receive_json()["error"]
        ws.send_json({"op": "unsubscribe", "id": ev.DEFAULT_SUB_ID})
        assert ws.receive_json() == {"unack": ev.DEFAULT_SUB_ID}
