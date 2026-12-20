"""Each refusal of the `/events` handshake reaches the client as its own close code.

A WebSocket closed before it is accepted is answered as a bare HTTP 403, so a client could not tell a refused
key from a busy lane or a store that would not open, and treated a passing refusal as final.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from mantle.routers import events_router as ev  # noqa: E402


def test_a_handshake_with_no_token_is_accepted_then_closed_with_4401():
    client = TestClient(Starlette(routes=[WebSocketRoute("/events", ev.events_ws)]))
    with client.websocket_connect("/events") as ws:
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()
    assert closed.value.code == 4401
