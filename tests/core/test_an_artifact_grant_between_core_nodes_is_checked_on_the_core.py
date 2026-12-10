"""An artifact's grant on another, between nodes only the core holds, is checked on the core.

The web makes artifacts on the core, and a share gives one artifact a grant on another. The
check read only the current store, which holds neither, so `/grants/prepare` refused its own maker
('you hold no update on the parent', 'you hold no read on the child') and the share dialog never
offered Confirm and send (B-7096).
"""
from __future__ import annotations

import os
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.routers import artifacts_router, grants_router
from mantle.services.dependencies import AuthContext

WORKSPACE = "application/vnd.agience.workspace+json"


@pytest.fixture
def nodes(tmp_path, monkeypatch):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "open_core", lambda: core)
    monkeypatch.setattr(artifacts_router, "_find_artifact", lambda db, aid: None)
    ann = core.session("ann")
    desk = ann.create(content_type=WORKSPACE, context={"title": "Desk"})["id"]
    note = ann.create(content_type="text/markdown", context={"title": "Note"}, parent=desk)["id"]
    yield desk, note
    core.store.close()


def _ask(parent, child, **acts):
    return NS(effect="allow", grantee_id=parent, resource_id=child,
              **{f"can_{a}": acts.get(a, False) for a in
                 ("create", "read", "update", "delete", "invoke", "add", "share", "admin", "evict")})


def _as(who):
    return AuthContext(principal_id=who, principal_type="user", user_id=who)


def test_its_maker_gives_one_core_node_a_grant_on_another(nodes):
    desk, note = nodes
    grants_router._require_artifact_grant(_as("ann"), _ask(desk, note, read=True), MagicMock())


def test_someone_who_reaches_neither_is_refused(nodes):
    desk, note = nodes
    with pytest.raises(HTTPException) as refused:
        grants_router._require_artifact_grant(_as("bob"), _ask(desk, note, read=True), MagicMock())
    assert refused.value.status_code == 403 and "on the child" in refused.value.detail
