"""Under threshold custody a page of members asks Origin about their reads in one question.

Every member's read goes through `check_access`, which asks Origin (`authority_ledger.origin_allows`).
Before a chunk is authorized, `prefetch_allows` asks Origin's `reach-many` about the whole chunk and
remembers each allow, so the per-member questions are answered from the memo. A refusal is not
remembered, and an Origin without the batch route leaves each member to ask alone.
"""
from __future__ import annotations

import asyncio
import types

import pytest

from mantle.db import lattice_api, reach_journal
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant
from mantle.routers import artifacts_router as ar
from mantle.search.mantle import threshold_custody
from mantle.services import authority_ledger as al
from mantle.services.dependencies import AuthContext

pytestmark = pytest.mark.usefixtures("content_keys")


def _board(tmp_path, n):
    db = lattice_api.LatticeDatabase(str(tmp_path / "p.db"), origin="node-a")
    lattice_api.create_artifact(db, Artifact(
        id="board", root_id="board", collection_id="", name="board", content="",
        created_by="u-1", modified_by="u-1"))
    for i in range(n):
        aid = f"t-{i}"
        lattice_api.create_artifact(db, Artifact(
            id=aid, root_id=aid, collection_id="board", name=aid, content="",
            created_by="u-1", modified_by="u-1"))
        lattice_api.add_artifact_to_collection(db, "board", aid)
    lattice_api.create_grant(db, Grant(
        id="g1", resource_id="board", grantee_type="user", grantee_id="u-1", granted_by="admin",
        can_read=True, effect="allow", state="active"))
    return db


def _page(db):
    auth = AuthContext(principal_id="u-1", principal_type="user", user_id="u-1")
    return asyncio.run(ar.list_children(
        "board", request=None, content_type=None, workspace_id=None, state="live", limit=100,
        offset=0, links=None, store_db=db, auth=auth))


def _custody(monkeypatch, custodian):
    monkeypatch.setattr(reach_journal, "required", lambda: True)
    monkeypatch.setattr(reach_journal, "_authority", types.SimpleNamespace(custodian=custodian))
    monkeypatch.setattr(threshold_custody, "acting_credential", lambda *a, **k: "cred")
    al.forget_verdicts()


def test_a_page_asks_origin_once_and_no_member_asks_alone(tmp_path, monkeypatch):
    db = _board(tmp_path, 300)
    one, many = [], []
    refused = {"t-3"}

    def reach_verdicts(ids, action, credential=None):
        many.append((len(ids), action))
        return {i: i not in refused for i in ids}

    _custody(monkeypatch, types.SimpleNamespace(
        reach_verdict=lambda r, a, credential=None: one.append((r, a)) or r not in refused,
        reach_verdicts=reach_verdicts))
    out = _page(db)
    assert len(out["items"]) == 100 and "t-3" not in {i["id"] for i in out["items"]}
    assert many and all(a == "read" for _, a in many)
    assert sum(n for n, _ in many) <= 102
    # The container's own read asks once; of the members, only the refused one asks again on its
    # own: a refusal is never remembered.
    assert [r for r, a in one if a == "read"] == ["board", "t-3"]


def test_an_origin_without_the_batch_route_is_asked_per_member(tmp_path, monkeypatch):
    db = _board(tmp_path, 120)
    one = []

    def reach_verdicts(ids, action, credential=None):
        raise RuntimeError("404")

    _custody(monkeypatch, types.SimpleNamespace(
        reach_verdict=lambda r, a, credential=None: one.append((r, a)) or True,
        reach_verdicts=reach_verdicts))
    out = _page(db)
    assert len(out["items"]) == 100 and out["has_more"] is True
    assert len([r for r, a in one if a == "read"]) >= 100
