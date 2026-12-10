"""A grant or an edge on a node only the core holds is the core's alone.

The web makes a workspace on the core, and the invite that shares it writes a grant on that node.
Origin's replica never sees a core node, so every such grant was refused ('the resource is unknown
to Origin's replica', 'the parent artifact is unknown to Origin's replica') and Build 4's invite
never went out (B-7100). The core decides reach on its own nodes (§51, §52): such a change is not
sent to Origin, and the comparison with Origin's replica leaves it out.
"""
from __future__ import annotations

import os
from unittest.mock import MagicMock

import pytest

from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.routers import artifacts_router
from mantle.services import authority_ledger

WORKSPACE = "application/vnd.agience.workspace+json"


@pytest.fixture
def desk(tmp_path, monkeypatch):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "open_core", lambda: core)
    # The current store holds only what it is told it holds.
    held = {"old-1"}
    monkeypatch.setattr(artifacts_router, "_find_artifact",
                        lambda db, aid: {"id": aid} if aid in held else None)
    node = core.session("ann").create(content_type=WORKSPACE, context={"title": "Desk"})["id"]
    yield node
    core.store.close()


def _grant(resource):
    return {"kind": "grant", "grant_id": "g-1", "grantee_id": "bob", "grantee_type": "user",
            "resource_id": resource, "actions": ["read"], "effect": "allow", "state": "active",
            "expires_at": None, "target": None, "max_claims": None}


def test_a_grant_on_a_core_node_goes_to_no_origin(desk):
    custodian = MagicMock()
    submit = authority_ledger.Submitter(custodian, "enforce")
    assert submit(_grant(desk)) is None
    custodian.submit_entry.assert_not_called()


def test_an_edge_into_a_core_node_goes_to_no_origin(desk):
    custodian = MagicMock()
    submit = authority_ledger.Submitter(custodian, "enforce")
    assert submit({"kind": "edge.add", "src": desk, "dst": "child", "origin": True,
                   "propagate": None}) is None
    custodian.submit_entry.assert_not_called()


def test_a_node_the_current_store_holds_is_still_origin_s(desk):
    assert authority_ledger.core_decides(_grant(desk), MagicMock())
    assert not authority_ledger.core_decides(_grant("old-1"), MagicMock())
    assert not authority_ledger.core_decides(_grant("nowhere"), MagicMock())
    assert not authority_ledger.core_decides({"kind": "root", "principal_id": desk}, MagicMock())


def test_an_artifact_s_grant_held_by_a_core_node_goes_to_no_origin(desk):
    # An old-store artifact shared into a workspace made on the core: the grant's parent (its
    # grantee) is the core node, which Origin's replica never sees (rc.14 Build 4).
    custodian = MagicMock()
    submit = authority_ledger.Submitter(custodian, "enforce")
    entry = {**_grant("old-1"), "grantee_type": "artifact", "grantee_id": desk}
    assert submit(entry) is None
    custodian.submit_entry.assert_not_called()
    person = {**_grant("old-1"), "grantee_type": "user", "grantee_id": desk}
    assert not authority_ledger.core_decides(person, MagicMock())


# -- the digest of reach and the co-sign pass ask it of every entry at once ------------------------

def _store(tmp_path):
    from mantle.db import lattice_api as la
    return la.LatticeDatabase(str(tmp_path / "store.db"), origin="s")


def _stored_grant(gid, resource, **kw):
    from mantle.attenuation import ACTIONS
    from mantle.entities.grant import Grant
    return Grant(id=gid, resource_id=resource, grantee_type=kw.pop("grantee_type", "user"),
                 grantee_id=kw.pop("grantee_id", "bob"), granted_by="ann", name="Bob's access",
                 **{f"can_{a}": a == "read" for a in ACTIONS}, **kw)


def test_the_digest_of_reach_reads_the_core_in_a_few_reads_not_one_per_entry(desk, tmp_path,
                                                                            monkeypatch):
    # Prod's reach check ran core_decides on every grant and edge, each a core read and, for a node
    # the core holds, the artifact read and opened from the store: tens of seconds a pass (B-7401).
    from mantle.core import router as core_router
    from mantle.db import lattice_api as la
    db = _store(tmp_path)
    la.create_grant(db, _stored_grant("g-core", desk))
    la.create_grant(db, _stored_grant("g-old", "old-1"))
    la.create_grant(db, _stored_grant("g-held", "old-1", grantee_type="artifact", grantee_id=desk))
    db.graph.add_edges([(desk, "m-1", "contains", {"is_origin": 1}),
                        ("C1", "m-2", "contains", {"is_origin": 1})])
    core = core_router.open_core()
    one_by_one = []
    monkeypatch.setattr(core.store, "node", lambda i: one_by_one.append(i))
    monkeypatch.setattr(artifacts_router, "_find_artifact", lambda db, aid: one_by_one.append(aid))
    digest = authority_ledger.reach_digest(db)
    assert one_by_one == []
    assert digest["grants"] == 1 and digest["edges"] == 1          # g-old, and C1 -> m-2


def test_a_node_the_store_holds_is_not_the_core_s_alone_in_the_bulk_answer(desk, tmp_path):
    from mantle.core import bridge
    from mantle.db import lattice_api as la
    db = _store(tmp_path)
    la.create_grant(db, _stored_grant("g-1", "C1"))                 # a row the store holds
    assert bridge._store_holds(db, ["g-1", "nowhere"]) == {"g-1"}
    assert bridge.core_only_among(db, [desk, "g-1", "nowhere", None]) == {desk}
    entries = [_grant(desk), _grant("old-1"), {"kind": "root", "principal_id": desk},
               {"kind": "edge.remove", "src": "x", "dst": desk}]
    only = authority_ledger.core_only_of(entries, db)
    assert [any(i in only for i in authority_ledger.reach_ids(e)) for e in entries] == \
        [True, False, False, True]


def test_no_core_leaves_every_entry_to_origin(tmp_path, monkeypatch):
    from mantle.core import router as core_router
    monkeypatch.setattr(core_router, "open_core", lambda: None)
    assert authority_ledger.core_only_of([_grant("C1")], _store(tmp_path)) == set()
