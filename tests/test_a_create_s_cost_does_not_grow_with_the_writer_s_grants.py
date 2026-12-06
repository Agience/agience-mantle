"""A create reads the writer's grants on the container's light cone, never every grant the writer holds.

Each create gives its writer an owner grant on what it made, so a writer who has made a thousand artifacts holds a
thousand grants. The create's own reach check (may the writer read the container, and does it hold the owner's
rights there) must cost the same at the thousandth create as at the fifth (B-768).
"""
from __future__ import annotations

import json

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api
from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.entities.grant import Grant
from mantle.search.mantle.oracle import LightConeGrantVerifier
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_there_is_no_promotion_state import USER, real_node

T = "application/json"


def _make(db, col, i):
    with acting_as(USER, principal_type="user"):
        return ws.create_workspace_artifact(db, USER, col, context=json.dumps({"content_type": T, "title": "t%d" % i}),
                                            content=json.dumps({"i": i}), content_type=T)


def _grants_read(monkeypatch, db, col, i):
    """How many grants one create hydrates from the ledger."""
    seen = []
    real = lattice_api.from_lattice_doc

    def counting(doc, cls, *a, **k):
        if cls is Grant:
            seen.append(doc.get("id"))
        return real(doc, cls, *a, **k)

    monkeypatch.setattr(lattice_api, "from_lattice_doc", counting)
    _make(db, col, i)
    monkeypatch.setattr(lattice_api, "from_lattice_doc", real)
    return len(seen)


def test_a_create_reads_as_many_grants_at_the_fortieth_child_as_at_the_fifth(tmp_path, monkeypatch):
    db = real_node(tmp_path, monkeypatch)
    with acting_as(USER, principal_type="user"):
        col = ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="Board").id
    for i in range(4):
        _make(db, col, i)
    early = _grants_read(monkeypatch, db, col, 4)
    for i in range(5, 40):
        _make(db, col, i)
    late = _grants_read(monkeypatch, db, col, 40)
    assert late == early, (early, late)


def test_a_create_s_reach_decides_every_action_as_the_key_check_does(tmp_path, monkeypatch):
    db = real_node(tmp_path, monkeypatch)
    with acting_as(USER, principal_type="user"):
        col = ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="Board").id
    child = _make(db, col, 0)
    verifier = LightConeGrantVerifier(db, ttl_s=0)
    for target in (col, child.root_id or child.id):
        for who in (USER, "u-stranger"):
            each = ws._reach(db, who, target)
            assert each == {a: verifier.authorized(requester_id=who, requester_type="user",
                                                    principal_id=USER, collection_id=target,
                                                    action=a) for a in ACTIONS}
    assert all(ws._reach(db, USER, col).values())
    assert not any(ws._reach(db, "u-stranger", col).values())
