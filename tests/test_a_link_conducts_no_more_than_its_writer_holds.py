"""A link conducts no more than its writer holds on the artifact it links.

Every `contains` edge conducts by its mask through the light cone, links included. A link written
with no mask conducted every action, so a holder of Read and Share alone gained Update and Delete
on the artifact by linking it into a collection of its own, and so did anyone holding those on
that collection. A link's mask is its writer's own actions on the artifact, less Share and Admin
(`dependencies.link_mask`), and a static guard holds every link writer in the source to a mask.
"""
from __future__ import annotations

import ast
import json
import uuid
from pathlib import Path

import pytest
from fastapi import HTTPException

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api as la
from mantle.entities.grant import Grant
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import check_access

from .test_a_typed_link_names_what_it_links import _auth, _create
from .test_there_is_no_promotion_state import OTHER, USER, real_node

THIRD = "u-third"


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


def _grant(db, resource_id, who, *actions):
    la.create_grant(db, Grant(id=str(uuid.uuid4()), resource_id=resource_id, grantee_type="user",
                              grantee_id=who, granted_by=USER, effect="allow",
                              state=Grant.STATE_ACTIVE, **{f"can_{a}": a in actions for a in ACTIONS}))


async def _world(db):
    """USER's note X; OTHER holds Read and Share on X and owns collection B; THIRD may update B."""
    with acting_as(USER, principal_type="user"):
        home = ws.create_container(db, USER, content_type="application/vnd.agience.workspace+json",
                                   name="Carol's").id
    x = (await _create(db, container_id=home, context=json.dumps({"title": "x"}), content="x"))["id"]
    _grant(db, x, OTHER, "read", "share")
    with acting_as(OTHER, principal_type="user"):
        b = ws.create_container(db, OTHER, content_type="application/vnd.agience.workspace+json",
                                name="Bob's").id
    _grant(db, b, THIRD, "read", "update", "delete")
    return x, b


def _may(db, who, artifact_id, action):
    try:
        check_access(_auth(who), artifact_id, action, db)
        return True
    except HTTPException:
        return False


async def test_a_share_holder_s_link_conducts_no_update_delete_or_admin(db):
    x, b = await _world(db)
    await _create(db, user=OTHER, container_id=b, source_artifact_id=x)
    for who in (OTHER, THIRD):
        for action in ("update", "delete", "admin", "evict"):
            assert not _may(db, who, x, action), (who, action)
    assert _may(db, OTHER, x, "read")
    assert _may(db, THIRD, x, "read"), "the link still shares what its writer could share"
    assert not _may(db, THIRD, x, "share"), "a link passes on no Share"


async def test_the_link_is_written_with_its_writer_s_actions_less_share_and_admin(db):
    x, b = await _world(db)
    await _create(db, user=OTHER, container_id=b, source_artifact_id=x)
    [edge] = [e for e in db.graph.edges_of(x, label="contains", direction="in") if e["src"] == b]
    assert la._prop_mask(edge) == ["read"]


async def test_a_reader_without_share_links_a_blocked_entry(db):
    x, b = await _world(db)
    _grant(db, x, THIRD, "read")
    with acting_as(THIRD, principal_type="user"):
        c = ws.create_container(db, THIRD, content_type="application/vnd.agience.workspace+json",
                                name="Third's").id
    await _create(db, user=THIRD, container_id=c, source_artifact_id=x)
    [edge] = [e for e in db.graph.edges_of(x, label="contains", direction="in") if e["src"] == c]
    assert la._prop_mask(edge) == []


# ── the guard: no link writer leaves its mask open ─────────────────────────────────────────────

SRC = Path(__import__("mantle").__file__).parent

#: Writers that pass on a mask decided elsewhere, each with why that is not an open link.
PASSES_ON = {
    "db/lattice_api.py": "the batch form passes its caller's mask through",
    "services/authority_ledger.py": "replays edges with the mask Origin co-signed",
    "services/seed_provisioning/loader.py": "writes the mask the seed declares",
}

#: Writers whose edge is the creation edge of what they make, never a link.
CREATES = {
    ("services/workspace_service.py", "create_workspace_artifact"),
}


def open_links(tree, rel):
    """The calls in *tree* that write containment with no mask: `add_artifact_to_collection` with
    neither `origin=True`, a `relationship`, nor a `propagate` that is not the literal None."""
    out = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for call in ast.walk(fn):
            if not isinstance(call, ast.Call):
                continue
            name = getattr(call.func, "attr", None) or getattr(call.func, "id", None)
            if name not in ("add_artifact_to_collection", "db_add_artifact_to_collection"):
                continue
            kw = {k.arg: k.value for k in call.keywords if k.arg}
            origin = kw.get("origin")
            if isinstance(origin, ast.Constant) and origin.value is True:
                continue
            if "relationship" in kw and not (isinstance(kw["relationship"], ast.Constant)
                                             and kw["relationship"].value is None):
                continue
            prop = kw.get("propagate")
            if prop is not None and not (isinstance(prop, ast.Constant) and prop.value is None):
                continue
            if (rel, fn.name) in CREATES:
                continue
            out.append(f"{rel}:{call.lineno} in {fn.name}()")
    return out


def test_no_link_writer_leaves_its_mask_open():
    found = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        if rel in PASSES_ON or "/test_" in "/" + rel:
            continue
        found += open_links(ast.parse(path.read_text(encoding="utf-8")), rel)
    assert not found, ("these write a link with no mask, which conducts every action; pass "
                       "`propagate=dependencies.link_mask(...)` or `[]`:\n  " + "\n  ".join(found))


def test_the_guard_blocks_a_planted_open_link():
    planted = ast.parse(
        "def a(db, c, r):\n    add_artifact_to_collection(db, c, r, origin=False)\n"
        "def b(db, c, r):\n    add_artifact_to_collection(db, c, r, origin=False, propagate=None)\n"
        "def c(db, c, r):\n    add_artifact_to_collection(db, c, r, order_key)\n"
        "def d(db, c, r):\n    add_artifact_to_collection(db, c, r, origin=False, propagate=['read'])\n"
        "def e(db, c, r):\n    add_artifact_to_collection(db, c, r, origin=True)\n")
    assert [f.split(" in ")[1] for f in open_links(planted, "planted.py")] == ["a()", "b()", "c()"]


# ── the release step: links already open are narrowed to Read ─────────────────────────────────

async def test_an_open_link_already_in_the_store_is_narrowed_to_read(db):
    from mantle.system import narrow_open_links as narrow

    x, b = await _world(db)
    # A link as the store held it before links were masked.
    la.add_artifact_to_collection(db, b, x, origin=False, propagate=None)
    assert _may(db, OTHER, x, "update") and _may(db, THIRD, x, "delete")
    with acting_as(USER, principal_type="user"):
        home = ws.create_container(db, USER, content_type="application/vnd.agience.workspace+json",
                                   name="Kept").id
    y = (await _create(db, container_id=home, context=json.dumps({"title": "y"}), content="y"))["id"]
    la.add_artifact_to_collection(db, b, y, origin=False, propagate=["read", "update"])

    assert narrow.narrow_open_links(db, dry_run=True) == {"found": 1, "narrowed": 0, "refused": 0}
    assert narrow.narrow_open_links(db) == {"found": 1, "narrowed": 1, "refused": 0}
    assert not _may(db, OTHER, x, "update") and not _may(db, THIRD, x, "delete")
    assert _may(db, THIRD, x, "read"), "the narrowed link still lists and reads"
    [kept] = [e for e in db.graph.edges_of(y, label="contains", direction="in") if e["src"] == b]
    assert la._prop_mask(kept) == ["read", "update"], "a masked link is left as it is"
    origin = [e for e in db.graph.edges_of(x, label="contains", direction="in")
              if la._eprop(e, "is_origin")]
    assert origin and la._prop_mask(origin[0]) is None, "the creation edge is left as it is"
    assert narrow.narrow_open_links(db) == {"found": 0, "narrowed": 0, "refused": 0}
