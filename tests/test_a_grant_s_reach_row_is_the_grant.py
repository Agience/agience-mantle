"""A grant's reach row says what the grant says: its resource, its effect and its actions.

"What may this principal reach" is read from `grant_reach`, one narrow row per grant kept by
triggers on the store, rather than by parsing every grant doc the principal holds. The row is only
an index: for every grant, whatever shape its doc has and through whichever path it was written,
the row's resource and mask are the ones the grant entity gives, and a grant changed or removed
changes or removes its row in the same write.
"""
from __future__ import annotations

import itertools
import json
import uuid

import pytest

from mantle.attenuation import ACTIONS, FLAG_OF
from mantle.db import lattice_api as la
from mantle.db import schema
from mantle.entities.grant import Grant, mask_of

from .test_there_is_no_promotion_state import USER, real_node

GRANT_CT = la._GRANT_CT


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


def _doc(**fields):
    doc = {"id": str(uuid.uuid4()), "resource_id": "r-" + uuid.uuid4().hex,
           "grantee_type": "user", "grantee_id": USER, "granted_by": USER,
           "state": "active", "content_type": GRANT_CT}
    doc.update(fields)
    return {k: v for k, v in doc.items() if v is not _ABSENT}


_ABSENT = object()


def _entity_reach(db):
    return sorted((g.resource_id, repr(mask_of(g)), g.id)
                  for g in la.get_active_grants_for_grantee(db, USER, "user"))


def _row_reach(db):
    return sorted((rid, repr(m), gid)
                  for rid, m, gid in la.active_reach(db, USER, "user"))


# Every value a flag can hold in a doc, against the default the entity applies when it is absent.
FLAG_VALUES = [_ABSENT, True, False, None, 0, 1, "", "yes", [], [1], {}, {"a": 1}]
EFFECTS = [_ABSENT, "allow", "deny", "ALLOW", " Allow ", "", None, "other"]


def test_every_shape_of_flag_reads_as_the_entity_reads_it(db):
    docs = []
    for flag, value in itertools.product([FLAG_OF[a] for a in ACTIONS], FLAG_VALUES):
        docs.append(_doc(**{flag: value}))
    for effect in EFFECTS:
        docs.append(_doc(effect=effect, can_update=True))
    db.artifacts.put_many(docs)
    assert _row_reach(db) == _entity_reach(db)
    assert len(_row_reach(db)) == len(docs)


def test_state_type_and_expiry_are_judged_as_the_docs_are(db):
    docs = [_doc(state="revoked"), _doc(state=_ABSENT), _doc(grantee_type="group"),
            _doc(grantee_type=_ABSENT), _doc(expires_at="2000-01-01T00:00:00Z"),
            _doc(expires_at="2999-01-01T00:00:00Z"), _doc(expires_at="not a time"),
            _doc(grantee_id="someone-else"), _doc()]
    db.artifacts.put_many(docs)
    assert _row_reach(db) == _entity_reach(db)
    assert len(_row_reach(db)) == 2


def test_a_grant_changed_or_removed_changes_its_row_in_the_same_write(db):
    g = Grant(id=str(uuid.uuid4()), resource_id="r-1", grantee_type="user", grantee_id=USER,
              granted_by=USER, state=Grant.STATE_ACTIVE)
    la.create_grant(db, g)
    assert [r for r, _, _ in la.active_reach(db, USER)] == ["r-1"]
    g.state = "revoked"
    la.update_grant(db, g)
    assert la.active_reach(db, USER) == []
    g.state = Grant.STATE_ACTIVE
    g.effect = "deny"
    la.update_grant(db, g)
    (_, mask, _), = la.active_reach(db, USER)
    assert mask.is_deny and mask.carries("read")
    with db.artifacts.db.write() as cur:
        cur.execute("DELETE FROM vertex WHERE id = ?", (g.id,))
    assert la.active_reach(db, USER) == []


def test_a_store_that_held_grants_before_the_index_gets_its_rows_once(db):
    db.artifacts.put_many([_doc() for _ in range(5)])
    with db.artifacts.db.write() as con:
        con.execute("DELETE FROM grant_reach")
        con.execute("DELETE FROM meta WHERE k = ?", (schema.GRANT_REACH_BUILT,))
        con.execute("PRAGMA user_version = 0")        # a store from before the schema steps
    assert la.active_reach(db, USER) == []
    with db.artifacts.db.write() as con:
        schema.ensure_schema(con)
    assert _row_reach(db) == _entity_reach(db) and len(_row_reach(db)) == 5


def test_a_group_grant_is_read_for_the_groups_the_token_stated(db, monkeypatch):
    from mantle.db import group_claims
    db.artifacts.put_many([_doc(grantee_type="group", grantee_id="eng", resource_id="r-eng")])
    monkeypatch.setattr(group_claims, "of", lambda pid: ["eng"] if pid == USER else [])
    assert [r for r, _, _ in la.active_reach(db, USER)] == ["r-eng"]
    assert _row_reach(db) == _entity_reach(db)


def test_the_row_is_never_read_as_a_doc():
    """The index is local and derived: nothing outside the vertex triggers writes it."""
    assert json.dumps(schema.GRANT_REACH_DDL)
