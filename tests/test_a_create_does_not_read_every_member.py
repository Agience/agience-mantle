"""B-1751: placing a new member reads the collection's order from the index, not every edge back.

A create into a collection asked for the last `order_key`, the key before a named member, and
whether the new root was already a member. Each read every outbound edge of the collection and
decoded its props, so a create grew with the collection. The store answers all three with indexed
reads now; these tests pin the answers and that no full edge list is read for them.
"""
import json

from mantle.db import lattice_api as la
from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_there_is_no_promotion_state import USER, real_node


def _seed(db, n):
    with acting_as(USER, principal_type="user"):
        col = ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="W").id
        ids = [ws.create_workspace_artifact(db, USER, col, context=json.dumps({"title": "t%d" % i}),
                                            content="b%d" % i, content_type="text/plain").id
               for i in range(n)]
    return col, ids


def _keys(db, col):
    return sorted((e["order_key"], e["dst"]) for e in db.graph.edges_of(col))


def test_the_ordering_reads_agree_with_the_full_edge_list(tmp_path, monkeypatch):
    db = real_node(tmp_path, monkeypatch)
    col, ids = _seed(db, 5)
    pairs = _keys(db, col)
    assert la.get_last_order_key(db, col) == max(k for k, _ in pairs)
    # Before the third member: strictly between the second and third keys.
    k = la.key_before(db, col, pairs[2][1])
    assert pairs[1][0] < k < pairs[2][0]
    # Before the first: under it. Before none, or a non-member: after the last.
    assert la.key_before(db, col, pairs[0][1]) < pairs[0][0]
    assert la.key_before(db, col, None) > pairs[-1][0]
    assert la.key_before(db, col, "not-a-member") > pairs[-1][0]
    assert la._find_membership(db, col, ids[3])["dst"] == ids[3]
    assert la._find_membership(db, col, "not-a-member") is None


def test_placing_a_member_reads_no_full_edge_list(tmp_path, monkeypatch):
    db = real_node(tmp_path, monkeypatch)
    col, ids = _seed(db, 3)
    seen = []
    real = db.graph.edges_of

    def spy(node_id, *a, **kw):
        seen.append(node_id)
        return real(node_id, *a, **kw)

    monkeypatch.setattr(db.graph, "edges_of", spy)
    la.get_last_order_key(db, col)
    la.key_before(db, col, ids[1])
    la.key_before(db, col, None)
    la._find_membership(db, col, ids[0])
    assert col not in seen
