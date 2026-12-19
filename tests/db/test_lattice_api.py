"""Tests for `db.lattice_api` — the function-compatible `db` surface over the lattice,
covering brick 1 through 7: artifact CRUD, collections and membership, grants, origin lineage and
the propagation light-cone, keys/credentials, and the shared persistence boundary.

These prove the standalone-Mantle contract at its root: an `ArtifactEntity` round-trips through the
same function names/signatures the routers already call, against Mantle's own store (a temp SQLite
lattice) — no MinIO, no server, no network.
"""
import sqlite3

import pytest

try:
    from mantle.db import lattice_api as api
    from mantle.entities.artifact import Artifact
    from mantle.entities.grant import Grant
except ImportError:  # mantle dir itself on the path
    from mantle.db import lattice_api as api
    from mantle.entities.artifact import Artifact
    from mantle.entities.grant import Grant

try:
    from prism.trust import key_manager as _key_manager
except ImportError:
    _key_manager = None

#: A grant's fields and a link's name are sealed under the node's data key, which comes from
#: `agience-prism` (`db.node_seal`). The base install, which the `embeddable-surface` job tests,
#: has no prism: there the store holds no grants and no named links, and says so.
needs_node_key = pytest.mark.skipif(_key_manager is None, reason="needs the node's data key (agience-prism)")


@pytest.fixture(autouse=True)
def _node_key(monkeypatch):
    """The node's data key, as a node's startup loads it, wherever prism is installed."""
    if _key_manager is not None:
        from cryptography.fernet import Fernet
        monkeypatch.setattr(_key_manager, "_encryption_key", Fernet.generate_key().decode())


@pytest.fixture(autouse=True)
def _test_master_key(monkeypatch):
    """A deterministic content master key — the key oracle isn't up in unit tests, but the
    envelope boundary itself must run for real (MEC1 at rest, plaintext on read)."""
    try:                                   # plain path first — the module doc_boundary imports
        from mantle.services import content_crypto
    except ImportError:
        from mantle.services import content_crypto
    # Must mirror the real signature, including `may_create` and `creator_id`. The oracle separates
    # "which right the requester must hold" (`action`) from "may this call mint a key"
    # (`may_create`) and from "is this the creator keying the artifact it is creating"
    # (`creator_id`) — see `KeyRequest`. A stub that swallowed any of them would keep passing while
    # the real encrypt path could not create the key it was about to use, leaving a fresh store
    # unable to store its first artifact.
    #
    # The stub's signature must mirror the real one rather than use `**kwargs`: a `**kwargs`
    # stub would absorb a new argument silently, so if the real path started passing one and
    # the oracle required it, these tests would stay green while only production noticed.
    monkeypatch.setattr(
        content_crypto, "_default_master_key",
        lambda principal_id, collection_id=None, *, may_create=False, creator_id=None: b"\x01" * 32,
    )
    # Collection-scoped content is keyed under the collection's own key; stubbed the same way.
    monkeypatch.setattr(
        content_crypto, "_default_collection_key",
        lambda principal_id, collection_id, *, may_create=False, creator_id=None: b"\x02" * 32,
    )


@pytest.fixture()
def db(tmp_path):
    return api.open_database(str(tmp_path / "mantle-lattice.db"), origin="test-mantle")


# ── ordering keys (pure) ─────────────────────────────────────────────────────
def test_after_key_orders():
    a = api.after_key(None)
    assert api.after_key(a) > a
    assert api.after_key("Uz") > "Uz"


def test_mid_key_between():
    a, b = "U", api.after_key(api.after_key("U"))
    m = api.mid_key(a, b)
    assert a < m < b
    assert api.mid_key(None, None) == "U"
    assert api.mid_key("U", None) > "U"


# ── artifact CRUD round-trip against the standalone store ────────────────────
def _entity(aid="art-lattice-1", **kw):
    fields = dict(id=aid, collection_id="col-1", content="hello lattice",
                  content_type="text/markdown", state="live",
                  name="brick one", created_by="test-mantle")
    fields.update(kw)
    return Artifact(**fields)


def test_create_and_get_round_trip(db):
    ent = _entity()
    api.create_artifact(db, ent)
    got = api.get_artifact(db, "art-lattice-1")
    assert got is not None
    assert got.id == "art-lattice-1"
    assert got.content == "hello lattice"
    assert got.collection_id == "col-1"
    assert got.state == "live"
    # origin_root inherits from the collection (the key principal roots at the
    # collection's chain, never self — self-rooting would give every child its own key)
    assert got.origin_root == "col-1"


def test_update_reflects(db):
    api.create_artifact(db, _entity())
    api.update_artifact(db, _entity(content="hello again"))
    got = api.get_artifact(db, "art-lattice-1")
    assert got.content == "hello again"


def test_get_missing_is_none(db):
    assert api.get_artifact(db, "nope") is None


def test_delete_removes(db):
    api.create_artifact(db, _entity())
    assert api.delete_artifact(db, "art-lattice-1") is True
    assert api.get_artifact(db, "art-lattice-1") is None


def test_no_lattice_internals_leak(db):
    api.create_artifact(db, _entity())
    got = api.get_artifact(db, "art-lattice-1")
    d = got.to_dict()
    for k in ("_origin", "_seq", "_rev", "_fp", "_type"):
        assert k not in d


# ── brick 2: lineage heads / version history / children ──────────────────────
def _version(vid, root, state="live", collection="col-1", content="v"):
    return _entity(aid=vid, root_id=root, state=state, collection_id=collection, content=content)


def _legacy(db, vid, root, state, collection="col-1", content="v"):
    """A row recording a legacy `committed` or `draft`, as a store that has not been migrated
    holds it. Written raw: the entity refuses both values."""
    db.artifacts.put_artifact({"id": vid, "root_id": root, "collection_id": collection,
                               "state": state, "content": content, "created_by": "test-mantle"})


def test_latest_live_is_the_newest_non_archived_version(db):
    api.create_artifact(db, _version("v1", "root-A", content="first"))
    _legacy(db, "v2", "root-A", "committed", content="second")
    api.create_artifact(db, _version("v3-old", "root-A", state="archived", content="retired"))

    latest = api.get_latest_live_artifact(db, "root-A")
    assert latest.id == "v2" and latest.state == "live"   # a legacy value reads as live
    assert api.get_latest_live_artifact(db, "root-A", "other-col") is None


def test_current_in_collection_is_the_newest_live_row(db):
    api.create_artifact(db, _version("c1", "root-B", content="first"))
    assert api.get_current_in_collection(db, "col-1", "root-B").id == "c1"
    _legacy(db, "c2", "root-B", "draft")
    assert api.get_current_in_collection(db, "col-1", "root-B").id == "c2"
    api.create_artifact(db, _version("c3", "root-B", state="archived"))
    assert api.get_current_in_collection(db, "col-1", "root-B").id == "c2"


def test_current_in_any_collection_answers_the_same_as_asking_one_at_a_time(db):
    """The batched form must pick the collection the loop would have picked.

    Which collection wins is decided by the order the caller supplies, and within a collection
    the newest live row wins — same two rules, one lineage read instead of one per candidate
    collection."""
    api.create_artifact(db, _version("m1", "root-M", collection="col-1"))
    api.create_artifact(db, _version("m2", "root-M", collection="col-2"))
    _legacy(db, "m2-draft", "root-M", "draft", collection="col-2")

    for order in (["col-1", "col-2"], ["col-2", "col-1"]):
        one_at_a_time = next(
            (a for a in (api.get_current_in_collection(db, c, "root-M") for c in order)
             if a is not None), None)
        assert api.get_current_in_any_collection(db, "root-M", order).id == one_at_a_time.id

    assert api.get_current_in_any_collection(db, "root-M", ["col-2"]).id == "m2-draft"
    assert api.get_current_in_any_collection(db, "root-M", ["col-9"]) is None
    assert api.get_current_in_any_collection(db, "root-M", []) is None
    assert api.get_current_in_any_collection(db, "no-such-root", ["col-1"]) is None


def test_current_in_any_collection_reads_the_lineage_once(db):
    """The point of the batch. Asking N collections must not read the lineage N times."""
    api.create_artifact(db, _version("n1", "root-N", collection="col-9"))
    calls = []
    real = db.artifacts.newest_of_many
    db.artifacts.newest_of_many = lambda rids, *a, **k: (calls.append(list(rids)),
                                                         real(rids, *a, **k))[1]
    try:
        got = api.get_current_in_any_collection(db, "root-N", ["col-1", "col-2", "col-3", "col-9"])
    finally:
        db.artifacts.newest_of_many = real
    assert calls == [["root-N"]]
    assert got.id == "n1"


def test_current_in_collection_many_answers_the_same_as_asking_one_root_at_a_time(db):
    """The plural must not be a second opinion: same newest-live rule, same proper-time order,
    one read for the set."""
    api.create_artifact(db, _version("p1", "root-P", collection="col-1"))
    _legacy(db, "p1-draft", "root-P", "draft", collection="col-1")
    api.create_artifact(db, _version("q1", "root-Q", collection="col-1"))
    api.create_artifact(db, _version("s1", "root-S", collection="col-2"))

    roots = ["root-P", "root-Q", "root-S", "no-such-root", "root-P"]
    got = api.get_current_in_collection_many(db, "col-1", roots)
    for root in roots:
        one = api.get_current_in_collection(db, "col-1", root)
        assert (got[root].id if root in got else None) == (one.id if one else None)
    assert set(got) == {"root-P", "root-Q"}, "a root with no version here is ABSENT, not None"
    assert got["root-P"].id == "p1-draft"


def test_current_in_any_collection_many_reads_every_lineage_in_one_call(db):
    """The point of the batch. R roots over C collections must be one store read, not R and
    not R x C."""
    api.create_artifact(db, _version("t1", "root-T", collection="col-2"))
    api.create_artifact(db, _version("u1", "root-U", collection="col-3"))

    calls = []
    real = db.artifacts.newest_of_many
    db.artifacts.newest_of_many = lambda rids, *a, **k: (calls.append(list(rids)),
                                                         real(rids, *a, **k))[1]
    try:
        got = api.get_current_in_any_collection_many(
            db, ["root-T", "root-U", "root-T"], ["col-1", "col-2", "col-3"])
    finally:
        db.artifacts.newest_of_many = real

    assert calls == [["root-T", "root-U", "root-T"]], "one call, the whole set"
    assert {k: v.id for k, v in got.items()} == {"root-T": "t1", "root-U": "u1"}
    for root in ("root-T", "root-U"):
        assert got[root].id == api.get_current_in_any_collection(
            db, root, ["col-1", "col-2", "col-3"]).id


def test_current_in_any_collection_many_honours_the_candidate_order(db):
    """Which collection wins is the caller's ordering, exactly as in the singular form — and
    no candidates at all is an empty answer, not every collection."""
    api.create_artifact(db, _version("w1", "root-W", collection="col-1"))
    api.create_artifact(db, _version("w2", "root-W", collection="col-2"))

    for order in (["col-1", "col-2"], ["col-2", "col-1"]):
        got = api.get_current_in_any_collection_many(db, ["root-W"], order)
        assert got["root-W"].id == api.get_current_in_any_collection(db, "root-W", order).id

    assert api.get_current_in_any_collection_many(db, ["root-W"], []) == {}
    assert api.get_current_in_any_collection_many(db, [], ["col-1"]) == {}


def test_version_history_newest_first_live_only(db):
    api.create_artifact(db, _version("h1", "root-C"))
    _legacy(db, "h2", "root-C", "committed")
    api.create_artifact(db, _version("h3-old", "root-C", state="archived"))
    hist = api.list_version_history(db, "root-C")
    assert [a.id for a in hist] == ["h2", "h1"]   # newest first, archived excluded


def test_children_containment_edges(db):
    api.create_artifact(db, _entity(aid="parent-1"))
    api.create_artifact(db, _entity(aid="kid-1"))
    api.create_artifact(db, _entity(aid="kid-2"))
    assert api.has_children(db, "parent-1") is False
    assert api.count_children(db, "parent-1") == 0
    db.graph.add_edge("parent-1", "kid-1", "contains")
    db.graph.add_edge("parent-1", "kid-2", "contains")
    db.graph.add_edge("parent-1", "kid-1", "references")   # typed relation ≠ containment
    assert api.has_children(db, "parent-1") is True
    assert api.count_children(db, "parent-1") == 2


# ── brick 3: collections + membership + order keys ───────────────────────────
def _mk_collection(db, cid="col-A"):
    api.create_collection(db, _entity(aid=cid, collection_id="",
                                      content_type="application/vnd.agience.collection+json",
                                      content="", name="a container"))
    return cid


def test_collection_crud_is_artifact_crud(db):
    _mk_collection(db, "col-A")
    got = api.get_collection_by_id(db, "col-A")
    assert got is not None and got.id == "col-A"
    got.name = "renamed"
    api.update_collection(db, got)
    assert api.get_collection_by_id(db, "col-A").name == "renamed"
    assert api.delete_collection(db, "col-A") is True
    assert api.get_collection_by_id(db, "col-A") is None


def test_membership_add_last_key_and_remove(db):
    _mk_collection(db, "col-A")
    api.create_artifact(db, _version("m1", "root-M1"))
    api.create_artifact(db, _version("m2", "root-M2"))
    assert api.get_last_order_key(db, "col-A") is None
    assert api.add_artifact_to_collection(db, "col-A", "root-M1") is True
    k1 = api.get_last_order_key(db, "col-A")
    assert k1 is not None
    assert api.add_artifact_to_collection(db, "col-A", "root-M2") is True
    k2 = api.get_last_order_key(db, "col-A")
    assert k2 > k1                                  # appended after the end
    assert api.remove_artifact_from_collection(db, "col-A", "root-M1") is True
    assert api.remove_artifact_from_collection(db, "col-A", "root-M1") is True   # idempotent
    assert len(api.list_collection_artifacts(db, "col-A")) == 1


@needs_node_key
def test_list_collection_artifacts_resolution_and_order(db):
    _mk_collection(db, "col-A")
    # root-X: live in-collection, then a newer legacy draft (the newest live row wins)
    api.create_artifact(db, _version("x1", "root-X", collection="col-A", content="x first"))
    _legacy(db, "x2", "root-X", "draft", collection="col-A", content="x newer")
    # root-Y: live only in ANOTHER collection (a cross-collection link → newest live anywhere)
    api.create_artifact(db, _version("y1", "root-Y", collection="col-B", content="y live"))
    # root-Z: archived in-collection (hidden unless include_archived)
    api.create_artifact(db, _version("z1", "root-Z", state="archived", collection="col-A"))
    api.add_artifact_to_collection(db, "col-A", "root-X")
    api.add_artifact_to_collection(db, "col-A", "root-Y", relationship="operator")
    api.add_artifact_to_collection(db, "col-A", "root-Z")
    rows = api.list_collection_artifacts(db, "col-A")
    by_root = {r["root_id"]: r for r in rows}
    assert set(by_root) == {"root-X", "root-Y"}                 # Z archived → hidden
    assert by_root["root-X"]["id"] == "x2"                      # newest live row
    assert "has_committed_version" not in by_root["root-X"]
    assert by_root["root-X"]["relationship"] is None            # containment
    assert by_root["root-Y"]["id"] == "y1"                      # live-anywhere fallback
    assert by_root["root-Y"]["relationship"] == "operator"      # typed relation = the label
    assert [r["root_id"] for r in rows] == ["root-X", "root-Y"] # order_key order (insertion)
    rows_all = api.list_collection_artifacts(db, "col-A", include_archived=True)
    assert {r["root_id"] for r in rows_all} == {"root-X", "root-Y", "root-Z"}


def test_reorder_and_set_order_key(db):
    _mk_collection(db, "col-A")
    for i, root in enumerate(["root-R1", "root-R2", "root-R3"]):
        api.create_artifact(db, _version(f"r{i}", root))
        api.add_artifact_to_collection(db, "col-A", root)
    assert api.reorder_collection_artifacts(db, "col-A", ["root-R3", "root-R1", "root-R2"]) == 3
    rows = api.list_collection_artifacts(db, "col-A")
    assert [r["root_id"] for r in rows] == ["root-R3", "root-R1", "root-R2"]
    # a mid_key insert between the first two lands between them
    k1, k2 = rows[0]["order_key"], rows[1]["order_key"]
    assert api.set_edge_order_key(db, "col-A", "root-R2", api.mid_key(k1, k2)) is True
    rows = api.list_collection_artifacts(db, "col-A")
    assert [r["root_id"] for r in rows] == ["root-R3", "root-R2", "root-R1"]


def test_count_other_containers_for_root(db):
    _mk_collection(db, "col-A")
    _mk_collection(db, "col-B")
    api.create_artifact(db, _version("s1", "root-S"))
    api.add_artifact_to_collection(db, "col-A", "root-S")
    api.add_artifact_to_collection(db, "col-B", "root-S")
    assert api.count_other_containers_for_root(db, "root-S", "col-A") == 1
    assert api.count_other_containers_for_root(db, "root-S", "col-B") == 1


def test_a_typed_link_is_not_a_home(db):
    _mk_collection(db, "col-A")
    _mk_collection(db, "view-V")
    api.create_artifact(db, _version("t1", "root-T"))
    api.add_artifact_to_collection(db, "col-A", "root-T")
    api.add_artifact_to_collection(db, "view-V", "root-T", relationship="target")
    assert api.count_other_containers_for_root(db, "root-T", "col-A") == 0
    _mk_collection(db, "col-B")
    api.add_artifact_to_collection(db, "col-B", "root-T")
    assert api.count_other_containers_for_root(db, "root-T", "col-A") == 1


# ── brick 4: grants — the CRUDEASIO authorization plane ──────────────────────
def _grant(gid="g-1", **kw):
    fields = dict(id=gid, resource_id="col-A", grantee_type="user", grantee_id="user-1",
                  granted_by="admin-1", can_read=True)
    fields.update(kw)
    return Grant(**fields)


@needs_node_key
def test_grant_crud_round_trip(db):
    api.create_grant(db, _grant(can_update=True, name="editor grant"))
    g = api.get_grant_by_id(db, "g-1")
    assert g is not None and g.resource_id == "col-A" and g.grantee_id == "user-1"
    assert g.can_read is True and g.can_update is True and g.can_delete is False
    assert g.state == "active" and g.effect == "allow" and g.name == "editor grant"
    g.state = Grant.STATE_REVOKED
    api.update_grant(db, g)
    assert api.get_grant_by_id(db, "g-1").state == "revoked"


def test_grant_scoping_artifact_id_is_not_a_grant(db):
    api.create_artifact(db, _entity(aid="art-1"))
    assert api.get_grant_by_id(db, "art-1") is None      # collection scoping preserved


def test_active_grants_filters_state_and_expiry(db):
    api.create_grant(db, _grant("g-live"))
    api.create_grant(db, _grant("g-revoked", state="revoked"))
    api.create_grant(db, _grant("g-expired", expires_at="2001-01-01T00:00:00+00:00"))
    api.create_grant(db, _grant("g-future", expires_at="2999-01-01T00:00:00Z"))
    got = api.get_active_grants_for_principal_resource(db, "user-1", "col-A")
    assert sorted(g.id for g in got) == ["g-future", "g-live"]
    assert [g.id for g in api.get_active_grants_for_grantee(db, "user-1", "user")
            ] == sorted(g.id for g in got)


def test_light_cone_and_grants_for_collection(db):
    api.create_grant(db, _grant("g-a", resource_id="col-A"))
    api.create_grant(db, _grant("g-b", resource_id="col-B", can_read=False))   # unreadable
    api.create_grant(db, _grant("g-c", resource_id="col-C", grantee_id="user-2"))
    from mantle.db import access
    assert access.granted_resources(db, "user-1") == ["col-A"]
    api.create_grant(db, _grant("g-a2", resource_id="col-A", grantee_id="user-2", state="revoked"))
    assert sorted(g.id for g in api.get_grants_for_collection(db, "col-A")) == ["g-a", "g-a2"]


def _plan(db, sql, params):
    return [r[-1] for r in db.conn.read().execute("EXPLAIN QUERY PLAN " + sql, params)]


def test_a_grant_lookup_seeks_an_index_rather_than_scanning_every_grant(db):
    """The authorization hot path must not cost O(every grant on the platform).

    All grants share one content type, so `ix_v_ct` narrows a grant lookup to "the grant bucket"
    and no further — which is the whole store's grants, sifted in Python, on nearly every
    authenticated request. The fix is an index on the fields the question is actually about, and
    the only way to know an index is used is to ask the planner."""
    api.create_grant(db, _grant("g-1"))

    for field, index in (("grantee_id", "ix_v_grantee"), ("resource_id", "ix_v_resource")):
        sql = ("SELECT doc FROM vertex WHERE ct = ? AND json_extract(doc, '$.%s') = ? "
               "ORDER BY id LIMIT ?" % field)
        plan = _plan(db, sql, (api._GRANT_CT, "v", 10))
        assert any(index in step for step in plan), (
            "%s lookup does not use %s — plan was %r" % (field, index, plan))
        # No temp b-tree: `id` is the last index column, so the ordering is the index's own and
        # a keyset page over it stays an indexed range.
        assert not any("TEMP B-TREE" in step for step in plan), plan


def test_the_grant_indexes_hold_only_grants(db):
    """Partial, on `IS NOT NULL`, so the index does not grow with a corpus that has no grants
    in it. An ordinary artifact carries neither field and must not take a slot."""
    api.create_artifact(db, _entity(aid="art-1"))
    api.create_grant(db, _grant("g-1"))

    for index in ("ix_v_grantee", "ix_v_resource"):
        rows = db.conn.read().execute(
            "SELECT partial FROM pragma_index_list('vertex') WHERE name = ?", (index,)).fetchall()
        assert rows and rows[0][0] == 1, "%s must be a partial index" % index

    # And the seek genuinely reaches the grant while the artifact stays out of the answer.
    assert [g.id for g in api.get_active_grants_for_grantee(db, "user-1", "user")] == ["g-1"]


def test_a_seeking_grant_lookup_answers_exactly_what_the_whole_plane_scan_answered(db):
    """The equivalence that makes this a performance change and not a security change.

    A grant query that returns a different set is a security bug. So the seek is checked against
    the scan it replaces, over a population that exercises every predicate the scan applied:
    lifecycle state, expiry, grantee type, and the other principals and resources the answer
    must exclude."""
    api.create_grant(db, _grant("g-live"))
    api.create_grant(db, _grant("g-revoked", state="revoked"))
    api.create_grant(db, _grant("g-archived", state="archived"))
    api.create_grant(db, _grant("g-expired", expires_at="2001-01-01T00:00:00+00:00"))
    api.create_grant(db, _grant("g-future", expires_at="2999-01-01T00:00:00Z"))
    api.create_grant(db, _grant("g-key", grantee_type="grant_key"))
    api.create_grant(db, _grant("g-other-user", grantee_id="user-2"))
    api.create_grant(db, _grant("g-other-res", resource_id="col-B"))

    docs = list(db.artifacts.list_artifacts(content_type=api._GRANT_CT, include_archived=True))

    def scan_active_for(grantee_id, resource_id):
        return sorted(d["id"] for d in docs
                      if d.get("state") == "active"
                      and d.get("grantee_id") == grantee_id
                      and d.get("resource_id") == resource_id
                      and api._unexpired(d))

    def scan_head_on(resource_id):
        return sorted(d["id"] for d in docs
                      if d.get("state") != "archived" and d.get("resource_id") == resource_id)

    assert sorted(g.id for g in api.get_active_grants_for_principal_resource(
        db, "user-1", "col-A")) == scan_active_for("user-1", "col-A") == \
        ["g-future", "g-key", "g-live"]
    assert sorted(g.id for g in api.get_grants_for_collection(db, "col-A")) == \
        scan_head_on("col-A") == ["g-expired", "g-future", "g-key", "g-live",
                                  "g-other-user", "g-revoked"]
    assert sorted(g.id for g in api.get_active_grants_for_grantee(
        db, "user-1", "grant_key")) == ["g-key"]
    assert sorted(g.id for g in api.get_active_grant_key_grants_for_collection(
        db, "col-A")) == ["g-key"]
    # A principal with nothing gets nothing, not everyone else's grants.
    assert api.get_active_grants_for_principal_resource(db, "nobody", "col-A") == []
    from mantle.db import access
    assert access.granted_resources(db, "nobody") == []


def test_a_grant_read_is_an_index_seek_never_cut_short_and_never_every_grant(db, monkeypatch):
    """A LIMIT that silently drops grants is a security defect, so a grant read takes none; and it
    is the index seek, never a read of every grant on the platform, which held an operator's
    workspace lists for tens of seconds on production."""
    api.create_grant(db, _grant("g-1"))
    api.create_grant(db, _grant("g-2", resource_id="col-B"))
    api.create_grant(db, _grant("g-other", grantee_id="user-2"))

    def no_scan(*a, **kw):
        raise AssertionError("every grant on the platform was read")
    monkeypatch.setattr(db.artifacts, "list_artifacts", no_scan)

    assert sorted(g.id for g in api.get_active_grants_for_grantee(db, "user-1", "user")) == [
        "g-1", "g-2"]
    assert [g.id for g in api.get_active_grants_for_principal_resource(db, "user-1", "col-B")] == [
        "g-2"]


def test_upsert_user_collection_grant(db):
    g1, changed = api.upsert_user_collection_grant(
        db, user_id="user-9", collection_id="col-A", granted_by="admin-1")
    assert changed is True and g1.can_read is True and g1.can_update is False
    g2, changed = api.upsert_user_collection_grant(          # same flags → no-op
        db, user_id="user-9", collection_id="col-A", granted_by="admin-1")
    assert changed is False and g2.id == g1.id
    g3, changed = api.upsert_user_collection_grant(          # flag flip → in-place update
        db, user_id="user-9", collection_id="col-A", granted_by="admin-1", can_update=True)
    assert changed is True and g3.id == g1.id
    assert api.get_grant_by_id(db, g1.id).can_update is True


def test_upsert_user_collection_grant_without_create_changes_only_a_grant_that_exists(db):
    assert api.upsert_user_collection_grant(
        db, user_id="user-8", collection_id="col-A", granted_by="admin-1", create=False) == (
        None, False)
    assert api.get_active_grants_for_principal_resource(db, "user-8", "col-A") == []
    g, _ = api.upsert_user_collection_grant(
        db, user_id="user-8", collection_id="col-A", granted_by="admin-1", can_admin=True)
    g2, changed = api.upsert_user_collection_grant(
        db, user_id="user-8", collection_id="col-A", granted_by="admin-1", create=False)
    assert changed is True and g2.id == g.id and g2.can_admin is False


def test_grant_key_auth_by_token_hash(db):
    from mantle.services.grant_key_service import KEY_PREFIX, hash_token

    token = KEY_PREFIX + "test-token-123"
    api.create_grant(db, _grant("g-key", grantee_type="grant_key",
                                grantee_id=hash_token(token)))
    got = api.get_active_grants_by_key(db, token)
    assert [g.id for g in got] == ["g-key"]
    assert api.get_active_grants_by_key(db, KEY_PREFIX + "wrong-token") == []
    assert [g.id for g in api.get_active_grant_key_grants_for_collection(db, "col-A")] == ["g-key"]


def test_bundle_members_are_found_by_the_ordinary_grantee_lookup(db):
    """A bundle edge is just a grant granted TO another grant.

    This is the whole of the composition mechanism — if this lookup works, bundles
    need no storage, no edge label, and no traversal of their own.
    """
    api.create_grant(db, _grant("bundle", grantee_type="grant_key",
                                grantee_id="hash-of-token", resource_id=""))
    api.create_grant(db, _grant("m-1", grantee_type="grant",
                                grantee_id="bundle", resource_id="col-A"))
    api.create_grant(db, _grant("m-2", grantee_type="grant",
                                grantee_id="bundle", resource_id="col-B"))
    # A member of a DIFFERENT bundle must not leak into this one.
    api.create_grant(db, _grant("other", grantee_type="grant",
                                grantee_id="another-bundle", resource_id="col-C"))

    members = api.get_active_grants_for_grantee(db, grantee_id="bundle", grantee_type="grant")
    assert sorted(g.id for g in members) == ["m-1", "m-2"]


def test_get_containers_for_user_via_light_cone(db):
    _mk_collection(db, "col-A")
    _mk_collection(db, "col-B")
    api.create_grant(db, _grant("g-a", resource_id="col-A"))
    api.create_grant(db, _grant("g-b", resource_id="col-B"))
    api.create_grant(db, _grant("g-x", resource_id="col-missing"))   # dangling grant → skipped
    got = api.get_containers_for_user(db, "user-1")
    assert sorted(c.id for c in got) == ["col-A", "col-B"]
    typed = api.get_containers_for_user(
        db, "user-1", content_type="application/vnd.agience.collection+json")
    assert sorted(c.id for c in typed) == ["col-A", "col-B"]
    assert api.get_containers_for_user(db, "user-1", content_type="text/markdown") == []


# ── brick 5: origin lineage & the propagation light-cone ─────────────────────
def test_origin_chain_and_root(db):
    # ws → col → art: two origin containment hops
    for aid in ("ws-1", "col-1x", "art-1x"):
        api.create_artifact(db, _entity(aid=aid))
    api.add_artifact_to_collection(db, "ws-1", "col-1x")
    api.add_artifact_to_collection(db, "col-1x", "art-1x", propagate=["read"])
    assert api.get_origin_parent(db, "art-1x") == ("col-1x", ["read"])
    assert api.get_origin_parent(db, "ws-1") is None
    assert api.get_origin_root(db, "art-1x") == "ws-1"
    assert api.get_origin_root(db, "ws-1") == "ws-1"
    # a non-origin LINK edge must not become a parent
    api.create_artifact(db, _entity(aid="other-col"))
    api.add_artifact_to_collection(db, "other-col", "art-1x", origin=False)
    assert api.get_origin_parent(db, "art-1x") == ("col-1x", ["read"])


def test_light_cone_propagation_mask(db):
    for aid in ("ws-1", "a", "b", "c", "d"):
        api.create_artifact(db, _entity(aid=aid))
    api.add_artifact_to_collection(db, "ws-1", "a")                       # unrestricted
    api.add_artifact_to_collection(db, "a", "b", propagate=["read"])      # read flows
    api.add_artifact_to_collection(db, "a", "c", propagate=["update"])    # read blocked
    api.add_artifact_to_collection(db, "b", "d")                          # behind b
    cone = api.list_cone_descendants(db, ["ws-1"], "read")
    assert cone == {"a", "b", "d"}                 # c pruned, seeds excluded
    assert api.list_cone_descendants(db, ["ws-1"], "update") == {"a", "c"}
    # a two-hop descendant still resolves: pruning stops the masked subtree, not the walk itself
    assert "d" in api.list_cone_descendants(db, ["ws-1"], "read")
    assert api.list_cone_descendants(db, [], "read") == set()


@needs_node_key
def test_get_edge_and_relationship_target(db):
    api.create_artifact(db, _entity(aid="col-E"))
    api.create_artifact(db, _version("t1", "root-T"))
    api.add_artifact_to_collection(db, "col-E", "root-T", relationship="operator")
    e = api.get_edge(db, "col-E", "root-T")
    assert e is not None and e["relationship"] == "operator" and e["origin"] is True
    assert e["relation"] == "operator"             # what was observed, returned unchanged
    assert api.get_edge(db, "col-E", "nope") is None
    assert api.get_relationship_target(db, "col-E", "operator") == "root-T"
    assert api.get_relationship_target(db, "col-E", "missing") is None


def test_remove_all_edges_and_delete_by_root(db):
    api.create_artifact(db, _entity(aid="col-A"))
    api.create_artifact(db, _entity(aid="col-B"))
    api.create_artifact(db, _version("w1", "root-W"))
    api.create_artifact(db, _version("w2", "root-W"))
    api.add_artifact_to_collection(db, "col-A", "root-W")
    api.add_artifact_to_collection(db, "col-B", "root-W", origin=False)
    assert api.remove_all_edges_for_root(db, "root-W") == 2
    assert api.get_edge(db, "col-A", "root-W") is None
    assert sorted(api.delete_artifacts_by_root(db, "root-W")) == ["w1", "w2"]
    assert api.get_artifact(db, "w1") is None


def test_archive_artifact_gated_on_delete_grant(db):
    api.create_artifact(db, _entity(aid="arch-1"))
    assert api.archive_artifact(db, "user-1", "arch-1") is False          # no grant
    api.create_grant(db, _grant("g-del", resource_id="col-1", can_delete=True))
    assert api.archive_artifact(db, "user-1", "arch-1") is True
    # the default head-only read does not surface it; querying explicit state does
    assert all(d.get("id") != "arch-1"
               for d in db.artifacts.list_artifacts(content_type="text/markdown"))


# ── brick 6: api keys + server credentials + JWKs ──────────────────

def test_content_is_ciphertext_at_rest_plaintext_on_read(db):
    import base64
    api.create_artifact(db, _entity())
    raw = db.artifacts.get_artifact("art-lattice-1")          # the STORED doc
    assert raw["content_encrypted"] is True
    assert base64.b64decode(raw["content"])[:4] == b"MEC3"    # envelope, under the collection key
    assert "hello lattice" not in raw["content"]
    assert raw["content_key_principal"] == "col-1"    # keyed on the COLLECTION's origin root
    got = api.get_artifact(db, "art-lattice-1")               # the read chokepoint decrypts
    assert got.content == "hello lattice"


def test_list_collection_artifacts_returns_plaintext(db):
    _mk_collection(db, "col-A")
    api.create_artifact(db, _version("p1", "root-P", collection="col-A", content="secret text"))
    api.add_artifact_to_collection(db, "col-A", "root-P")
    rows = api.list_collection_artifacts(db, "col-A")
    assert rows[0]["content"] == "secret text"


def test_grants_are_not_content_encrypted(db):
    api.create_grant(db, _grant("g-plain"))
    raw = db.artifacts.get_artifact("g-plain")
    assert not raw.get("content_encrypted")                   # no inline content, no envelope


def test_materialized_markers_namespaced(db):
    api.create_artifact(db, _entity(aid="mat-1"))
    assert api.is_materialized(db, "mat-1") is False
    api.mark_materialized(db, "mat-1")
    api.mark_materialized(db, "mat-1")                                   # idempotent
    assert api.is_materialized(db, "mat-1") is True
    assert api.get_artifact(db, "mat-1").content == "hello lattice"      # artifact untouched
    assert api.is_materialized(db, "materialized:mat-1") is False        # no double-prefix leak


def test_a_db_fault_is_not_served_as_no_children(tmp_path):
    """A DB fault surfaces as an exception rather than as `has_children() -> False`. The router
    serves that boolean straight to clients as `doc["has_children"]`, then forces `child_count` to
    0 without attempting the count, so a caught fault would make a populated container look empty
    to every caller — indistinguishable from a genuinely childless artifact."""
    import pytest

    from mantle.db import lattice_api as api

    class _BrokenGraph:
        def edges_of(self, *a, **kw):
            raise sqlite3.OperationalError("database is locked")

    class _BrokenDB:
        graph = _BrokenGraph()

    db = _BrokenDB()
    with pytest.raises(sqlite3.OperationalError):
        api.has_children(db, "parent-1")
    with pytest.raises(sqlite3.OperationalError):
        api.count_children(db, "parent-1")


@pytest.mark.skipif(_key_manager is not None, reason="the base install alone: no agience-prism")
def test_without_the_node_key_a_grant_is_refused_naming_what_to_install(db):
    """The embedded store without agience-prism seals no grant's fields: a grant with a field to
    seal (its name) is refused, saying why, rather than stored with that field in the clear."""
    with pytest.raises(ImportError, match="install agience-prism"):
        api.create_grant(db, _grant(name="editor grant"))


# ── the member walk parses newest first ──────────────────────────────────────
def _member_by_whole_lineage(versions, collection_id, include_archived):
    """The member rule read over the whole lineage, oldest first: the reference the walk keeps."""
    in_coll = [v for v in versions if v.get("collection_id") == collection_id]
    live = [v for v in versions if v.get("state") != "archived"]
    newest = in_coll or versions
    return (next((v for v in reversed(versions)
                  if v.get("state") != "archived" and v.get("collection_id") == collection_id), None)
            or (live[-1] if live else None)
            or (newest[-1] if newest and include_archived else None))


def test_member_pick_matches_the_whole_lineage_rule():
    import itertools
    kinds = [(s, c) for s in ("live", "archived") for c in ("col-1", "col-2")]
    for n in range(1, 4):
        for combo in itertools.product(kinds, repeat=n):
            versions = [{"id": "v%d" % i, "state": s, "collection_id": c}
                        for i, (s, c) in enumerate(combo)]
            for inc in (False, True):
                want = _member_by_whole_lineage(versions, "col-1", inc)
                got = api._member_pick("col-1", inc)(iter(reversed(versions)))
                assert got is want, (combo, inc)


def test_member_pick_stops_at_a_live_newest_version():
    seen = []

    def docs():
        for i in range(50):
            seen.append(i)
            yield {"id": "v%d" % i, "state": "live", "collection_id": "col-1"}

    assert api._member_pick("col-1", False)(docs())["id"] == "v0"
    assert seen == [0], "one parsed doc, however long the lineage"


def test_newest_of_many_walks_each_lineage_newest_first(db):
    api.create_artifact(db, _version("a1", "root-A"))
    api.create_artifact(db, _version("a2", "root-A", collection="col-2"))
    api.create_artifact(db, _version("b1", "root-B", state="archived"))
    full = db.artifacts.versions_of_many(["root-A", "root-B"])
    assert db.artifacts.newest_of_many(["root-A", "no-such-root"], lambda docs: None) == {},         "a pick of None, like a root with no versions, is absent"
    order = {}
    db.artifacts.newest_of_many(["root-A", "root-B"],
                                lambda docs: order.setdefault(len(order), [d["id"] for d in docs]))
    assert sorted(order.values()) == sorted([[d["id"] for d in reversed(v)] for v in full.values()])


def test_newest_of_many_reads_one_doc_per_root_however_long_the_lineage(db):
    for i in range(40):
        api.create_artifact(db, _version("a%02d" % i, "root-A", content="a" * 2000))
    api.create_artifact(db, _version("b0", "root-B"))
    con = db.artifacts.db.conn()
    sent = []
    con.set_trace_callback(sent.append)
    try:
        got = db.artifacts.newest_of_many(["root-A", "root-B"], lambda docs: next(docs, None))
    finally:
        con.set_trace_callback(None)
    assert {k: v["id"] for k, v in got.items()} == {"root-A": "a39", "root-B": "b0"}
    # One statement for both roots, one row each: no older version's key or doc is read.
    assert len(sent) == 1, sent
    walked = db.artifacts.newest_of_many(["root-A"], lambda docs: {"ids": [d["id"] for d in docs]})
    assert walked["root-A"]["ids"] == ["a%02d" % i for i in reversed(range(40))]
    from mantle.db.vertex import LINEAGE_HEAD_SQL, LINEAGE_HEADS_SQL
    plan = con.execute("EXPLAIN QUERY PLAN " + LINEAGE_HEADS_SQL % ",".join([LINEAGE_HEAD_SQL] * 2),
                       ("root-A", "root-B")).fetchall()
    detail = " ".join(str(tuple(r)[-1]) for r in plan)
    assert "COVERING INDEX ix_v_lineage" in detail, detail
    assert "SCAN vertex" not in detail and "TEMP B-TREE" not in detail, detail


def test_newest_of_many_walks_past_the_head_once_without_repeating_it(db):
    for i in range(5):
        api.create_artifact(db, _version("w%d" % i, "root-W"))
    walk = []

    def pick(docs):
        for d in docs:
            walk.append(d["id"])
            if len(walk) == 1:  # a version written between the head read and the walk past it
                api.create_artifact(db, _version("w9", "root-W"))
        return None
    db.artifacts.newest_of_many(["root-W"], pick)
    assert walk == ["w4", "w3", "w2", "w1", "w0"], walk


def test_a_board_sized_member_listing_reads_one_row_per_member(db):
    """1500 members, each with a history, listed by content type as the Board lists its tickets:
    the store statements grow with the members walked, one per `MEMBER_CHUNK`, never with the
    versions behind them."""
    _mk_collection(db, "col-board")
    members, versions = 1500, 3
    for m in range(members):
        root = "root-%04d" % m
        for v in range(versions):
            api.create_artifact(db, _entity(
                aid="%s-v%d" % (root, v), root_id=root, collection_id="col-board",
                content_type="text/markdown" if m % 5 == 0 else "text/markdown; board=finished"))
        api.add_artifact_to_collection(db, "col-board", root)
    con = db.artifacts.db.conn()
    sent = []
    con.set_trace_callback(lambda sql: sent.append(sql) if "FROM vertex" in sql else None)
    try:
        live = [d for d in api.iter_collection_artifacts(db, "col-board", decrypt=False)
                if d.get("content_type") == "text/markdown"]
    finally:
        con.set_trace_callback(None)
    assert len(live) == members // 5
    assert all(d["id"].endswith("-v%d" % (versions - 1)) for d in live), "the newest version"
    assert len(sent) == -(-members // api.MEMBER_CHUNK), (len(sent), sent[:3])


def test_lineage_newest_first_is_versions_of_reversed_past_the_first_page(db):
    from mantle.db.vertex import LINEAGE_FIRST
    n = LINEAGE_FIRST * 2 + 3
    for i in range(n):
        api.create_artifact(db, _version("r%03d" % i, "root-L", collection="col-%d" % (i % 2)))
    want = [d["id"] for d in reversed(db.artifacts.versions_of("root-L"))]
    assert len(want) == n
    assert [d["id"] for d in db.artifacts.lineage_newest_first("root-L")] == want
    assert list(db.artifacts.lineage_newest_first("no-such-root")) == []


def test_lineage_newest_first_reads_the_index_and_no_doc(db):
    from mantle.db.vertex import LINEAGE_NEWEST_SQL
    for i in range(30):
        api.create_artifact(db, _version("q%02d" % i, "root-Q"))
    plan = db.artifacts.db.read().execute(
        "EXPLAIN QUERY PLAN " + LINEAGE_NEWEST_SQL, ("root-Q", 8, 0)).fetchall()
    detail = " ".join(str(tuple(r)[-1]) for r in plan)
    assert "COVERING INDEX ix_v_lineage" in detail, detail
    assert "TEMP B-TREE" not in detail, detail


def test_current_version_of_a_long_lineage_parses_one_doc(db, monkeypatch):
    from mantle.db import vertex
    for i in range(40):
        api.create_artifact(db, _version("h%02d" % i, "root-H"))
    parsed = []
    real = vertex.json.loads
    monkeypatch.setattr(vertex.json, "loads", lambda s, *a, **k: parsed.append(1) or real(s, *a, **k))
    got = db.artifacts.newest_of_many(["root-H"], api._member_pick("col-1", False))
    assert got["root-H"]["id"] == "h39"
    assert len(parsed) == 1, "the newest live version is the first doc read"
    walk = db.artifacts.lineage_newest_first
    drawn = []

    def counted(root):
        for d in walk(root):
            drawn.append(d["id"])
            yield d
    monkeypatch.setattr(db.artifacts, "lineage_newest_first", counted)
    assert api.get_current_in_collection(db, "col-1", "root-H").id == "h39"
    assert drawn == ["h39"], "the update path reads the head, not the history"


def test_current_in_collection_walks_past_newer_versions_elsewhere(db):
    api.create_artifact(db, _version("c1", "root-C", collection="col-1"))
    api.create_artifact(db, _version("c2", "root-C", collection="col-1", state="archived"))
    api.create_artifact(db, _version("c3", "root-C", collection="col-2"))
    assert api.get_current_in_collection(db, "col-1", "root-C").id == "c1"
    assert api.get_current_in_collection(db, "col-2", "root-C").id == "c3"
    assert api.get_current_in_collection(db, "col-3", "root-C") is None
    assert api.get_latest_live_artifact(db, "root-C").id == "c3"
    assert api.get_latest_live_artifact(db, "root-C", "col-1").id == "c1"


def test_the_lineage_placement_check_seeks_the_lineage_not_the_container(db):
    from mantle.db.vertex import LINEAGE_PLACED_SQL
    for i in range(30):
        api.create_artifact(db, _version("m%02d" % i, "root-%02d" % i))
    plan = db.artifacts.db.read().execute(
        "EXPLAIN QUERY PLAN " + LINEAGE_PLACED_SQL, ("root-01", "x", "col-1")).fetchall()
    detail = " ".join(str(tuple(r)[-1]) for r in plan)
    assert ("ix_v_root_id" in detail or "ix_v_lineage" in detail), detail
    assert "ix_v_collection" not in detail, detail
    api.create_artifact(db, _version("m01b", "root-01"))
    assert db.artifacts.db.read().execute(
        LINEAGE_PLACED_SQL, ("root-01", "m01b", "col-1")).fetchone() is not None
    assert db.artifacts.db.read().execute(
        LINEAGE_PLACED_SQL, ("root-01", "m01b", "col-2")).fetchone() is None
