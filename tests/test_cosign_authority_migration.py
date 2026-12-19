"""`mantle.system.cosign_authority` co-signs the authority this node already holds at Origin, once,
on the operator's bootstrap credential, and keeps each receipt beside its row.

Origin's replica holds only co-signed entries, so what was granted before the ledger existed is
invisible to Origin's release check until this runs. It submits every containment edge, then every
key principal's root, then every grant, as bootstrap entries; a second run appends nothing. A
member with more than one creation edge (a move, before the store kept one) does not stop it: the
edge Mantle reads as the creation edge goes as one, the others as secondary containment.
"""
from __future__ import annotations

import json

import pytest

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api as la
from mantle.db import reach_journal
from mantle.entities.grant import Grant
from mantle.system import cosign_authority as ca


class FakeOrigin:
    """Holds what it was sent; answers `unchanged` for an entry it already holds."""

    def __init__(self):
        self.held, self.calls, self.batches = {}, [], []

    def submit_entry(self, entry, *, credential, bootstrap=False, proof=None, compensates=None):
        self.calls.append((entry["kind"], credential, bootstrap))
        key = json.dumps(entry, sort_keys=True)
        if key in self.held:
            return {**self.held[key], "outcome": "unchanged"}
        seq = len(self.held) + 1
        self.held[key] = {"seq": seq, "entry_hash": f"h{seq}", "signature": "s", "kid": "k"}
        return {**self.held[key], "outcome": "appended"}

    def submit_bootstrap_entries(self, entries, *, credential):
        """Origin's batch route: each entry as `submit_entry` answers it; a refusal is answered
        in place, and one that is not a malformed entry ends the call."""
        from mantle.clients.origin_key_share_client import AuthorityRefused

        self.batches.append(len(entries))
        out = []
        for entry in entries:
            try:
                out.append(self.submit_entry(entry, credential=credential, bootstrap=True))
            except AuthorityRefused as exc:
                out.append({"outcome": "refused", "status": exc.status, "detail": exc.detail})
                if exc.status != 400:
                    break
        return out


@pytest.fixture
def db(tmp_path):
    d = la.LatticeDatabase(str(tmp_path / "c.db"), origin="c")
    la.add_artifact_to_collection(d, "W", "C", origin=True)
    la.add_artifact_to_collection(d, "C", "card", origin=True, propagate=["read"])
    la.add_artifact_to_collection(d, "W", "link", origin=False, relationship="cites")
    for gid, who, res in (("g1", "alice", "W"), ("g2", "bob", "C")):
        la.create_grant(d, Grant(id=gid, resource_id=res, grantee_type="user", grantee_id=who,
                                 granted_by="alice", name="named", **{f"can_{a}": a == "read"
                                                                       for a in ACTIONS}))
    d.artifacts.put_artifact({"id": "master-key:W", "content_type":
                              "application/vnd.agience.master-key+json", "token": "t"})
    return d


def _receipt(db, key):
    return reach_journal.receipt_of_row(db.graph.db.read(), key)


def test_a_dry_run_plans_edges_roots_and_grants_and_sends_nothing(db):
    p = ca.plan(db)
    assert sorted((e["src"], e["dst"], e["propagate"]) for e in p["edges"]) == [
        ("C", "card", ["read"]), ("W", "C", None)]                 # the link is not containment
    assert p["roots"] == [{"kind": "root", "principal_id": "W", "root_id": "W"}]
    assert sorted(e["grant_id"] for e in p["grants"]) == ["g1", "g2"]
    assert all("name" not in e for e in p["grants"]) and p["secondary"] == 0


def test_it_submits_in_order_as_bootstrap_on_the_bootstrap_credential(db):
    origin = FakeOrigin()
    counts = ca.cosign(db, origin, "bootstrap-token")
    kinds = [k for k, _, _ in origin.calls]
    assert kinds == ["edge.add", "edge.add", "root", "grant", "grant"]
    assert all(c == "bootstrap-token" and b is True for _, c, b in origin.calls)
    assert counts["appended"] == 5 and counts["unchanged"] == 0


def test_receipts_are_kept_beside_the_rows(db):
    ca.cosign(db, FakeOrigin(), "bootstrap-token")
    assert _receipt(db, "grant:g1")["entry_hash"]
    assert _receipt(db, "edge:C card")["entry_hash"]
    edge = next(e for e in db.graph.edges_of("card", direction="in") if e["src"] == "C")
    assert la._prop_mask(edge) == ["read"]                         # the row is untouched


def test_a_second_run_sends_nothing_origin_co_signed(db):
    """Each receipt kept says Origin co-signed that row: an edge or grant with one is not stated
    again. A key root keeps no receipt; Origin answers it `unchanged`."""
    origin = FakeOrigin()
    ca.cosign(db, origin, "bootstrap-token")
    origin.calls.clear()
    counts = ca.cosign(db, origin, "bootstrap-token")
    assert [k for k, _, _ in origin.calls] == ["root"]
    assert counts["held"] == 4 and counts["appended"] == 0 and counts["unchanged"] == 1


def test_the_pending_ids_are_what_origin_filters_and_only_those_are_stated(db):
    """Once Origin has ordinary entries it accepts a bootstrap only for ids it has not seen and
    the window lists: the run states only entries all of whose ids it was given."""
    assert ca.pending_ids(db) == ["C", "W", "card", "g1", "g2"]
    origin = FakeOrigin()
    counts = ca.cosign(db, origin, "b", only={"W", "C", "g1"})
    sent = sorted(k for k, _, _ in origin.calls)
    assert sent == ["edge.add", "grant", "root"]             # W->C, g1 on W, W's root
    assert counts["left_out"] == 2                           # C->card (card is not given), g2
    assert counts["left_out_by_kind"] == {"edges": 1, "roots": 0, "grants": 1}
    assert counts["left_out_grantees"] == {"bob": 1}       # g2 is bob's


def test_a_collection_origin_has_not_seen_goes_under_one_it_has(db):
    """W is a collection Origin holds, so it is not listed; C, made before the ledger, and its
    card are. W->C states only C, so it goes with C->card, and C comes into Origin's replica with
    its place: every later edge from C is then one Origin can co-sign."""
    origin = FakeOrigin()
    counts = ca.cosign(db, origin, "b", only={"C", "card"})
    sent = sorted(json.loads(k)["dst"] for k in origin.held if json.loads(k)["kind"] == "edge.add")
    assert sent == ["C", "card"]
    assert counts["left_out_by_kind"]["edges"] == 0


def test_a_member_with_two_creation_edges_goes_with_one(db):
    """A move written before the store kept one creation edge per member."""
    db.graph.add_edges([("W", "card", "contains", {"is_origin": 1})])
    p = ca.plan(db)
    card = [e for e in p["edges"] if e["dst"] == "card"]
    chosen = la.get_origin_parent(db, "card")[0]          # what Mantle reads as its creation
    other = ({"C", "W"} - {chosen}).pop()
    assert sorted((e["src"], e["origin"]) for e in card) == sorted([(chosen, True),
                                                                     (other, False)])
    assert p["secondary"] == 1
    assert ca.cosign(db, FakeOrigin(), "b")["secondary"] == 1


def test_the_counts_are_the_stores_own_and_move_with_what_it_gains(db):
    """What promote compares between two readings, without planning the lattice."""
    before = ca.store_counts(db)
    assert before == {"edges": 2, "roots": 1, "grants": 2}             # the link is not containment
    la.add_artifact_to_collection(db, "C", "card2", origin=True)
    la.create_grant(db, Grant(id="g3", resource_id="C", grantee_type="user", grantee_id="carol",
                              granted_by="alice", name="n", can_read=True))
    assert ca.store_counts(db) == {"edges": 3, "roots": 1, "grants": 3}


def test_a_store_whose_edge_labels_are_not_measured_has_no_count(db, monkeypatch):
    """An absent counter is no count: promote then decides by the plan."""
    monkeypatch.setattr(db.graph, "count_edges_by_label", lambda label: None)
    assert ca.store_counts(db) is None


def test_the_count_mode_needs_no_credential_and_reads_no_plan(db, monkeypatch, capsys):
    import mantle.services.dependencies as deps
    import prism.trust.key_manager as km
    from mantle.services import peer_signing

    monkeypatch.setattr(deps, "get_store_db", lambda: iter([db]))
    monkeypatch.setattr(km, "init_encryption_key", lambda: None)
    monkeypatch.setattr(km, "init_nonce_secret", lambda: None)
    monkeypatch.setattr(peer_signing, "init", lambda: None)
    monkeypatch.setattr(ca, "plan", lambda *a, **k: pytest.fail("--count planned the lattice"))
    assert ca.main(["--count"]) == 0
    assert capsys.readouterr().out.strip() == "mantle counts: edges=2 roots=1 grants=2"


def test_the_cli_needs_the_bootstrap_credential_unless_it_is_a_dry_run():
    with pytest.raises(SystemExit):
        ca.main([])


def test_a_malformed_row_is_counted_by_reason_and_the_run_goes_on(db):
    """2026-11-09, the RC's seed rehearsal: production holds a grant with no grantee, which Origin
    refuses as malformed (400). It reaches no one; the run counts it and states the rest. Any other
    refusal still stops the run."""
    from mantle.clients.origin_key_share_client import AuthorityRefused

    class Picky(FakeOrigin):
        def submit_entry(self, entry, **kw):
            if entry.get("grant_id") == "g1":
                raise AuthorityRefused(400, "grantee_id must be a non-empty string of at most 128")
            return super().submit_entry(entry, **kw)

    origin = Picky()
    counts = ca.cosign(db, origin, "b")
    assert counts["malformed"] == 1 and counts["malformed_by_kind"]["grants"] == 1
    assert counts["malformed_by_reason"] == {"grantee_id must be a non-empty string of at most 128": 1}
    assert counts["appended"] == 4

    class Refusing(FakeOrigin):
        def submit_entry(self, entry, **kw):
            raise AuthorityRefused(403, "a bootstrap window that lists ids states those ids only")

    with pytest.raises(AuthorityRefused):
        ca.cosign(db, Refusing(), "b")


def test_a_row_origin_already_holds_is_counted_and_the_run_goes_on(db, monkeypatch):
    """2026-12-06, every production seed pass: a grant Origin holds from an ordinary entry, with no
    receipt kept here, is refused as one the ledger already holds. Origin has it, so the run counts
    it and states the rest, the rows after it in the same call included (Origin ends a call at
    such a refusal)."""
    from mantle.clients.origin_key_share_client import AuthorityRefused

    class Holding(FakeOrigin):
        held_grant = None

        def submit_entry(self, entry, **kw):
            if entry["kind"] == "grant" and self.held_grant in (None, entry["grant_id"]):
                self.held_grant = entry["grant_id"]         # the first grant sent, then always
                raise AuthorityRefused(403, "a grant the ledger already holds is not restated by "
                                            "a bootstrap")
            return super().submit_entry(entry, **kw)

    origin = Holding()
    counts = ca.cosign(db, origin, "b")
    assert counts["held_at_origin"] == 1 and counts["held_at_origin_by_kind"]["grants"] == 1
    assert counts["appended"] == 4
    other = ({"g1", "g2"} - {origin.held_grant}).pop()
    assert other in {json.loads(k).get("grant_id") for k in origin.held}
    assert origin.batches == [5, 1]         # the grant after the held one went again


def test_entries_go_to_origin_many_to_a_call(db, monkeypatch):
    """One call carries up to `BOOTSTRAP_CHUNK` entries; the receipts before a refusal that stops
    the run are kept."""
    from mantle.clients import origin_key_share_client as oc

    monkeypatch.setattr(oc, "BOOTSTRAP_CHUNK", 2)
    origin = FakeOrigin()
    assert ca.cosign(db, origin, "b")["appended"] == 5
    assert origin.batches == [2, 2, 1]

    class StopsAtGrants(FakeOrigin):
        def submit_entry(self, entry, **kw):
            if entry["kind"] == "grant":
                raise oc.AuthorityRefused(403, "not in the window")
            return super().submit_entry(entry, **kw)

    db2 = db
    with db2.graph.db.write() as cur:                    # every row's receipt taken away
        cur.execute("UPDATE vertex SET doc = json_remove(doc, '$.authority')")
        cur.execute("UPDATE edge SET props = json_remove(props, '$.authority') "
                    "WHERE props IS NOT NULL")
    with pytest.raises(oc.AuthorityRefused):
        ca.cosign(db2, StopsAtGrants(), "b")
    assert _receipt(db2, "edge:C card")["entry_hash"]
    assert _receipt(db2, "grant:g1") is None


def test_pending_is_linear_in_the_rows_co_signed_before(db):
    """A store whose rows mostly carry their receipts already (every change journaled since) is
    read in one pass: 40,000 co-signed edges take well under a second, not the hours a check of each
    entry against a list of the co-signed ones took."""
    import time

    n = 40_000
    edges = [{"kind": "edge.add", "src": "W", "dst": f"n{i}", "origin": True, "propagate": None}
             for i in range(n)]
    receipt = '{"authority": {"seq": 1, "entry_hash": "h", "signature": "s", "kid": "k"}}'
    with db.graph.db.write() as cur:                     # rows that carry their receipt
        cur.executemany("INSERT INTO edge(edge_key, src, dst, label, props) VALUES(?,?,?,?,?)",
                        [(f"k{i}".encode(), "W", f"n{i}", "contains", receipt)
                         for i in range(n - 1)])
    started = time.monotonic()
    left = ca.pending(db, {"edges": edges, "roots": [], "grants": [], "secondary": 0})
    assert time.monotonic() - started < 5
    assert [e["dst"] for e in left["edges"]] == [f"n{n - 1}"] and left["held"] == n - 1


def test_a_long_run_says_where_it_is(caplog):
    t = [0.0]
    p = ca.Progress(100, clock=lambda: t[0])
    with caplog.at_level("INFO", logger="mantle.system.cosign_authority"):
        for _ in range(40):
            p.step("edges")
            t[0] += 1.0
        p.done()
    lines = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("co-sign: 15/100 (15%), at edges; 1.0/s, about 85s left") for m in lines)
    assert lines[-1] == "co-sign: 40/100 in 40.0s"


def test_a_run_told_its_ids_plans_only_what_touches_them_without_a_full_scan(db, monkeypatch):
    """Each seed pass replanned the whole 20 GB store (about 12 of its 30 window minutes)
    before it posted. Told its ids, the plan reads only the edges with a listed end, the roots of
    listed principals and the grants naming a listed id."""
    full = ca.plan(db)
    monkeypatch.setattr(ca, "_contains_edges", lambda d: (_ for _ in ()).throw(AssertionError("full scan")))
    monkeypatch.setattr(ca, "IDS_CHUNK", 1)                   # several chunks, each edge once
    only = {"W", "C", "g1"}
    p = ca.plan(db, only)
    touches = lambda e: bool(set(ca.entry_ids(e)) & only)
    for g in ("edges", "roots", "grants"):
        assert sorted(map(repr, p[g])) == sorted(repr(e) for e in full[g] if touches(e)), g
    assert ca.plan(db, {"nobody"}) == {"edges": [], "roots": [], "grants": [], "secondary": 0}


def test_a_run_told_its_ids_states_what_a_full_plan_would_have(db, monkeypatch):
    origin = FakeOrigin()
    monkeypatch.setattr(ca, "_contains_edges", lambda d: (_ for _ in ()).throw(AssertionError("full scan")))
    counts = ca.cosign(db, origin, "b", only={"W", "C", "card", "g1", "g2"})
    assert sorted(k for k, _, _ in origin.calls) == ["edge.add", "edge.add", "grant", "grant", "root"]
    assert counts["left_out"] == 0
