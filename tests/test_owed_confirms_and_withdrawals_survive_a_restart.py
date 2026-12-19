"""What Mantle owes Origin for its changes to reach survives a restart with no table of its own.

A confirmation Origin did not hear, and a withdrawal it did not take, are held in the process.
After a restart `reconcile` reads Origin's list of this service's unconfirmed entries and settles
each by the row here: a write that landed is confirmed, a widening that never landed is withdrawn,
and an entry younger than the grace is left to the write that may still be landing.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from mantle.db import lattice_api as la
from mantle.db import reach_journal
from mantle.services import authority_ledger
from .test_reach_changes_go_to_origin import FakeOrigin, _grant, db, person  # noqa: F401

OLD = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()


class ListingOrigin(FakeOrigin):
    """Origin that lists its unconfirmed entries, each with its body, and counts its feed reads."""

    def __init__(self):
        super().__init__()
        self.confirmed, self.confirm_down, self.created = set(), False, {}
        self.withdrawn, self.feed_reads = set(), 0

    def submit_entry(self, entry, **kw):
        receipt = super().submit_entry(entry, **kw)
        if kw.get("compensates") is not None:
            self.withdrawn.add(kw["compensates"])
        else:
            self.created[receipt["seq"]] = OLD
        return receipt

    def confirm_entries(self, seqs):
        from mantle.clients.origin_key_share_client import CustodianUnavailable
        if self.confirm_down:
            raise CustodianUnavailable("Origin is unreachable (ConnectError)")
        self.confirmed.update(seqs)

    def _row_key(self, e):
        if e["kind"] == "grant":
            return f"grant\n{e['grant_id']}"
        return f"edge\n{e['src']}\n{e['dst']}"

    def unconfirmed_entries(self):
        return [{"seq": s, "kind": e["kind"], "row_key": self._row_key(e), "entry_hash": "h",
                 "created_time": self.created[s], "body": e}
                for s, e in enumerate(self.entries, 1)
                if s not in self.confirmed and s not in self.withdrawn and s in self.created]

    def ledger_feed(self, after):
        self.feed_reads += 1
        return {"entries": [{"seq": s, "kind": e["kind"], "body": e}
                            for s, e in enumerate(self.entries, 1) if s > after]}


def _restart(origin):
    """A new process: nothing held in memory, the store and Origin as they were."""
    reach_journal.install(authority_ledger.Submitter(origin, "enforce"))


def test_a_confirmation_lost_to_a_restart_is_made_after_it_starts(db, person):  # noqa: F811
    origin = ListingOrigin()
    _restart(origin)
    db.artifacts.put_artifact({"id": "C1", "state": "live"})
    origin.confirm_down = True
    la.create_grant(db, _grant("g-1"))              # landed here; Origin did not hear the confirm
    assert sorted(reach_journal._owed) == [1]
    _restart(origin)                                # killed between the write and its confirm
    assert not reach_journal._owed
    origin.confirm_down = False
    assert authority_ledger.retry_outstanding(db) == 0      # startup reconcile
    assert origin.confirmed == {1}
    assert origin.unconfirmed_entries() == []


def test_a_widening_that_never_landed_is_withdrawn_after_a_restart(db, person, monkeypatch):  # noqa: F811
    origin = ListingOrigin()
    _restart(origin)
    origin.compensation_down = True
    real = reach_journal.write_receipts

    def then_fail(cur, done):
        real(cur, done)
        raise RuntimeError("disk full at commit")

    with monkeypatch.context() as m:
        m.setattr(reach_journal, "write_receipts", then_fail)
        with pytest.raises(RuntimeError):
            db.graph.add_edges([("C1", "m-1", "contains", {"is_origin": 1})])
    assert reach_journal.due() == [(1, {"kind": "edge.remove", "src": "C1", "dst": "m-1"})]
    _restart(origin)
    assert reach_journal.due() == []
    origin.compensation_down = False
    assert authority_ledger.retry_outstanding(db) == 0
    assert origin.compensations[-1] == ({"kind": "edge.remove", "src": "C1", "dst": "m-1"}, 1)
    assert 1 not in origin.confirmed


def test_a_young_entry_is_left_to_its_write(db, person):  # noqa: F811
    origin = ListingOrigin()
    _restart(origin)
    db.artifacts.put_artifact({"id": "C1", "state": "live"})
    origin.confirm_down = True
    la.create_grant(db, _grant("g-1"))
    origin.created[1] = datetime.now(timezone.utc).isoformat()
    _restart(origin)
    origin.confirm_down = False
    assert authority_ledger.retry_outstanding(db) == 0
    assert origin.confirmed == set(), "within the grace: its write may still be landing"
    assert origin.compensations == []


def test_a_pass_reads_no_ledger_page_however_long_an_entry_stays_unsettled(db, person):  # noqa: F811
    """An entry that never settles here (a narrowing left for the operator) is judged by the body
    Origin lists with it: a reconcile every feed interval reads no feed page for it. Each read was
    a page of the whole ledger, and a few such entries kept Origin serving pages five times a second."""
    origin = ListingOrigin()
    _restart(origin)
    db.artifacts.put_artifact({"id": "C1", "state": "live"})
    db.graph.add_edges([("C1", "m-1", "contains", {"is_origin": 1})])     # entry 1, confirmed
    origin.confirm_down = True
    origin.submit_entry({"kind": "edge.remove", "src": "C1", "dst": "m-1"}, credential="c")  # 2: not here
    origin.confirm_down = False
    for _ in range(3):
        authority_ledger.retry_outstanding(db)
    assert [e["seq"] for e in origin.unconfirmed_entries()] == [2], "left for the operator"
    assert origin.feed_reads == 0


def test_the_due_tables_are_gone_from_a_store_made_before(tmp_path):
    path = tmp_path / "old.db"
    store = la.LatticeDatabase(str(path), origin="j")
    del store
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE authority_confirm_due (seq INTEGER PRIMARY KEY)")
    c.execute("CREATE TABLE authority_compensation_due (seq INTEGER PRIMARY KEY, entry TEXT)")
    c.execute("PRAGMA user_version = 1")
    c.commit()
    c.close()
    la.LatticeDatabase(str(path), origin="j")
    c = sqlite3.connect(path)
    names = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    c.close()
    assert not names & {"authority_confirm_due", "authority_compensation_due"}
