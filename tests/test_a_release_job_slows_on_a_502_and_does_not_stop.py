"""A release job that writes to production goes at a settable rate, waits and tries again when
Origin answers 5xx (a 502 under load), and slows while Origin's health check answers slowly, so a
502 slows the job without stopping it (`mantle.system.pace`).

The ledger seed (`cosign_authority`) and each migration the release manifest runs take a pace.
"""
from __future__ import annotations

import json

import pytest

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api as la
from mantle.entities.grant import Grant

from mantle.clients.origin_key_share_client import AuthorityRefused, CustodianUnavailable
from mantle.db import reach_journal
from mantle.system import cosign_authority as ca
from mantle.system.pace import Pace, transient


class FakeOrigin:
    """Origin's batch route: a receipt per entry, `unchanged` for one it already holds."""

    def __init__(self):
        self.held, self.batches = {}, []

    def submit_bootstrap_entries(self, entries, *, credential):
        self.batches.append(len(entries))
        out = []
        for entry in entries:
            key = json.dumps(entry, sort_keys=True)
            if key not in self.held:
                seq = len(self.held) + 1
                self.held[key] = {"seq": seq, "entry_hash": f"h{seq}", "signature": "s", "kid": "k",
                                  "outcome": "appended"}
                out.append(self.held[key])
            else:
                out.append({**self.held[key], "outcome": "unchanged"})
        return out


@pytest.fixture
def db(tmp_path):
    d = la.LatticeDatabase(str(tmp_path / "c.db"), origin="c")
    la.add_artifact_to_collection(d, "W", "C", origin=True)
    la.add_artifact_to_collection(d, "C", "card", origin=True, propagate=["read"])
    for gid, who, res in (("g1", "alice", "W"), ("g2", "bob", "C")):
        la.create_grant(d, Grant(id=gid, resource_id=res, grantee_type="user", grantee_id=who,
                                 granted_by="alice", name="named", **{f"can_{a}": a == "read"
                                                                       for a in ACTIONS}))
    d.artifacts.put_artifact({"id": "master-key:W", "content_type":
                              "application/vnd.agience.master-key+json", "token": "t"})
    return d


class Clock:
    def __init__(self):
        self.t, self.slept = 0.0, []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def _pace(clock, **kw):
    return Pace(sleep=clock.sleep, clock=clock, **kw)


class Flaky(FakeOrigin):
    """Answers the first `fails` calls with a 502, as Origin did under co-sign load."""

    def __init__(self, fails):
        super().__init__()
        self.fails = fails

    def submit_bootstrap_entries(self, entries, *, credential):
        if self.fails:
            self.fails -= 1
            raise CustodianUnavailable("Origin answered 502 for bootstrap entries")
        return super().submit_bootstrap_entries(entries, credential=credential)


def test_a_502_slows_the_seed_and_it_finishes(db):
    clock = Clock()
    pace = _pace(clock, rate=100.0)
    origin = Flaky(fails=3)
    counts = ca.cosign(db, origin, "b", pace=pace)
    assert counts["appended"] == 5 and counts["retries"] == 3
    assert reach_journal.receipt_of_row(db.graph.db.read(), "grant:g2")["entry_hash"]
    assert [s for s in clock.slept if s >= 2] == [2.0, 4.0, 8.0], "it backs off, doubling"
    assert pace.factor == 1 / 8, "each 502 halves its speed"


def test_a_refusal_is_not_tried_again(db):
    class Refusing(FakeOrigin):
        def submit_bootstrap_entries(self, entries, *, credential):
            self.batches.append(len(entries))
            raise AuthorityRefused(401, "the window is closed")

    origin, clock = Refusing(), Clock()
    with pytest.raises(AuthorityRefused):
        ca.cosign(db, origin, "b", pace=_pace(clock))
    assert len(origin.batches) == 1 and clock.slept == []


def test_origin_down_past_every_try_stops_the_job_named():
    clock = Clock()
    pace = _pace(clock, tries=3)

    def down():
        raise CustodianUnavailable("Origin is unreachable (ConnectError)")
    with pytest.raises(CustodianUnavailable):
        pace.call(down)
    assert clock.slept == [2.0, 4.0]


def test_the_rate_holds_items_a_second():
    clock = Clock()
    pace = _pace(clock, rate=10.0)
    for _ in range(21):
        pace.tick()
    assert clock.t == pytest.approx(2.0)


def test_a_slow_health_check_slows_the_job_and_a_fast_one_restores_it():
    clock = Clock()
    took = [3.0]
    pace = _pace(clock, rate=10.0, probe=lambda: took[0], slow_s=1.0, probe_every_s=1.0)
    for _ in range(15):
        pace.tick()
    assert pace.factor < 1
    slowed = pace.factor
    took[0] = 0.05
    for _ in range(40):
        pace.tick()
    assert pace.factor == 1.0 and slowed < 1


def test_an_unpaced_job_still_slows_while_origin_is_slow():
    clock = Clock()
    pace = _pace(clock, probe=lambda: None, probe_every_s=0.0)
    pace.tick()
    t = clock.t
    pace.tick()
    assert clock.t > t


def test_transient_is_a_5xx_or_unreachable_and_never_a_refusal():
    assert transient(CustodianUnavailable("Origin answered 502"))
    assert transient(AuthorityRefused(503, "busy"))
    assert not transient(AuthorityRefused(403, "no"))
    assert not transient(ValueError("x"))
    try:
        try:
            raise CustodianUnavailable("Origin answered 502")
        except CustodianUnavailable as e:
            raise reach_journal.ReachChangeRefused("not written") from e
    except reach_journal.ReachChangeRefused as e:
        assert transient(e), "a journal flush that failed on a 502 is tried again"


def test_a_migration_s_writes_are_paced_and_a_502_at_commit_is_tried_again(db):
    """`writes(db)`: each artifact write a migration makes is a tick, and one whose reach change
    Origin answered 502 at commit (rolled back by the store) is tried again."""
    from mantle.system import drop_ungranteed_grants as dug

    store = db.artifacts
    real = store.delete_artifact
    calls = []

    def flaky_delete(aid, *a, **kw):
        calls.append(aid)
        if len(calls) == 1:
            try:
                raise CustodianUnavailable("Origin answered 502")
            except CustodianUnavailable as e:
                raise reach_journal.ReachChangeRefused("not written") from e
        return real(aid, *a, **kw)
    store.delete_artifact = flaky_delete
    doc = dict(store.get_artifact("g1"))
    doc["grantee_id"] = ""
    store.put_artifact(doc)
    clock = Clock()
    pace = _pace(clock, rate=5.0)
    with pace.writes(db):
        assert dug.drop_ungranteed_grants(db) == {"found": 1, "dropped": 1}
    assert calls == ["g1", "g1"] and pace.retries == 1 and 2.0 in clock.slept
    assert store.delete_artifact is flaky_delete, "the store's own writes are back after the block"


@pytest.mark.parametrize("module", ["seal_titles", "type_uploads", "reindex", "drop_ungranteed_grants",
                                    "drop_plaintext_index"])
def test_every_migration_the_release_runs_paces_its_writes(module):
    """The standard: each migration in the release manifest that writes rows runs its writes in a
    pace; one that writes no rows (a dropped table) has none to pace."""
    import importlib
    import inspect

    src = inspect.getsource(importlib.import_module(f"mantle.system.{module}").main)
    if module == "drop_plaintext_index":
        assert "put_artifact" not in inspect.getsource(importlib.import_module(f"mantle.system.{module}"))
        return
    assert "Pace.from_env(" in src and ".writes(db)" in src


def test_the_operators_seed_paces_its_grants():
    import inspect

    from mantle.services.seed_provisioning import platform_operators as po
    src = inspect.getsource(po.main)
    assert 'Pace.from_env("platform_operators").writes(db)' in src
