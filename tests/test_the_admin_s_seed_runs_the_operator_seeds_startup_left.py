"""The seeds that write as the platform operator (its mail sender and OAuth clients) answer not done
while no operator is known, which on a fresh node lasts until its first admin is made, after Mantle has
started. Startup runs them once and answers what is not done; the admin's platform seed runs them again
(`on_request`), so nothing waits on a timer."""
from __future__ import annotations

import contextlib

from mantle.services.seed_provisioning import operator_seeds


class _Seed:
    def __init__(self, ready_after: int):
        self.calls, self.ready_after = 0, ready_after

    def __call__(self, db) -> bool:
        self.calls += 1
        return self.calls > self.ready_after


def _quiet(monkeypatch):
    import mantle.services.system_identity as si
    monkeypatch.setattr(si, "system_acting_context", lambda scope: contextlib.nullcontext())


def test_startup_runs_each_seed_once_and_answers_what_is_not_done(monkeypatch):
    _quiet(monkeypatch)
    mail, oauth = _Seed(0), _Seed(1)
    monkeypatch.setattr(operator_seeds, "_seeds", lambda: (("mail", mail), ("oauth", oauth)))
    assert [s for s, _ in operator_seeds.start(None)] == ["oauth"]
    assert mail.calls == 1 and oauth.calls == 1


def test_a_seed_that_raises_counts_as_not_done(monkeypatch):
    _quiet(monkeypatch)

    def boom(db):
        raise RuntimeError("no operator")
    assert [s for s, _ in operator_seeds.run(None, [("boom", boom)])] == ["boom"]


def test_the_admin_s_seed_runs_what_startup_left(monkeypatch):
    _quiet(monkeypatch)
    oauth = _Seed(1)
    monkeypatch.setattr(operator_seeds, "_seeds", lambda: (("oauth", oauth),))
    monkeypatch.setattr(operator_seeds, "credential_ids", lambda: [])
    import mantle.services.seed_provisioning.platform_email as pe
    monkeypatch.setattr(pe, "record_seals", lambda db, ids: [])
    assert operator_seeds.start(None)
    assert operator_seeds.on_request(None) == [] and oauth.calls == 2
