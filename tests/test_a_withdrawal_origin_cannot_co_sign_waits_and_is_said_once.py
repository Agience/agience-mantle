"""A withdrawal Mantle owes Origin and cannot get co-signed stays owed, is retried with back-off,
and is said once, not on every feed interval (B-9192).

On prod, in record mode, background work holds no key to co-sign with (`MasterKeyUnavailable`), so
each retry of an owed withdrawal took record mode's path for a change: an ALARM, then an answer as
though Origin had taken it. The retry dropped it, `reconcile` found it unconfirmed at Origin and
owed it again five seconds later, and the journal took about 130 ALARMs a minute. A withdrawal
writes nothing here, so one Origin was not asked about is still owed; and a retry that fails waits
twice as long as the last before the next.
"""
from __future__ import annotations

import logging

import pytest

from mantle.db import reach_journal
from mantle.search.mantle.custody import MasterKeyUnavailable
from mantle.services import authority_ledger

INVERSE = {"kind": "edge.remove", "src": "a", "dst": "b"}


@pytest.fixture(autouse=True)
def _clean():
    yield
    reach_journal.uninstall()


def test_a_withdrawal_with_no_key_to_co_sign_is_refused_and_not_written_on(monkeypatch, caplog):
    class Origin:
        def submit_entry(self, *a, **kw):
            raise AssertionError("never asked: there is no credential to ask with")

    def no_key(*a, **kw):
        raise MasterKeyUnavailable("background work ledger.retry under threshold")
    monkeypatch.setattr("mantle.search.mantle.threshold_custody.acting_credential", no_key)
    monkeypatch.setattr(authority_ledger, "_key_credential", lambda: None)
    monkeypatch.setattr(authority_ledger, "_system_id", lambda: "system")
    monkeypatch.setattr(authority_ledger, "core_decides", lambda entry, db=None: False)
    submitter = authority_ledger.Submitter(Origin(), "record")
    with caplog.at_level(logging.ERROR), pytest.raises(reach_journal.ReachChangeRefused):
        submitter.retry(INVERSE, 7)
    assert "ALARM" not in caplog.text, "a withdrawal is not a change record mode writes on"


def test_an_owed_withdrawal_is_retried_with_back_off_and_said_once(caplog):
    calls = []

    class Authority:
        fail = True

        def __call__(self, entry, **kw):
            return None

        def retry(self, entry, seq):
            calls.append(seq)
            if self.fail:
                raise reach_journal.ReachChangeRefused("no key for background work")

    authority = Authority()
    reach_journal.install(authority)
    reach_journal._owed_withdrawals[7] = INVERSE
    first = reach_journal._retrying.first
    with caplog.at_level(logging.WARNING):
        for at in (0.0, 5.0, first - 1, first, first + 5, 3 * first - 1, 3 * first):
            reach_journal.retry_due(None, now=at, patient=True)
    assert calls == [7, 7, 7], "at 0, after the first wait, then after twice that"
    assert caplog.text.count("not taken yet") == 1, "said once while what stops it is the same"
    assert reach_journal.due() == [(7, INVERSE)], "and still owed"
    reach_journal.retry_due(None, now=3 * first + 1)
    assert calls[-1:] == [7] and len(calls) == 4, "a retry before a change waits for nothing"

    authority.fail = False
    reach_journal.retry_due(None, now=20 * first, patient=True)   # past every wait
    assert reach_journal.due() == [] and 7 not in reach_journal._retrying


def test_the_wait_between_retries_stops_growing_at_its_most():
    class Authority:
        def __call__(self, entry, **kw):
            return None

        def retry(self, entry, seq):
            raise reach_journal.ReachChangeRefused("Origin is unreachable")

    reach_journal.install(Authority())
    reach_journal._owed_withdrawals[3] = INVERSE
    for at in range(0, 20 * 3600, 60):
        reach_journal.retry_due(None, now=float(at), patient=True)
    assert reach_journal._retrying.delay(3) == reach_journal._retrying.most
