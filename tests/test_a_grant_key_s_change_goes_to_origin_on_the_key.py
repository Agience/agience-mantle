"""An agent's change to reach on a grant key goes to Origin on the key itself.

Origin checks the key against the key entry it holds and co-signs only what the key's members
reach, and a refusal is never written. A key Origin did not mint (one Mantle minted) is one Origin
cannot verify: in record mode its change is written with the alarm, under enforce it is refused.
The key's token is held for the ledger alone: it is never the credential for a key-share release.
"""
from __future__ import annotations

import pytest

from mantle.db import lattice_api as la
from mantle.db import reach_journal
from mantle.services import authority_ledger
from mantle.services.acting_principal import (
    ActingPrincipal, ForwardedCredential, acting_as, acting_from_auth, reset_acting_principal,
    set_acting_principal)
from mantle.services.dependencies import AuthContext, grant_key_credential

from .test_reach_changes_go_to_origin import FakeOrigin, _edge

TOKEN = "agk_" + "s" * 40


@pytest.fixture
def db(tmp_path):
    return la.LatticeDatabase(str(tmp_path / "k.db"), origin="k")


@pytest.fixture(autouse=True)
def _no_ledger_after():
    yield
    reach_journal.uninstall()


def _key_auth():
    return AuthContext(principal_id="key-1", principal_type="grant_key", user_id=None,
                       grant_key_id="key-1")


@pytest.fixture
def key():
    auth = _key_auth()
    tok = set_acting_principal(acting_from_auth(
        auth, key_credential=grant_key_credential(f"Bearer {TOKEN}", auth)))
    yield
    reset_acting_principal(tok)


@pytest.mark.parametrize("mode", ["record", "enforce"])
def test_a_key_s_edge_is_co_signed_on_the_key(db, key, mode):
    origin = FakeOrigin()
    reach_journal.install(authority_ledger.Submitter(origin, mode))
    la.add_artifact_to_collection(db, "C1", "m-1")
    assert origin.credentials == [TOKEN]
    assert _edge(db, "C1", "m-1") is not None


def test_the_key_stays_with_the_key_acting_again(db, key):
    origin = FakeOrigin()
    reach_journal.install(authority_ledger.Submitter(origin, "record"))
    with acting_as("key-1", principal_type="grant_key", source="request"):
        la.add_artifact_to_collection(db, "C1", "m-1")
    assert origin.credentials == [TOKEN]


def test_a_key_origin_refuses_is_not_written(db, key):
    origin = FakeOrigin(refuse=lambda e: True)
    reach_journal.install(authority_ledger.Submitter(origin, "record"))
    with pytest.raises(reach_journal.ReachChangeRefused):
        la.add_artifact_to_collection(db, "C1", "m-1")
    assert _edge(db, "C1", "m-1") is None


class _UnmintedKey(FakeOrigin):
    """Origin answering for a key it did not mint: it does not recognise the credential."""

    def submit_entry(self, entry, **kw):
        from mantle.clients.origin_key_share_client import AuthorityRefused
        raise AuthorityRefused(401, "a grant key Origin did not mint changes nothing here")


def test_a_key_origin_did_not_mint_is_written_with_the_alarm_in_record_mode(db, key, caplog):
    import logging
    reach_journal.install(authority_ledger.Submitter(_UnmintedKey(), "record"))
    with caplog.at_level(logging.ERROR, logger="mantle.services.authority_ledger"):
        la.add_artifact_to_collection(db, "C1", "m-1")
    assert _edge(db, "C1", "m-1") is not None
    assert any("ALARM" in r.getMessage() and "does not recognise" in r.getMessage()
               for r in caplog.records)


def test_a_key_origin_did_not_mint_is_refused_under_enforce(db, key):
    reach_journal.install(authority_ledger.Submitter(_UnmintedKey(), "enforce"))
    with pytest.raises(reach_journal.ReachChangeRefused):
        la.add_artifact_to_collection(db, "C1", "m-1")
    assert _edge(db, "C1", "m-1") is None


def test_the_key_is_read_from_an_artifact_prefixed_bearer_and_only_for_a_key():
    assert grant_key_credential(f"art-1:{TOKEN}", _key_auth()).token == TOKEN
    person = AuthContext(principal_id="ann", principal_type="user", user_id="ann")
    assert grant_key_credential(TOKEN, person) is None
    assert acting_from_auth(person, key_credential=ForwardedCredential(TOKEN)).key_credential is None


def test_the_key_is_never_shown_for_a_share(key):
    from mantle.search.mantle.threshold_custody import GrantKeyCannotOpenShare, acting_credential
    with pytest.raises(GrantKeyCannotOpenShare):
        acting_credential("key-1", None)


def test_the_key_never_appears_in_a_repr(key):
    from mantle.services.acting_principal import current_acting_principal
    acting = current_acting_principal()
    assert isinstance(acting, ActingPrincipal) and TOKEN not in repr(acting)
