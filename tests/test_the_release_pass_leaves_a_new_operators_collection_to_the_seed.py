"""The release pass leaves a new operators collection to the seed route, which Origin co-signs.

B-978: the `platform_operators` migration carries no operator credential, so a collection it
wrote on a store whose changes to reach go to Origin was unknown to Origin's replica, and the
seed's creation edges into it were refused.
"""
from __future__ import annotations

import pytest


def _main_with(monkeypatch, *, ledger, exists, plane=""):
    from mantle.services import authority_ledger
    from mantle.services.seed_provisioning import platform_operators as po
    import mantle.services.dependencies as deps
    import mantle.services.peer_signing as ps
    import prism.trust.key_manager as km
    from mantle.services import platform_settings_service as pss
    from mantle import config

    monkeypatch.setenv("AGIENCE_PLANE", plane)
    monkeypatch.setattr(authority_ledger, "mode", lambda: ledger)
    monkeypatch.setattr(po, "ids", lambda: {po._COLLECTION_SLUG: "11111111-1111-4111-8111-111111111111"})
    monkeypatch.setattr(po, "_exists", lambda _db, _id: exists)
    calls = []
    monkeypatch.setattr(po, "ensure_platform_operators", lambda _db: calls.append("ensure") or True)
    monkeypatch.setattr(po, "grant_to_every_account", lambda _db: calls.append("grant") or {"accounts": 0, "granted": 0})
    monkeypatch.setattr(km, "init_encryption_key", lambda: None)
    monkeypatch.setattr(km, "init_nonce_secret", lambda: None)
    monkeypatch.setattr(ps, "init", lambda: None)
    monkeypatch.setattr(deps, "get_store_db", lambda: iter([object()]))
    monkeypatch.setattr(pss.settings, "load_all", lambda _db: None)
    monkeypatch.setattr(config, "set_settings_provider", lambda _f: None)
    monkeypatch.setattr(config, "load_settings_from_db", lambda: None)
    return po.main(), calls


@pytest.mark.parametrize("ledger", ["record", "enforce"])
def test_a_new_collection_is_left_to_the_seed_where_origin_co_signs(monkeypatch, ledger):
    assert _main_with(monkeypatch, ledger=ledger, exists=False) == (0, [])


@pytest.mark.parametrize("ledger, exists, plane", [
    ("record", True, ""),      # a collection the seed made: converged and granted
    ("off", False, ""),        # no Origin: the store makes it itself
    ("record", False, "rc"),   # the release candidate converges production's copy
])
def test_otherwise_the_pass_converges_and_grants(monkeypatch, ledger, exists, plane):
    assert _main_with(monkeypatch, ledger=ledger, exists=exists, plane=plane) == (0, ["ensure", "grant"])
