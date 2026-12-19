"""A home node whose owner signed in and wrote there before it was enrolled minted the owner's
master key itself. Enrolling it from the source replaces that key with the source's: what was
written here under the node's own key is first moved onto its collections' keys, so every earlier
write still reads here. A row that has no collection key to move to refuses the enrolment, and the
node's own key stays.
"""
from __future__ import annotations

import os

import pytest

pyrage = pytest.importorskip("pyrage")

from mantle.search.mantle import oracle as o  # noqa: E402
from mantle.services.acting_principal import (  # noqa: E402
    ActingPrincipal, ForwardedCredential, reset_acting_principal, set_acting_principal)
from mantle.services.home_enrol import (  # noqa: E402
    EnrolRefused, export_bundle, import_bundle, rekey_own_writes)

from .test_each_collection_has_its_own_key import (  # noqa: E402,F401
    OWNER, FakeCas, _legacy_row, _readable, node)
from .test_home_node_enrolment import _Db, _Kek  # noqa: E402


class _OwnerReaches:
    def authorized(self, *, requester_id, **_):
        return requester_id == OWNER


def _bundle(source_master):
    """The source's bundle for OWNER, sealed to a fresh home identity."""
    db = _Db()
    store = o.LatticeMasterKeyStore(_Kek(0x11), lambda: db)
    store.put(OWNER, source_master)
    oracle = o.OracleService(store, grant_verifier=_OwnerReaches(), cache_ttl_s=0)
    identity = pyrage.x25519.Identity.generate()
    tok = set_acting_principal(ActingPrincipal(principal_id=OWNER, principal_type="user",
                                               credential=ForwardedCredential("owner-token")))
    try:
        bundle = export_bundle(OWNER, str(identity.to_public()), oracle=oracle,
                               collection_ids=[])
    finally:
        reset_acting_principal(tok)
    return bundle, str(identity)


def test_the_source_s_master_key_replaces_the_node_s_own_and_every_write_still_reads(node):  # noqa: F811 - the fixture imported above
    db, oracle, home_master, _clock = node
    cas = FakeCas()
    _legacy_row(db, home_master, "a1", "C", "one", cas=cas)
    _legacy_row(db, home_master, "a3", "C3", "three")
    source_master = os.urandom(32)
    bundle, identity = _bundle(source_master)

    result = import_bundle(oracle._store, bundle, identity,
                           rekey=rekey_own_writes(lambda: db, cas=cas.as_cas()))

    assert result == {"written": 0, "unchanged": 0, "replaced": 1}
    assert oracle._store.get(OWNER) == source_master
    assert _readable(db, "a1", cas)[1:] == ("t-a1", "body of a1")
    assert _readable(db, "a3")[1] == "t-a3"


def test_a_row_left_under_the_node_s_own_key_refuses_and_keeps_it(node):  # noqa: F811 - the fixture imported above
    _db, oracle, home_master, _clock = node
    bundle, identity = _bundle(os.urandom(32))
    with pytest.raises(EnrolRefused, match="1 row"):
        import_bundle(oracle._store, bundle, identity, rekey=lambda owner: 1)
    assert oracle._store.get(OWNER) == home_master


def test_without_a_rekey_a_different_master_key_still_refuses(node):  # noqa: F811 - the fixture imported above
    _db, oracle, home_master, _clock = node
    bundle, identity = _bundle(os.urandom(32))
    with pytest.raises(EnrolRefused, match="different key"):
        import_bundle(oracle._store, bundle, identity)
    assert oracle._store.get(OWNER) == home_master
