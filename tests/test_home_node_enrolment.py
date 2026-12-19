"""The home node holds its own key custody, enrolled once by the owner.

The owner's keys reach the home node only sealed to a recipient the home node made, on the
owner's own sign-in; they never reach it through sync.
"""
from __future__ import annotations

import asyncio
import base64
import os

import pytest

pyrage = pytest.importorskip("pyrage")

from fastapi import HTTPException  # noqa: E402

from mantle.mesh import sync  # noqa: E402
from mantle.search.mantle import oracle as orc  # noqa: E402
from mantle.search.mantle.oracle import LatticeMasterKeyStore, collection_key_id  # noqa: E402
from mantle.search.mantle.threshold_custody import SHARE_CONTENT_TYPE  # noqa: E402
from mantle.services import home_enrol  # noqa: E402
from mantle.services.acting_principal import (  # noqa: E402
    ActingPrincipal, ForwardedCredential, reset_acting_principal, set_acting_principal)
from mantle.services.home_enrol import EnrolRefused, export_bundle, import_bundle  # noqa: E402

OWNER = "owner-1"


class _Kek:
    """A KEK of its own per node: a fixed XOR pad, enough to tell two nodes' rows apart."""

    def __init__(self, pad: int) -> None:
        self._pad = pad

    def wrap(self, plaintext: bytes) -> str:
        return bytes(b ^ self._pad for b in plaintext).hex()

    def unwrap(self, token: str) -> bytes:
        return bytes(b ^ self._pad for b in bytes.fromhex(token))


class _Artifacts:
    def __init__(self):
        self.docs = {}

    def put_artifact(self, doc):
        self.docs[doc["id"]] = dict(doc)

    def get_artifact(self, artifact_id):
        return self.docs.get(artifact_id)


class _Db:
    def __init__(self):
        self.artifacts = _Artifacts()


class _OwnerReaches:
    """The owner reaches what they created; no one else reaches anything."""

    def authorized(self, *, requester_id, requester_type, principal_id, collection_id, action,
                   **_):
        return requester_id == OWNER


def _node(pad: int):
    db = _Db()
    return db, LatticeMasterKeyStore(_Kek(pad), lambda: db)


@pytest.fixture()
def source():
    db, store = _node(0x11)
    master, ck_a, ck_b = os.urandom(32), os.urandom(32), os.urandom(32)
    store.put(OWNER, master)
    store.put(collection_key_id("col-a"), ck_a)
    store.put(collection_key_id("col-b"), ck_b)
    oracle = orc.OracleService(store, grant_verifier=_OwnerReaches(), cache_ttl_s=0)
    return oracle, {OWNER: master, collection_key_id("col-a"): ck_a,
                    collection_key_id("col-b"): ck_b}


def _acting(principal_id=OWNER, **kw):
    kw.setdefault("credential", ForwardedCredential("owner-token"))
    return ActingPrincipal(principal_id=principal_id, principal_type=kw.pop("principal_type",
                                                                            "user"), **kw)


def _as(principal):
    class _Ctx:
        def __enter__(self):
            self._tok = set_acting_principal(principal)

        def __exit__(self, *a):
            reset_acting_principal(self._tok)
    return _Ctx()


def _export(oracle, acting=None, cols=("col-a", "col-b", "col-none")):
    identity = pyrage.x25519.Identity.generate()
    with _as(acting or _acting()):
        bundle = export_bundle(OWNER, str(identity.to_public()), oracle=oracle,
                               collection_ids=list(cols))
    return bundle, str(identity)


def test_an_export_and_import_round_trip_and_the_home_node_opens_with_its_own_kek(source):
    oracle, keys = source
    bundle, identity = _export(oracle)
    assert {e["id"] for e in bundle["keys"]} == {"master-key:" + k for k in keys}
    assert all(base64.b64decode(e["sealed"]) for e in bundle["keys"])
    assert not any(k.hex() in str(bundle) for k in keys.values())   # nothing leaves unsealed

    home_db, home = _node(0x5A)
    assert import_bundle(home, bundle, identity) == {"written": 3, "unchanged": 0, "replaced": 0}
    for key_id, key in keys.items():
        assert home.get(key_id) == key
    # the home node's rows are under its own KEK, not a copy of the source's rows
    row = home_db.artifacts.docs["master-key:" + OWNER]
    try:
        under_source_kek = LatticeMasterKeyStore(_Kek(0x11), lambda: home_db).get(OWNER)
    except Exception:  # noqa: BLE001 - a row that does not open under the source's KEK
        under_source_kek = None
    assert under_source_kek != keys[OWNER]
    assert row["content_type"] == LatticeMasterKeyStore.CONTENT_TYPE


def test_an_owner_enrolled_before_any_write_holds_the_source_s_one_master_key_on_both_nodes():
    """B-9249: a fresh owner has no master key on the source yet. The export mints it there, so the
    home node takes that one, and a write on either node is under the same key."""
    _src_db, src = _node(0x11)
    oracle = orc.OracleService(src, grant_verifier=_OwnerReaches(), cache_ttl_s=0)
    bundle, identity = _export(oracle, cols=())
    assert src.get(OWNER) is not None and [e["id"] for e in bundle["keys"]] == ["master-key:" + OWNER]

    _home_db, home = _node(0x5A)
    import_bundle(home, bundle, identity)
    write = orc.KeyRequest(requester_id=OWNER, purpose=orc.KeyPurpose.GRANT, requester_type="user",
                           action="read", may_create=True)
    at_home = orc.OracleService(home, grant_verifier=_OwnerReaches(), cache_ttl_s=0)
    with _as(_acting()):
        assert at_home.get_or_create_master_key(OWNER, write) == src.get(OWNER) == \
            oracle.get_or_create_master_key(OWNER, write), "one master key, the source's, on both nodes"


def test_a_second_import_changes_nothing(source):
    oracle, _keys = source
    bundle, identity = _export(oracle)
    _db, home = _node(0x5A)
    import_bundle(home, bundle, identity)
    assert import_bundle(home, bundle, identity) == {"written": 0, "unchanged": 3, "replaced": 0}


def test_a_row_holding_a_different_key_refuses_the_whole_bundle(source):
    oracle, _keys = source
    bundle, identity = _export(oracle)
    home_db, home = _node(0x5A)
    home.put(collection_key_id("col-b"), os.urandom(32))
    with pytest.raises(EnrolRefused, match="different key"):
        import_bundle(home, bundle, identity)
    assert set(home_db.artifacts.docs) == {"master-key:" + collection_key_id("col-b")}


def test_a_bundle_opens_only_with_the_home_nodes_identity(source):
    oracle, _keys = source
    bundle, _identity = _export(oracle)
    _db, home = _node(0x5A)
    with pytest.raises(EnrolRefused, match="does not open"):
        import_bundle(home, bundle, str(pyrage.x25519.Identity.generate()))


def test_an_entry_relabelled_to_another_row_is_refused(source):
    oracle, _keys = source
    bundle, identity = _export(oracle)
    entry = next(e for e in bundle["keys"] if e["id"].endswith("col-a"))
    entry["id"] = "master-key:" + collection_key_id("col-z")
    _db, home = _node(0x5A)
    with pytest.raises(EnrolRefused, match="another row"):
        import_bundle(home, bundle, identity)


def test_someone_else_cannot_export_the_owners_keys(source):
    oracle, _keys = source
    with pytest.raises(EnrolRefused, match="owner"):
        _export(oracle, acting=_acting("someone-else"))


@pytest.mark.parametrize("acting", [
    _acting(credential=None),                                  # background work, no sign-in
    _acting(principal_type="grant_key"),
    _acting(narrowed="ember"),
    _acting(scope="artifacts:read"),
    _acting(actor="agience-server-persona"),                   # a persona's delegation
    _acting(source="seed"),
], ids=["no-credential", "grant-key", "narrowed", "scoped", "persona", "seed"])
def test_only_the_owners_own_credential_exports(source, acting):
    oracle, _keys = source
    with pytest.raises(EnrolRefused, match="own sign-in"):
        _export(oracle, acting=acting)


def test_a_bad_recipient_is_refused(source):
    oracle, _keys = source
    with _as(_acting()), pytest.raises(EnrolRefused, match="recipient"):
        export_bundle(OWNER, "not-a-recipient", oracle=oracle, collection_ids=[])


def test_a_home_node_takes_the_keys_of_what_the_owner_reaches_a_share_included(monkeypatch):
    from mantle.db import access, typed_fetch

    monkeypatch.setattr(typed_fetch, "list_by_content_type",
                        lambda arts, ct: [{"id": "c1", "created_by": OWNER}])
    monkeypatch.setattr(access, "reachable_collections", lambda db, owner: {"c1", "shared-by-ann"})
    assert home_enrol.enrolled_collection_ids(_Db(), OWNER) == ["c1", "shared-by-ann"]


def test_a_key_the_oracle_refuses_is_left_out_and_the_rest_export(source):
    oracle, keys = source

    class _DeniesB(_OwnerReaches):
        def authorized(self, *, collection_id, **kw):
            return collection_id != "col-b" and super().authorized(collection_id=collection_id, **kw)

    oracle = orc.OracleService(oracle._store, grant_verifier=_DeniesB(), cache_ttl_s=0)
    bundle, _ = _export(oracle)
    ids = {e["id"] for e in bundle["keys"]}
    assert "master-key:" + collection_key_id("col-a") in ids
    assert "master-key:" + collection_key_id("col-b") not in ids


def test_owned_collections_are_the_ones_the_owner_created(monkeypatch):
    from mantle.db import typed_fetch

    docs = [{"id": "c2", "created_by": OWNER}, {"id": "c1", "created_by": OWNER},
            {"id": "c3", "created_by": "other"}]
    monkeypatch.setattr(typed_fetch, "list_by_content_type", lambda arts, ct: docs)
    assert home_enrol.owned_collection_ids(_Db(), OWNER) == ["c1", "c2"]


@pytest.mark.parametrize("kw", [dict(principal_type="grant_key", grant_key_id="g1"),
                                dict(token_artifact="key-1"), dict(user_id=None)],
                         ids=["grant-key", "artifact-token", "no-person"])
def test_the_route_refuses_any_credential_but_a_persons_own(kw):
    from mantle.routers.home_enrol_router import home_enrol as route
    from mantle.services.dependencies import AuthContext

    base = dict(principal_id=OWNER, principal_type="user", user_id=OWNER)
    base.update(kw)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(route(recipient="age1x", auth=AuthContext(**base)))
    assert exc.value.status_code == 403


@pytest.mark.parametrize("row_id", ["master-key:" + OWNER, "master-key:ck:col-a",
                                    "custody:lock"])
def test_sync_never_applies_a_custody_row(row_id):
    class _Store:
        def __getattr__(self, name):
            raise AssertionError(f"sync touched the store ({name}) for {row_id}")

    assert sync._apply_artifacts(_Store(), [{"id": row_id, "content_type": "text/markdown"}]) == 0


@pytest.mark.parametrize("ct", [LatticeMasterKeyStore.CONTENT_TYPE, SHARE_CONTENT_TYPE])
def test_sync_never_publishes_a_key_type(ct):
    assert not sync._is_replicated(ct)


def _lattice(tmp_path):
    from mantle.db import lattice_api as la

    return la.open_database(str(tmp_path / "source.db"), origin="test-source")


def test_an_export_with_a_node_registers_its_home_lane(source, tmp_path, monkeypatch):
    from mantle.mesh import home_lane

    oracle, _keys = source
    db = _lattice(tmp_path)
    identity = pyrage.x25519.Identity.generate()
    monkeypatch.setenv("EMBER_NODE_ID", "test-source")
    monkeypatch.delenv(home_lane.IDENTITY_ENV, raising=False)
    with _as(_acting()):
        bundle = export_bundle(OWNER, str(identity.to_public()), oracle=oracle,
                               collection_ids=[], db=db, node="home-1")
    [reg] = home_lane.registrations(db)
    assert (reg["owner"], reg["node"], reg["recipient"]) == (OWNER, "home-1",
                                                             str(identity.to_public()))
    assert bundle["lane"] == {"node": "test-source", "recipient": ""}


def test_the_bundle_names_the_source_s_lane_recipient(source, tmp_path, monkeypatch):
    """A source holding a lane identity names its recipient, so the home node's writes can be
    sealed up to it."""
    from mantle.mesh import home_lane

    oracle, _keys = source
    own = pyrage.x25519.Identity.generate()
    path = tmp_path / "source.identity"
    home_lane.write_identity(str(path), str(own))
    monkeypatch.setenv("EMBER_NODE_ID", "test-source")
    monkeypatch.setenv(home_lane.IDENTITY_ENV, str(path))
    with _as(_acting()):
        bundle = export_bundle(OWNER, str(pyrage.x25519.Identity.generate().to_public()),
                               oracle=oracle, collection_ids=[], db=_lattice(tmp_path),
                               node="home-1")
    assert bundle["lane"] == {"node": "test-source", "recipient": str(own.to_public())}


def test_a_refused_export_registers_no_lane(source, tmp_path):
    from mantle.mesh import home_lane

    oracle, _keys = source
    db = _lattice(tmp_path)
    identity = pyrage.x25519.Identity.generate()
    with _as(_acting("someone-else")), pytest.raises(EnrolRefused):
        export_bundle(OWNER, str(identity.to_public()), oracle=oracle, collection_ids=[],
                      db=db, node="home-1")
    with _as(_acting()), pytest.raises(EnrolRefused):
        export_bundle(OWNER, str(identity.to_public()), oracle=oracle, collection_ids=[],
                      db=db, node="a/b")
    assert home_lane.registrations(db) == []


#: The Key type as Crystal publishes it: its token is stamped on create.
_KEY_CT = "application/vnd.agience.key+json"
_KEY_DEF = {"content_type": _KEY_CT, "fields": {"token_hash": {"on_create": {
    "stamp": "token", "prefix": "agk_", "hint": "hint", "acts": "agent", "reach": "collections",
    "actions": "actions", "ends": "expires_at"}}}}


def test_a_home_node_with_no_crystal_takes_its_types_from_the_source_at_enrolment(
        source, tmp_path, monkeypatch):
    """The Key type reaches a home node with no Crystal beside it in its enrolment bundle, as the
    source's Crystal published it, so the home node knows the Key's token rule, which its device
    credential needs (`system.device_credential`). The home node knew no type before."""
    from mantle.db import lattice_api as la
    from mantle.mesh import home_lane
    from mantle.services import type_offers
    from mantle.services.system_identity import system_acting_context

    oracle, _keys = source
    monkeypatch.setattr(type_offers, "_system_principal_id", lambda: "system-1")
    monkeypatch.setenv("EMBER_NODE_ID", "test-source")
    monkeypatch.delenv(home_lane.IDENTITY_ENV, raising=False)
    src = _lattice(tmp_path)
    home = la.open_database(str(tmp_path / "home.db"), origin="test-home")
    before = dict(type_offers._definitions)
    try:
        with system_acting_context(scope="platform.types"):
            assert type_offers.publish(src, "crystal", [_KEY_DEF])["stored"] == 1
        type_offers.set_definitions({})
        assert type_offers.load_definitions(home) == 0, "the home node knows no type yet"
        assert type_offers.token_rule(_KEY_CT) is None

        identity = pyrage.x25519.Identity.generate()
        with _as(_acting()):
            bundle = export_bundle(OWNER, str(identity.to_public()), oracle=oracle,
                                   collection_ids=[], db=src, node="home-1")
        assert [d["content_type"] for d in bundle["types"]["crystal"]] == [_KEY_CT]

        assert home_enrol.import_types(home, bundle) == 1
        assert type_offers.token_rule(_KEY_CT) is not None, "the Key's token rule is loaded"
        assert home_enrol.import_types(home, bundle) == 1, "a second import stores nothing new"
        assert type_offers.published(home) == {"crystal": [_KEY_DEF]}
    finally:
        type_offers.set_definitions(before)


def test_an_export_without_a_node_carries_no_types(source):
    bundle, _identity = _export(source[0])
    assert "types" not in bundle
