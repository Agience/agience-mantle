"""Local-first shard step 4: the owner's opened keys are sealed to the device, so the owner reads
their encrypted content offline across a restart, and nobody else can.

Threshold custody (`threshold_custody`) as in `test_a_split_master_key_needs_two_custodians`, with
Origin a fake that goes down. The owner arms the device seal while Origin answers and reads their
content; the shard restarts (a new seal and a new store over the same files) with Origin down. The
owner reads nothing until they unseal with their passphrase, and then reads everything they had
opened. Another person, a grant key and a wrong passphrase read nothing, a copy of the sealed files
without the device's secret opens nothing, and an answer from Origin is never overridden.
"""
from __future__ import annotations

import os

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.search.mantle import device_seal as ds
from mantle.search.mantle.oracle import MasterKeyUnavailable
from mantle.services.acting_principal import ForwardedCredential, acting_as

from .test_a_split_master_key_needs_two_custodians import ALICE_KEY, OTHER_KEY, make_env

PASS = "a long passphrase for alice"
TEXT = b"alice's field notes, read on the train"


def _as(person):
    return acting_as(person, principal_type="user", source="request",
                     credential=ForwardedCredential(f"{person}-token"))


def _encrypt(key: bytes) -> bytes:
    nonce = os.urandom(12)
    return nonce + AESGCM(key).encrypt(nonce, TEXT, None)


def _read(key: bytes, blob: bytes) -> bytes:
    return AESGCM(key).decrypt(blob[:12], blob[12:], None)


@pytest.fixture()
def shard(tmp_path):
    """Alice's shard: her key and a collection key opened while Origin answered, her device
    seal armed, and her content encrypted under her key."""
    keys = tmp_path / "keys"
    e = make_env(tmp_path)
    ds.set_device_seal(ds.DeviceSeal(keys))
    with _as("alice"):
        e.store.put("alice", ALICE_KEY)
        e.store.put("collection-key:c1", OTHER_KEY)
        ds.device_seal().arm("alice", PASS)
        assert e.store.get("alice") == ALICE_KEY
        assert e.store.get("collection-key:c1") == OTHER_KEY
    e.keys, e.blob = keys, _encrypt(ALICE_KEY)
    yield e
    ds.set_device_seal(None)


def _restart_offline(e):
    """The process ends: nothing is open. Origin cannot be reached."""
    ds.set_device_seal(ds.DeviceSeal(e.keys))
    e.store = e.make()
    e.origin.down = True


def test_after_an_offline_restart_the_owner_unseals_and_reads(shard):
    _restart_offline(shard)
    with _as("alice"):
        with pytest.raises(MasterKeyUnavailable):
            shard.store.get("alice")                  # nothing opens before the owner unseals
        assert ds.device_seal().unseal("alice", PASS) == 2
        assert _read(shard.store.get("alice"), shard.blob) == TEXT
        assert shard.store.get("collection-key:c1") == OTHER_KEY
        shard.store.verdict("collection-key:c1", collection_id="c1")   # a cached key is served


def test_a_wrong_passphrase_unseals_nothing(shard):
    _restart_offline(shard)
    with _as("alice"):
        with pytest.raises(ds.SealRefused):
            ds.device_seal().unseal("alice", "not alice's passphrase")
        with pytest.raises(MasterKeyUnavailable):
            shard.store.get("alice")


def test_nobody_else_reads_the_owner_s_keys(shard):
    _restart_offline(shard)
    with _as("alice"):
        ds.device_seal().unseal("alice", PASS)
    with _as("bob"):
        with pytest.raises(MasterKeyUnavailable):
            shard.store.get("alice")
        with pytest.raises(ds.SealRefused):
            ds.device_seal().unseal("bob", PASS)      # Bob sealed nothing here
    with acting_as("agk_x", principal_type="grant_key", source="request"):
        with pytest.raises(MasterKeyUnavailable):
            shard.store.get("alice")
    with acting_as("alice", principal_type="user", source="request",
                   credential=ForwardedCredential("narrowed"), scope="read:c1"):
        with pytest.raises(MasterKeyUnavailable):
            shard.store.get("alice")                  # a narrowed delegation is not the owner


def test_the_sealed_files_without_the_device_s_secret_open_nothing(shard, tmp_path):
    import shutil

    moved = tmp_path / "moved-keys"
    shutil.copytree(shard.keys / ds.SEALED_DIR, moved / ds.SEALED_DIR)   # not device-seal.key
    with pytest.raises(ds.SealRefused):
        ds.DeviceSeal(moved).unseal("alice", PASS)
    assert TEXT not in b"".join(p.read_bytes() for p in (shard.keys / ds.SEALED_DIR).rglob("*")
                                if p.is_file())
    assert ALICE_KEY.hex() not in "".join(p.read_text() for p in (shard.keys / ds.SEALED_DIR)
                                          .rglob("*.key"))


def test_an_answer_from_origin_is_never_overridden(shard):
    from mantle.search.mantle.threshold_custody import ShareRefused

    ds.set_device_seal(ds.DeviceSeal(shard.keys))
    shard.store = shard.make()

    def refused(*_a, **_k):
        from mantle.clients.origin_key_share_client import AuthorityRefused
        raise AuthorityRefused(403, "alice no longer reaches it")

    with _as("alice"):
        ds.device_seal().unseal("alice", PASS)
        shard.origin.get_share = refused
        with pytest.raises(ShareRefused):
            shard.store.get("collection-key:c1")


def test_a_sealed_key_that_does_not_match_the_stored_check_is_not_served(shard):
    _restart_offline(shard)
    with _as("alice"):
        ds.device_seal().unseal("alice", PASS)
        ds.device_seal()._open["alice"]["alice"] = os.urandom(32)
        with pytest.raises(MasterKeyUnavailable):
            shard.store.get("alice")


def _app(principal_type="user", user_id="alice"):
    from mantle.routers.device_seal_router import router
    from mantle.services.dependencies import AuthContext, get_auth

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id=user_id, principal_type=principal_type, user_id=user_id)
    return TestClient(app)


def test_the_owner_arms_and_unseals_over_http_and_a_grant_key_cannot(tmp_path):
    ds.set_device_seal(ds.DeviceSeal(tmp_path / "keys"))
    try:
        client = _app()
        assert client.post("/device-seal", json={"passphrase": PASS}).json() == {"armed": True}
        assert client.post("/device-seal", json={"passphrase": "another passphrase"}).status_code == 409
        ds.set_device_seal(ds.DeviceSeal(tmp_path / "keys"))          # a restart
        assert client.post("/device-seal/unseal", json={"passphrase": PASS}).json() == {"opened": 0}
        assert client.post("/device-seal/unseal",
                           json={"passphrase": "wrong passphrase"}).status_code == 409
        assert _app("grant_key", "agk_1").post(
            "/device-seal", json={"passphrase": PASS}).status_code == 403
    finally:
        ds.set_device_seal(None)
