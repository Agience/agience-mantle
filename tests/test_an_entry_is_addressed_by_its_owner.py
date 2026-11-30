"""An entry's address within a shard is an HMAC of its content under its owner's key.

The same content gets the same address for one owner on two shards, and unrelated addresses for two
owners, so holding a file does not let anyone test whether another owner holds it. The owner key is
never written to the entry; the plain `hash` stays for integrity.
"""
from __future__ import annotations

import json

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from mantle.mesh.manifest import build_manifest, entry_address, item_hash, verify_manifest
from mantle.mesh.node import MeshNode

ALICE_KEY = bytes(range(32))
BOB_KEY = bytes(range(32, 64))
FILE = b"the same quarterly report, held by two owners"


def _addresses(manifest):
    return {si["id"]: si["address"] for si in manifest.items}


def test_one_owner_gets_one_address_on_two_shards():
    a = build_manifest("region-a", 1, "auth", {"x": FILE}, address_key=ALICE_KEY)
    b = build_manifest("region-b", 3, "auth", {"y": FILE, "z": b"other"}, address_key=ALICE_KEY)
    assert _addresses(a)["x"] == _addresses(b)["y"] == entry_address(ALICE_KEY, FILE)


def test_two_owners_get_unrelated_addresses_for_the_same_content():
    a = build_manifest("region-a", 1, "auth", {"x": FILE}, address_key=ALICE_KEY)
    b = build_manifest("region-a", 1, "auth", {"x": FILE}, address_key=BOB_KEY)
    assert _addresses(a)["x"] != _addresses(b)["x"]
    # The plain hash is what would leak: it is the same for both, and is not the address.
    assert a.items[0]["hash"] == b.items[0]["hash"] == item_hash(FILE)
    assert _addresses(a)["x"] != item_hash(FILE)


def test_the_owner_key_is_never_stored_with_the_entry():
    priv = Ed25519PrivateKey.generate()
    node = MeshNode("leaf-1")
    m = node.put_shard("region-a", {"x": FILE}, version=1, authority="auth", priv=priv,
                       address_key=ALICE_KEY)
    text = json.dumps(m.to_dict())
    for form in (ALICE_KEY.hex(), ALICE_KEY.hex().upper(), repr(ALICE_KEY)):
        assert form not in text
    assert set(m.items[0]) == {"id", "hash", "size", "origin", "channel", "address"}
    assert verify_manifest(m, priv.public_key())          # the address is signed with the rest


def test_an_unkeyed_shard_has_no_address_and_a_blank_key_is_refused():
    assert build_manifest("r", 1, "auth", {"x": FILE}).items[0]["address"] == ""
    with pytest.raises(ValueError):
        entry_address(b"", FILE)
