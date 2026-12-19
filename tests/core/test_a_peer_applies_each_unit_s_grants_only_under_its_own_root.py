"""B-9154: a peer verifies each grant against the authority key of the unit whose root the grant's
resource lies under (Pharos design/units.md), from a keyring of one key per unit root. One key
alone is every root's, as the mesh has had; a grant signed by another unit's key, or by a key
named for another root, is refused.
"""
from __future__ import annotations

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from mantle.core.peer import CorePeer, sync_round
from mantle.mesh import authority

from .test_two_cores_peer_their_nodes_edges_and_grants import BOB, _core, _write
from .test_two_cores_peer_their_nodes_edges_and_grants import FernetMasterKeyStore, Fernet


def _peers(tmp_path, ring_for):
    """Two cores: the first signs as its unit's origin, the second verifies with `ring_for(root,
    the signer's public key)`."""
    custody = FernetMasterKeyStore(Fernet(Fernet.generate_key()))
    unit = Ed25519PrivateKey.generate()
    first, second = _core(tmp_path / "first.db", custody), _core(tmp_path / "second.db", custody)
    space, note = _write(first)
    root = first.store.connect().execute("SELECT root_id FROM nodes WHERE id = ?", (note,)).fetchone()[0]
    a = CorePeer(first.store, signer=unit, authority=unit.public_key())
    b = CorePeer(second.store, authority=ring_for(root, unit.public_key()))
    sync_round(a, b)
    sync_round(a, b)                    # a grant whose node came in the round before is verified now
    return second, b, note


def _bob_reads(core, note) -> bool:
    try:
        core.session(BOB).read(note)
        return True
    except Exception:  # noqa: BLE001 — not found or refused: Bob holds no grant here
        return False


def test_a_grant_signed_by_its_unit_s_key_is_applied_under_that_root(tmp_path):
    second, b, note = _peers(tmp_path, lambda root, pub: {root: pub, "other-root": Ed25519PrivateKey.generate().public_key()})
    assert _bob_reads(second, note)
    assert b.stats.get("refused_unsigned_grants", 0) == 0


def test_a_grant_signed_by_another_unit_s_key_is_refused(tmp_path):
    second, b, note = _peers(tmp_path, lambda root, pub: {root: Ed25519PrivateKey.generate().public_key(),
                                                          authority.ANY_ROOT: pub})
    assert not _bob_reads(second, note), "the root's own entry decides; the catch-all does not override it"
    assert b.stats["refused_unsigned_grants"] >= 1


def test_a_key_named_for_another_root_signs_nothing_here(tmp_path):
    second, b, note = _peers(tmp_path, lambda root, pub: {"other-root": pub})
    assert not _bob_reads(second, note)
    assert b.stats["refused_unsigned_grants"] >= 1


def test_one_key_is_every_root_s_as_today(tmp_path):
    second, b, note = _peers(tmp_path, lambda root, pub: pub)
    assert _bob_reads(second, note)


def test_the_keyring_reads_one_key_or_root_key_pairs():
    one, two = (Ed25519PrivateKey.generate().public_key() for _ in range(2))
    hx = [k.public_bytes_raw().hex() for k in (one, two)]
    ring = authority.keyring(hx[0])
    assert list(ring) == [authority.ANY_ROOT]
    ring = authority.keyring(f"root-a={hx[0]}, root-b={hx[1]}")
    assert authority.key_for(ring, "root-b").public_bytes_raw() == two.public_bytes_raw()
    assert authority.key_for(ring, "root-c") is None
    assert authority.keyring("") == {}
