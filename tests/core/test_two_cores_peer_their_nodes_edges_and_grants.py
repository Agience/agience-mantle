"""Two nodes' cores peer: a node, an edge and a grant written on one are read on the other after
sync rounds, with grants signed by the mesh authority key as on the lattice path.

Both cores hold a custody of Alice's master key, so her rows open on either. The first node holds
the authority key and signs every grant it sends; the second verifies each against the public key.
A round moves only the rows that differ, and a round after the two are in line moves nothing.
"""
from __future__ import annotations

import os

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from mantle.attenuation import Mask
from mantle.core.peer import CorePeer, fingerprints, sync_round
from mantle.core.seal import PERSON
from mantle.core.service import Core, NotFound
from mantle.core.store import GrantRow, Store
from mantle.search.mantle.oracle import FernetMasterKeyStore

WORKSPACE = "application/vnd.agience.workspace+json"
ALICE, BOB = "alice", "bob"
READ = Mask.of(("read",)).code


def _core(path, custody):
    secret = os.urandom(32)
    return Core(Store(str(path)), lambda: secret, keyring=custody)


def _pair(tmp_path, authority=None):
    custody = FernetMasterKeyStore(Fernet(Fernet.generate_key()))
    key = Ed25519PrivateKey.generate()
    pub = key.public_key()
    first, second = _core(tmp_path / "first.db", custody), _core(tmp_path / "second.db", custody)
    return (first, CorePeer(first.store, signer=key, authority=pub),
            second, CorePeer(second.store, authority=authority or pub))


def _write(core):
    s = core.session(ALICE)
    space = s.create(content_type=WORKSPACE, context={"title": "Notes"})["id"]
    note = s.create(content_type="text/markdown", context={"title": "plan"},
                    content="first draft", parent=space)["id"]
    s.update(note, content="second draft")
    s.append(note, "a line appended")
    core.store.put_grant(GrantRow("share:bob", BOB, note, READ, "active"))
    return space, note


def test_a_node_an_edge_and_a_grant_written_on_one_core_are_read_on_the_other(tmp_path):
    first, a, second, b = _pair(tmp_path)
    space, note = _write(first)
    chain = first.session(ALICE).chain(note)

    moved = sync_round(a, b)
    assert moved["b"]["applied"] > 0

    assert second.store.node(note).sealed.startswith(PERSON)
    assert [e.src for e in second.store.parents(note)] == [space]
    s = second.session(ALICE)
    assert s.read(note)["content"] == "second draft\na line appended"
    assert s.read(space)["context"]["title"] == "Notes"
    assert s.chain(note) == chain
    assert second.session(BOB).read(note)["content"] == "second draft\na line appended"
    assert b.stats.get("refused_unsigned_grants", 0) == 0

    again = sync_round(a, b)
    assert again["a"]["asked"] == 0 and again["b"]["asked"] == 0


def test_a_write_on_the_second_core_reaches_the_first_and_the_newer_record_wins(tmp_path):
    first, a, second, b = _pair(tmp_path)
    space, note = _write(first)
    sync_round(a, b)

    s2 = second.session(ALICE)
    added = s2.create(content_type="text/markdown", context={"title": "later"},
                      content="written on the second node", parent=space)["id"]
    s2.update(note, content="edited on the second node")
    sync_round(a, b)

    s1 = first.session(ALICE)
    assert s1.read(added)["content"] == "written on the second node"
    assert s1.read(note)["content"] == "edited on the second node\na line appended"
    again = sync_round(a, b)
    assert again["a"]["asked"] == 0 and again["b"]["asked"] == 0


def test_a_grant_not_signed_by_the_authority_key_is_refused(tmp_path):
    other = Ed25519PrivateKey.generate().public_key()
    first, a, second, b = _pair(tmp_path, authority=other)
    _, note = _write(first)
    sync_round(a, b)

    assert second.store.node(note) is not None
    assert b.stats["refused_unsigned_grants"] >= 2
    try:
        second.session(BOB).read(note)
    except NotFound:
        pass
    else:
        raise AssertionError("bob reached the note on a grant the second node never verified")


def test_a_core_without_the_authority_key_sends_no_grants(tmp_path):
    first, a, second, b = _pair(tmp_path)
    _write(first)
    sync_round(a, b)
    s2 = second.session(ALICE)
    s2.create(content_type=WORKSPACE, context={"title": "Mine on the second"})
    sync_round(a, b)
    held = [key for key, _ in fingerprints(second.store)]
    assert any(key.startswith("grant") for key in held)
    assert b.rows(held) and not any(r["key"].startswith("grant") for r in b.rows(held))


def test_a_stream_finalised_on_one_core_is_not_doubled_on_the_other(tmp_path):
    first, a, second, b = _pair(tmp_path)
    _, note = _write(first)
    sync_round(a, b)
    second.session(ALICE).finalise(note)
    assert second.store.segments(note) == []

    sync_round(b, a)              # the stale side is pulled from first: its segment is refused
    sync_round(a, b)
    assert first.store.segments(note) == [] and second.store.segments(note) == []
    for core in (first, second):
        assert core.session(ALICE).read(note)["content"] == "second draft\na line appended"
