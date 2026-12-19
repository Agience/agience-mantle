"""The core seals and signs with the person's own keys, so a row written on one node opens and
verifies on another that holds a custody of the same person.

Two cores, each with its own `core.key`, share one custody of Alice's master key. What Alice writes
on the first opens on the second, and its version chain verifies there as hers. A node holding no
custody of her key opens none of it. A core with no custody seals under its `core.key`, as before;
a row sealed that way keeps opening once the node gains a custody, and the next write is sealed
under the owner's key.
"""
from __future__ import annotations

import os
import shutil

import pytest
from cryptography.fernet import Fernet

from mantle.core.seal import KEYED, MAGIC, PERSON, SealError
from mantle.core.service import Core, NotFound
from mantle.core.store import Store
from mantle.search.mantle.oracle import FernetMasterKeyStore

WORKSPACE = "application/vnd.agience.workspace+json"
ALICE = "alice"


def _core(path, custody=None):
    secret = os.urandom(32)
    return Core(Store(str(path)), lambda: secret, keyring=custody)


def _write(core):
    s = core.session(ALICE)
    space = s.create(content_type=WORKSPACE, context={"title": "Notes"})["id"]
    note = s.create(content_type="text/markdown", context={"title": "plan"},
                    content="first draft", parent=space)["id"]
    s.update(note, content="second draft")
    s.append(note, "a line appended")
    return space, note


def _moved(core, tmp_path, name, custody):
    """``core``'s rows, as another node with its own core.key holding ``custody``."""
    core.store.close()
    shutil.copy(core.store.path, tmp_path / name)
    return _core(tmp_path / name, custody)


def test_a_row_written_on_one_node_opens_and_verifies_on_another(tmp_path):
    custody = FernetMasterKeyStore(Fernet(Fernet.generate_key()))
    first = _core(tmp_path / "first.db", custody)
    space, note = _write(first)
    head = first.store.node(note)
    assert head.sealed.startswith(PERSON)
    record = first.seal().open(head.root_id, head.id, head.sealed)
    assert record[KEYED] == "person" and record["signed_by"] == ALICE
    chain = first.session(ALICE).chain(note)

    second = _moved(first, tmp_path, "second.db", custody)
    s = second.session(ALICE)
    assert s.read(note)["content"] == "second draft\na line appended"
    assert s.chain(note) == chain and len(chain) == 2
    assert s.read(space)["context"]["title"] == "Notes"


def test_a_node_without_the_persons_key_opens_none_of_it(tmp_path):
    custody = FernetMasterKeyStore(Fernet(Fernet.generate_key()))
    first = _core(tmp_path / "first.db", custody)
    _, note = _write(first)
    stranger = _moved(first, tmp_path, "stranger.db",
                      FernetMasterKeyStore(Fernet(Fernet.generate_key())))
    with pytest.raises((SealError, NotFound)):
        stranger.session(ALICE).read(note)


def test_a_core_with_no_custody_seals_under_core_key_and_its_rows_open_after(tmp_path):
    secret = os.urandom(32)
    plain = Core(Store(str(tmp_path / "plain.db")), lambda: secret)
    _, note = _write(plain)
    assert plain.store.node(note).sealed.startswith(MAGIC)
    plain.store.close()

    custody = FernetMasterKeyStore(Fernet(Fernet.generate_key()))
    later = Core(Store(str(tmp_path / "plain.db")), lambda: secret, keyring=custody)
    s = later.session(ALICE)
    assert s.read(note)["content"] == "second draft\na line appended"
    s.chain(note)
    s.update(note, content="third draft")
    assert later.store.node(note).sealed.startswith(PERSON)  # its root's owner, recorded at create
    assert len(s.chain(note)) == 3


def test_the_release_migration_reseals_old_rows_so_another_node_opens_them(tmp_path):
    from mantle.system.reseal_core_under_owners import reseal_core_under_owners

    secret = os.urandom(32)
    old = Core(Store(str(tmp_path / "old.db")), lambda: secret)
    space, note = _write(old)
    old.store.close()

    custody = FernetMasterKeyStore(Fernet(Fernet.generate_key()))
    node = Core(Store(str(tmp_path / "old.db")), lambda: secret, keyring=custody)
    before = node.store.node(note).sealed
    dry = reseal_core_under_owners(node, dry_run=True)
    assert dry["resealed"] == 2 and dry["segments"] == 1
    assert node.store.node(note).sealed == before and custody.get(ALICE) is None

    assert reseal_core_under_owners(node)["resealed"] == 2
    assert node.store.node(note).sealed.startswith(PERSON)
    assert node.store.owner_of(space) == ALICE
    chain = node.session(ALICE).chain(note)
    assert len(chain) == 2
    assert reseal_core_under_owners(node) == {"resealed": 0, "versions": 0, "segments": 0,
                                              "kept": 2, "ownerless": 0}

    other = _moved(node, tmp_path, "other.db", custody)
    s = other.session(ALICE)
    assert s.read(note)["content"] == "second draft\na line appended"
    assert s.chain(note) == chain
