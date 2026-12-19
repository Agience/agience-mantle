"""Each write on the core is a version signed by its writer that names its parent's digest, so a
node's versions verify back to its first, and a version changed by anyone but its writer does not
(Pharos §24: immutable versions, each naming its parent). A record the core held before it
signed is signed in place as its node's first version by the release migration."""
from __future__ import annotations

import os

import pytest

from mantle.core import history
from mantle.core.seal import Seal, Tampered, digest
from mantle.core.service import FULL, Core
from mantle.core.store import GrantRow, Node, Store
from mantle.system.sign_core_versions import CUSTODIAN, sign_core_versions


@pytest.fixture
def core(tmp_path):
    secret = os.urandom(32)
    c = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    yield c
    c.store.close()


def _record(core, node_id):
    n = core.store.node(node_id)
    return Seal(core.secret).open(n.root_id, n.id, n.sealed)


def test_three_writes_verify_back_to_the_first(core):
    ann = core.session("ann")
    nid = ann.create(content_type="text/plain", context={"title": "v1"}, content="one")["id"]
    first = _record(core, nid)
    assert (first["signed_by"], first["parent"]) == ("ann", None)

    ann.update(nid, context={"title": "v2"}, content="two")
    second = _record(core, nid)
    assert (second["signed_by"], second["parent"]) == ("ann", digest(first))
    ann.update(nid, context={"title": "v3"}, content="three")
    third = _record(core, nid)
    assert third["parent"] == digest(second)

    assert ann.chain(nid) == [digest(third), digest(second), digest(first)]
    seal = Seal(core.secret)
    assert seal.public("ann").public_bytes_raw() != seal.public("bob").public_bytes_raw(), \
        "each writer signs with a key of their own"


def test_a_version_changed_by_anyone_but_its_writer_is_refused(core):
    ann = core.session("ann")
    nid = ann.create(content_type="text/plain", context={"title": "v1"}, content="one")["id"]
    ann.update(nid, context={"title": "v2"}, content="two")
    ann.update(nid, context={"title": "v3"}, content="three")
    store, seal = core.store, Seal(core.secret)

    node = store.node(nid)
    (middle, was), = [(v, history.record(store, seal, node, v)[1]) for v, _ in store.versions(nid)
                      if history.record(store, seal, node, v)[1]["content"] == "two"]
    forged = {**was, "content": "forged"}
    with store.write() as cur:             # written whole, as the version's own row
        cur.execute("UPDATE chain SET sealed = ?, base = NULL WHERE node_id = ? AND version = ?",
                    (seal.seal(nid, nid, forged), nid, middle))
    with pytest.raises(Tampered):
        ann.chain(nid)

    head = store.node(nid)
    resigned = seal.sign(nid, {**seal.open(nid, nid, head.sealed), "content": "x"}, by="mallory",
                         parent=None)
    resigned["signed_by"] = "ann"
    store.put_node(Node(head.id, head.root_id, head.content_type, head.created_at, head.updated_at,
                        seal.seal(nid, nid, resigned), None))
    with pytest.raises(Tampered):
        ann.chain(nid)


def test_the_migration_signs_a_node_written_before_versions_were_signed(core):
    seal = Seal(core.secret)
    record = {"context": {"title": "old"}, "content": "kept", "created_by": "ann"}
    core.store.put_node(Node("old", "old", "text/plain", 1.0, 2.0, seal.seal("old", "old", record),
                             None))
    core.store.put_grant(GrantRow("own:old", "ann", "old", FULL, "active"))
    with pytest.raises(Tampered):
        core.session("ann").chain("old")

    once = {"signed": 1, "versions": 0, "detached": 0, "kept": 0}
    assert sign_core_versions(core, dry_run=True) == once
    assert _record(core, "old") == record, "a dry run writes nothing"
    assert sign_core_versions(core) == once
    signed = _record(core, "old")
    assert ({k: signed[k] for k in record}, signed["signed_by"], signed["parent"]) == \
        (record, CUSTODIAN, None)
    assert core.session("ann").chain("old") == [digest(signed)]
    assert core.store.node("old").updated_at == 2.0, "the node keeps its times"
    assert sign_core_versions(core) == {"signed": 0, "versions": 0, "detached": 0, "kept": 1}, \
        "a second run finds nothing to do"

    core.session("ann").update("old", context={"title": "new"})
    assert core.session("ann").chain("old")[1] == digest(signed), "the next write names it"
