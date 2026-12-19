"""The core keeps a node's replaced records small: each as a delta against the node's newest whole
version, kept whole again when a delta would not pay, so a version reads in one hop (its base and
its delta), byte for byte as it was written, author included. A delta is sealed to its own place.
A node keeps its newest versions and the whole ones they need; a pruned version's file is erased
once nothing names it, and an erase of the node drops every row."""
from __future__ import annotations

import base64
import os
import random

import pytest

from mantle.core import history
from mantle.core.seal import Seal, SealError
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.db.content_cache import FileContentCache
from mantle.db.content_tier import TieredContentStore

BODY = "\n".join(f"Line {i}: the plan for the quarter, item {i}." for i in range(400))


@pytest.fixture
def world(tmp_path):
    secret = os.urandom(32)
    cas = tmp_path / "cas"
    tier = TieredContentStore(FileContentCache(str(cas), key=os.urandom(32)))
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret, blobs=lambda: tier)
    yield core, core.session("ann"), cas
    core.store.close()


def _edit(body: str, n: int) -> str:
    lines = body.split("\n")
    lines[(n * 37) % len(lines)] = f"Line edited at step {n}."
    return "\n".join(lines)


def _rows(core, nid):
    return core.store.connect().execute(
        "SELECT version, base, length(sealed) FROM chain WHERE node_id = ?", (nid,)).fetchall()


def test_small_edits_keep_deltas_that_read_back_as_written(world):
    core, ann, _ = world
    nid = ann.create(content_type="text/markdown", context={"title": "Plan"}, content=BODY)["id"]
    body, written = BODY, []
    for n in range(20):
        written.append(ann.read(nid))
        body = _edit(body, n)
        ann.update(nid, content=body, context={"title": f"Plan {n}"})
    rows = _rows(core, nid)
    assert len(rows) == 20
    whole = [r for r in rows if r[1] is None]
    deltas = [r for r in rows if r[1] is not None]
    assert len(whole) == 1 and len(deltas) == 19
    assert sum(r[2] for r in deltas) * 20 < whole[0][2] * 19      # each delta under a twentieth
    for was in written:
        got = ann.version(nid, was["version"])
        assert (got["content"], got["context"], got["created_by"]) == (
            was["content"], was["context"], "ann")
    assert [v["title"] for v in ann.versions(nid)][-1] == "Plan"


def test_a_version_reads_in_one_hop_however_many_came_before(world, monkeypatch):
    core, ann, _ = world
    nid = ann.create(content_type="text/markdown", context={"title": "Plan"}, content=BODY)["id"]
    body = BODY
    for n in range(30):
        body = _edit(body, n)
        ann.update(nid, content=body)
    newest = ann.versions(nid)[0]["version"]
    opened = []
    real = Seal._open
    monkeypatch.setattr(Seal, "_open", lambda self, *a: opened.append(1) or real(self, *a))
    ann.version(nid, newest)
    assert len(opened) <= 2


def test_a_change_that_shares_little_is_kept_whole(world):
    core, ann, _ = world
    nid = ann.create(content_type="text/plain", context={"title": "Noise"}, content="x")["id"]
    for _ in range(3):                     # noise neither shares nor compresses
        ann.update(nid, content=base64.b64encode(os.urandom(3000)).decode())
    assert all(base is None for _, base, _ in _rows(core, nid))


def test_a_delta_opens_only_in_its_own_place(world):
    core, ann, _ = world
    nid = ann.create(content_type="text/markdown", context={"title": "Plan"}, content=BODY)["id"]
    ann.update(nid, content=_edit(BODY, 1))
    ann.update(nid, content=_edit(BODY, 2))
    (v, base, _), = [r for r in _rows(core, nid) if r[1] is not None]
    node = core.store.node(nid)
    sealed = core.store.version_row(nid, v)[1]
    with pytest.raises(SealError):
        ann.seal.open_version(node.root_id, nid, base, sealed)


def test_delta_and_apply_round_trip(world):
    rng = random.Random(3)
    for _ in range(200):
        base = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 300)))
        rec = bytearray(base)
        for _ in range(rng.randrange(0, 4)):
            at = rng.randrange(0, len(rec) + 1)
            rec[at:at + rng.randrange(0, 20)] = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 20)))
        assert history.apply(base, history.delta(base, bytes(rec))) == bytes(rec)


def test_a_node_keeps_its_newest_versions_and_the_whole_ones_they_need(world, monkeypatch):
    core, ann, _ = world
    monkeypatch.setattr(history, "KEEP", 5)
    nid = ann.create(content_type="text/markdown", context={"title": "Plan"}, content=BODY)["id"]
    body = BODY
    for n in range(12):
        body = _edit(body, n)
        ann.update(nid, content=body)
    rows = _rows(core, nid)
    listed = ann.versions(nid)
    assert 5 <= len(rows) <= 6
    assert {base for _, base, _ in rows if base} <= {v for v, _, _ in rows}
    for v in listed:
        assert ann.version(nid, v["version"])["content"]


def test_a_pruned_version_s_file_is_erased_and_an_erase_drops_every_row(world, monkeypatch):
    core, ann, cas = world
    monkeypatch.setattr(history, "KEEP", 2)
    root = ann.create(content_type="application/vnd.agience.collection+json",
                      context={"title": "Desk"})["id"]
    up = ann.upload(root, filename="a.txt")["id"]

    def blobs():
        return sum(len(f) for _, _, f in os.walk(cas)) if cas.exists() else 0
    for n in range(5):
        ann.put_bytes(up, f"version {n} of the file".encode())
    assert blobs() <= 3                    # the current file and the two kept versions' files
    ann.delete(up)
    assert _rows(core, up) == [] and blobs() == 0


def test_a_pruned_history_still_verifies_and_a_row_taken_by_hand_does_not(world, monkeypatch):
    from mantle.core.seal import Tampered
    core, ann, _ = world
    monkeypatch.setattr(history, "KEEP", 4)
    nid = ann.create(content_type="text/markdown", context={"title": "Plan"}, content=BODY)["id"]
    body = BODY
    for n in range(10):
        body = _edit(body, n)
        ann.update(nid, content=body)
    assert len(ann.chain(nid)) == 5                    # the current version and the four kept
    newest = ann.versions(nid)[0]["version"]
    core.store.connect().execute("DELETE FROM chain WHERE node_id = ? AND version = ?",
                                 (nid, newest))
    with pytest.raises(Tampered):
        ann.chain(nid)


# -- a changed row reads as Tampered ------------------------------------------------------------

def _delta_world(core, ann):
    """A node with one version kept as a delta: (node id, the delta's version, its base)."""
    nid = ann.create(content_type="text/markdown", context={"title": "Plan"}, content=BODY)["id"]
    ann.update(nid, content=_edit(BODY, 1))
    ann.update(nid, content=_edit(BODY, 2))
    (v, base, _), = [r for r in _rows(core, nid) if r[1] is not None]
    assert ann.version(nid, v)["content"] == _edit(BODY, 1), "the delta reads before it is changed"
    return nid, v, base


def _set_sealed(core, nid, version, sealed):
    core.store.connect().execute("UPDATE chain SET sealed = ? WHERE node_id = ? AND version = ?",
                                 (sealed, nid, version))


def _flip_middle(blob: bytes) -> bytes:
    mid = len(blob) // 2
    return blob[:mid] + bytes([blob[mid] ^ 0xFF]) + blob[mid + 1:]


def _changed(core, nid, version, base, how):
    node = core.store.node(nid)
    seal = core.session("ann").seal
    if how == "base bytes flipped":
        _set_sealed(core, nid, base, _flip_middle(core.store.version_row(nid, base)[1]))
    elif how == "base resealed with other bytes":
        _set_sealed(core, nid, base, seal.seal_raw(node.root_id, nid, b"not the record it was"))
    elif how == "base row gone":
        core.store.connect().execute("DELETE FROM chain WHERE node_id = ? AND version = ?",
                                     (nid, base))
    elif how == "delta bytes flipped":
        _set_sealed(core, nid, version, _flip_middle(core.store.version_row(nid, version)[1]))
    elif how == "delta resealed as no delta":
        _set_sealed(core, nid, version,
                    seal.seal_version(node.root_id, nid, version, b"\x00" * 8 + b"not a delta"))
    elif how == "delta rebuilds no record":
        _set_sealed(core, nid, version, seal.seal_version(
            node.root_id, nid, version,
            history.delta(seal.open_raw(node.root_id, nid, core.store.version_row(nid, base)[1]),
                          b"{not json")))


CHANGES = ("base bytes flipped", "base resealed with other bytes", "base row gone",
           "delta bytes flipped", "delta resealed as no delta", "delta rebuilds no record")


@pytest.mark.parametrize("how", CHANGES)
def test_a_changed_base_or_delta_reads_as_tampered(world, how):
    from mantle.core.seal import Tampered
    core, ann, _ = world
    nid, v, base = _delta_world(core, ann)
    _changed(core, nid, v, base, how)
    with pytest.raises(Tampered):
        ann.version(nid, v)
    with pytest.raises(Tampered):
        ann.versions(nid)
    with pytest.raises(Tampered):
        ann.chain(nid)


def test_a_whole_version_changed_in_place_reads_as_tampered(world):
    from mantle.core.seal import Tampered
    core, ann, _ = world
    nid, _, base = _delta_world(core, ann)
    _set_sealed(core, nid, base, _flip_middle(core.store.version_row(nid, base)[1]))
    with pytest.raises(Tampered):
        ann.version(nid, base)
