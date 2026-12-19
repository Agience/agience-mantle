"""A peer that receives a delete's tombstone erases the artifact as the deleting node did
(Pharos design/local-first-shard.md; `services/artifact_erasure`).

Two on-disk lattices share one spool plane. An artifact erased on one is, after a round, gone from
the other with every copy the peer held of it: its row, the blob its version named in the peer's
content tier, its search entries, and the payload of each event the peer's feed keeps about it,
cut to the artifact's id. The peer's tombstone stays at the deleting node's `(_origin, _seq)`.
"""
from __future__ import annotations

import json

from mantle.search.ingest import pipeline_unified
from mantle.services import artifact_erasure, content_service

from .test_a_peer_applies_a_tombstone_it_reads_over_the_mesh import (  # noqa: F401
    COL, _test_keys, _tomb, nodes)

REF = "cas/" + "ab" * 32


class _Cache:
    def __init__(self, root):
        self.root = root

    def path_of(self, ref):
        return str(self.root / ref.replace("/", "_"))


class _Tier:
    def __init__(self, root):
        self.cache, self.remote = _Cache(root), None


def _kept_event(store, artifact_id):
    from mantle.events.row_feed import KEPT_DDL

    with store.artifacts.db.write() as cur:
        for statement in filter(str.strip, KEPT_DDL.split(";")):
            cur.execute(statement)
        cur.execute(
            "INSERT INTO kept_event(_origin, _seq, event_id, name, ts, container_id, artifact_id,"
            " content_type, actor_id, containers, payload) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            ("node-b", 1, "ev-1", "artifact.created", 1.0, "col-1", artifact_id, "text/plain",
             "alice", "[]", json.dumps({"artifact": {"id": artifact_id, "content_ref": REF}})))


def _payload(store, artifact_id):
    row = store.artifacts.db.read().execute(
        "SELECT payload FROM kept_event WHERE artifact_id = ?", (artifact_id,)).fetchone()
    return json.loads(row[0])


def test_a_peer_erases_the_row_blob_index_entries_and_feed_payload_a_delete_erased(
        nodes, tmp_path, monkeypatch):  # noqa: F811
    a, b, rounds = nodes
    tier = _Tier(tmp_path)
    monkeypatch.setattr(content_service, "local_content_tier", lambda: tier)
    monkeypatch.setattr(content_service, "edge_store_configured", lambda: False)
    purged = []
    monkeypatch.setattr(pipeline_unified, "purge_artifact_from_index",
                        lambda aid, root, collection_id=None: purged.append((aid, collection_id))
                        or {"embeddings": 1, "index_entries": 1})
    a.artifacts.put_artifact({"id": "col-1", "content_type": COL, "state": "live",
                              "created_by": "alice"})
    a.artifacts.put_artifact({"id": "m1", "content_type": "text/plain", "state": "live",
                              "collection_id": "col-1", "created_by": "alice", "content_ref": REF})
    rounds()
    assert b.artifacts.get_artifact("m1") is not None

    artifact_erasure.erase_artifact(a, "m1", collection_id="col-1")
    deleted_at = _tomb(a, "vertex", "m1")
    assert deleted_at and deleted_at[0] == "node-a"
    # What the peer holds of it: the blob in its own tier, and an event its feed keeps.
    blob = tmp_path / REF.replace("/", "_")
    blob.write_bytes(b"the body")
    _kept_event(b, "m1")
    purged.clear()
    rounds()

    assert b.artifacts.get_artifact("m1") is None
    assert not b.artifacts.db.read().execute(
        "SELECT 1 FROM vertex WHERE id = 'm1' OR content_ref = ?", (REF,)).fetchone()
    assert not blob.exists(), "the peer's copy of the blob is erased"
    assert ("m1", "col-1") in purged, "the peer's search entries are purged"
    assert _payload(b, "m1") == {"artifact": {"id": "m1", "root_id": "m1"}}
    assert _tomb(b, "vertex", "m1") == deleted_at
