"""The core's vector arm (Pharos §24 "the vector read seam"; retrieval.md, the semantic arm).

The core never embeds. A writer supplies the vector of what it stores, in a named space
(`mantle.api.vectors.validate_vector`), with the model that made it. Each vector is kept as one
cell per (node, space): its components packed as float32 and sealed under the node's root key, with
associated data naming the node and the space, so a cell opens only in its own place. The store
holds the space name, the model and the dimension in the clear, and never a component.

A query vector is ranked against the cells of its own space only: two spaces are never compared.
Reach is asked first, of each page of the space's node ids, and only a cell the person reaches is
opened and scored, so a node out of reach is never scored. Distance is L2, smallest first.
"""
from __future__ import annotations

import heapq
import json
import math
import struct
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from mantle.core.seal import Seal
from mantle.core.store import Store

SCHEMA = """
CREATE TABLE IF NOT EXISTS vectors (
    node_id TEXT NOT NULL,
    space_id TEXT NOT NULL,
    root_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    dim INTEGER NOT NULL,
    sealed BLOB NOT NULL,
    PRIMARY KEY (node_id, space_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS vectors_space ON vectors (space_id, node_id);
"""

#: Node ids read from a space per reach check.
PAGE = 500


def _aad(space_id: str) -> str:
    return "\x00vector\x00" + space_id


def _pack(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _unpack(raw: bytes) -> Tuple[float, ...]:
    return struct.unpack(f"<{len(raw) // 4}f", raw)


class Vectors:
    def __init__(self, store: Store) -> None:
        self.store = store
        self.store.connect().executescript(SCHEMA)

    def put(self, seal: Seal, root_id: str, node_id: str, space_id: str, model_id: str,
            values: Sequence[float]) -> None:
        """Keep `node_id`'s vector in `space_id`, replacing the one it had there."""
        blob = seal.seal_bytes(root_id, node_id + _aad(space_id), _pack(values))
        self.store.connect().execute(
            "INSERT OR REPLACE INTO vectors (node_id, space_id, root_id, model_id, dim, sealed) "
            "VALUES (?, ?, ?, ?, ?, ?)", (node_id, space_id, root_id, model_id, len(values), blob))

    def drop(self, node_id: str) -> None:
        self.store.connect().execute("DELETE FROM vectors WHERE node_id = ?", (node_id,))

    def query(self, seal: Seal, space_id: str, vector: Sequence[float],
              visible: Callable[[List[str]], List[str]], limit: int = 20,
              ) -> List[Tuple[str, float, Dict[str, object]]]:
        """Up to `limit` reachable nodes with a vector in `space_id`, nearest `vector` first:
        each as (node id, L2 distance, its embedding: model, dimension and space)."""
        cx = self.store.connect()
        best: List[Tuple[float, str, Dict[str, object]]] = []
        after = ""
        while True:
            rows = cx.execute(
                "SELECT node_id, root_id, model_id, dim, sealed FROM vectors "
                "WHERE space_id = ? AND node_id > ? ORDER BY node_id LIMIT ?",
                (space_id, after, PAGE)).fetchall()
            if not rows:
                break
            after = rows[-1][0]
            keep = set(visible([r[0] for r in rows]))
            for nid, root, model, dim, blob in rows:
                if nid not in keep or dim != len(vector):
                    continue
                cell = _unpack(seal.open_bytes(root, nid + _aad(space_id), blob))
                d = _l2(vector, cell)
                item = (-d, nid, {"model_id": model, "dim": dim, "space_id": space_id})
                if len(best) < limit:
                    heapq.heappush(best, item)
                elif item > best[0]:
                    heapq.heapreplace(best, item)
        return [(nid, -neg, emb) for neg, nid, emb in sorted(best, reverse=True)]

    def distances(self, seal: Seal, space_id: str, vector: Sequence[float], ids: List[str],
                  ) -> Dict[str, Tuple[float, Dict[str, object]]]:
        """The L2 distance from `vector` of each node of `ids` that has a vector in `space_id`,
        with its embedding. `ids` are nodes the person reaches: reach is asked before this."""
        if not ids:
            return {}
        out: Dict[str, Tuple[float, Dict[str, object]]] = {}
        for nid, root, model, dim, blob in self.store.connect().execute(
                "SELECT node_id, root_id, model_id, dim, sealed FROM vectors WHERE space_id = ? "
                "AND node_id IN (SELECT value FROM json_each(?))", (space_id, json.dumps(ids))):
            if dim != len(vector):
                continue
            cell = _unpack(seal.open_bytes(root, nid + _aad(space_id), blob))
            out[nid] = (_l2(vector, cell), {"model_id": model, "dim": dim, "space_id": space_id})
        return out

    def spaces(self, node_id: str) -> List[Dict[str, object]]:
        return [{"space_id": s, "model_id": m, "dim": d} for s, m, d in self.store.connect().execute(
            "SELECT space_id, model_id, dim FROM vectors WHERE node_id = ? ORDER BY space_id",
            (node_id,))]


def _l2(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def checked(vectors: Optional[Sequence[Dict]]) -> List[Tuple[str, str, List[float]]]:
    """The supplied vectors as (space, model, values), each validated for shape; a vector with no
    model names its space as its model."""
    from mantle.api.vectors import validate_vector
    out = []
    for v in vectors or ():
        ok = validate_vector(v.get("values") or [], v.get("space_id"))
        out.append((ok.space_id.strip(), str(v.get("model_id") or ok.space_id).strip(),
                    [float(x) for x in ok.values]))
    return out


__all__ = ["PAGE", "Vectors", "checked"]
