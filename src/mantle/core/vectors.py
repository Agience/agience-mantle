"""The core's vector arm (Pharos §24 "the vector read seam"; retrieval.md, the semantic arm).

The core never embeds. A writer supplies the vector of what it stores, in a named space
(`mantle.api.vectors.validate_vector`), with the model that made it, and may supply several in one
space, such as one for each passage of a long file. Each vector is kept as one cell per (node, space,
part): its components packed as float32 and sealed under the node's root key, with associated data
naming the node, the space and the part, so a cell opens only in its own place. The store holds the
space name, the model and the dimension in the clear, and never a component.

A query vector is ranked against the cells of its own space only: two spaces are never compared.
Reach is asked first, of each page of the space's node ids, and only a cell the person reaches is
opened and scored, so a node out of reach is never scored. A node's distance is the root mean square
of its nearest part's L2 distance and its first part's, and the nearest node comes first. A query reads each node's first part, which a writer makes the
vector of the whole (a file's path and lead), and then every part of the `SHORTLIST` nodes nearest by
it, so its cost is one cell per node and not one per passage.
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
    part INTEGER NOT NULL DEFAULT 0,
    UNIQUE (node_id, space_id, part)
);
CREATE INDEX IF NOT EXISTS vectors_space ON vectors (space_id, node_id);
CREATE INDEX IF NOT EXISTS vectors_first ON vectors (space_id, part, node_id);
"""

#: The nodes nearest by their first part whose every part a query scores.
SHORTLIST = 30

#: A store written with one cell per (node, space) is rebuilt with each cell as part 0, which
#: opens as it did: part 0's associated data is what that cell was sealed with. The table has a
#: rowid: a cell of a few hundred floats is too large a row for a table without one.
_PARTS = """
ALTER TABLE vectors RENAME TO vectors_one;
DROP INDEX IF EXISTS vectors_space;
""" + SCHEMA + """
INSERT INTO vectors (node_id, space_id, part, root_id, model_id, dim, sealed)
    SELECT node_id, space_id, 0, root_id, model_id, dim, sealed FROM vectors_one;
DROP TABLE vectors_one;
"""

#: Node ids read from a space per reach check.
PAGE = 500


def _aad(space_id: str, part: int = 0) -> str:
    return "\x00vector\x00" + space_id + (f"\x00{part}" if part else "")


def _pack(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _unpack(raw: bytes) -> Tuple[float, ...]:
    return struct.unpack(f"<{len(raw) // 4}f", raw)


class Vectors:
    def __init__(self, store: Store) -> None:
        self.store = store
        cx = self.store.connect()
        held = {r[1] for r in cx.execute("PRAGMA table_info(vectors)")}
        if held and "part" not in held:
            cx.executescript("BEGIN;" + _PARTS + "COMMIT;")
        cx.executescript(SCHEMA)

    def put(self, seal: Seal, root_id: str, node_id: str, space_id: str, model_id: str,
            parts: Sequence[Sequence[float]]) -> None:
        """Keep `parts` as `node_id`'s vectors in `space_id`, replacing those it had there."""
        cx = self.store.connect()
        cx.execute("DELETE FROM vectors WHERE node_id = ? AND space_id = ?", (node_id, space_id))
        cx.executemany(
            "INSERT INTO vectors (node_id, space_id, part, root_id, model_id, dim, sealed) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(node_id, space_id, i, root_id, model_id, len(values),
              seal.seal_bytes(root_id, node_id + _aad(space_id, i), _pack(values)))
             for i, values in enumerate(parts)])

    def drop(self, node_id: str) -> None:
        self.store.connect().execute("DELETE FROM vectors WHERE node_id = ?", (node_id,))

    def query(self, seal: Seal, space_id: str, vector: Sequence[float],
              visible: Callable[[List[str]], List[str]], limit: int = 20,
              ) -> List[Tuple[str, float, Dict[str, object]]]:
        """Up to `limit` reachable nodes with a vector in `space_id`, nearest `vector` first:
        each as (node id, its distance (`distances`), its embedding: model, dimension and space)."""
        cx = self.store.connect()
        first: List[Tuple[float, str]] = []
        keep = max(limit, SHORTLIST)
        after = ""
        while True:
            rows = cx.execute(
                "SELECT node_id, root_id, dim, sealed FROM vectors WHERE space_id = ? AND part = 0 "
                "AND node_id > ? ORDER BY node_id LIMIT ?", (space_id, after, PAGE)).fetchall()
            if not rows:
                break
            after = rows[-1][0]
            reached = set(visible([r[0] for r in rows]))
            for nid, root, dim, blob in rows:
                if nid not in reached or dim != len(vector):
                    continue
                item = (-_l2(vector, _unpack(seal.open_bytes(root, nid + _aad(space_id), blob))), nid)
                if len(first) < keep:
                    heapq.heappush(first, item)
                elif item > first[0]:
                    heapq.heapreplace(first, item)
        near = self.distances(seal, space_id, vector, [nid for _, nid in first])
        ranked = sorted(near.items(), key=lambda kv: (kv[1][0], kv[0]))[:limit]
        return [(nid, d, emb) for nid, (d, emb) in ranked]

    def distances(self, seal: Seal, space_id: str, vector: Sequence[float], ids: List[str],
                  ) -> Dict[str, Tuple[float, Dict[str, object]]]:
        """The distance from `vector` of each node of `ids` that has a vector in `space_id`, with its
        embedding: the root mean square of its nearest part's L2 distance and its first part's (the
        whole: a file's path and lead), neither weighted, so a question in the file's own terms finds
        it as well as one a passage answers. A node with one part is at that part's distance (Pharos
        retrieval.md section 5). `ids` are nodes the person reaches: reach is asked before this."""
        if not ids:
            return {}
        near: Dict[str, float] = {}
        whole: Dict[str, float] = {}
        emb: Dict[str, Dict[str, object]] = {}
        for nid, part, root, model, dim, blob in self.store.connect().execute(
                "SELECT node_id, part, root_id, model_id, dim, sealed FROM vectors "
                "WHERE space_id = ? AND node_id IN (SELECT value FROM json_each(?))",
                (space_id, json.dumps(ids))):
            if dim != len(vector):
                continue
            d = _l2(vector, _unpack(seal.open_bytes(root, nid + _aad(space_id, part), blob)))
            near[nid] = min(d, near.get(nid, d))
            if part == 0:
                whole[nid] = d
            emb[nid] = {"model_id": model, "dim": dim, "space_id": space_id}
        return {nid: (_mean(d, whole.get(nid, d)), emb[nid]) for nid, d in near.items()}

    def spaces(self, node_id: str) -> List[Dict[str, object]]:
        return [{"space_id": s, "model_id": m, "dim": d} for s, m, d in self.store.connect().execute(
            "SELECT DISTINCT space_id, model_id, dim FROM vectors WHERE node_id = ? "
            "ORDER BY space_id",
            (node_id,))]


def _l2(a: Sequence[float], b: Sequence[float]) -> float:
    return math.dist(a, b)


def _mean(near: float, whole: float) -> float:
    """The root mean square of two distances; exactly the one when they are the same part's."""
    return near if near == whole else math.sqrt((near * near + whole * whole) / 2)


def by_space(vectors: Optional[Sequence[Dict]]) -> List[Tuple[str, str, List[List[float]]]]:
    """The supplied vectors as (space, model, parts), one entry per space in the order first
    given, its vectors as that space's parts; each validated for shape (`checked`)."""
    out: Dict[str, Tuple[str, List[List[float]]]] = {}
    for space, model, values in checked(vectors):
        out.setdefault(space, (model, []))[1].append(values)
    return [(space, model, parts) for space, (model, parts) in out.items()]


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


__all__ = ["PAGE", "Vectors", "by_space", "checked"]
