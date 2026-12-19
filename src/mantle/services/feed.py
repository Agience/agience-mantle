"""The feed: one page of what changed in a person's light cone, newest first, in one call
(Pharos design/feed.md, "How it is served").

A row is in a person's light cone when its grounding (`access.grounding_of`) or its own id is in
`access.reachable_collections`, the set `access.can_read` asks, so the feed shows exactly what the
person may read, and a revoked grant takes its rows out at the next page.

Change order is the store's proper time, `(_origin, _seq)` (`db.seq`): every write gives its row a
fresh `_seq`, so the rows of one origin below a cursor, highest `_seq` first, are what changed, newest
first, read on the `(_origin, _seq)` index. No clock and no time index is read. Equal `_seq` from two
origins are concurrent, so a reader that shows one list merges the origins by each row's own
`modified_time`; the cursor stays per origin.

The cursor is `{origin: seq}`: the next page reads each origin below its entry, and a page keeps
every row it read of each origin, at most `limit` an origin, so no row is skipped between pages.
Each call reads at most `scan` rows per origin, so a person whose light cone is a small part of a large store gets a
short page and a cursor to go on from, never a scan of the store.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from mantle.db import access

#: The most rows one call reads per origin, matching or not.
SCAN = 2000
#: The most items one page returns from each origin.
LIMIT = 50
#: Rows read per statement while scanning down an origin.
_CHUNK = 200
#: Types that are the store's own bookkeeping, never something a person reads in a feed.
INTERNAL = ("application/vnd.agience.grant+json",)


def _conn(store):
    return access._DB(store).artifacts.db.read()


def _origins(conn) -> Dict[str, int]:
    """Every origin this store holds rows of, with its last `_seq`."""
    return {str(r[0]): int(r[1]) for r in conn.execute("SELECT origin, last_seq FROM seq_counter")}


def _scan(conn, origin: str, below: int, reach, limit: int, scan: int):
    """The rows of `origin` below `below` that `reach` holds, highest `_seq` first: at most `limit`
    of them, from at most `scan` rows read. Returns (rows, lowest seq read, whether rows remain)."""
    out: List[Dict[str, Any]] = []
    read, low = 0, below
    while len(out) < limit and read < scan:
        rows = conn.execute(
            "SELECT id, ct, _seq, origin_root, json_extract(doc, '$.collection_id') "
            "FROM vertex WHERE _origin = ? AND _seq < ? ORDER BY _seq DESC LIMIT ?",
            (origin, low, min(_CHUNK, scan - read))).fetchall()
        if not rows:
            return out, low, False
        for rid, ct, seq, root, cid in rows:
            read += 1
            low = int(seq)
            home = str(cid or root or "")
            if ct in INTERNAL or not (str(rid) in reach or (home and home in reach)):
                continue
            out.append({"id": str(rid), "why": str(rid) if str(rid) in reach else home})
            if len(out) >= limit:
                break
    return out, low, True


def page(store, principal: Optional[str], *, cursor: Optional[Dict[str, int]] = None,
         limit: int = LIMIT, scan: int = SCAN, principal_type: str = "user") -> Dict[str, Any]:
    """One page of the feed: `{"items": [{"id", "why"}, ...], "cursor": {origin: seq}, "more": bool}`,
    at most `limit` items from each origin the store holds rows of, each origin's newest first.

    `why` is the collection (or the shared artifact itself) that brings the row into the person's
    light cone. The caller opens the rows (`/artifacts/visible?order=changed` reads them through
    the batch reader). Pass the returned cursor to read on; `more` is false once every origin is
    read to its first row."""
    reach = access.reachable_collections(store, principal, principal_type=principal_type)
    if not reach:
        return {"items": [], "cursor": dict(cursor or {}), "more": False}
    conn = _conn(store)
    heads = _origins(conn)
    nxt: Dict[str, int] = {}
    hits: List[Dict[str, Any]] = []
    more = False
    for origin, last in sorted(heads.items()):
        below = int((cursor or {}).get(origin, last + 1))
        rows, low, left = _scan(conn, origin, below, reach, limit, scan)
        hits.extend(rows)
        nxt[origin] = low
        more = more or (left and low > 1)
    items = [{"id": h["id"], "why": h["why"]} for h in hits]
    return {"items": items, "cursor": nxt, "more": more}
