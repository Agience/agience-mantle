"""The change feed read from the rows themselves: every vertex, edge and tombstone row after a
cursor, in `(_origin, _seq)` order, each made one `Event`.

A write is its row: the row's `(_origin, _seq)` is the write's place in its observer's proper time,
so a reader holding a cursor sees every write since it, and a delete as the tombstone the delete
left (`seq.tombstone`). An update moves its row to a fresh seq, so a reader that was behind sees a
row's newest version once, which is what it needs to be current.

Each row is named by the event it was written for (`cause`, `seq.caused`), else by what it is:

    vertex row       artifact.created (its modified time is its created time), else artifact.updated
    edge row         edge.added
    vertex tombstone artifact.deleted, with no payload
    edge tombstone   edge.removed

An artifact's event carries its descriptor with no body (`event_bus.redacted_artifact`), as a
published one does; a tombstone carries nothing of what was deleted. Each event is addressed to
its container and the containers above it (`event_bus.containers_of`). An edge tombstone whose
end is a deleted vertex is not read: the vertex's tombstone says the edge went with it, and an
erased artifact's feed is its tombstone alone, naming none of the collections that held it.

A write on the core has no row in this store, so its event is kept apart: published with
`origin=CORE_ORIGIN`, it is appended to the feed's `kept` log (`KeptLog`, table `kept_event`) under that origin, and a reader's
cursor holds that origin's mark beside the rows'. An event with no row and no such origin is
delivered live only, and a durable reader learns of its write by the row's `cause`.
"""
from __future__ import annotations

import json
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple

from mantle.events.event_bus import (Batch, Cursor, Event, EventFilter, containers_of,
                                     redact_content, redacted_artifact)

logger = logging.getLogger(__name__)

#: The origin a core write's event is kept under (`core.router.to_bus`).
CORE_ORIGIN = "core"

_COLUMNS = "k, _origin, _seq, id, src, dst, label, body, cause, extra, at"


def _gone(col: str) -> str:
    """True when the vertex `col` names was deleted and is not back."""
    return ("(EXISTS (SELECT 1 FROM tombstone g WHERE g.kind = 'vertex' AND g.id = %s)"
            " AND NOT EXISTS (SELECT 1 FROM vertex w WHERE w.id = %s))" % (col, col))


_SELECTS = (
    "SELECT 'vertex' AS k, _origin, _seq, id, NULL AS src, NULL AS dst, NULL AS label, doc AS body,"
    " cause, ct AS extra, NULL AS at FROM vertex",
    "SELECT 'edge', _origin, _seq, lower(hex(edge_key)), src, dst, label, NULL, cause, NULL, NULL"
    " FROM edge",
    "SELECT 'tomb:' || kind, _origin, _seq, id, src, dst, label, container, cause, root_id,"
    " deleted_at FROM (SELECT * FROM tombstone t WHERE t.kind = 'vertex'"
    " OR NOT (%s OR %s))" % (_gone("t.src"), _gone("t.dst")),
)


def _after(marks: Dict[str, int]) -> Tuple[str, List[Any]]:
    """The WHERE clause for the rows strictly after `marks`, and its parameters."""
    if not marks:
        return " WHERE _origin IS NOT NULL", []
    clauses = ["_origin NOT IN (%s)" % ",".join("?" for _ in marks)]
    params: List[Any] = list(marks)
    for origin, seq in marks.items():
        clauses.append("(_origin = ? AND _seq > ?)")
        params += [origin, int(seq)]
    return " WHERE _origin IS NOT NULL AND (" + " OR ".join(clauses) + ")", params


#: The kept log's table: one row per kept event, keyed by `(_origin, _seq)`.
KEPT_DDL = """
CREATE TABLE IF NOT EXISTS kept_event (
    _origin      TEXT    NOT NULL,
    _seq         INTEGER NOT NULL,
    event_id     TEXT    NOT NULL,
    name         TEXT    NOT NULL,
    ts           REAL    NOT NULL,
    container_id TEXT,
    artifact_id  TEXT,
    content_type TEXT,
    actor_id     TEXT,
    containers   TEXT,
    payload      TEXT    NOT NULL,
    PRIMARY KEY (_origin, _seq)
) WITHOUT ROWID
"""


class KeptLog:
    """The events the feed keeps because no row of this store holds them (a core write's), each
    appended under its origin at the next `_seq` and read back in `(_origin, _seq)` order.

    Its seq is its own, not `seq.SeqAllocator`'s: the allocator's `live_rows + vacated ==
    last_seq` accounts for vertex and edge rows, and a kept event is neither. A failed append is
    logged and counted and never breaks the write that raised the event.
    """

    def __init__(self, conn: Any, origin: str, *, ensure: bool = True):
        self.conn = conn
        self.origin = str(origin)
        self._lock = threading.Lock()
        self.appended = 0
        self.failed = 0
        if ensure:
            self.ensure_schema()

    def ensure_schema(self) -> None:
        """Create the table if the store has none (`IF NOT EXISTS`)."""
        with self.conn.write() as cur:
            cur.execute(KEPT_DDL)

    # -- append ------------------------------------------------------------------------

    def append(self, event: Event) -> Optional[Cursor]:
        """Append one event and stamp its `(origin, seq)` onto it. Returns the new head, or `None`
        if the append failed.

        Allocation and insert share one transaction, so a rolled-back append consumes no proper
        time and the next one reissues the same seq — the gap-freeness the cursor arithmetic rests
        on. The store's write lock serializes allocation; the log's own lock is taken inside it, so
        a caller already inside a write (an emit from a store method) and one outside it take the
        two locks in the same order and cannot deadlock each other.
        """
        try:
            with self.conn.write() as cur, self._lock:
                row = cur.execute(
                    "SELECT _seq FROM kept_event WHERE _origin = ? "
                    "ORDER BY _origin DESC, _seq DESC LIMIT 1", (self.origin,)).fetchone()
                seq = (int(row[0]) if row is not None else 0) + 1
                cur.execute(
                    "INSERT INTO kept_event(_origin, _seq, event_id, name, ts, container_id, "
                    "artifact_id, content_type, actor_id, containers, payload) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (self.origin, seq, event.event_id, event.name, float(event.ts),
                     event.container_id, event.artifact_id, event.content_type, event.actor_id,
                     json.dumps(list(event.containers)),
                     json.dumps(event.payload, default=str)))
            event.origin = self.origin
            event.seq = seq
            self.appended += 1
            return Cursor.of({self.origin: seq})
        except Exception:
            self.failed += 1
            logger.error("kept event append failed for %s — the write itself stands; a "
                         "durable subscriber will not learn of this change by cursor",
                         event.name, exc_info=True)
            return None

    # -- read --------------------------------------------------------------------------

    def read_since(self, cursor: Any, *, event_filter: Optional[EventFilter] = None,
                   limit: int = 500) -> "Batch":
        """Events strictly after *cursor*, in `(origin, seq)` order, from at most *limit* rows.

        Strictly after, so acking a cursor and resuming from it cannot redeliver the acked event —
        the one redelivery at-least-once still permits is the one where the consumer never got to
        ack. Filtering is applied after the read rather than pushed into SQL for the glob cases,
        since `event_names` is fnmatch and SQL has no equivalent; the indexed columns still narrow
        the scan.

        So a page of rows can hold no event the filter keeps. The `Batch` says how far the read
        went (`scanned`, `rows`): a reader resumes from `scanned`, and is caught up only when a read
        looks at no rows at all, never merely when it returns no events.
        """
        cur = Cursor.parse(cursor)
        marks = cur.to_dict()
        clauses: List[str] = []
        params: List[Any] = []
        if marks:
            placeholders = ",".join("?" for _ in marks)
            clauses.append(f"_origin NOT IN ({placeholders})")
            params.extend(marks.keys())
            for origin, seq in marks.items():
                clauses.append("(_origin = ? AND _seq > ?)")
                params.extend((origin, int(seq)))
        where = (" WHERE " + " OR ".join(clauses)) if clauses else ""
        sql = ("SELECT _origin, _seq, event_id, name, ts, container_id, artifact_id, "
               "content_type, actor_id, containers, payload FROM kept_event"
               f"{where} ORDER BY _origin, _seq LIMIT ?")
        rows = self.conn.read().execute(sql, (*params, max(1, int(limit)))).fetchall()

        out = Batch(scanned=cur, rows=len(rows))
        for row in rows:
            out.scanned = out.scanned.advanced(str(row[0]), int(row[1]))
            event = self._row_to_event(row)
            if event_filter is not None and not event_filter.matches(event):
                continue
            out.append(event)
        return out

    def head(self) -> Cursor:
        """The cursor a subscriber would hold if it had already read everything."""
        rows = self.conn.read().execute(
            "SELECT _origin, MAX(_seq) FROM kept_event GROUP BY _origin").fetchall()
        return Cursor.of({str(r[0]): int(r[1]) for r in rows if r[1] is not None})

    @staticmethod
    def _row_to_event(row: Any) -> Event:
        try:
            payload = json.loads(row[10])
        except Exception:
            payload = {}
        # A replayed row is held to the rule a published one is (`redact_content`).
        payload = redact_content(payload)
        try:
            containers = tuple(json.loads(row[9] or "[]"))
        except Exception:
            containers = ()
        return Event(
            name=row[3], payload=payload if isinstance(payload, dict) else {},
            container_id=row[5], artifact_id=row[6], content_type=row[7], actor_id=row[8],
            ts=float(row[4]), event_id=row[2],
            containers=tuple(str(c) for c in containers),
            origin=str(row[0]), seq=int(row[1]),
        )

    # -- retention ---------------------------------------------------------------------

    def prune(self, *, keep_last: int) -> int:
        """Drop all but the most recent *keep_last* events per origin. Returns rows removed.

        Uncalled by default, and deliberately so: retention is an operator's fact about their disk
        and their slowest consumer, not a constant this module can know. Trimming past a live
        subscriber's cursor turns at-least-once into at-most-once for that subscriber, which is why
        this is a call an operator makes rather than a default that makes it for them.
        """
        removed = 0
        with self.conn.write() as cur, self._lock:
            for row in cur.execute("SELECT DISTINCT _origin FROM kept_event").fetchall():
                origin = str(row[0])
                keep = cur.execute(
                    "SELECT _seq FROM kept_event WHERE _origin = ? "
                    "ORDER BY _seq DESC LIMIT 1 OFFSET ?",
                    (origin, max(0, int(keep_last)) - 1 if keep_last > 0 else 0)).fetchone()
                if keep is None:
                    continue
                result = cur.execute("DELETE FROM kept_event WHERE _origin = ? AND _seq < ?",
                                     (origin, int(keep[0])))
                removed += int(result.rowcount or 0)
        return removed


class RowFeed:
    """The feed over one store's rows, with a log's reading surface (`read_since`, `head`)."""

    def __init__(self, conn: Any, *, kept: Optional[KeptLog] = None) -> None:
        self.conn = conn
        self.kept = kept if kept is not None else KeptLog(conn, CORE_ORIGIN)

    def read_since(self, cursor: Any, *, event_filter: Optional[EventFilter] = None,
                   limit: int = 500) -> Batch:
        """The events strictly after `cursor`, in `(_origin, _seq)` order, from at most `limit`
        rows. As `KeptLog.read_since`: the batch says how far the read went (`scanned`, `rows`),
        and a reader is caught up only when a read looks at no rows."""
        cur = Cursor.parse(cursor)
        where, params = _after(cur.to_dict())
        sql = ("SELECT %s FROM (%s) ORDER BY _origin, _seq LIMIT ?"
               % (_COLUMNS, " UNION ALL ".join(s + where for s in _SELECTS)))
        rows = self.conn.read().execute(sql, (*params, *params, *params,
                                              max(1, int(limit)))).fetchall()
        out = Batch(scanned=cur, rows=len(rows))
        for row in rows:
            out.scanned = out.scanned.advanced(str(row[1]), int(row[2]))
            event = event_of(row)
            if event is None or (event_filter is not None and not event_filter.matches(event)):
                continue
            out.append(event)
        kept = self.kept.read_since(cur, event_filter=event_filter, limit=limit)
        out.scanned = out.scanned.joined(kept.scanned)
        out.rows += kept.rows
        out.extend(e for e in kept if e.origin == self.kept.origin)
        return out

    def append(self, event: Event) -> Optional[Cursor]:
        """A core write's event (`origin=CORE_ORIGIN`, no seq) is kept, and takes its place in the
        kept log. Any other event appends nothing: one that announces a row carries the row's place
        already (`doc_boundary.emit_artifact_change`), and one that announces no row is live
        only."""
        if event.seq is None and event.origin == self.kept.origin:
            event.origin = None
            return self.kept.append(event)
        return None

    def head(self) -> Cursor:
        """The cursor of a reader that has read every row."""
        marks: Dict[str, int] = {}
        cx = self.conn.read()
        for table in ("vertex", "edge", "tombstone"):
            for origin, seq in cx.execute(
                    "SELECT _origin, MAX(_seq) FROM %s WHERE _origin IS NOT NULL GROUP BY _origin"
                    % table):
                if seq is not None:
                    marks[str(origin)] = max(marks.get(str(origin), 0), int(seq))
        return Cursor.of(marks).joined(self.kept.head())


def _float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def event_of(row: Any) -> Optional[Event]:
    """The event one feed row reads as."""
    kind, origin, seq, rid, src, dst, label, body, cause, extra, at = tuple(row)
    if kind == "vertex":
        try:
            doc = json.loads(body or "{}")
        except ValueError:
            return None
        created, modified = doc.get("created_time"), doc.get("modified_time")
        name = cause or ("artifact.created" if not modified or modified == created
                         else "artifact.updated")
        container = doc.get("collection_id") or doc.get("root_id") or rid
        event = Event(name=name, payload={"artifact": redacted_artifact(doc)},
                      container_id=container, artifact_id=rid, content_type=extra,
                      actor_id=doc.get("modified_by") or doc.get("created_by"))
    elif kind == "edge":
        event = Event(name=cause or "edge.added",
                      payload={"edge": {"src": src, "dst": dst, "label": label}},
                      container_id=src, artifact_id=dst)
    elif kind == "tomb:vertex":
        event = Event(name=cause or "artifact.deleted", payload={},
                      container_id=body or extra or rid, artifact_id=rid)
    elif kind == "tomb:edge":
        event = Event(name=cause or "edge.removed",
                      payload={"edge": {"src": src, "dst": dst, "label": label}},
                      container_id=src, artifact_id=dst)
    else:
        return None
    if at is not None:
        event.ts = float(at)
    else:
        ts = _float((event.payload.get("artifact") or {}).get("modified_time"))
        if ts is not None:
            event.ts = ts
    event.payload = redact_content(event.payload)
    event.event_id = "%s:%s" % (origin, seq)
    event.origin, event.seq = str(origin), int(seq)
    event.containers = containers_of(event)
    return event


__all__ = ["RowFeed", "event_of"]
