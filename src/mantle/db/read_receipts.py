"""Read receipts: each read of someone else's content through a grant, kept for whoever administers the
collection it was read in.

A receipt names the reader, the artifact, the collection and the time, and nothing of what was asked:
no query text, no excerpt. It is written when a request opens an artifact's body (`doc_boundary.
decrypt_artifact_content`) for a reader who is neither its creator nor the principal its content is
keyed to. Opening another person's content takes a grant that reaches it, so "a read through a
grant" is decided where the content key is released, whatever route, tool or search asked for it.

A request collects its receipts as it reads (`note`) and writes them once when it ends (`write`),
from the middleware that opens the queue (`main._read_receipts`): one write per request, never one
per hit, and none from work no request asked for (indexing, migration, a mesh merge), which runs
with no queue. A service principal's reads are the node's own and leave none.

Local, never replicated: the node that served the read keeps its receipt. Listed by `list_for` for
a collection's admins (`GET /grants/receipts`, the `list_read_receipts` tool). Kept for the Trash
window and no longer (`expire`, run by `services.trash.expire_events`).
"""

from __future__ import annotations

import contextvars
import time
from typing import List, Optional, Tuple

DDL = [
    """CREATE TABLE IF NOT EXISTS read_receipt (
         id            INTEGER PRIMARY KEY AUTOINCREMENT,
         collection_id TEXT NOT NULL,
         artifact_id   TEXT NOT NULL,
         reader_id     TEXT NOT NULL,
         reader_type   TEXT NOT NULL,
         at            REAL NOT NULL
       )""",
    "CREATE INDEX IF NOT EXISTS ix_read_receipt_collection ON read_receipt(collection_id, id)",
    "CREATE INDEX IF NOT EXISTS ix_read_receipt_at ON read_receipt(at)",
]

#: The principal types whose reads leave receipts: a person and a key acting for one. A `service`
#: principal is the node reading for itself.
READERS = ("user", "grant_key")

_QUEUE: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("mantle_read_receipts",
                                                                       default=None)


def begin() -> Tuple[contextvars.Token, dict]:
    """Open a request's receipt queue. Returns the token for `end` and the queue for `write`."""
    queue: dict = {}
    return _QUEUE.set(queue), queue


def note(doc: dict) -> None:
    """Queue a receipt for this request's opening of `doc`'s body, when its reader is someone other
    than the artifact's creator or the principal its content is keyed to. One per artifact and
    reader for the request, however often it is opened."""
    queue = _QUEUE.get()
    if queue is None or not doc:
        return
    from mantle.services.acting_principal import current_acting_principal
    actor = current_acting_principal()
    if actor is None or actor.principal_type not in READERS or not actor.principal_id:
        return
    from mantle.db.doc_boundary import CONTENT_KEY_PRINCIPAL
    reader = str(actor.principal_id)
    if reader in {str(doc.get("created_by") or ""), str(doc.get(CONTENT_KEY_PRINCIPAL) or "")}:
        return
    collection = doc.get("collection_id")
    artifact = doc.get("root_id") or doc.get("id") or doc.get("_key")
    if not collection or not artifact:
        return
    queue.setdefault((str(collection), str(artifact), reader),
                     (actor.principal_type, time.time()))


def end(token: contextvars.Token) -> None:
    """Close a request's queue, in the context `begin` opened it in."""
    _QUEUE.reset(token)


def write(queue: dict, db=None) -> int:
    """Write the receipts a closed queue holds, in one write. The receipts written."""
    if not queue:
        return 0
    if db is None:
        from mantle.db import backend
        db = backend.store_handle()
    rows = [(c, a, r, kind, at) for (c, a, r), (kind, at) in queue.items()]
    with db.artifacts.db.write() as cur:
        cur.executemany("INSERT INTO read_receipt(collection_id, artifact_id, reader_id, reader_type, "
                        "at) VALUES(?, ?, ?, ?, ?)", rows)
    return len(rows)


def expire(db, before: float) -> int:
    """Delete the receipts written before `before` (epoch seconds). The receipts deleted."""
    with db.artifacts.db.write() as cur:
        return int(cur.execute("DELETE FROM read_receipt WHERE at < ?", (float(before),)).rowcount or 0)


def list_for(db, collection_id: str, *, limit: int = 100, before: Optional[int] = None) -> List[dict]:
    """The receipts of `collection_id`, newest first, `limit` at most, those older than receipt
    `before` when it is given."""
    sql = ("SELECT id, collection_id, artifact_id, reader_id, reader_type, at FROM read_receipt "
           "WHERE collection_id = ?")
    args: list = [str(collection_id)]
    if before is not None:
        sql += " AND id < ?"
        args.append(int(before))
    sql += " ORDER BY id DESC LIMIT ?"
    args.append(int(limit))
    got = db.artifacts.db.read().execute(sql, args).fetchall()
    from datetime import datetime, timezone
    return [{"id": r[0], "collection_id": r[1], "artifact_id": r[2], "reader_id": r[3],
             "reader_type": r[4], "at": datetime.fromtimestamp(r[5], timezone.utc).isoformat()}
            for r in got]
