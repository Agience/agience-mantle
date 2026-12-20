"""The core's lattice (Pharos §24): nodes, edges and grants in one SQLite file.

The store reads structure only: ids, types, times, edges and grants, and when each workflow rule
armed on a node falls due (`services.workflow`). A node's context and body are one sealed blob
(`mantle.core.seal`), opaque here.

Every read is on an indexed column and every list pages by keyset (`after`, `limit`): nothing
counts rows, and no predicate reads inside a JSON field (§24, practical lattice discipline).

A mask is `mantle.attenuation.Mask.code`: nine CRUDEASIO action bits and the allow bit. An edge's
`propagate` holds the actions it conducts as a mask code; a grant's `mask` holds its actions and
effect.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

SCHEMA = """
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    root_id TEXT NOT NULL,
    content_type TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    sealed BLOB,
    content_ref TEXT
);
CREATE INDEX IF NOT EXISTS nodes_root ON nodes (root_id);
CREATE TABLE IF NOT EXISTS root_owners (
    root_id TEXT PRIMARY KEY,
    owner TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS edges (
    src TEXT NOT NULL,
    dst TEXT NOT NULL,
    origin INTEGER NOT NULL,
    propagate INTEGER NOT NULL,
    pos REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (src, dst)
);
CREATE INDEX IF NOT EXISTS edges_dst ON edges (dst, src);
CREATE TABLE IF NOT EXISTS grants (
    id TEXT PRIMARY KEY,
    grantee TEXT NOT NULL,
    resource TEXT NOT NULL,
    mask INTEGER NOT NULL,
    state TEXT NOT NULL DEFAULT 'active'
);
CREATE INDEX IF NOT EXISTS grants_grantee ON grants (grantee, resource);
CREATE INDEX IF NOT EXISTS grants_resource ON grants (resource);
-- A deny is a mask below the allow bit (512): few, and read once per request.
CREATE INDEX IF NOT EXISTS grants_deny ON grants (grantee) WHERE mask < 512 AND state = 'active';
-- A node's chain: its replaced versions, one per write, each found by its record's digest
-- (`mantle.core.seal.digest`), which the version after it names as its parent: what History walks,
-- reads and restores. A row with no base holds the record whole, sealed as the node's own; a row
-- with a base holds a delta against that version of the node, a whole one (`mantle.core.history`).
-- A digest is NULL only on a record written before the core signed its versions, until
-- `mantle.system.sign_core_versions` signs it.
CREATE TABLE IF NOT EXISTS chain (
    node_id TEXT NOT NULL,
    version TEXT NOT NULL,
    at REAL NOT NULL,
    sealed BLOB,
    content_ref TEXT,
    base TEXT,
    digest TEXT,
    PRIMARY KEY (node_id, version)
);
CREATE INDEX IF NOT EXISTS chain_at ON chain (node_id, at);
CREATE INDEX IF NOT EXISTS chain_digest ON chain (node_id, digest);
-- The digest of the newest version retention dropped from a node's History: where its chain of
-- versions ends by design rather than by a missing row (`mantle.core.history.prune`).
CREATE TABLE IF NOT EXISTS history_floor (
    node_id TEXT PRIMARY KEY,
    digest TEXT NOT NULL
);
-- A named link: it names a node, and conducts nothing.
CREATE TABLE IF NOT EXISTS links (
    src TEXT NOT NULL,
    label TEXT NOT NULL,
    dst TEXT NOT NULL,
    PRIMARY KEY (src, label, dst)
);
CREATE INDEX IF NOT EXISTS links_dst ON links (dst, label);
"""

#: A container's member order: each edge's `pos`, members listed by (pos, dst), and the order's
#: version, which each move raises. Run after `SCHEMA`, once an older file's edges have `pos`.
ORDER_SCHEMA = """
CREATE INDEX IF NOT EXISTS edges_order ON edges (src, pos, dst);
CREATE TABLE IF NOT EXISTS orders (
    src TEXT PRIMARY KEY,
    version INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS segments (
    node_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    at REAL NOT NULL,
    sealed BLOB NOT NULL,
    PRIMARY KEY (node_id, seq)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS streams (
    node_id TEXT PRIMARY KEY,
    final INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS blob_drops (
    ref TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS workflow_stay (
    root_id TEXT NOT NULL,
    rule TEXT NOT NULL,
    due_at REAL NOT NULL,
    fired INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (root_id, rule)
);
CREATE INDEX IF NOT EXISTS workflow_stay_due ON workflow_stay (fired, due_at);
CREATE TABLE IF NOT EXISTS workflow_due (
    root_id TEXT NOT NULL,
    rule TEXT NOT NULL,
    due_at REAL NOT NULL,
    PRIMARY KEY (root_id, rule)
);
CREATE INDEX IF NOT EXISTS workflow_due_at ON workflow_due (due_at);
CREATE TABLE IF NOT EXISTS files_unopened (
    node_id TEXT PRIMARY KEY,
    at REAL NOT NULL,
    why TEXT NOT NULL DEFAULT ''
);
"""

#: A node's archive state, the index of its newest record's ``archived`` (`Session._put`): who
#: archived it and when, and whether it is kept archived for good (1) or in their Trash (0). A
#: node whose `archived_by` is NULL is live.
ARCHIVE_COLUMNS = (("archived_by", "TEXT"), ("archived_at", "REAL"),
                   ("kept", "INTEGER NOT NULL DEFAULT 0"))
ARCHIVE_SCHEMA = """
CREATE INDEX IF NOT EXISTS nodes_trash ON nodes (archived_by, kept, archived_at)
    WHERE archived_by IS NOT NULL;
CREATE INDEX IF NOT EXISTS nodes_trash_at ON nodes (kept, archived_at) WHERE archived_by IS NOT NULL;
CREATE INDEX IF NOT EXISTS nodes_type ON nodes (content_type, id) WHERE archived_by IS NULL;
"""


def _columns(cx: sqlite3.Connection, table: str) -> Set[str]:
    return {r[1] for r in cx.execute(f"PRAGMA table_info({table})")}


def _fold_side_tables(cx: sqlite3.Connection) -> None:
    """Fold a file's `versions` and `archived` tables, from before the chain, into the chain and
    the nodes' archive columns, and drop them, in one transaction. A file without them is left as
    it is."""
    cx.executescript(ARCHIVE_SCHEMA)
    tables = {r for (r,) in cx.execute("SELECT name FROM sqlite_master WHERE type = 'table' "
                                       "AND name IN ('versions', 'archived')")}
    if not tables:
        return
    cx.execute("BEGIN IMMEDIATE")
    try:
        if "versions" in tables:
            base = "base" if "base" in _columns(cx, "versions") else "NULL"
            cx.execute("INSERT OR IGNORE INTO chain (node_id, version, at, sealed, content_ref, "
                       f"base, digest) SELECT node_id, version, at, sealed, content_ref, {base}, "
                       "NULL FROM versions")
            cx.execute("DROP TABLE versions")
        if "archived" in tables:
            kept = "a.kept" if "kept" in _columns(cx, "archived") else "0"
            cx.execute("UPDATE nodes SET (archived_by, archived_at, kept) = "
                       f"(SELECT a.by, a.at, {kept} FROM archived a WHERE a.node_id = nodes.id) "
                       "WHERE id IN (SELECT node_id FROM archived)")
            cx.execute("DROP TABLE archived")
        cx.execute("COMMIT")
    except BaseException:
        cx.execute("ROLLBACK")
        raise


#: SQLite's default bound on host parameters is 999 on older builds; stay under it.
CHUNK = 500


@dataclass(frozen=True)
class Node:
    id: str
    root_id: str
    content_type: str
    created_at: float
    updated_at: float
    sealed: Optional[bytes]
    content_ref: Optional[str]


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    origin: bool
    propagate: int
    pos: float = 0.0

    @property
    def cursor(self) -> str:
        """Where a page of its container's members that ends at this edge goes on from."""
        return f"{self.pos!r}/{self.dst}"


@dataclass(frozen=True)
class GrantRow:
    id: str
    grantee: str
    resource: str
    mask: int
    state: str


class Store:
    """One SQLite file. Each thread gets its own connection; writes are serialized by SQLite's
    own lock (WAL mode), so readers never wait on a writer. A thread's connection is closed once
    the thread has ended (the server's worker threads come and go), so open connections stay as
    many as the live threads that read."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._local = threading.local()
        self._open: List[Tuple[threading.Thread, sqlite3.Connection]] = []
        self._open_lock = threading.Lock()
        with self.connect() as cx:
            cx.executescript(SCHEMA)
            if "pos" not in {r[1] for r in cx.execute("PRAGMA table_info(edges)")}:
                cx.execute("ALTER TABLE edges ADD COLUMN pos REAL NOT NULL DEFAULT 0")
            have = {r[1] for r in cx.execute("PRAGMA table_info(nodes)")}
            for col, decl in ARCHIVE_COLUMNS:
                if col not in have:
                    cx.execute(f"ALTER TABLE nodes ADD COLUMN {col} {decl}")
            cx.executescript(ORDER_SCHEMA)
            _fold_side_tables(cx)

    def connect(self) -> sqlite3.Connection:
        cx = getattr(self._local, "cx", None)
        if cx is None:
            cx = sqlite3.connect(self.path, timeout=30.0, isolation_level=None,
                                 check_same_thread=False)
            cx.execute("PRAGMA journal_mode=WAL")
            cx.execute("PRAGMA synchronous=NORMAL")
            cx.execute("PRAGMA foreign_keys=OFF")
            # A deleted row's cells are zeroed, not left in a free page (`settle`).
            cx.execute("PRAGMA secure_delete=ON")
            self._local.cx = cx
            with self._open_lock:
                ended = [c for t, c in self._open if not t.is_alive()]
                self._open = [(t, c) for t, c in self._open if t.is_alive()]
                self._open.append((threading.current_thread(), cx))
            for gone in ended:
                gone.close()
        return cx

    def read(self) -> sqlite3.Connection:
        """This thread's connection, for a read of the workflow rule rows (`services.workflow`)."""
        return self.connect()

    @contextmanager
    def write(self) -> Iterator[sqlite3.Cursor]:
        """A cursor for a write of the workflow rule rows: inside the node write this thread has
        open, so they commit with it, or in a transaction of their own."""
        cx = self.connect()
        if cx.in_transaction:
            yield cx.cursor()
            return
        cx.execute("BEGIN IMMEDIATE")
        try:
            yield cx.cursor()
            cx.execute("COMMIT")
        except BaseException:
            cx.execute("ROLLBACK")
            raise

    def connections(self) -> int:
        """How many connections the store holds open."""
        with self._open_lock:
            return len(self._open)

    def close(self) -> None:
        """Close every thread's connection; a thread that reads again opens a new one."""
        with self._open_lock:
            opened, self._open = self._open, []
        for _, cx in opened:
            cx.close()
        self._local = threading.local()

    # -- nodes ------------------------------------------------------------------------------

    def put_node(self, node: Node) -> None:
        self.connect().execute(
            "INSERT INTO nodes (id, root_id, content_type, created_at, updated_at, sealed, "
            "content_ref) VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (id) DO UPDATE SET "
            "root_id = excluded.root_id, content_type = excluded.content_type, "
            "updated_at = excluded.updated_at, "
            "sealed = excluded.sealed, content_ref = excluded.content_ref",
            (node.id, node.root_id, node.content_type, node.created_at, node.updated_at,
             node.sealed, node.content_ref))

    # -- root owners: whose own key seals a root (`mantle.core.seal`) -----------------------

    def owner_of(self, root_id: str) -> Optional[str]:
        """The person whose own key seals ``root_id``'s blobs, where one is recorded."""
        row = self.connect().execute(
            "SELECT owner FROM root_owners WHERE root_id = ?", (root_id,)).fetchone()
        return row[0] if row else None

    def set_owner(self, root_id: str, owner: str) -> None:
        """Record ``owner`` for ``root_id``, once: a root's owner never changes, since its blobs
        are sealed under the owner's key."""
        self.connect().execute(
            "INSERT INTO root_owners (root_id, owner) VALUES (?, ?) ON CONFLICT (root_id) "
            "DO NOTHING", (root_id, owner))

    # -- streams: a node that grows by appended segments ---------------------------------------

    def next_segment(self, node_id: str) -> int:
        """The number `node_id`'s next segment takes (0 first)."""
        (seq,) = self.connect().execute(
            "SELECT COALESCE(MAX(seq) + 1, 0) FROM segments WHERE node_id = ?", (node_id,)).fetchone()
        return seq

    def put_segment(self, node_id: str, seq: int, at: float, sealed: bytes) -> None:
        """Keep one sealed segment as `node_id`'s number `seq`, and mark the node a stream."""
        cx = self.connect()
        cx.execute("INSERT INTO segments (node_id, seq, at, sealed) VALUES (?, ?, ?, ?)",
                   (node_id, seq, at, sealed))
        cx.execute("INSERT OR IGNORE INTO streams (node_id, final) VALUES (?, 0)", (node_id,))

    def rewrite_segment(self, node_id: str, seq: int, sealed: bytes) -> None:
        """Replace segment ``seq`` of ``node_id``'s sealed bytes, as a reseal does."""
        self.connect().execute("UPDATE segments SET sealed = ? WHERE node_id = ? AND seq = ?",
                               (sealed, node_id, seq))

    def segments(self, node_id: str) -> List[Tuple[int, float, bytes]]:
        """`node_id`'s segments as (number, when, sealed), in append order."""
        return [(q, at, bytes(b)) for q, at, b in self.connect().execute(
            "SELECT seq, at, sealed FROM segments WHERE node_id = ? ORDER BY seq", (node_id,))]

    def stream_state(self, node_id: str) -> Optional[str]:
        """"open" or "final" for a node that was appended to or finalised, else None."""
        row = self.connect().execute("SELECT final FROM streams WHERE node_id = ?",
                                     (node_id,)).fetchone()
        return None if row is None else ("final" if row[0] else "open")

    def streamed(self, node_ids: List[str]) -> set:
        """Those of `node_ids` that were appended to or finalised: one read for all of them."""
        if not node_ids:
            return set()
        return {r[0] for r in self.connect().execute(
            "SELECT node_id FROM streams WHERE node_id IN (SELECT value FROM json_each(?))",
            (json.dumps(node_ids),))}

    def finalise_stream(self, node_id: str) -> None:
        self.connect().execute(
            "INSERT INTO streams (node_id, final) VALUES (?, 1) "
            "ON CONFLICT (node_id) DO UPDATE SET final = 1", (node_id,))

    def reopen_stream(self, node_id: str) -> None:
        self.connect().execute("UPDATE streams SET final = 0 WHERE node_id = ?", (node_id,))

    def drop_segments(self, node_id: str) -> None:
        """Drop `node_id`'s segments: a finalised stream's content holds them."""
        self.connect().execute("DELETE FROM segments WHERE node_id = ?", (node_id,))

    # -- versions ---------------------------------------------------------------------------

    def put_version(self, node: Node, version: str, sealed: Optional[bytes] = None,
                    base: Optional[str] = None, digest: Optional[str] = None) -> None:
        """Keep ``node``'s record as it is now, as ``version`` with its record's ``digest``,
        before a write replaces it: whole, or as ``sealed``, a delta against the node's version
        ``base``."""
        self.connect().execute(
            "INSERT OR IGNORE INTO chain (node_id, version, at, sealed, content_ref, base, digest) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (node.id, version, node.updated_at, node.sealed if base is None else sealed,
             node.content_ref, base, digest))

    def version_of_digest(self, node_id: str, digest: str) -> Optional[str]:
        """The kept version of ``node_id`` whose record has ``digest``."""
        row = self.connect().execute("SELECT version FROM chain WHERE node_id = ? AND digest = ? "
                                     "LIMIT 1", (node_id, digest)).fetchone()
        return row[0] if row else None

    def unsigned_versions(self, node_id: str) -> List[str]:
        """``node_id``'s kept versions written before the core signed them, oldest first."""
        return [v for (v,) in self.connect().execute(
            "SELECT version FROM chain WHERE node_id = ? AND digest IS NULL ORDER BY at, rowid",
            (node_id,))]

    def rewrite_version(self, node_id: str, version: str, sealed: bytes, digest: str) -> None:
        """Hold ``version`` whole as ``sealed``, its record's ``digest``."""
        self.connect().execute("UPDATE chain SET sealed = ?, base = NULL, digest = ? "
                               "WHERE node_id = ? AND version = ?", (sealed, digest, node_id, version))

    def version_row(self, node_id: str, version: str) -> Optional[Tuple[float, bytes, Optional[str], Optional[str]]]:
        """``node_id``'s kept ``version`` as stored: (when, sealed, content_ref, base)."""
        return self.connect().execute(
            "SELECT at, sealed, content_ref, base FROM chain WHERE node_id = ? AND version = ?",
            (node_id, version)).fetchone()

    def newest_whole(self, node_id: str) -> Optional[Tuple[str, bytes]]:
        """``node_id``'s newest version kept whole, as (version, sealed)."""
        return self.connect().execute(
            "SELECT version, sealed FROM chain WHERE node_id = ? AND base IS NULL "
            "AND sealed IS NOT NULL ORDER BY at DESC, rowid DESC LIMIT 1", (node_id,)).fetchone()

    def versions_past(self, node_id: str, keep: int) -> List[Tuple[str, Optional[str]]]:
        """``node_id``'s versions past its newest ``keep``, newest first, apart from a whole one a
        kept delta is taken against: each as (version, content_ref)."""
        kept = ("SELECT version, base FROM chain WHERE node_id = ? "
                "ORDER BY at DESC, rowid DESC LIMIT ?")
        return [(v, ref) for v, ref in self.connect().execute(
            f"SELECT version, content_ref FROM chain WHERE node_id = ? "
            f"AND version NOT IN (SELECT version FROM ({kept})) "
            f"AND version NOT IN (SELECT base FROM ({kept}) WHERE base IS NOT NULL) "
            f"ORDER BY at DESC, rowid DESC", (node_id, node_id, keep, node_id, keep))]

    def drop_versions(self, node_id: str, versions: Sequence[str], floor: Optional[str]) -> None:
        """Drop ``versions`` of ``node_id``, and set its History's floor to ``floor``."""
        cx = self.connect()
        cx.executemany("DELETE FROM chain WHERE node_id = ? AND version = ?",
                       [(node_id, v) for v in versions])
        if floor:
            cx.execute("INSERT OR REPLACE INTO history_floor (node_id, digest) VALUES (?, ?)",
                       (node_id, floor))

    def kept_versions(self, node_id: str) -> List[Tuple[str, bytes, Optional[str]]]:
        """``node_id``'s kept versions as stored: (version, sealed, base)."""
        return list(self.connect().execute(
            "SELECT version, sealed, base FROM chain WHERE node_id = ? AND sealed IS NOT NULL",
            (node_id,)))

    def reseal_version(self, node_id: str, version: str, sealed: bytes) -> None:
        self.connect().execute("UPDATE chain SET sealed = ? WHERE node_id = ? AND version = ?",
                               (sealed, node_id, version))

    def move_ref(self, node_id: str, old: str, new: str) -> None:
        """Name ``new`` where ``node_id`` and its kept versions named the file ``old``."""
        cx = self.connect()
        cx.execute("UPDATE nodes SET content_ref = ? WHERE id = ? AND content_ref = ?",
                   (new, node_id, old))
        cx.execute("UPDATE chain SET content_ref = ? WHERE node_id = ? AND content_ref = ?",
                   (new, node_id, old))

    def reseal_segment(self, node_id: str, seq: int, sealed: bytes) -> None:
        self.connect().execute("UPDATE segments SET sealed = ? WHERE node_id = ? AND seq = ?",
                               (sealed, node_id, seq))

    def history_floor(self, node_id: str) -> Optional[str]:
        row = self.connect().execute(
            "SELECT digest FROM history_floor WHERE node_id = ?", (node_id,)).fetchone()
        return row[0] if row else None

    def versions(self, node_id: str) -> List[Tuple[str, float]]:
        """``node_id``'s kept versions as (version, when it was written), newest first."""
        return [(v, at) for v, at in self.connect().execute(
            "SELECT version, at FROM chain WHERE node_id = ? ORDER BY at DESC, rowid DESC",
            (node_id,))]

    def node(self, node_id: str) -> Optional[Node]:
        row = self.connect().execute(
            "SELECT id, root_id, content_type, created_at, updated_at, sealed, content_ref "
            "FROM nodes WHERE id = ?", (node_id,)).fetchone()
        return Node(*row) if row else None

    def made_in(self, src: str, content_type: str) -> List[Node]:
        """The live nodes of `content_type` made in `src` (its origin members), in id order."""
        return [Node(*r) for r in self.connect().execute(
            "SELECT n.id, n.root_id, n.content_type, n.created_at, n.updated_at, n.sealed, "
            "n.content_ref FROM edges e JOIN nodes n ON n.id = e.dst WHERE e.src = ? AND e.origin "
            "AND n.content_type = ? AND n.archived_by IS NULL ORDER BY n.id",
            (src, content_type))]

    def of_type(self, content_type: str, *, after: str = "", limit: int = 200) -> List[Node]:
        """A keyset page of the live nodes of `content_type`, in id order, after the id `after`."""
        return [Node(*r) for r in self.connect().execute(
            "SELECT id, root_id, content_type, created_at, updated_at, sealed, content_ref FROM nodes "
            "WHERE content_type = ? AND archived_by IS NULL AND id > ? ORDER BY id LIMIT ?",
            (content_type, after, int(limit)))]

    def made_by(self, node_id: str) -> Optional[str]:
        """The node `node_id` was made in (its origin parent), or None for a root."""
        row = self.connect().execute(
            "SELECT src FROM edges WHERE dst = ? AND origin ORDER BY src LIMIT 1", (node_id,)).fetchone()
        return row[0] if row else None

    def nodes(self, ids: Sequence[str]) -> List[Node]:
        out: List[Node] = []
        for at in range(0, len(ids), CHUNK):
            part = list(ids[at:at + CHUNK])
            marks = ",".join("?" * len(part))
            out += [Node(*r) for r in self.connect().execute(
                "SELECT id, root_id, content_type, created_at, updated_at, sealed, content_ref "
                f"FROM nodes WHERE id IN ({marks})", part)]
        order = {i: n for n, i in enumerate(ids)}
        return sorted(out, key=lambda n: order[n.id])

    def page(self, *, after: str = "", limit: int = 500) -> List[Node]:
        """A keyset page of every node, in id order, after the id ``after``."""
        return [Node(*r) for r in self.connect().execute(
            "SELECT id, root_id, content_type, created_at, updated_at, sealed, content_ref "
            "FROM nodes WHERE id > ? ORDER BY id LIMIT ?", (after, int(limit)))]

    def drop_node(self, node_id: str) -> None:
        """Erase `node_id`: the node, every edge into or out of it, the grants on it and its
        Trash entry, and its member order."""
        cx = self.connect()
        cx.execute("DELETE FROM nodes WHERE id = ?", (node_id,))
        cx.execute("DELETE FROM edges WHERE src = ? OR dst = ?", (node_id, node_id))
        cx.execute("DELETE FROM grants WHERE resource = ?", (node_id,))
        cx.execute("DELETE FROM links WHERE src = ? OR dst = ?", (node_id, node_id))
        cx.execute("DELETE FROM orders WHERE src = ?", (node_id,))
        cx.execute("DELETE FROM chain WHERE node_id = ?", (node_id,))
        cx.execute("DELETE FROM history_floor WHERE node_id = ?", (node_id,))
        cx.execute("DELETE FROM segments WHERE node_id = ?", (node_id,))
        cx.execute("DELETE FROM streams WHERE node_id = ?", (node_id,))

    def content_refs(self, node_ids: Sequence[str]) -> Set[str]:
        """The content addresses the nodes of `node_ids` name, in their live row or any kept
        version."""
        ids = list(node_ids)
        out: Set[str] = set()
        cx = self.connect()
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            marks = ",".join("?" * len(chunk))
            for sql in (f"SELECT content_ref FROM nodes WHERE id IN ({marks})",
                        f"SELECT content_ref FROM chain WHERE node_id IN ({marks})"):
                out |= {r[0] for r in cx.execute(sql, chunk) if r[0]}
        return out

    def mark_blob_drops(self, refs) -> None:
        """Record content addresses whose blobs are to be removed, in the caller's write, so the
        record commits with the rows that stopped naming them (`blob_drops`)."""
        self.connect().executemany("INSERT OR IGNORE INTO blob_drops (ref) VALUES (?)",
                                   [(r,) for r in refs])

    def blob_drops(self) -> List[str]:
        """The content addresses recorded for removal and not yet swept."""
        return [r[0] for r in self.connect().execute("SELECT ref FROM blob_drops ORDER BY ref")]

    def clear_blob_drop(self, ref: str) -> None:
        """Forget `ref`'s record once its blob is removed or found named again."""
        cx = self.connect()
        cx.execute("DELETE FROM blob_drops WHERE ref = ?", (ref,))
        if not cx.in_transaction:
            cx.commit()

    def note_unopened_file(self, node_id: str, why: str) -> bool:
        """Record that `node_id`'s file did not open when it was to be moved here, once: the first
        record and its time are kept. Whether this record is new."""
        cx = self.connect()
        new = cx.execute("INSERT OR IGNORE INTO files_unopened (node_id, at, why) VALUES (?, ?, ?)",
                         (node_id, now(), why)).rowcount == 1
        if not cx.in_transaction:
            cx.commit()
        return new

    def clear_unopened_file(self, node_id: str) -> None:
        """Forget `node_id`'s record once its file is held here."""
        cx = self.connect()
        cx.execute("DELETE FROM files_unopened WHERE node_id = ?", (node_id,))
        if not cx.in_transaction:
            cx.commit()

    def unopened_files(self) -> Dict[str, str]:
        """Every file recorded as not opening, by node id, with why."""
        return dict(self.connect().execute("SELECT node_id, why FROM files_unopened ORDER BY node_id"))

    def names_ref(self, ref: str) -> bool:
        """Does any node or kept version still name the content address `ref`?"""
        cx = self.connect()
        return any(cx.execute(sql, (ref,)).fetchone() for sql in (
            "SELECT 1 FROM nodes WHERE content_ref = ? LIMIT 1",
            "SELECT 1 FROM chain WHERE content_ref = ? LIMIT 1"))

    def settle(self) -> None:
        """Take the page images an erase left out of the file: a truncating checkpoint moves the
        WAL's frames, whose freed cells `secure_delete` zeroed, into the main file and empties the
        WAL."""
        self.connect().execute("PRAGMA wal_checkpoint(TRUNCATE)")

    # -- trash and archive ------------------------------------------------------------------

    def set_archived(self, node_id: str, archived: Optional[Dict]) -> None:
        """Index ``node_id``'s archive state as its newest record has it: ``{"by", "at",
        "kept"}``, or None for live."""
        a = archived or {}
        self.connect().execute(
            "UPDATE nodes SET archived_by = ?, archived_at = ?, kept = ? WHERE id = ?",
            (a.get("by"), a.get("at"), 1 if a.get("kept") else 0, node_id))

    def archived_state(self, node_id: str) -> Optional[Dict]:
        """``node_id``'s archive state, ``{"by", "at", "kept"}``, or None when it is live."""
        row = self.connect().execute(
            "SELECT archived_by, archived_at, kept FROM nodes WHERE id = ? "
            "AND archived_by IS NOT NULL", (node_id,)).fetchone()
        return {"by": row[0], "at": row[1], "kept": bool(row[2])} if row else None

    def _archived_in(self, ids: Sequence[str], where: str) -> set:
        out: set = set()
        for at in range(0, len(ids), CHUNK):
            part = list(ids[at:at + CHUNK])
            out |= {r for (r,) in self.connect().execute(
                f"SELECT id FROM nodes WHERE id IN ({','.join('?' * len(part))}) "
                "AND archived_by IS NOT NULL" + where, part)}
        return out

    def archived_among(self, ids: Sequence[str]) -> set:
        """Which of `ids` are archived: in Trash or kept."""
        return self._archived_in(ids, "")

    def kept_among(self, ids: Sequence[str]) -> set:
        """Which of `ids` are kept archived (not in Trash)."""
        return self._archived_in(ids, " AND kept = 1")

    def trashed_among(self, ids: Sequence[str]) -> set:
        """Which of `ids` are in Trash."""
        return self._archived_in(ids, " AND kept = 0")

    def archived_by(self, by: str) -> List[str]:
        """What `by` put in Trash, most recent first."""
        return [r for (r,) in self.connect().execute(
            "SELECT id FROM nodes WHERE archived_by = ? AND kept = 0 ORDER BY archived_at DESC",
            (by,))]

    def archived_at(self, by: str) -> Dict[str, float]:
        """When `by` put each of its Trash in it."""
        return dict(self.connect().execute(
            "SELECT id, archived_at FROM nodes WHERE archived_by = ? AND kept = 0", (by,)).fetchall())

    def archived_before(self, cutoff: float) -> List[Tuple[str, str]]:
        """Each node put in Trash before `cutoff`, with who put it there, oldest first. A kept
        archive is never listed: it is never purged."""
        return [(r, b) for r, b in self.connect().execute(
            "SELECT id, archived_by FROM nodes WHERE archived_by IS NOT NULL AND kept = 0 "
            "AND archived_at < ? ORDER BY archived_at", (cutoff,))]

    # -- links ------------------------------------------------------------------------------

    def put_link(self, src: str, label: str, dst: str) -> None:
        self.connect().execute("INSERT OR IGNORE INTO links (src, label, dst) VALUES (?, ?, ?)",
                               (src, label, dst))

    def drop_links(self, src: str, label: str) -> int:
        return self.connect().execute("DELETE FROM links WHERE src = ? AND label = ?",
                                      (src, label)).rowcount

    def links_out(self, src: str, label: Optional[str] = None) -> List[tuple]:
        """`(label, dst)` of the links out of `src`, of one label when given."""
        q, args = "SELECT label, dst FROM links WHERE src = ?", [src]
        if label is not None:
            q, args = q + " AND label = ?", args + [label]
        return list(self.connect().execute(q + " ORDER BY label, dst", args))

    def links_in(self, dst: str) -> List[tuple]:
        """`(label, src)` of the links into `dst`."""
        return list(self.connect().execute(
            "SELECT label, src FROM links WHERE dst = ? ORDER BY label, src", (dst,)))

    # -- edges ------------------------------------------------------------------------------

    def put_edge(self, src: str, dst: str, *, origin: bool, propagate: int) -> None:
        """Hold `dst` in `src`: a new member goes last; a member already held keeps its place."""
        self.connect().execute(
            "INSERT INTO edges (src, dst, origin, propagate, pos) VALUES (?, ?, ?, ?, "
            "(SELECT COALESCE(MAX(pos), 0) + 1 FROM edges WHERE src = ?)) "
            "ON CONFLICT (src, dst) DO UPDATE SET origin = excluded.origin, "
            "propagate = excluded.propagate", (src, dst, int(origin), int(propagate), src))

    def set_positions(self, src: str, positions: Sequence[Tuple[str, float]]) -> None:
        self.connect().executemany(
            "UPDATE edges SET pos = ? WHERE src = ? AND dst = ?",
            [(float(p), src, d) for d, p in positions])

    def order_version(self, src: str) -> int:
        row = self.connect().execute("SELECT version FROM orders WHERE src = ?", (src,)).fetchone()
        return int(row[0]) if row else 0

    def bump_order(self, src: str) -> int:
        """Raise `src`'s order version by one, and answer it."""
        cx = self.connect()
        cx.execute("INSERT INTO orders (src, version) VALUES (?, 1) "
                   "ON CONFLICT (src) DO UPDATE SET version = version + 1", (src,))
        return self.order_version(src)

    def drop_edge(self, src: str, dst: str) -> None:
        self.connect().execute("DELETE FROM edges WHERE src = ? AND dst = ?", (src, dst))

    def parents(self, node_id: str) -> List[Edge]:
        """Every edge into `node_id`, in `src` order."""
        return [Edge(s, d, bool(o), p, q) for s, d, o, p, q in self.connect().execute(
            "SELECT src, dst, origin, propagate, pos FROM edges WHERE dst = ? ORDER BY src",
            (node_id,))]

    def children(self, node_id: str, *, after: str = "", limit: int = 50,
                 content_type: Optional[str] = None, archived: Optional[bool] = None) -> List[Edge]:
        """A keyset page of the edges out of `node_id`, in member order (`pos`, then `dst`), after
        the cursor `after` (an `Edge.cursor`; empty for the first page). Given `content_type`, or
        `archived` (False: not archived; True: kept archived, not in Trash), only the edges to
        such members, selected in the query, so a page costs the same however many other members
        the container holds."""
        pos, _, dst = after.rpartition("/")
        at = (float(pos), dst) if pos else (float("-inf"), dst)
        where, args = "", []
        if content_type is not None:
            where, args = where + " AND n.content_type = ?", args + [content_type]
        if archived is False:
            where += " AND n.archived_by IS NULL"
        elif archived:
            where += " AND n.archived_by IS NOT NULL AND n.kept = 1"
        join = " JOIN nodes n ON n.id = e.dst" if where else ""
        return [Edge(s, d, bool(o), p, q) for s, d, o, p, q in self.connect().execute(
            f"SELECT e.src, e.dst, e.origin, e.propagate, e.pos FROM edges e{join} WHERE e.src = ? "
            f"AND (e.pos, e.dst) > (?, ?){where} ORDER BY e.pos, e.dst LIMIT ?",
            (node_id, *at, *args, int(limit)))]

    def under(self, roots: Sequence[str], content_types: Sequence[str]) -> List[str]:
        """The nodes at or below `roots`, each once and in id order, of any of `content_types`."""
        if not roots or not content_types:
            return []
        types = ",".join("?" * len(content_types))
        return [i for (i,) in self.connect().execute(
            "WITH RECURSIVE r(id) AS (SELECT value FROM json_each(?) UNION "
            "SELECT e.dst FROM edges e JOIN r ON e.src = r.id) "
            f"SELECT n.id FROM nodes n JOIN r ON n.id = r.id WHERE n.content_type IN ({types}) "
            "ORDER BY n.id", (json.dumps(list(roots)), *content_types))]

    def changed_under(self, roots: Sequence[str], *, after: Optional[Tuple[float, str]] = None,
                      limit: int = 50) -> List[Tuple[Node, str]]:
        """The nodes at or below `roots`, newest change first (`updated_at`, then id), below
        `after` (a node's `(updated_at, id)`) when given: at most `limit` of them, each with the
        container it sits in (a root, itself). A node in two containers comes once."""
        if not roots:
            return []
        t, last = after if after is not None else (float("inf"), "")
        out: Dict[str, Tuple[Node, str]] = {}
        for r in self.connect().execute(
                "WITH RECURSIVE r(id, via) AS (SELECT value, value FROM json_each(?) UNION "
                "SELECT e.dst, e.src FROM edges e JOIN r ON e.src = r.id) "
                "SELECT n.id, n.root_id, n.content_type, n.created_at, n.updated_at, n.sealed, "
                "n.content_ref, r.via FROM nodes n JOIN r ON n.id = r.id "
                "WHERE n.updated_at < ? OR (n.updated_at = ? AND n.id < ?) "
                "ORDER BY n.updated_at DESC, n.id DESC LIMIT ?",
                (json.dumps(list(roots)), t, t, last, int(limit))):
            out.setdefault(r[0], (Node(*r[:7]), r[7]))
        return list(out.values())

    # -- grants -----------------------------------------------------------------------------

    def put_grant(self, grant: GrantRow) -> None:
        self.connect().execute(
            "INSERT INTO grants (id, grantee, resource, mask, state) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (id) DO UPDATE SET mask = excluded.mask, state = excluded.state",
            (grant.id, grant.grantee, grant.resource, grant.mask, grant.state))

    def drop_grants(self, ids: Iterable[str]) -> None:
        ids = sorted(set(ids))
        for at in range(0, len(ids), CHUNK):
            part = ids[at:at + CHUNK]
            self.connect().execute(f"DELETE FROM grants WHERE id IN ({','.join('?' * len(part))})",
                                   part)

    def grants_of_on(self, grantee: str, resources: Iterable[str]) -> List[GrantRow]:
        """`grantee`'s active grants on `resources`: one indexed read per chunk."""
        ids = sorted(set(resources))
        out: List[GrantRow] = []
        for at in range(0, len(ids), CHUNK):
            part = ids[at:at + CHUNK]
            marks = ",".join("?" * len(part))
            out += [GrantRow(*r) for r in self.connect().execute(
                "SELECT id, grantee, resource, mask, state FROM grants WHERE grantee = ? "
                f"AND state = 'active' AND resource IN ({marks})", [grantee, *part])]
        return out

    def held_by(self, grantee: str) -> List[str]:
        """The resources `grantee` holds an active allow grant on: the roots of what it reaches."""
        return [r for (r,) in self.connect().execute(
            "SELECT DISTINCT resource FROM grants WHERE grantee = ? AND state = 'active' "
            "AND mask >= 512 ORDER BY resource", (grantee,))]

    def denies_of(self, grantee: str) -> List[GrantRow]:
        """`grantee`'s active deny grants. A deny is a rare, deliberate act, so this is short;
        the allow bit is `Mask`'s highest, so a deny is a mask below it."""
        return [GrantRow(*r) for r in self.connect().execute(
            "SELECT id, grantee, resource, mask, state FROM grants WHERE grantee = ? "
            "AND mask < 512 AND state = 'active'", (grantee,))]


def now() -> float:
    return time.time()


__all__ = ["ARCHIVE_COLUMNS", "CHUNK", "Edge", "GrantRow", "Node", "SCHEMA", "Store", "now"]
