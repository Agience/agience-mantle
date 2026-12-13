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
-- An archived node, by `by` at `at`: in Trash when `kept` is 0, else kept archived for good.
-- Every other node is live.
-- A node's replaced records, one per update: what History lists, reads and restores.
-- A row with no base holds the record whole, sealed as the node's own; a row with a base holds a
-- delta against that version of the node, a whole one (`mantle.core.history`).
CREATE TABLE IF NOT EXISTS versions (
    node_id TEXT NOT NULL,
    version TEXT NOT NULL,
    at REAL NOT NULL,
    sealed BLOB,
    content_ref TEXT,
    base TEXT,
    PRIMARY KEY (node_id, version)
);
CREATE INDEX IF NOT EXISTS versions_at ON versions (node_id, at);
-- The digest of the newest version retention dropped from a node's History: where its chain of
-- versions ends by design rather than by a missing row (`mantle.core.history.prune`).
CREATE TABLE IF NOT EXISTS history_floor (
    node_id TEXT PRIMARY KEY,
    digest TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS archived (
    node_id TEXT PRIMARY KEY,
    at REAL NOT NULL,
    by TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS archived_by ON archived (by, at);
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
"""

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
            if "kept" not in {r[1] for r in cx.execute("PRAGMA table_info(archived)")}:
                cx.execute("ALTER TABLE archived ADD COLUMN kept INTEGER NOT NULL DEFAULT 0")
            if "base" not in {r[1] for r in cx.execute("PRAGMA table_info(versions)")}:
                cx.execute("ALTER TABLE versions ADD COLUMN base TEXT")
            cx.executescript(ORDER_SCHEMA)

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

    def segments(self, node_id: str) -> List[Tuple[int, float, bytes]]:
        """`node_id`'s segments as (number, when, sealed), in append order."""
        return [(q, at, bytes(b)) for q, at, b in self.connect().execute(
            "SELECT seq, at, sealed FROM segments WHERE node_id = ? ORDER BY seq", (node_id,))]

    def stream_state(self, node_id: str) -> Optional[str]:
        """"open" or "final" for a node that was appended to or finalised, else None."""
        row = self.connect().execute("SELECT final FROM streams WHERE node_id = ?",
                                     (node_id,)).fetchone()
        return None if row is None else ("final" if row[0] else "open")

    def finalise_stream(self, node_id: str) -> None:
        self.connect().execute(
            "INSERT INTO streams (node_id, final) VALUES (?, 1) "
            "ON CONFLICT (node_id) DO UPDATE SET final = 1", (node_id,))

    def reopen_stream(self, node_id: str) -> None:
        self.connect().execute("UPDATE streams SET final = 0 WHERE node_id = ?", (node_id,))

    # -- versions ---------------------------------------------------------------------------

    def put_version(self, node: Node, version: str, sealed: Optional[bytes] = None,
                    base: Optional[str] = None) -> None:
        """Keep ``node``'s record as it is now, as ``version``, before an update replaces it:
        whole, or as ``sealed``, a delta against the node's version ``base``."""
        self.connect().execute(
            "INSERT OR IGNORE INTO versions (node_id, version, at, sealed, content_ref, base) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (node.id, version, node.updated_at, node.sealed if base is None else sealed,
             node.content_ref, base))

    def version_row(self, node_id: str, version: str) -> Optional[Tuple[float, bytes, Optional[str], Optional[str]]]:
        """``node_id``'s kept ``version`` as stored: (when, sealed, content_ref, base)."""
        return self.connect().execute(
            "SELECT at, sealed, content_ref, base FROM versions WHERE node_id = ? AND version = ?",
            (node_id, version)).fetchone()

    def newest_whole(self, node_id: str) -> Optional[Tuple[str, bytes]]:
        """``node_id``'s newest version kept whole, as (version, sealed)."""
        return self.connect().execute(
            "SELECT version, sealed FROM versions WHERE node_id = ? AND base IS NULL "
            "AND sealed IS NOT NULL ORDER BY at DESC, version LIMIT 1", (node_id,)).fetchone()

    def versions_past(self, node_id: str, keep: int) -> List[Tuple[str, Optional[str]]]:
        """``node_id``'s versions past its newest ``keep``, newest first, apart from a whole one a
        kept delta is taken against: each as (version, content_ref)."""
        kept = ("SELECT version, base FROM versions WHERE node_id = ? "
                "ORDER BY at DESC, version LIMIT ?")
        return [(v, ref) for v, ref in self.connect().execute(
            f"SELECT version, content_ref FROM versions WHERE node_id = ? "
            f"AND version NOT IN (SELECT version FROM ({kept})) "
            f"AND version NOT IN (SELECT base FROM ({kept}) WHERE base IS NOT NULL) "
            f"ORDER BY at DESC, version", (node_id, node_id, keep, node_id, keep))]

    def drop_versions(self, node_id: str, versions: Sequence[str], floor: Optional[str]) -> None:
        """Drop ``versions`` of ``node_id``, and set its History's floor to ``floor``."""
        cx = self.connect()
        cx.executemany("DELETE FROM versions WHERE node_id = ? AND version = ?",
                       [(node_id, v) for v in versions])
        if floor:
            cx.execute("INSERT OR REPLACE INTO history_floor (node_id, digest) VALUES (?, ?)",
                       (node_id, floor))

    def kept_versions(self, node_id: str) -> List[Tuple[str, bytes, Optional[str]]]:
        """``node_id``'s kept versions as stored: (version, sealed, base)."""
        return list(self.connect().execute(
            "SELECT version, sealed, base FROM versions WHERE node_id = ? AND sealed IS NOT NULL",
            (node_id,)))

    def reseal_version(self, node_id: str, version: str, sealed: bytes) -> None:
        self.connect().execute("UPDATE versions SET sealed = ? WHERE node_id = ? AND version = ?",
                               (sealed, node_id, version))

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
            "SELECT version, at FROM versions WHERE node_id = ? ORDER BY at DESC, version",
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
            "AND n.content_type = ? AND n.id NOT IN (SELECT node_id FROM archived) ORDER BY n.id",
            (src, content_type))]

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
        cx.execute("DELETE FROM archived WHERE node_id = ?", (node_id,))
        cx.execute("DELETE FROM links WHERE src = ? OR dst = ?", (node_id, node_id))
        cx.execute("DELETE FROM orders WHERE src = ?", (node_id,))
        cx.execute("DELETE FROM versions WHERE node_id = ?", (node_id,))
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
                        f"SELECT content_ref FROM versions WHERE node_id IN ({marks})"):
                out |= {r[0] for r in cx.execute(sql, chunk) if r[0]}
        return out

    def names_ref(self, ref: str) -> bool:
        """Does any node or kept version still name the content address `ref`?"""
        cx = self.connect()
        return any(cx.execute(sql, (ref,)).fetchone() for sql in (
            "SELECT 1 FROM nodes WHERE content_ref = ? LIMIT 1",
            "SELECT 1 FROM versions WHERE content_ref = ? LIMIT 1"))

    def settle(self) -> None:
        """Take the page images an erase left out of the file: a truncating checkpoint moves the
        WAL's frames, whose freed cells `secure_delete` zeroed, into the main file and empties the
        WAL."""
        self.connect().execute("PRAGMA wal_checkpoint(TRUNCATE)")

    # -- trash and archive ------------------------------------------------------------------

    def archive(self, node_id: str, by: str, *, kept: bool = False) -> None:
        """Archive `node_id` by `by`: into Trash, or with `kept` archived for good. A node moved
        between the two takes `by` and the time anew, so its Trash clock starts when it goes in;
        one already where it is asked to go keeps both."""
        self.connect().execute(
            "INSERT INTO archived (node_id, at, by, kept) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (node_id) DO UPDATE SET at = excluded.at, by = excluded.by, "
            "kept = excluded.kept WHERE archived.kept != excluded.kept",
            (node_id, now(), by, 1 if kept else 0))

    def unarchive(self, node_id: str, *, kept: Optional[bool] = None) -> None:
        """Make `node_id` live again: from either state, or with `kept` only from that one."""
        if kept is None:
            self.connect().execute("DELETE FROM archived WHERE node_id = ?", (node_id,))
        else:
            self.connect().execute("DELETE FROM archived WHERE node_id = ? AND kept = ?",
                                   (node_id, 1 if kept else 0))

    def _archived_in(self, ids: Sequence[str], where: str) -> set:
        out: set = set()
        for at in range(0, len(ids), CHUNK):
            part = list(ids[at:at + CHUNK])
            out |= {r for (r,) in self.connect().execute(
                f"SELECT node_id FROM archived WHERE node_id IN ({','.join('?' * len(part))})"
                + where, part)}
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
            "SELECT node_id FROM archived WHERE by = ? AND kept = 0 ORDER BY at DESC", (by,))]

    def archived_at(self, by: str) -> Dict[str, float]:
        """When `by` put each of its Trash in it."""
        return dict(self.connect().execute(
            "SELECT node_id, at FROM archived WHERE by = ? AND kept = 0", (by,)).fetchall())

    def archived_before(self, cutoff: float) -> List[Tuple[str, str]]:
        """Each node put in Trash before `cutoff`, with who put it there, oldest first. A kept
        archive is never listed: it is never purged."""
        return [(r, b) for r, b in self.connect().execute(
            "SELECT node_id, by FROM archived WHERE at < ? AND kept = 0 ORDER BY at", (cutoff,))]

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

    def children(self, node_id: str, *, after: str = "", limit: int = 50) -> List[Edge]:
        """A keyset page of the edges out of `node_id`, in member order (`pos`, then `dst`), after
        the cursor `after` (an `Edge.cursor`; empty for the first page)."""
        pos, _, dst = after.rpartition("/")
        at = (float(pos), dst) if pos else (float("-inf"), dst)
        return [Edge(s, d, bool(o), p, q) for s, d, o, p, q in self.connect().execute(
            "SELECT src, dst, origin, propagate, pos FROM edges WHERE src = ? "
            "AND (pos, dst) > (?, ?) ORDER BY pos, dst LIMIT ?", (node_id, *at, int(limit)))]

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


__all__ = ["CHUNK", "Edge", "GrantRow", "Node", "SCHEMA", "Store", "now"]
