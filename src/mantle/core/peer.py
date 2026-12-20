"""The core peers: two nodes bring their cores' rows in line by comparing a digest, never by
reading each other whole.

Every row the core keeps that describes the lattice is a keyed row with a fingerprint: a node and
its archive state, a root's owner, an edge, a named link, a grant, a kept version of a node's
chain, a segment of a stream and a stream's state. The digest is a fixed array of buckets; a row
falls in the bucket its key hashes to, and a bucket holds the XOR of its rows' key-and-fingerprint
hashes. XOR is order-free, so two cores holding the same rows give the same buckets, and a bucket
that differs is where they differ. A round reads the peer's digest, then the keys and fingerprints
of each bucket that differs, then only the rows this node lacks or holds otherwise, and applies
them. `sync_round` pulls both ways.

Rows travel as the core keeps them: a node's record, each kept version and each segment stay
sealed (`mantle.core.seal`). They open on a node holding a custody of the owner's master key, which
is the person's own key on every node they use, and a version chain verifies there as the same
writer's. A node with no custody of that key holds the rows and opens none of them.

A grant decides what a principal may do, so it travels signed, as on the lattice path
(`mantle.mesh.authority`): the node holding the mesh authority key signs each grant it sends, and
a node applies a grant only when it carries a valid signature by the authority public key. A node
that does not hold the key sends no grants, so the grants every node holds are the signer's.

Which of two differing rows a node keeps is fixed, so both nodes settle on the same one: a node's
newer record (by `updated_at`) wins; for every other row the one with the greater fingerprint
wins. A grant is the signer's as it arrives. A node's record names the segments its stream holds,
so a newer record takes away a segment its write dropped, and a segment sent with an older record
of its node than this core holds is not applied (a finalised stream folds its segments into the
record, so one kept would read twice). A line appended on one node while another node wrote the
same node is that write's fork, and the newer record decides it. Other rows are added and changed, never
taken away: a node or edge dropped on one core stays on the other (`DEFERRED`). A file's bytes (`content_ref`) do not
travel with its node.

A peer may be scoped to one root (`scope`): it serves only the rows of that root's nodes, the edges
and links from them and the grants on them, so a shard follows one collection, such as a team's
board, and nothing else of the source. A core that applies rows indexes each node and segment it
applied for search under its own search key, opening them with the owner's key it holds, so what
arrives is found as what is written there is. `follow` keeps a shard in line with a source by
events: it pulls, then waits on the source's change mark (`wait`), which answers as soon as the
source's file commits a write, and pulls again.

A pull compares the whole digest, so it is the repair path. `catch_up` reads the source node's
event log from a cursor instead, keeps the events addressed to the shard root
(`mantle.events.containment` addresses each core write to every container up to it), asks for only
the rows those events name, applies them and returns the cursor to resume from. An event the log
lost is a row the next pull finds.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Protocol, Sequence, Tuple

from mantle.core import shard
from mantle.core.store import GrantRow, Node, Store

#: Buckets in a digest. Each holds the XOR of ~N/BUCKETS rows, so a round over a few changed rows
#: reads a few buckets' keys.
BUCKETS = 256
#: Rows asked for, and keys read from SQLite, at a time.
PAGE = 500
#: The content type a grant crosses as, which `mantle.mesh.authority` signs and verifies.
GRANT_TYPE = "application/vnd.agience.grant+json"

KINDS = ("node", "owner", "edge", "link", "grant", "chain", "seg", "stream")
#: How often a wait reads the source's change counter.
TICK = 0.05

log = logging.getLogger(__name__)


def _h(data: str) -> bytes:
    return hashlib.sha256(data.encode("utf-8")).digest()


def _blob(b: Optional[bytes]) -> str:
    return "" if b is None else hashlib.sha256(b).hexdigest()


def _b64(b: Optional[bytes]) -> Optional[str]:
    return None if b is None else base64.b64encode(b).decode("ascii")


def _unb64(s: Optional[str]) -> Optional[bytes]:
    return None if s is None else base64.b64decode(s)


def bucket_of(key: str, buckets: int = BUCKETS) -> int:
    return int.from_bytes(_h(key)[:4], "big") % buckets


def _mark(key: str, fp: str) -> int:
    return int.from_bytes(_h(key + "\0" + fp), "big")


def _k(*parts: Any) -> str:
    return "\x1f".join(str(p) for p in parts)


def _split(key: str) -> List[str]:
    return key.split("\x1f")


def fingerprints(store: Store) -> Iterator[Tuple[str, str]]:
    """Every row the core peers, as (key, fingerprint), read a table at a time by a cursor. The
    shard root, its owner, its grant and its edges are the shard's own and never cross
    (`mantle.core.shard`)."""
    cx = store.connect()
    top = shard.root_of(store)
    for nid, root, ct, created, updated, sealed, ref, by, at, kept in cx.execute(
            "SELECT id, root_id, content_type, created_at, updated_at, sealed, content_ref, "
            "archived_by, archived_at, kept FROM nodes"):
        if nid == top:
            continue
        yield _k("node", nid), _k(repr(updated), root, ct, repr(created), _blob(sealed), ref or "",
                                  by or "", repr(at), kept)
    for root, owner in cx.execute("SELECT root_id, owner FROM root_owners"):
        if root == top:
            continue
        yield _k("owner", root), owner
    for src, dst, origin, prop, pos in cx.execute(
            "SELECT src, dst, origin, propagate, pos FROM edges"):
        if src == top:
            continue
        yield _k("edge", src, dst), _k(origin, prop, repr(pos))
    for src, label, dst in cx.execute("SELECT src, label, dst FROM links"):
        yield _k("link", src, label, dst), ""
    for gid, grantee, resource, mask, state in cx.execute(
            "SELECT id, grantee, resource, mask, state FROM grants"):
        if resource == top:
            continue
        yield _k("grant", gid), _k(grantee, resource, mask, state)
    for nid, version, at, sealed, ref, base, digest in cx.execute(
            "SELECT node_id, version, at, sealed, content_ref, base, digest FROM chain"):
        if nid == top:
            continue
        yield _k("chain", nid, version), _k(repr(at), _blob(sealed), ref or "", base or "",
                                            digest or "")
    for nid, seq, at, sealed in cx.execute("SELECT node_id, seq, at, sealed FROM segments"):
        yield _k("seg", nid, seq), _k(repr(at), _blob(sealed))
    for nid, final in cx.execute("SELECT node_id, final FROM streams"):
        yield _k("stream", nid), str(final)


def _row(store: Store, key: str) -> Optional[Dict[str, Any]]:
    """The row ``key`` names, as it crosses to a peer; None when this core no longer holds it."""
    kind, *rest = _split(key)
    cx = store.connect()
    if kind == "node":
        r = cx.execute("SELECT id, root_id, content_type, created_at, updated_at, sealed, "
                       "content_ref, archived_by, archived_at, kept FROM nodes WHERE id = ?",
                       (rest[0],)).fetchone()
        if r is None:
            return None
        return {"key": key, "id": r[0], "root_id": r[1], "content_type": r[2], "created_at": r[3],
                "updated_at": r[4], "sealed": _b64(r[5]), "content_ref": r[6],
                "archived": None if r[7] is None else {"by": r[7], "at": r[8], "kept": bool(r[9])},
                "seqs": [seq for seq, _, _ in store.segments(r[0])]}
    if kind == "owner":
        owner = store.owner_of(rest[0])
        return None if owner is None else {"key": key, "root_id": rest[0], "owner": owner}
    if kind == "edge":
        r = cx.execute("SELECT origin, propagate, pos FROM edges WHERE src = ? AND dst = ?",
                       (rest[0], rest[1])).fetchone()
        return None if r is None else {"key": key, "src": rest[0], "dst": rest[1],
                                       "origin": bool(r[0]), "propagate": r[1], "pos": r[2]}
    if kind == "link":
        r = cx.execute("SELECT 1 FROM links WHERE src = ? AND label = ? AND dst = ?",
                       tuple(rest)).fetchone()
        return None if r is None else {"key": key, "src": rest[0], "label": rest[1], "dst": rest[2]}
    if kind == "grant":
        r = cx.execute("SELECT grantee, resource, mask, state FROM grants WHERE id = ?",
                       (rest[0],)).fetchone()
        return None if r is None else {"key": key, "id": rest[0], "content_type": GRANT_TYPE,
                                       "grantee": r[0], "resource": r[1], "mask": r[2],
                                       "state": r[3]}
    if kind == "chain":
        r = cx.execute("SELECT at, sealed, content_ref, base, digest FROM chain "
                       "WHERE node_id = ? AND version = ?", (rest[0], rest[1])).fetchone()
        return None if r is None else {"key": key, "node_id": rest[0], "version": rest[1],
                                       "at": r[0], "sealed": _b64(r[1]), "content_ref": r[2],
                                       "base": r[3], "digest": r[4]}
    if kind == "seg":
        r = cx.execute("SELECT at, sealed FROM segments WHERE node_id = ? AND seq = ?",
                       (rest[0], int(rest[1]))).fetchone()
        if r is None:
            return None
        node = store.node(rest[0])
        return {"key": key, "node_id": rest[0], "seq": int(rest[1]), "at": r[0],
                "sealed": _b64(r[1]), "node_at": None if node is None else node.updated_at}
    if kind == "stream":
        r = cx.execute("SELECT final FROM streams WHERE node_id = ?", (rest[0],)).fetchone()
        return None if r is None else {"key": key, "node_id": rest[0], "final": int(r[0])}
    return None


def _fp_of_row(row: Dict[str, Any]) -> str:
    """The fingerprint ``row`` gives once applied: what `fingerprints` reads back for it."""
    kind = _split(row["key"])[0]
    if kind == "node":
        a = row.get("archived") or {}
        return _k(repr(row["updated_at"]), row["root_id"], row["content_type"],
                  repr(row["created_at"]), _blob(_unb64(row["sealed"])), row["content_ref"] or "",
                  a.get("by") or "", repr(a.get("at")), 1 if a.get("kept") else 0)
    if kind == "owner":
        return row["owner"]
    if kind == "edge":
        return _k(int(row["origin"]), row["propagate"], repr(float(row["pos"])))
    if kind == "link":
        return ""
    if kind == "grant":
        return _k(row["grantee"], row["resource"], row["mask"], row["state"])
    if kind == "chain":
        return _k(repr(row["at"]), _blob(_unb64(row["sealed"])), row["content_ref"] or "",
                  row["base"] or "", row["digest"] or "")
    if kind == "seg":
        return _k(repr(row["at"]), _blob(_unb64(row["sealed"])))
    return str(row["final"])


#: The rows a node sends of its owner's own writes (`CorePeer.push`, `owners_writes`): a node and
#: its kept versions, segments and stream, and the edges and links from it. Never a grant or a
#: root's owner, which only the unit's origin writes.
OWN_KINDS = ("node", "chain", "seg", "stream", "edge", "link")


def _key_of(row: Dict[str, Any]) -> Optional[str]:
    """The key ``row``'s own fields name, so a row whose key names another is refused."""
    kind = _split(str(row.get("key") or ""))[0]
    try:
        if kind == "node":
            return _k("node", row["id"])
        if kind == "chain":
            return _k("chain", row["node_id"], row["version"])
        if kind == "seg":
            return _k("seg", row["node_id"], int(row["seq"]))
        if kind == "stream":
            return _k("stream", row["node_id"])
        if kind == "edge":
            return _k("edge", row["src"], row["dst"])
        if kind == "link":
            return _k("link", row["src"], row["label"], row["dst"])
    except (KeyError, TypeError, ValueError):
        return None
    return None


def owners_writes(store: Store, root_id: str, rows: Sequence[Dict[str, Any]],
                  can: Callable[[str, str], bool]) -> Tuple[List[Dict[str, Any]], int]:
    """Of ``rows`` a caller sent from its own node for ``root_id``, those it may write here, as
    its own writes (Pharos, peering a local shard with a hosted shard): a node of the root it may
    update, or a new node of the root where it may create, and the versions, segments, stream,
    edges and links of such nodes, an edge only to a node of the root. A grant, a root's owner, a
    row outside the root and a row whose key names another row are refused. ``can(node_id,
    action)`` is the caller's reach here. Answers the rows taken and how many were refused."""
    def in_root(nid: Any) -> bool:
        held = store.node(str(nid))
        return held is not None and held.root_id == root_id

    taken: List[Dict[str, Any]] = []
    ours: set = set()
    refused = 0
    for row in rows:
        if _split(str(row.get("key") or ""))[0] != "node":
            continue
        nid, held = str(row.get("id") or ""), store.node(str(row.get("id") or ""))
        if _key_of(row) != row.get("key") or row.get("root_id") != root_id:
            ok = False
        elif held is not None:
            ok = held.root_id == root_id and can(nid, "update")
        else:
            ok = nid != root_id and can(root_id, "create")
        if ok:
            ours.add(nid)
            taken.append(row)
        else:
            refused += 1

    def writes(nid: Any, *actions: str) -> bool:
        return str(nid) in ours or (in_root(nid) and any(can(str(nid), a) for a in actions))

    for row in rows:
        kind = _split(str(row.get("key") or ""))[0]
        if kind == "node":
            continue
        ok = kind in OWN_KINDS and _key_of(row) == row.get("key")
        if ok and kind in ("chain", "seg", "stream"):
            ok = writes(row["node_id"], "update")
        elif ok and kind == "edge":
            ok = writes(row["src"], "create", "update") and (str(row["dst"]) in ours
                                                              or in_root(row["dst"]))
        elif ok:
            ok = writes(row["src"], "update")
        if ok:
            taken.append(row)
        else:
            refused += 1
    return taken, refused


def _wins(kind: str, ours: Optional[str], theirs: str) -> bool:
    """Whether the peer's row, fingerprint ``theirs``, replaces ours. Both nodes decide alike."""
    if ours is None:
        return True
    if ours == theirs:
        return False
    if kind == "node":
        mine, other = float(_split(ours)[0]), float(_split(theirs)[0])
        if mine != other:
            return other > mine
    return theirs > ours


class Peer(Protocol):
    """What a round reads of the other node: its digest, a bucket's keys, and rows by key."""

    def digest(self, buckets: int = BUCKETS) -> List[int]: ...

    def keys(self, bucket: int, buckets: int = BUCKETS) -> Dict[str, str]: ...

    def rows(self, keys: Sequence[str]) -> List[Dict[str, Any]]: ...

    def mark(self) -> int: ...

    def wait(self, mark: int, timeout: float) -> int: ...

    def named(self, cursor: str = "", limit: int = PAGE) -> Dict[str, Any]: ...

    def keys_of(self, ids: Sequence[str]) -> Dict[str, str]: ...

    def apply(self, rows: Sequence[Dict[str, Any]]) -> Dict[str, int]: ...


@dataclass
class CorePeer:
    """One node's core as a peer: what it serves to another node, and how it applies what it
    pulls. ``signer`` is the authority key of the unit whose origin this node is; ``authority`` the
    keyring a grant is verified against, by the root its resource lies under (one public key is
    every root's). Both default to the node's configuration (`mantle.mesh.authority`)."""

    store: Store
    signer: Any = None
    authority: Any = None
    stats: Dict[str, int] = field(default_factory=dict)
    #: The root whose rows alone this peer serves; None serves every row.
    scope: Optional[str] = None
    #: The core whose search index takes what this peer applies.
    core: Any = None
    #: The node's durable feed (`mantle.events.row_feed.RowFeed`), which `named` reads; None for a
    #: peer that only pulls.
    log: Any = None

    @classmethod
    def of(cls, store: Store, *, scope: Optional[str] = None, core: Any = None) -> "CorePeer":
        from mantle.mesh import authority
        return cls(store, authority.signing_key(), authority.keyring(), scope=scope, core=core)

    # -- what a peer reads ----------------------------------------------------------------

    def digest(self, buckets: int = BUCKETS, *, held: bool = False) -> List[int]:
        """The digest of the rows this peer serves; with ``held``, of every row it holds in its
        scope, the grants it would not send included, which is what it compares a peer's against."""
        marks = [0] * buckets
        rows = self._served(held=True) if held else self._served()
        for key, fp in rows:
            marks[bucket_of(key, buckets)] ^= _mark(key, fp)
        return marks

    def keys(self, bucket: int, buckets: int = BUCKETS) -> Dict[str, str]:
        return {key: fp for key, fp in self._served() if bucket_of(key, buckets) == bucket}

    def rows(self, keys: Sequence[str]) -> List[Dict[str, Any]]:
        out = []
        ids = None if self.scope is None else self._scoped()
        for key in keys:
            if not self._serves(key, ids):
                continue
            row = _row(self.store, key)
            if row is None:
                continue
            if _split(key)[0] == "grant":
                from mantle.mesh import authority
                row = authority.sign_row(row, self.signer)
            out.append(row)
        return out

    def named(self, cursor: str = "", limit: int = PAGE) -> Dict[str, Any]:
        """The nodes the events after ``cursor`` name, of those addressed to the shard root, read
        from at most ``limit`` log rows: ``ids``, the ``cursor`` the read reached and how many
        ``rows`` it looked at (none: the reader is caught up)."""
        top = shard.root_of(self.store)
        batch = self.log.read_since(cursor or "", limit=limit)
        ids: List[str] = []
        for event in batch:
            nid = event.artifact_id
            if nid and nid != top and top in (event.containers or ()) and nid not in ids:
                ids.append(nid)
        return {"ids": ids, "cursor": str(batch.scanned), "rows": batch.rows}

    def keys_of(self, ids: Sequence[str]) -> Dict[str, str]:
        """The keys and fingerprints of the rows this peer serves that describe the nodes ``ids``:
        each node and, for a root, its owner; the edges and links into and out of it; the grants
        on it; its kept versions, segments and stream."""
        want = set(ids)
        out = {}
        for key, fp in self._served():
            kind, *parts = _split(key)
            named = _split(fp)[1:2] if kind == "grant" else parts
            if want.intersection(named):
                out[key] = fp
        return out

    def _serves(self, key: str, ids: Optional[set] = None, grants: Optional[bool] = None) -> bool:
        """Whether this peer serves ``key``: a grant only from the node that signs grants (or
        with ``grants``), and with a scope only a row of the scope's nodes, ``ids``."""
        kind, *rest = _split(key)
        if kind == "grant" and not (self.signer is not None if grants is None else grants):
            return False
        if self.scope is None:
            return True
        ids = self._scoped() if ids is None else ids
        if kind == "owner":
            return rest[0] == self.scope
        if kind == "grant":
            row = self.store.connect().execute("SELECT resource FROM grants WHERE id = ?",
                                               (rest[0],)).fetchone()
            return row is not None and row[0] in ids
        if kind == "edge":
            return rest[0] in ids or rest[1] in ids
        return rest[0] in ids

    def _scoped(self) -> set:
        return {nid for (nid,) in self.store.connect().execute(
            "SELECT id FROM nodes WHERE root_id = ?", (self.scope,))}

    def _served(self, *, held: bool = False) -> Iterator[Tuple[str, str]]:
        grants_too = held or self.signer is not None
        ids = None if self.scope is None else self._scoped()
        grants = {}
        if self.scope is not None:
            grants = {gid: res for gid, res in self.store.connect().execute(
                "SELECT id, resource FROM grants")}
        for k, fp in fingerprints(self.store):
            kind, *rest = _split(k)
            if kind == "grant" and self.scope is not None:
                if grants_too and grants.get(rest[0]) in ids:
                    yield k, fp
                continue
            if self._serves(k, ids, grants_too):
                yield k, fp

    # -- a change mark --------------------------------------------------------------------

    def mark(self) -> int:
        """This core's change mark: it moves whenever another connection commits to its file."""
        return _watch(self.store).mark()

    def wait(self, mark: int, timeout: float) -> int:
        """The change mark once it is no longer ``mark``, or as it is after ``timeout`` s."""
        return _watch(self.store).wait(mark, timeout)

    # -- what this node applies -----------------------------------------------------------

    def _held(self) -> Dict[str, str]:
        return dict(fingerprints(self.store))

    def apply(self, rows: Sequence[Dict[str, Any]], held: Optional[Dict[str, str]] = None) -> int:
        """Apply the rows that replace what this core holds, in one transaction; how many."""
        from mantle.mesh import authority
        held = self._held() if held is None else held
        store = self.store
        cx = store.connect()
        applied = 0
        landed: List[Dict[str, Any]] = []
        # The unit a grant's resource lies under is its node's root, from this batch or this core.
        roots = {r["id"]: r.get("root_id") for r in rows if _split(r["key"])[0] == "node"}

        def root_of(resource: Any) -> Optional[str]:
            if resource in roots:
                return roots[resource]
            found = cx.execute("SELECT root_id FROM nodes WHERE id = ?", (resource,)).fetchone()
            return found[0] if found else None

        cx.execute("BEGIN IMMEDIATE")
        try:
            for row in rows:
                key = row["key"]
                kind = _split(key)[0]
                if kind == "grant":
                    if not authority.verifies_under(row, self.authority, root_of(row.get("resource"))):
                        self.stats["refused_unsigned_grants"] = (
                            self.stats.get("refused_unsigned_grants", 0) + 1)
                        continue
                    if self.signer is not None or held.get(key) == _fp_of_row(row):
                        continue                # the signer's own grants are the grants
                elif not _wins(kind, held.get(key), _fp_of_row(row)):
                    continue
                elif kind == "seg" and self._stale(row):
                    continue
                self._put(kind, row)
                applied += 1
                if kind in ("node", "seg"):
                    landed.append(row)
            if applied:
                shard.hold_loose(store)
            cx.execute("COMMIT")
        except BaseException:
            cx.execute("ROLLBACK")
            raise
        self.stats["applied"] = self.stats.get("applied", 0) + applied
        if self.core is not None and landed:
            self._index(landed)
        return applied

    def _index(self, rows: Sequence[Dict[str, Any]]) -> None:
        """Index each node and segment applied, under this core's search key, as a write here
        would. One this core cannot open (it holds no custody of the owner) is counted."""
        from mantle.core.search import body_text, search_key
        from mantle.core.seal import NODE_PRINCIPAL, SealError
        core, store = self.core, self.store
        seal, key = core.seal(), search_key(core.secret())
        with store.write():
            for row in rows:
                node = store.node(row.get("id") or row.get("node_id"))
                if node is None:
                    continue
                if seal.strict and store.owner_of(node.root_id) != NODE_PRINCIPAL:
                    # Under principal custody a person's words are indexed only under their own
                    # key, at their own write or open; a round runs with no one here.
                    self.stats["unopened"] = self.stats.get("unopened", 0) + 1
                    continue
                try:
                    if "seq" in row:
                        text = seal.open_segment(node.root_id, node.id, int(row["seq"]),
                                                 _unb64(row["sealed"]))
                        core.index.put_segment(key, node.id, text)
                    elif node.sealed:
                        head = seal.open(node.root_id, node.id, node.sealed)
                        core.index.put(key, node.id, head.get("context") or {},
                                       body_text(node.content_type, head.get("content")))
                except SealError:
                    self.stats["unopened"] = self.stats.get("unopened", 0) + 1

    def _stale(self, seg: Dict[str, Any]) -> bool:
        """Whether ``seg`` comes from a record of its node older than the one this core holds,
        whose write may have dropped it."""
        node = self.store.node(seg["node_id"])
        sent = seg.get("node_at")
        return node is not None and sent is not None and float(sent) < node.updated_at

    def _put(self, kind: str, row: Dict[str, Any]) -> None:
        store, cx = self.store, self.store.connect()
        if kind == "node":
            store.put_node(Node(row["id"], row["root_id"], row["content_type"],
                                float(row["created_at"]), float(row["updated_at"]),
                                _unb64(row["sealed"]), row["content_ref"]))
            store.set_archived(row["id"], row.get("archived"))
            keep = {int(q) for q in row.get("seqs") or ()}
            for seq, _, _ in store.segments(row["id"]):
                if seq not in keep:
                    cx.execute("DELETE FROM segments WHERE node_id = ? AND seq = ?",
                               (row["id"], seq))
        elif kind == "owner":
            cx.execute("INSERT INTO root_owners (root_id, owner) VALUES (?, ?) ON CONFLICT "
                       "(root_id) DO UPDATE SET owner = excluded.owner",
                       (row["root_id"], row["owner"]))
        elif kind == "edge":
            cx.execute("INSERT INTO edges (src, dst, origin, propagate, pos) VALUES (?, ?, ?, ?, ?) "
                       "ON CONFLICT (src, dst) DO UPDATE SET origin = excluded.origin, "
                       "propagate = excluded.propagate, pos = excluded.pos",
                       (row["src"], row["dst"], int(row["origin"]), int(row["propagate"]),
                        float(row["pos"])))
        elif kind == "link":
            store.put_link(row["src"], row["label"], row["dst"])
        elif kind == "grant":
            store.put_grant(GrantRow(row["id"], row["grantee"], row["resource"], int(row["mask"]),
                                     row["state"]))
        elif kind == "chain":
            cx.execute("INSERT INTO chain (node_id, version, at, sealed, content_ref, base, digest) "
                       "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (node_id, version) DO UPDATE SET "
                       "at = excluded.at, sealed = excluded.sealed, content_ref = "
                       "excluded.content_ref, base = excluded.base, digest = excluded.digest",
                       (row["node_id"], row["version"], float(row["at"]), _unb64(row["sealed"]),
                        row["content_ref"], row["base"], row["digest"]))
        elif kind == "seg":
            cx.execute("INSERT INTO segments (node_id, seq, at, sealed) VALUES (?, ?, ?, ?) "
                       "ON CONFLICT (node_id, seq) DO UPDATE SET at = excluded.at, "
                       "sealed = excluded.sealed",
                       (row["node_id"], int(row["seq"]), float(row["at"]), _unb64(row["sealed"])))
        elif kind == "stream":
            cx.execute("INSERT INTO streams (node_id, final) VALUES (?, ?) ON CONFLICT (node_id) "
                       "DO UPDATE SET final = excluded.final", (row["node_id"], int(row["final"])))

    # -- a round --------------------------------------------------------------------------

    def pull(self, peer: Peer, buckets: int = BUCKETS) -> Dict[str, int]:
        """Bring in what ``peer`` holds and this core lacks or holds otherwise. Says how many
        buckets differed, rows were asked for and rows were applied."""
        theirs = peer.digest(buckets)
        ours = self.digest(buckets, held=True)
        differing = [b for b in range(buckets) if theirs[b] != ours[b]]
        held = self._held()
        wanted: List[str] = []
        for b in differing:
            for key, fp in peer.keys(b, buckets).items():
                if held.get(key) != fp:
                    wanted.append(key)
        applied = 0
        for at in range(0, len(wanted), PAGE):
            applied += self.apply(peer.rows(wanted[at:at + PAGE]), held)
            held = self._held() if at + PAGE < len(wanted) else held
        return {"buckets": len(differing), "asked": len(wanted), "applied": applied}

    def push(self, peer: Peer, buckets: int = BUCKETS) -> Dict[str, int]:
        """Send ``peer`` what this core holds in scope and it lacks or holds older: `pull` the
        other way, for the node that dials (Pharos, peering a local shard with a hosted shard).
        Only rows of `OWN_KINDS` go, and the peer applies only the caller's own writes
        (`owners_writes`). Says how many buckets differed and rows were sent, applied and refused."""
        theirs = peer.digest(buckets)
        ours = self.digest(buckets, held=True)
        differing = {b for b in range(buckets) if theirs[b] != ours[b]}
        mine: Dict[int, Dict[str, str]] = {}
        for key, fp in self._served(held=True):
            b = bucket_of(key, buckets)
            if b in differing and _split(key)[0] in OWN_KINDS:
                mine.setdefault(b, {})[key] = fp
        sending: List[str] = []
        for b, held in mine.items():
            have = peer.keys(b, buckets)
            sending += [key for key, fp in held.items() if _wins(_split(key)[0], have.get(key), fp)]
        applied = refused = 0
        for at in range(0, len(sending), PAGE):
            got = peer.apply(self.rows(sending[at:at + PAGE]))
            applied += int(got.get("applied") or 0)
            refused += int(got.get("refused") or 0)
        return {"buckets": len(differing), "sent": len(sending), "applied": applied,
                "refused": refused}


def follow(shard: CorePeer, source: Peer, stop: threading.Event, *, timeout: float = 25.0,
           on_pull=None) -> None:
    """Keep ``shard`` in line with ``source`` until ``stop`` is set: pull, then wait on the
    source's change mark and pull again each time it moves. A failed pull or wait is logged and
    tried again after a second; the timed wait is the repair path for a change a wait missed."""
    mark = None
    while not stop.is_set():
        try:
            if mark is None:
                mark = source.mark()
                moved = shard.pull(source)
            else:
                now_mark = source.wait(mark, timeout)
                if now_mark == mark:
                    continue
                mark = now_mark
                moved = shard.pull(source)
            if on_pull is not None:
                on_pull(moved)
        except Exception as e:                  # noqa: BLE001 - the follower outlives a bad round
            log.warning("core follow: %s; trying again", e)
            mark = None
            stop.wait(1.0)


def catch_up(ours: CorePeer, peer: Peer, cursor: str = "", limit: int = PAGE) -> Dict[str, Any]:
    """Bring into ``ours`` what ``peer``'s events after ``cursor`` name, a page of its log at a
    time until a read looks at no rows: only those nodes' rows, and no digest. Returns the
    ``cursor`` to resume from, and how many nodes the events named, rows were asked for and rows
    were applied."""
    named = asked = applied = 0
    while True:
        got = peer.named(cursor, limit)
        cursor = got["cursor"]
        if not got["rows"]:
            break
        named += len(got["ids"])
        if not got["ids"]:
            continue
        held = ours._held()
        wanted = [k for k, fp in peer.keys_of(got["ids"]).items() if held.get(k) != fp]
        asked += len(wanted)
        for at in range(0, len(wanted), PAGE):
            applied += ours.apply(peer.rows(wanted[at:at + PAGE]), held)
    return {"cursor": cursor, "named": named, "asked": asked, "applied": applied}


class _Watch:
    """A connection of its own to a core's file, whose `PRAGMA data_version` moves when any
    other connection commits there."""

    def __init__(self, path: str) -> None:
        self._cx = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()

    def mark(self) -> int:
        with self._lock:
            return int(self._cx.execute("PRAGMA data_version").fetchone()[0])

    def wait(self, mark: int, timeout: float) -> int:
        end = time.monotonic() + max(0.0, timeout)
        while True:
            now_mark = self.mark()
            if now_mark != mark or time.monotonic() >= end:
                return now_mark
            time.sleep(TICK)


_watches: Dict[str, _Watch] = {}
_watches_lock = threading.Lock()


def _watch(store: Store) -> _Watch:
    with _watches_lock:
        w = _watches.get(store.path)
        if w is None:
            w = _watches[store.path] = _Watch(store.path)
        return w


def sync_round(a: CorePeer, b: CorePeer, buckets: int = BUCKETS) -> Dict[str, Dict[str, int]]:
    """One sync round between two cores: each pulls what the other holds."""
    return {"a": a.pull(b, buckets), "b": b.pull(a, buckets)}


def rows_json(rows: Sequence[Dict[str, Any]]) -> str:
    """Rows as they cross a wire."""
    return json.dumps(list(rows), separators=(",", ":"))


__all__ = ["BUCKETS", "CorePeer", "Peer", "bucket_of", "catch_up", "fingerprints", "follow", "rows_json",
           "sync_round"]
