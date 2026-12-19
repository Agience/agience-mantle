"""`LatticeGraphStore` — the edge half of the lattice store.

An edge is an observation: it records that some observer looked and found a
relation. That is why edges carry `(_origin, _seq)` exactly as vertices do — they
replicate, so they need a replication-stable version identity — and it is why
`add_edges` must be idempotent rather than merely convenient.

Idempotency is the load-bearing property here. Mesh segments are replayed:
consume is retried on any held cursor, so the same edge arrives again and again,
by design. The primary key `edge_key = blake2b(src || \\0 || dst || \\0 || label, 16)`
makes a re-add an update in place, so replaying a segment any number of times
leaves exactly one row per edge.
"""
from __future__ import annotations

import json
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import constants as K
from . import reach_journal as _journal
from . import schema as _schema
from . import seq as _seq
from .seq import LatticeConn, SeqAllocator

try:
    from .store import GraphStore as _GraphStoreABC
except Exception:
    _GraphStoreABC = object             # type: ignore[assignment,misc]

# props keys that are promoted to real columns rather than left in the JSON blob
_PROMOTED = ("force", "propagate", "is_origin", "order_key")

#: The context relation: **`src` is the context, `dst` is what sits in it.**
#:
#: The direction is load-bearing, and it is the opposite of how the relation reads in prose
#: ("an artifact has an edge to its context"). `propagate` means *what authority passes from
#: src to dst* everywhere else in this store; pointing the edge the other way and keeping the
#: column would silently invert that meaning for one label, which is the kind of local
#: exception that turns a mask into a footgun. So authority descends along the arrow here
#: exactly as it does along `contains`, and "what is this node's context?" is the inbound
#: read — one indexed seek on `ix_e_dst`, no more expensive than the outbound one.
#:
#: A context edge is a distinct label, so `edge_key = blake2b(src ‖ dst ‖ label)` never
#: collides with the containment edge between the same pair: the two relations can coexist
#: on one pair and a re-add of either updates only its own row. That is what makes this
#: additive — no existing walk sees a new edge, because every existing walk names its label.
CONTEXT_LABEL = "context"

#: What a context edge propagates when its writer does not say.
#:
#: **The empty mask — nothing.** `Mask.from_propagate` decodes `'[]'` to `attenuation.NOTHING`:
#: a permitted, navigable path that transmits no authority. It is not a new encoding; it is the
#: value `artifacts_router` already writes on a non-lineage link, read by the one decoder.
#:
#: A `None` default is what the column defines as *unrestricted*, and the decoder turns it into
#: :data:`attenuation.TOP`, so a context edge written with no arguments would propagate **every**
#: CRUDEASIO action. A default that confers maximum authority is the wrong default for a
#: security-relevant edge: it makes the careless write the dangerous one, and it means an
#: endpoint that forwards a caller-supplied pair without a mask hands out full authority over
#: whatever it names. Fail-closed is the only defensible direction here, and unlike a
#: containment edge (whose NULL default is load-bearing for a corpus already on disk) no context
#: edge exists yet to be re-interpreted — the relation has no production writer, so changing the
#: default costs nothing and is free only until it is not.
#:
#: A writer that wants authority to flow states which actions: `propagate=["read"]`,
#: `propagate=Mask.of(("read", "update"))`, or `propagate=None` for genuinely unrestricted.
#: `None` keeps meaning what the column has always meant — this changes the *default*, never the
#: decoding of a stored value.
DEFAULT_CONTEXT_PROPAGATE: Tuple[str, ...] = ()

#: The cap :meth:`LatticeGraphStore.edges_of` reads to when the caller does not name one.
#:
#: It is a memory backstop, not a page size — matched to `dst_ids_by_label`'s, because both answer
#: "everything about this one thing" rather than "the next N". The old value was 1000 and it was
#: reached in practice: a container with more members than that returned 1000 edges and no way to
#: know it. Exceeding this now raises :class:`EdgesTruncated`, so the number bounds how much a
#: single read may materialize, and never how much of the graph a caller is allowed to see.
EDGES_OF_LIMIT = 1_000_000


class EdgesTruncated(RuntimeError):
    """More edges exist on this node than the read was allowed to return.

    Raised rather than returning a short list because the two are indistinguishable to the caller,
    and eight in-tree callers of `edges_of` want every edge — including the authorization light
    cone. "I could not ask" is not "no", and a clipped edge list is the version of that mistake
    that shows up later as a document that stopped coming back.

    A caller that genuinely wants a bounded peek passes `partial_ok=True` and never sees this.
    """


class LatticeGraphStore(_GraphStoreABC):  # type: ignore[misc,valid-type]
    """Typed, idempotent, replicating edges.

    Pass the same `LatticeConn` the artifact store uses when vertices and edges
    live in one file — then an artifact and its edges commit atomically, and
    `LatticeConn.write()`'s reentrancy makes that composition safe. Two separate
    connections means two separate transactions and a window in which an artifact
    exists with no edges."""

    EDGE_TYPE = "edge"      # `sync.py` interpolates this into edge-feed queries

    def __init__(self, path_or_conn: Any, *, origin: str,
                 allocator: Optional[SeqAllocator] = None,
                 leaves: int = K.DEFAULT_LEAVES):
        """`path_or_conn` is a filesystem path or an existing `LatticeConn`. The
        allocator is reused automatically; there is no default `origin`, since a
        generated one would change on restart and fork this node's proper time."""
        if not origin:
            raise ValueError("LatticeGraphStore requires an explicit `origin`")
        self.origin = origin
        if isinstance(path_or_conn, LatticeConn):
            self.db = path_or_conn
        else:
            self.db = LatticeConn(str(path_or_conn))
        self.seq = _seq.allocator_for(self.db, origin, override=allocator)
        # Edges XOR into the same leaf_digest tree vertices use, so the leaf modulus must match the
        # artifact store's — `open_lattice` resolves one value (the derived `natural_leaves(corpus)`,
        # or a stored value) and hands it to both. A mismatch would put an edge and a vertex with the
        # "same" leaf index into different buckets and no two nodes could ever agree on a root.
        # `reshard()` keeps the two in lockstep when the corpus grows.
        self.leaves = int(leaves)

    def ensure_schema(self) -> None:
        with self.db.write() as cur:
            _schema.ensure_schema(cur)

    # ── writes ───────────────────────────────────────────────────────────────
    def add_edge(self, from_id: str, to_id: str, label: str,
                 props: Optional[Dict[str, Any]] = None, *,
                 stamp_rev: bool = True) -> None:
        """Singular add. Delegates to the bulk path so there is one write path and
        the two cannot drift apart in idempotency semantics."""
        self.add_edges([(from_id, to_id, label, props or {})], stamp_rev=stamp_rev)

    def add_edges(self, edges: Iterable[Any], *, batch: int = 500,
                  stamp_rev: bool = True) -> int:
        """Bulk upsert. Returns the number handled, not written — same contract
        as `put_many`: written counts, a correct LWW rejection counts, an error
        does not count. Callers use the shortfall as a data-loss guard.

        `edges` is an iterable of `(src, dst, label, props)`; `props` may carry the
        promoted keys `force` / `propagate` / `is_origin` / `order_key`, which land
        in real columns, plus anything else, which stays in the JSON blob.

        Idempotent: re-adding an existing edge updates in place via the `edge_key`
        primary key, so replaying the same segment any number of times leaves
        exactly one row and one edge counter increment.

        `stamp_rev` carries the same meaning as on the artifact store:
        `True` = locally authored, allocate fresh proper time; `False` = mesh
        consume, preserve the incoming `(_origin, _seq)`."""
        handled = 0
        chunk: List[Any] = []
        for e in edges:
            chunk.append(e)
            if len(chunk) >= max(1, int(batch)):
                handled += self._add_chunk(chunk, stamp_rev)
                chunk = []
        if chunk:
            handled += self._add_chunk(chunk, stamp_rev)
        return handled

    @_seq.cosigned(lambda a: a[0].db)
    def _add_chunk(self, chunk: List[Any], stamp_rev: bool) -> int:
        handled = 0
        with self.db.write() as cur:
            for i, e in enumerate(chunk):
                sp = "esp_%d" % i
                snapshot = self.seq.mark()
                cur.execute("SAVEPOINT " + sp)
                try:
                    handled += self._add_one(cur, e, stamp_rev)
                    cur.execute("RELEASE " + sp)
                except Exception:
                    cur.execute("ROLLBACK TO " + sp)
                    cur.execute("RELEASE " + sp)
                    self.seq.restore(snapshot)   # a rolled-back write consumes no proper time
        return handled

    def _add_one(self, cur: sqlite3.Cursor, e: Any, stamp_rev: bool) -> int:
        src, dst, label, props = self._unpack(e)
        key = K.edge_key(src, dst, label)
        self.leaves = _seq.recorded_leaves(cur, self.leaves)
        # An edge that touches a row this node keeps local is local too (`seq.LOCAL_LEAF`).
        local = cur.execute("SELECT 1 FROM vertex WHERE id IN (?, ?) AND _leaf = ? LIMIT 1",
                            (src, dst, _seq.LOCAL_LEAF)).fetchone()
        leaf = _seq.LOCAL_LEAF if local else K.leaf_of(key.hex(), self.leaves)

        # One read of the prior row — used for version comparison, accounting, and the merkle XOR-out.
        old = cur.execute(
            "SELECT _origin, _seq, _leaf, force, propagate, is_origin, order_key, props "
            "FROM edge WHERE edge_key = ?", (key,)).fetchone()

        if stamp_rev:
            origin, seq_val = self.origin, self.seq.allocate(cur)
        else:
            origin = props.get("_origin")
            seq_val = props.get("_seq")
            if not isinstance(origin, str) or not origin or not isinstance(seq_val, int):
                raise ValueError(
                    "add_edges(stamp_rev=False) requires (_origin, _seq) on the "
                    "incoming edge props — that is what 'preserve the origin's "
                    "version' means. Got _origin=%r _seq=%r for (%r,%r,%r)."
                    % (origin, seq_val, src, dst, label))
            _seq.observe_seq(cur, origin, seq_val)
            if old is not None:
                verdict = K.compare_version(origin, seq_val, old["_origin"], old["_seq"])
                if verdict in (K.OLDER, K.SAME):
                    return 1                     # correctly rejected -> handled
                if verdict == K.UNORDERED:
                    _seq.bump(cur, "conflict:unordered_edge", 1)
                    return 1                     # keep local; a decision -> handled

        blob = {k: v for k, v in props.items()
                if k not in _PROMOTED and not k.startswith("_")}
        # A containment edge's receipt lives in its props (`reach_journal.put_receipt`): a rewrite
        # that does not carry it keeps the one the row holds.
        if (label == _journal.CONTAINS and old is not None
                and _journal.RECEIPT_FIELD not in blob and old["props"]):
            kept = (json.loads(old["props"]) or {}).get(_journal.RECEIPT_FIELD)
            if kept:
                blob[_journal.RECEIPT_FIELD] = kept
        is_origin = props.get("is_origin")
        norm_io = None if is_origin is None else int(bool(is_origin))

        # A peer's widening of reach is held, not written, under threshold custody: a person here
        # accepts it, and that acceptance is what Origin co-signs (`services.held_reach`).
        if (not stamp_rev and label == _journal.CONTAINS and _journal.required()
                and _journal.edge_widens(
                    None if old is None else (bool(old["is_origin"]), old["propagate"]),
                    bool(norm_io), props.get("propagate"))):
            _journal.hold(cur, "edge", f"edge:{src} {dst}",
                          {"src": src, "dst": dst, "label": label,
                           "props": {k: v for k, v in props.items() if not k.startswith("_")}},
                          origin)
            return 1
        cur.execute(
            "INSERT INTO edge(edge_key, src, dst, label, force, propagate, is_origin,"
            " order_key, _origin, _seq, _leaf, props, cause) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(edge_key) DO UPDATE SET force=excluded.force,"
            " propagate=excluded.propagate, is_origin=excluded.is_origin,"
            " order_key=excluded.order_key, _origin=excluded._origin,"
            " _seq=excluded._seq, _leaf=excluded._leaf, props=excluded.props,"
            " cause=excluded.cause",
            (key, src, dst, label, props.get("force"), props.get("propagate"),
             norm_io, props.get("order_key"), origin, seq_val, leaf, json.dumps(blob),
             _seq.cause()))

        # ── the authority ledger: a containment edge added, or its origin flag or mask changed ──
        if label == _journal.CONTAINS and (
                old is None or bool(old["is_origin"]) != bool(norm_io)
                or _journal.propagate_of(old["propagate"])
                != _journal.propagate_of(props.get("propagate"))):
            _journal.record(_journal.edge_entry(src, dst, origin=bool(norm_io),
                                                propagate=props.get("propagate")),
                            f"edge:{src} {dst}")
        if label in (_journal.CONTAINS, CONTEXT_LABEL) and (
                old is None or bool(old["is_origin"]) != bool(norm_io)
                or _journal.propagate_of(old["propagate"])
                != _journal.propagate_of(props.get("propagate"))):
            _seq.reach_moved(cur, "context" if label == CONTEXT_LABEL
                             else "add" if old is None else "change",
                             src, dst, mask=props.get("propagate"), origin=bool(norm_io))

        # ── incremental merkle: the same leaf_digest vertices use, so one tree covers both ──
        # An edge is an identity fact, so its contribution is edge_hash(edge_key, content) —
        # node-invariant (excludes _origin/_seq). XOR out the old content, XOR in the new. An
        # idempotent replay of an identical edge XORs the same value out then in and cancels to a
        # no-op, so replay never churns the leaf; a genuine props change updates it exactly.
        if old is not None:
            _seq.xor_leaf(cur, old["_leaf"] if old["_leaf"] is not None else leaf,
                          K.edge_hash(key, self._hash_content(old)))
        _seq.xor_leaf(cur, leaf, K.edge_hash(key, {
            "force": props.get("force"), "propagate": props.get("propagate"),
            "is_origin": norm_io, "order_key": props.get("order_key"), **blob}))

        # ── allocation accounting ──
        # An idempotent replay that UPDATES in place still allocates a fresh seq and vacates the old
        # one — edges replicate, so they are accounted exactly as vertices are.
        if old is None:
            _seq.bump(cur, _schema.c_edge_total(), 1)
            # The per-relation extent, in the same transaction and the same branch as the total —
            # so the two cannot drift apart, and an idempotent replay (which takes the `else`
            # branch) double-counts neither. `label` is inside `edge_key`, so an upsert can never
            # move a row between labels and there is no relabel case to account for.
            _seq.bump(cur, _schema.c_edge_label(label), 1)
        else:
            _seq.vacate(cur, old["_origin"])
        _seq.bump(cur, _schema.c_rows(origin), 1)
        return 1

    @staticmethod
    def _hash_content(row: sqlite3.Row) -> Dict[str, Any]:
        """The node-invariant content of an existing edge row, for `edge_hash` on the XOR-out.

        :func:`_edge_row_content` is the implementation — one reconstruction shared with every
        retirement path, because a XOR-out that does not reproduce the XOR-in byte for byte
        strands the row's contribution in the merkle leaf permanently.
        """
        return _edge_row_content(row)

    @staticmethod
    def _unpack(e: Any) -> Tuple[str, str, str, Dict[str, Any]]:
        if isinstance(e, dict):
            src, dst, label = e.get("src"), e.get("dst"), e.get("label")
            props = {k: v for k, v in e.items() if k not in ("src", "dst", "label")}
        else:
            t = tuple(e)
            src, dst, label = t[0], t[1], t[2]
            props = dict(t[3]) if len(t) > 3 and t[3] else {}
        if not src or not dst or not label:
            raise ValueError("edge requires non-empty (src, dst, label); got %r" % (e,))
        return str(src), str(dst), str(label), props

    @_seq.cosigned(lambda a: a[0].db)
    def delete_edge(self, from_id: str, to_id: str, label: str, *,
                    tomb_at: Optional[Tuple[str, int]] = None) -> bool:
        """Delete one edge, with its tombstone; ``tomb_at`` is a peer's delete applied here
        (`_retire_edge_row`)."""
        key = K.edge_key(from_id, to_id, label)
        with self.db.write() as cur:
            prev = cur.execute(
                "SELECT src, dst, _origin, _seq, _leaf, force, propagate, is_origin, order_key, props "
                "FROM edge WHERE edge_key = ?", (key,)).fetchone()
            if prev is None:
                return False
            self.leaves = _seq.recorded_leaves(cur, self.leaves)
            return _retire_edge_row(cur, key, label, prev, leaves=self.leaves, tomb=self.seq,
                                    tomb_at=tomb_at)

    @_seq.cosigned(lambda a: a[0].db)
    def delete_members(self, from_id: str, to_ids: Iterable[str], label: str) -> int:
        """Delete the `label` edges from `from_id` to each of `to_ids`, in one write, and move the
        reach generation by one step for all of them. Returns how many edges went.

        Each row is retired as `delete_edge` retires it (`_retire_edge_row`: the merkle XOR-out,
        the totals, the vacate, the journal entry Origin co-signs), so a batch cannot drift from
        single deletion. Only the reach step is shared: one `remove_all` step naming `from_id`
        (`context` for context edges), where single deletions would log one step per edge and run
        past `seq.REACH_LOG_KEEP` on a large container, making every held cone walk again."""
        with self.db.write() as cur:
            self.leaves = _seq.recorded_leaves(cur, self.leaves)
            gone = 0
            for to_id in dict.fromkeys(to_ids):
                key = K.edge_key(from_id, to_id, label)
                prev = cur.execute(
                    "SELECT src, dst, _origin, _seq, _leaf, force, propagate, is_origin, order_key, props "
                    "FROM edge WHERE edge_key = ?", (key,)).fetchone()
                if prev is not None and _retire_edge_row(cur, key, label, prev,
                                                         leaves=self.leaves, step=False,
                                                         tomb=self.seq):
                    gone += 1
            if gone and label in (_journal.CONTAINS, CONTEXT_LABEL):
                _seq.reach_moved(cur, "remove_all" if label == _journal.CONTAINS else "context",
                                 from_id)
            return gone

    @_seq.cosigned(lambda a: a[0].db)
    def delete_edges_touching(self, node_id: str) -> int:
        """Delete every edge with `node_id` on either side. Returns how many rows went.

        An edge outliving its node is an authorization fact with nothing to anchor it.
        `edge_key = blake2b(src ‖ dst ‖ label)` is derived from the id strings, so a dangling edge
        is not garbage waiting on a sweep but a live row that any future artifact created with the
        same id inherits, `is_origin=1` and `propagate` mask included. That is the
        edge `list_cone_descendants` walks to decide who holds authority over a subtree, so a
        delete-then-recreate silently hands the new artifact the old one's grant reach.

        BOTH SIDES, and that is the point rather than thoroughness for its own sake: authority
        descends along the arrow, so it is the INBOUND `contains` edge — the one naming this node
        as a member of someone's collection — that confers reach over it. Deleting only the
        outbound half would leave exactly the dangerous half behind.

        The per-row accounting is `_retire_edge_row`, the same function `delete_edge` calls, so
        this cannot drift from single-edge deletion: the merkle XOR-out, the total, the per-label
        extent and the proper-time vacate all happen here exactly once per row.
        """
        with self.db.write() as cur:
            self.leaves = _seq.recorded_leaves(cur, self.leaves)
            return _retire_edges_touching(cur, node_id, leaves=self.leaves, tomb=self.seq)

    # ── the context relation ─────────────────────────────────────────────────
    # A typed name over `add_edge` / `edges_of`, not a second write path: `add_context_edge`
    # delegates to `add_edges` like every other write, so idempotency, proper time and the
    # merkle XOR are the ones already proved above rather than a copy of them.
    def add_context_edge(self, context_id: str, node_id: str, *,
                         propagate: Any = DEFAULT_CONTEXT_PROPAGATE,
                         is_origin: bool = True,
                         order_key: Optional[str] = None,
                         stamp_rev: bool = True) -> None:
        """Record that `node_id` sits in the context `context_id`.

        A node may sit in several contexts — that is the point of making context an artifact
        — so this is an add, never a set. Re-adding the same pair updates one row in place.

        `is_origin` carries the same weight it does on a containment edge and defaults the
        same way: **True marks the defining context, through which authority propagates**;
        a shared or referential context edge must pass `is_origin=False`. Without that
        distinction anyone able to write an edge could name someone else's artifact as
        sitting in their context and inherit authority over it — the exact reason
        `list_cone_descendants` refuses to walk a non-origin link.

        `propagate` accepts what the column accepts: `None` (unrestricted), a list of action
        names, an already-encoded string, or an `attenuation.Mask`. See :meth:`_encode`.

        It **defaults to** :data:`DEFAULT_CONTEXT_PROPAGATE`, the empty mask — an edge written
        with no mask carries no authority at all. See that constant for why the old `None`
        default was the wrong one. `is_origin` and `propagate` are two independent narrowings and
        both must be opened for authority to flow: `is_origin=False` says *this is not a
        defining context*, `propagate=[]` says *and nothing passes through it either*.
        """
        self.add_edge(context_id, node_id, CONTEXT_LABEL,
                      {"propagate": self._encode(propagate),
                       "is_origin": bool(is_origin),
                       "order_key": order_key},
                      stamp_rev=stamp_rev)

    def delete_context_edge(self, context_id: str, node_id: str) -> bool:
        """Remove one context edge. Leaves any containment edge on the same pair alone —
        different label, different `edge_key`, different row."""
        return self.delete_edge(context_id, node_id, CONTEXT_LABEL)

    def context_edges(self, node_id: str, *, direction: str = "out",
                      limit: int = EDGES_OF_LIMIT,
                      partial_ok: bool = False) -> List[Dict[str, Any]]:
        """Full context-edge rows on one side of `node_id`.

        Rows, not neighbour ids, because `is_origin` and `propagate` are the whole question a
        traversal asks of a context edge; an id list would drop both and any walk built on it
        would confer authority a link was never meant to carry.

        `direction="out"` reads *what sits in this context*; `direction="in"` reads *the
        contexts this node sits in*. Both are composite index seeks (`ix_e_src` / `ix_e_dst`
        are `(src, label)` / `(dst, label)`), so neither direction is the expensive one.
        """
        return self.edges_of(node_id, label=CONTEXT_LABEL, direction=direction, limit=limit,
                             partial_ok=partial_ok)

    @staticmethod
    def _encode(propagate: Any) -> Any:
        """A `propagate` value in the form the TEXT column stores.

        Byte-identical to `lattice_api._ser_propagate` for the list form, and to
        `attenuation.Mask.to_propagate()` for the mask form — the encoding is not reinvented
        here, it is just applied at the one point a context edge is written. A raw string
        (including the substrate's compact `"r"`) passes through untouched, because this is a
        writer for a column that already holds three shapes and correcting one of them here
        would rewrite the meaning of live edges.
        """
        encoder = getattr(propagate, "to_propagate", None)
        if callable(encoder):
            return encoder()
        if isinstance(propagate, (list, tuple)):
            return json.dumps([str(v) for v in propagate])
        if isinstance(propagate, (set, frozenset)):
            # Sorted, because an unordered container has no order to preserve and two writes
            # of the same authority must produce the same bytes — the edge's merkle hash is
            # taken over the stored value, so a set that serialized differently on two nodes
            # would give the same edge two leaf contributions and they could never converge.
            return json.dumps(sorted(str(v) for v in propagate))
        return propagate

    # ── reads ────────────────────────────────────────────────────────────────
    def edge_mark(self, node_id: str, *, direction: str = "out",
                  cap: int = 256) -> Tuple[int, int, bool]:
        """`(degree, max _seq, exhaustive)` over the edges on one side of `node_id` — that node's
        edge set's own freshness stamp, the edge half of `version_of`.

        A vertex's `_seq` does not move when only its edges change, and on this corpus the
        edges are not decoration: `wn-dog.n.01` carries no `hypernyms` field at all, so
        `wn_store._synset_from_doc` reads the taxonomy from `edge WHERE src=?`. A reader that
        verified only the vertex would serve a synset whose parents had moved.

        Both halves are needed and neither alone is enough: `max(_seq)` alone misses the
        deletion of any edge that was not the newest, and `count` alone misses an update
        (which reallocates `_seq` in place). Together they move on every write to this
        node's edges — every write allocates a fresh `_seq`, so an add, a re-add and a
        delete each change one term or the other.

        Seeks `ix_e_src`/`ix_e_dst`, i.e. an index range over this node's handful of edges
        — never a scan and never a `count(*)` over the table."""
        return edge_mark(self.db, node_id, direction=direction, cap=cap)

    def neighbors(self, node_id: str, label: Optional[str] = None, *,
                  direction: str = "out") -> List[str]:
        """Neighbor ids. `direction` in {'out','in','both'}. Seeks `ix_e_src` /
        `ix_e_dst`, which are `(src, label)` / `(dst, label)` — so a labelled walk
        is a composite seek, not a filtered scan."""
        if direction == "both":
            out = self.neighbors(node_id, label, direction="out")
            inn = self.neighbors(node_id, label, direction="in")
            return list(dict.fromkeys(out + inn))
        if direction == "out":
            sel, key = "dst", "src"
        elif direction == "in":
            sel, key = "src", "dst"
        else:
            raise ValueError("direction must be out|in|both, got %r" % (direction,))
        params: List[Any] = [node_id]
        clause = ""
        if label:
            clause = " AND label = ?"
            params.append(label)
        rows = self.db.read().execute(
            "SELECT %s AS nid FROM edge WHERE %s = ?%s" % (sel, key, clause), params)
        return list(dict.fromkeys(r["nid"] for r in rows))

    def descendants(self, root_id: str, label: str, *,
                    direction: str = "out") -> List[str]:
        """Transitive reachable ids — the PRUNE/BFS analogue. `seen` includes the
        root, so a cycle terminates rather than looping; on a single-owner leaf
        there is no authorization prune.
        """
        seen = {root_id}
        frontier = [root_id]
        out: List[str] = []
        while frontier:
            nxt: List[str] = []
            for nid in frontier:
                for m in self.neighbors(nid, label, direction=direction):
                    if m not in seen:
                        seen.add(m)
                        nxt.append(m)
                        out.append(m)
            frontier = nxt
        return out

    def edges_of(self, node_id: str, *, label: Optional[str] = None,
                 direction: str = "out", limit: int = EDGES_OF_LIMIT,
                 partial_ok: bool = False) -> List[Dict[str, Any]]:
        """Full edge rows, not just neighbor ids — needed wherever `force`,
        `propagate`, `is_origin` or `order_key` matter (grant propagation reads
        `is_origin`; ordered collections read `order_key`).

        Raises :class:`EdgesTruncated` rather than returning a short list. A bare `LIMIT 1000` with
        no `ORDER BY` and a plain list back leaves a caller unable to tell a complete answer from a
        clipped one, which is the cap discipline every other surface in the package holds. Eight
        in-tree callers want every edge, and one of them is
        `lattice_api.list_cone_descendants` — which means the **authorization light cone was
        silently and non-deterministically incomplete past 1000 edges**. It also made
        `count_children` return exactly 1000 for any larger container, and
        `remove_artifact_from_collection` report success having removed nothing, because
        `_find_membership` looked for its edge in a list the edge had been clipped out of.

        Refusing is the discipline this store already applies wherever degradation would be
        invisible (`ListIndexUnbuilt` rather than `[]`, `Page.truncated`, `edge_mark`'s
        `exhaustive`). Under-reaching a light cone is fail-closed for authority, which is why it
        was survivable — but it is silent, and silent under-reach in a search result reads as
        "that document just isn't there".

        ``partial_ok=True`` is for callers that genuinely want a bounded peek and have said so:
        `has_children` asks for one row to answer a yes/no question, and a truncated answer is the
        answer it wanted. Everything else gets all of them or an exception.

        ``ORDER BY edge_key`` makes the result deterministic AND node-invariant — `edge_key` is
        `blake2b(src ‖ dst ‖ label)`, identical on every node, so two nodes reading the same edge
        set walk it in the same order. That matters beyond tidiness:
        `lattice_api.get_relationship_target` returns "the first outbound edge with this label",
        and without the ordering that is whichever row SQLite happens to visit first.
        """
        key = "src" if direction == "out" else "dst"
        params: List[Any] = [node_id]
        clause = ""
        if label:
            clause = " AND label = ?"
            params.append(label)
        capped = max(0, int(limit))
        # One more than asked for: the extra row is how "there are more" is learned without a
        # second query, and it is the same trick `edge_mark` uses for its `exhaustive` term.
        params.append(capped + 1)
        rows = self.db.read().execute(
            "SELECT src, dst, label, force, propagate, is_origin, order_key, "
            "_origin, _seq, props FROM edge WHERE %s = ?%s ORDER BY edge_key LIMIT ?"
            % (key, clause), params).fetchall()
        if len(rows) > capped:
            if not partial_ok:
                raise EdgesTruncated(
                    "%s has more than %d %sedge(s) %sbound; refusing to return a clipped list "
                    "that a caller cannot tell from a complete one — raise `limit` or pass "
                    "`partial_ok=True` if a bounded peek is what you meant"
                    % (node_id, capped, ("%s " % label) if label else "", direction)
                )
            rows = rows[:capped]
        return [self._row(r) for r in rows]

    def members_after(self, src: str, after: Optional[Tuple[Optional[str], str]] = None,
                      limit: int = 100) -> List[Dict[str, Any]]:
        """Up to `limit` outbound edges of `src` in walk order, after position `after`.

        Walk order is `order_key` ascending with the edges that have none last, and `edge_key`
        between edges with the same key: the order `lattice_api.iter_collection_artifacts` lists
        a container in. A position is `(order_key, edge_key hex)`, as each returned edge carries
        it in `position`; None starts at the first edge. Each call is a seek on `ix_e_order` and
        reads only the rows it returns, so a page deep in a large container costs what the first
        one does."""
        con = self.db.read()
        cols = ("SELECT src, dst, label, force, propagate, is_origin, order_key, _origin, _seq, "
                "props, edge_key FROM edge WHERE src = ? ")
        n = max(0, int(limit))
        rows: List[Any] = []
        key, edge_hex = after if after is not None else (None, None)
        edge_key = bytes.fromhex(edge_hex) if edge_hex else b""
        if after is None or key is not None:
            if after is None:
                rows = con.execute(cols + "AND order_key IS NOT NULL ORDER BY order_key, edge_key "
                                   "LIMIT ?", (src, n)).fetchall()
            else:
                rows = con.execute(cols + "AND order_key IS NOT NULL AND (order_key > ? OR "
                                   "(order_key = ? AND edge_key > ?)) ORDER BY order_key, edge_key "
                                   "LIMIT ?", (src, key, key, edge_key, n)).fetchall()
        if len(rows) < n:
            if after is not None and key is None:
                rows += con.execute(cols + "AND order_key IS NULL AND edge_key > ? "
                                    "ORDER BY edge_key LIMIT ?",
                                    (src, edge_key, n - len(rows))).fetchall()
            else:
                rows += con.execute(cols + "AND order_key IS NULL ORDER BY edge_key LIMIT ?",
                                    (src, n - len(rows))).fetchall()
        out = []
        for r in rows:
            d = self._row(r)
            d["position"] = (r["order_key"], bytes(r["edge_key"]).hex())
            out.append(d)
        return out

    def edges_between(self, src: str, dst: str) -> List[Dict[str, Any]]:
        """Every edge from `src` to `dst`, ordered by `edge_key`: one indexed read of the few
        parents `dst` has, not every member of `src`."""
        rows = self.db.read().execute(
            "SELECT src, dst, label, force, propagate, is_origin, order_key, "
            "_origin, _seq, props FROM edge WHERE dst = ? AND src = ? ORDER BY edge_key",
            (dst, src)).fetchall()
        return [self._row(r) for r in rows]

    def max_order_key(self, src: str, below: Optional[str] = None) -> Optional[str]:
        """The largest non-empty `order_key` on an outbound edge of `src`, or the largest one
        under `below`. SQLite answers it from the edge rows alone, with no props decoded, so a
        create into a large collection does not read its members back."""
        sql = "SELECT MAX(order_key) FROM edge WHERE src = ? AND order_key IS NOT NULL AND order_key != ''"
        params: List[Any] = [src]
        if below is not None:
            sql += " AND order_key < ?"
            params.append(below)
        row = self.db.read().execute(sql, params).fetchone()
        return row[0] if row and row[0] else None

    def edges_of_many(self, node_ids: Iterable[str], *, label: Optional[str] = None,
                      direction: str = "out", limit: int = EDGES_OF_LIMIT,
                      chunk: int = 500) -> Dict[str, List[Dict[str, Any]]]:
        """`edges_of` for many nodes at once: one indexed `IN (...)` query per *chunk* ids
        instead of one query per node. A breadth-first walk reads a whole frontier this way.

        The answer per node is the one `edges_of` gives: every edge, ordered by `edge_key`, and
        :class:`EdgesTruncated` for a node with more than *limit* edges. A node with no edges is
        in the result with an empty list."""
        key = "src" if direction == "out" else "dst"
        ids = list(dict.fromkeys(n for n in node_ids if n))
        out: Dict[str, List[Dict[str, Any]]] = {n: [] for n in ids}
        capped = max(0, int(limit))
        step = max(1, int(chunk))
        for i in range(0, len(ids), step):
            part = ids[i:i + step]
            params: List[Any] = list(part)
            clause = ""
            if label:
                clause = " AND label = ?"
                params.append(label)
            rows = self.db.read().execute(
                "SELECT src, dst, label, force, propagate, is_origin, order_key, "
                "_origin, _seq, props FROM edge WHERE %s IN (%s)%s ORDER BY %s, edge_key"
                % (key, ",".join("?" * len(part)), clause, key), params).fetchall()
            for r in rows:
                bucket = out[r[key]]
                if len(bucket) >= capped:
                    raise EdgesTruncated(
                        "%s has more than %d %sedge(s) %sbound; refusing to return a clipped list "
                        "that a caller cannot tell from a complete one"
                        % (r[key], capped, ("%s " % label) if label else "", direction))
                bucket.append(self._row(r))
        return out

    def dst_ids_by_label(self, label: str, *, limit: int = 1_000_000) -> List[str]:
        """Every id with an incoming edge of `label` — one query, not N."""
        rows = self.db.read().execute(
            "SELECT DISTINCT dst FROM edge WHERE label = ? LIMIT ?",
            (label, int(limit))).fetchall()
        return [r["dst"] for r in rows]

    def src_ids_by_label(self, label: str, *, limit: int = 1_000_000) -> List[str]:
        rows = self.db.read().execute(
            "SELECT DISTINCT src FROM edge WHERE label = ? LIMIT ?",
            (label, int(limit))).fetchall()
        return [r["src"] for r in rows]

    def page_by_origin(self, *, origin: Optional[str] = None, after_seq: int = 0,
                       limit: int = 200) -> List[Dict[str, Any]]:
        """The edge publish scan: `WHERE _origin = :me AND _seq > :cursor`, an
        indexed range walk on `ix_e_origin`. Edges replicate, so they get the same
        cursor primitive vertices do — a strict `>` cursor with no revision-group
        completion workaround, because `_seq` is injective."""
        origin = origin or self.origin
        rows = self.db.read().execute(
            "SELECT src, dst, label, force, propagate, is_origin, order_key, "
            "_origin, _seq, props FROM edge WHERE _origin = ? AND _seq > ? "
            "ORDER BY _seq LIMIT ?", (origin, int(after_seq), int(limit))).fetchall()
        return [self._row(r) for r in rows]

    def count_edges(self) -> int:
        """Counter lookup. No `count(*)` on any path."""
        return _seq.counter_of(self.db, _schema.c_edge_total())

    # ── the per-relation extent ──────────────────────────────────────────────
    def edge_labels_measured(self) -> bool:
        """Do the `edge:label:*` counters cover every edge in this store?

        See `schema.c_edge_label_built`. False is not a failure — it is the state of a store
        whose edges have not yet been counted, and the only correct response to it
        is to say not measured (or to run the backfill), never to read 0 out of an absent row."""
        return _seq.counter_of(self.db, _schema.c_edge_label_built()) == 1

    def count_edges_by_label(self, label: str) -> Optional[int]:
        """How many edges carry `label` — or `None`, meaning not measured.

        A counter lookup: one indexed read of one row, no `count(*)`, no scan. A plain
        `SELECT COUNT(*) FROM edge WHERE label=?` has no index to seek (the edge indexes lead
        with `src`/`dst`), so it would dereference the whole edge table for one integer.

        `None` and `0` are different answers and callers must keep them different. `0` is a
        measured zero: this store has been counted and holds no such relation. `None` is the
        absence of a measurement, and any caller that maps it to 0 has invented a number."""
        if not self.edge_labels_measured():
            return None
        return _seq.counter_of(self.db, _schema.c_edge_label(label))

    def labels_with_edges(self) -> Optional[List[str]]:
        """Every label with a non-zero extent, off the counters — or `None` if unmeasured.

        The counter-served answer to `SELECT DISTINCT label FROM edge`, which is a full scan
        (no index leads with `label`). Zero-extent counters are filtered out so a relation whose
        last edge was deleted stops being listed, exactly as `DISTINCT` over the rows would."""
        if not self.edge_labels_measured():
            return None
        pre = _schema.c_edge_label("")
        rows = self.db.read().execute(
            "SELECT name, n FROM counter WHERE name LIKE ? ORDER BY name", (pre + "%",)).fetchall()
        return [str(r["name"])[len(pre):] for r in rows if int(r["n"]) > 0]

    def backfill_edge_label_counters(self, *, chunk: int = 5000) -> Dict[str, Any]:
        """One-time measurement of `edge:label:*` for a store where the counter has not yet been
        computed.

        It may not use `count(*)`, which is the entire point of the counter — the ban is on
        `count(*)` dereferencing every record to produce one integer, not on iteration, so this
        walks the rows in keyset pages (`WHERE rowid > :cur ORDER BY rowid LIMIT n`, never
        `OFFSET`) reading only `(rowid, label)`, and tallies in Python. The working set is one
        page plus one integer per distinct label.

        One write transaction, paged reads inside it. `LatticeConn.write()` is `BEGIN IMMEDIATE`,
        so no other writer can interleave, which is what makes the tally exact rather than merely
        likely: a concurrent `add_edges` during a multi-transaction pass would either bump a
        counter for a row this scan then counts again (double), or insert below a cursor already
        passed (missed). Under WAL, readers are never blocked by this. It is an operator-run
        migration — the same standing as `rebuild_list_index` and `verify_counters` — never a
        request path.

        It sets rather than adds, and clears the whole `edge:label:` namespace first, so it is
        idempotent and it also drops a stale counter for a label whose rows are all gone. The
        marker is written last and in the same transaction: an interrupted backfill leaves the
        store uncertified and still answering not measured, which is the honest state.

        Returns `{"built", "scanned", "labels", "already"}`. Re-running on a certified store is a
        no-op (`already=True`) — the counters are maintained from the write path by then, and a
        re-measurement could only overwrite a live value with a stale one."""
        if self.edge_labels_measured():
            return {"built": True, "scanned": 0, "labels": 0, "already": True}
        tally: Dict[str, int] = {}
        scanned = 0
        with self.db.write() as cur:
            cursor = 0
            while True:
                rows = cur.execute(
                    "SELECT rowid AS rid, label FROM edge WHERE rowid > ? "
                    "ORDER BY rowid LIMIT ?", (cursor, int(chunk))).fetchall()
                if not rows:
                    break
                for r in rows:
                    lab = str(r["label"])
                    tally[lab] = tally.get(lab, 0) + 1
                    scanned += 1
                cursor = int(rows[-1]["rid"])
            cur.execute("DELETE FROM counter WHERE name LIKE ?",
                        (_schema.c_edge_label("") + "%",))
            for lab, n in sorted(tally.items()):
                cur.execute("INSERT OR REPLACE INTO counter(name, n) VALUES(?,?)",
                            (_schema.c_edge_label(lab), int(n)))
            cur.execute("INSERT OR REPLACE INTO counter(name, n) VALUES(?, 1)",
                        (_schema.c_edge_label_built(),))
        return {"built": True, "scanned": scanned, "labels": len(tally), "already": False}

    def list_by_leaf(self, leaf: int, *,
                     cap: int = 200_000) -> Tuple[List[Dict[str, Any]], bool]:
        """Edges whose `_leaf == leaf`, as shipped wire records `{"f","t","label","props"}`, plus an
        `exhaustive` flag — the edge half of the read side of the Merkle tree.

        Publish rebuilds a changed leaf's object from this (indexed by `ix_e_leaf`), and `_apply_edges`
        consumes exactly this shape, so a leaf object can carry vertex docs and these edge records
        side by side and each applier takes its own lines. `props` carries the promoted grant/order
        columns so the consumer can rebuild them; `_origin`/`_seq` are not shipped — a consumer stamps
        its own reserved edge origin, which is why the edge merkle hash excludes them (node-invariant).

        `(records, exhaustive)` for the same reason as the vertex `list_by_leaf`: a truncated page must
        never be mistaken for a genuinely empty leaf, or a peer diffs a leaf whose object underserves
        it and stays divergent."""
        cap = max(0, int(cap))
        rows = self.db.read().execute(
            "SELECT src, dst, label, force, propagate, is_origin, order_key, props "
            "FROM edge WHERE _leaf = ? ORDER BY edge_key LIMIT ?",
            (int(leaf), cap + 1)).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows[:cap]:
            try:
                props = json.loads(r["props"]) if r["props"] else {}
            except Exception:
                props = {}
            for k in ("force", "propagate", "is_origin", "order_key"):
                if r[k] is not None:
                    props[k] = r[k]
            out.append({"f": r["src"], "t": r["dst"], "label": r["label"], "props": props})
        return out, len(rows) <= cap

    def backfill_edge_leaf(self, *, batch: int = 5000) -> Dict[str, Any]:
        """Stamp `_leaf` and XOR into `leaf_digest` for edges where `_leaf` has not yet been
        computed — the edge analogue of the vertex `_leaf` backfill. A one-shot pass over
        `WHERE _leaf IS NULL`.

        Idempotent: a row it stamps gets a non-NULL `_leaf` and is never revisited, so re-running
        double-counts nothing. A fresh store never needs this (every `_add_one` stamps `_leaf`); it
        exists only to bring an existing store's edges into the one tree without a rebuild."""
        stamped = 0
        while True:
            with self.db.write() as cur:
                rows = cur.execute(
                    "SELECT edge_key, force, propagate, is_origin, order_key, props "
                    "FROM edge WHERE _leaf IS NULL LIMIT ?", (int(batch),)).fetchall()
                if not rows:
                    break
                for r in rows:
                    key = r["edge_key"]
                    leaf = K.leaf_of(key.hex(), self.leaves)
                    cur.execute("UPDATE edge SET _leaf = ? WHERE edge_key = ?", (leaf, key))
                    _seq.xor_leaf(cur, leaf, K.edge_hash(key, self._hash_content(r)))
                    stamped += 1
            if len(rows) < int(batch):
                break
        return {"stamped": stamped}

    @staticmethod
    def _row(r: sqlite3.Row) -> Dict[str, Any]:
        d = {k: r[k] for k in ("src", "dst", "label", "force", "propagate",
                               "is_origin", "order_key", "_origin", "_seq")}
        try:
            d["props"] = json.loads(r["props"]) if r["props"] else {}
        except Exception:
            d["props"] = {}
        return d


# ── the edge half of a derivation's freshness stamp ──────────────────────────────────────────
def edge_mark(db: LatticeConn, node_id: str, *, direction: str = "out",
              cap: int = 256) -> Tuple[int, int, bool]:
    """`(degree, max _seq, exhaustive)` over the edges on one side of `node_id`. Module-level so a
    reader that holds only the artifact store — which shares this `LatticeConn` — can take the
    stamp without also being handed a graph store. `LatticeGraphStore.edge_mark` is this function.

    See the method's docstring for why both terms are needed and why neither alone is enough.
    Callers must treat `exhaustive=False` as unverifiable, never as approximate."""
    if direction == "out":
        key = "src"
    elif direction == "in":
        key = "dst"
    else:
        raise ValueError("direction must be out|in, got %r" % (direction,))
    cap = max(0, int(cap))
    rows = db.read().execute(
        "SELECT _seq FROM edge WHERE %s = ? LIMIT ?" % key, (node_id, cap + 1)).fetchall()
    hi = 0
    for r in rows:
        v = r[0]
        if isinstance(v, int) and v > hi:
            hi = v
    return (min(len(rows), cap), hi, len(rows) <= cap)


# ── retiring edges: one accounting, three callers ────────────────────────────────────────────
def _edge_row_content(row: Any) -> Dict[str, Any]:
    """The node-invariant content of an existing edge row, for `edge_hash` on the XOR-out.

    Must reconstruct EXACTLY what was hashed in on the prior write — promoted columns plus the
    blob props — or the XOR does not cancel and the row's contribution is stranded in the leaf
    forever. `LatticeGraphStore._hash_content` is this function; `add_edge`'s XOR-out and every
    retirement below go through the one reconstruction for that reason.
    """
    try:
        blob = json.loads(row["props"]) if row["props"] else {}
    except Exception:
        blob = {}
    return {"force": row["force"], "propagate": row["propagate"],
            "is_origin": row["is_origin"], "order_key": row["order_key"], **blob}


def restamp_edges_of(cur: Any, node_id: str, leaves: int) -> int:
    """Each edge touching ``node_id`` stamped for where its ends sit now: ``seq.LOCAL_LEAF`` while either end is a row
    this node keeps local, else its own leaf, its hash moved out of the one leaf and into the other (B-9120). Called
    in the vertex write that moved the row, so the tree never holds an edge whose end left it. Returns the edges
    moved."""
    moved = 0
    for r in cur.execute("SELECT edge_key, src, dst, _leaf, force, propagate, is_origin, order_key, props "
                         "FROM edge WHERE src = ? OR dst = ?", (node_id, node_id)).fetchall():
        key = bytes(r["edge_key"])
        local = cur.execute("SELECT 1 FROM vertex WHERE id IN (?, ?) AND _leaf = ? LIMIT 1",
                            (r["src"], r["dst"], _seq.LOCAL_LEAF)).fetchone()
        new = _seq.LOCAL_LEAF if local else K.leaf_of(key.hex(), leaves)
        old = int(r["_leaf"]) if r["_leaf"] is not None else K.leaf_of(key.hex(), leaves)
        if new == old:
            continue
        h = K.edge_hash(key, _edge_row_content(r))
        _seq.xor_leaf(cur, old, h)
        _seq.xor_leaf(cur, new, h)
        cur.execute("UPDATE edge SET _leaf = ? WHERE edge_key = ?", (new, r["edge_key"]))
        moved += 1
    return moved


def _retire_edge_row(cur: Any, key: bytes, label: str, prev: Any, *, leaves: int,
                     step: bool = True, tomb: Any = None,
                     tomb_at: Optional[Tuple[str, int]] = None) -> bool:
    """Delete one already-read edge row and account for it. `prev` must carry
    `_origin, _seq, force, propagate, is_origin, order_key, props`. ``tomb_at`` is a peer's delete
    applied here: the tombstone keeps that node's ``(_origin, _seq)``.

    The four things a deletion owes, in the caller's transaction:

    1. XOR the edge's contribution back out of the shared merkle tree. XOR is its own inverse, so
       a delete is just `xor_leaf(old_hash)` — the same reason vertex delete works.
    2. Drop the edge total.
    3. Drop the per-label extent, in the same transaction as the total so the two cannot drift.
    4. Vacate the origin's proper-time slot — an accounted removal.
    5. With `tomb`, the writer's seq allocator, leave the edge's tombstone at a fresh seq
       (`seq.tombstone`), so a reader of the change feed sees which edge went, marked `is_origin`
       for a creation edge, which deletes its member at Origin.

    Single-sourced because there are now three callers (`delete_edge`, `delete_edges_touching`,
    and the vertex delete path through :func:`retire_edges_touching`) and an accounting that is
    written out three times is an accounting that will be wrong in one of them. `live_rows +
    vacated == last_seq` is a checked invariant of this store; a retirement that skipped step 4
    would break it silently, and one that skipped step 1 would leave every node unable to agree
    on a merkle root.
    """
    cur.execute("DELETE FROM edge WHERE edge_key = ?", (key,))
    if cur.rowcount < 1:
        return False
    # `step=False`: the caller moves the reach generation once for a batch (`delete_members`).
    if step and label in (_journal.CONTAINS, CONTEXT_LABEL):
        _seq.reach_moved(cur, "context" if label == CONTEXT_LABEL else "remove",
                         prev["src"], prev["dst"])
    if label == _journal.CONTAINS:
        _journal.record(_journal.unedge_entry(prev["src"], prev["dst"]),
                        f"edge:{prev['src']} {prev['dst']}")
    held = prev["_leaf"] if "_leaf" in prev.keys() and prev["_leaf"] is not None else None
    _seq.xor_leaf(cur, held if held is not None else K.leaf_of(key.hex(), leaves),
                  K.edge_hash(key, _edge_row_content(prev)))
    _seq.bump(cur, _schema.c_edge_total(), -1)
    _seq.bump(cur, _schema.c_edge_label(label), -1)
    _seq.vacate(cur, prev["_origin"])
    if tomb is not None:
        # A creation edge removed deletes the member at Origin (review 15). Its tombstone says so,
        # as Origin's feed does, so this store's digest of reach reads a deleted node the same way.
        _seq.tombstone(cur, tomb, "edge", key.hex(), src=prev["src"], dst=prev["dst"],
                       label=label, is_origin=label == _journal.CONTAINS and bool(prev["is_origin"]),
                       parent=(prev["_origin"], prev["_seq"]), at=tomb_at)
    return True


def _retire_edges_touching(cur: Any, node_id: str, *, leaves: int, tomb: Any = None) -> int:
    """Retire every edge with `node_id` on either side, in the caller's transaction.

    Reads the rows first and retires them by `edge_key`, rather than issuing one
    `DELETE ... WHERE src = ? OR dst = ?`: the accounting needs each row's `label` and `_origin`
    and its content for the merkle XOR-out, none of which survive a bulk delete. A self-edge
    matches both sides, so the keys are de-duplicated — retiring one twice would double-count the
    vacate and break `live_rows + vacated == last_seq`.

    No `LIMIT`. Every other read in this module that caps says so and lets the caller see it
    (`edges_of`, `edge_mark`); a capped DELETE cannot, because the rows it left behind are
    indistinguishable from rows that were never there — and here they are exactly the dangling
    authorization edges the deletion exists to remove.
    """
    rows = cur.execute(
        "SELECT edge_key, src, dst, label, _origin, _seq, _leaf, force, propagate, is_origin, order_key, "
        "props FROM edge WHERE src = ? OR dst = ?", (node_id, node_id)).fetchall()
    seen: set = set()
    gone = 0
    for r in rows:
        key = r["edge_key"]
        if key in seen:
            continue                      # a self-edge matched both sides
        seen.add(key)
        if _retire_edge_row(cur, key, r["label"], r, leaves=leaves, tomb=tomb):
            gone += 1
    return gone


@_seq.cosigned(lambda a: a[0])
def retire_edges_touching(db: LatticeConn, node_id: str, *, leaves: int,
                          tomb: Any = None) -> int:
    """Retire every edge on either side of `node_id`. Module-level for the same reason
    :func:`edge_mark` is: the artifact store shares this `LatticeConn`, and its delete path must
    take the edges with the vertex without also being handed a graph store.

    `LatticeConn.write()` is reentrant, so calling this from inside an open write transaction
    joins it rather than opening a second one — which is what makes "the vertex and its edges go
    together" atomic rather than merely adjacent.
    """
    with db.write() as cur:
        return _retire_edges_touching(cur, node_id, leaves=leaves, tomb=tomb)
