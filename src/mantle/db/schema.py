"""The lattice schema — LATTICE-CONTRACT.md §2, authoritative.

`vertex` and `edge` are reproduced exactly as the contract specifies them.
Everything else in this module is bookkeeping that exists to make two hard rules
enforceable rather than aspirational:

  * **No `count(*)`, ever.** `count(*)` dereferences every record — EXPLAIN shows
    it loads every row to produce one integer, which can OOM a process on a large
    corpus. So every count this store can answer is maintained incrementally in
    `counter`, in the same transaction as the write that changes it.
  * **No `SKIP`/`OFFSET`, ever.** `SKIP` at a large offset costs roughly two orders
    of magnitude more than the equivalent keyset page. Every paging API here
    is `WHERE id > :cur ORDER BY id LIMIT n`.

1. **`task` sidecar table.** Contract §2 says there is no `state` column and that
   a migration shim "lives inside `doc` JSON where it can never become a query
   predicate". The work pool nevertheless needs an indexed, selective predicate
   on task status — `pool.claim()` scanning the whole task history is the exact
   pathology contract §5 records as "queue silently dead on sqlite". Resolution:
   task coordination state lives in a separate table keyed on `vertex.id`, never
   as a column on `vertex`. The contract's intent (artifact *lifecycle* `state`
   must not be a query predicate) is preserved intact; task `status` is a
   different field with a different owner — it is the work pool's coordination
   state, not the artifact's lifecycle.

2. **`leaf_digest` table.** Merkle leaves are maintained incrementally (XOR out
   the old row hash, XOR in the new) rather than by full rescan. This is not an
   optimization: a full rescan publish is far slower than incremental maintenance,
   slow enough that the corpus can keep growing during that same pass on a node
   that is still catching up. A rescan-built tree is stale before it finishes on
   such a node, and publishing it advertises a root that never matched any real
   state.
"""
from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from typing import Callable, List, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# The rule for adding a column — contract §2.3. Apply it before adding one.
#
#     A column is legitimate only if every observer would compute the same
#     value for it.
#
#   deterministic / content-addressed  -> column, indexable, a query predicate
#   frame-local / observer-dependent   -> content, in `doc`, never a predicate
#
# Neither `state` nor `_rev` is a column, because both fail this test. `created_time` also fails
# it and is present anyway, as a deliberate override — see the note on VERTEX_DDL. An override is
# not a counter-example to the rule; it is a decision taken with the rule understood.
#
# The point is not that observer-dependent values are worthless — they are
# content, and content lives in `doc`. The point is that a column is a standing
# invitation to a query predicate: nothing but this rule stops `ORDER BY created_time`
# from being accepted by the engine, so treat `created_time` strictly as local
# annotation, never as a cross-observer sort key.
#
# Ordering belongs on edges. Placement in an ordering is a relation between
# things — relative and frame-dependent — so it is `edge.order_key`, a
# fractional index. `created_time` is a second, worse ordering primitive
# sitting next to a working one. Across frames the answer is graph
# reachability (§1.2), and unordered is a valid answer (§C.7) — not a gap to
# paper over with a timestamp.
# ─────────────────────────────────────────────────────────────────────────────

# ── contract §2, verbatim ────────────────────────────────────────────────────
#: A row's created time as a typed listing orders by it: the column, else the doc's, else empty.
CREATED_KEY = "COALESCE(created_time, json_extract(doc, '$.created_time'), '')"

VERTEX_DDL: List[str] = [
    # `created_time` is kept as a deliberate override of the column test: two observers reading
    # their own clocks disagree and no function reconciles them, so by the column test it is
    # content, not a column. `state` and `_rev` remain removed.
    #
    # ── Deprecated: `created_by` and `created_time` ───────────────────────────────────────────
    # Both columns are declared and populated. Each has a named deterministic replacement, and
    # each may be dropped once that replacement is populated and verified on the live store.
    # `test_deprecated_columns.py` is the removal gate and asserts the replacements behave, so
    # "we have a replacement" is a measurement rather than a claim.
    #
    #   created_by   -> the creation edge (`label=created`, `is_origin=1`, `propagate="r"`).
    #                   Contract §2.1 already makes the edge authoritative and the column the
    #                   non-authoritative duplicate: "the who is expressed twice and the edge is
    #                   authoritative, because authorization flows through it and it carries the
    #                   `propagate` mask, which a column cannot."
    #                   Removal precondition: the `creation` stage has run and every artifact with
    #                   a who has its edge. That stage reads this column to build the edges, so the
    #                   column is the source — it outlives the edges it generates.
    #
    #   created_time -> for ordering: `(_origin, _seq)` within an origin (gap-free within each
    #                   origin) and `edge.order_key` within a frame.
    #                   -> for provenance: the `provenance` rung + `cited_from` + `origin_root`.
    #                   Removal precondition: `_seq` is gap-free per origin, and every consumer
    #                   reads `(_origin, _seq)` as the pair.
    #                   And the honest limit: ordering holds within an origin. Two nodes' counters
    #                   run independently, so equal `_seq` from different origins are concurrent.
    #                   A cross-origin ordering is graph reachability rather than a timestamp —
    #                   unordered is a valid answer.
    """CREATE TABLE IF NOT EXISTS vertex (
         id           TEXT PRIMARY KEY,
         ct           TEXT,
         offer        TEXT,
         content_ref  TEXT,
         created_by   TEXT,
         created_time TEXT,
         origin_root  TEXT,
         root_id      TEXT,
         _origin      TEXT,
         _seq         INTEGER,
         _leaf        INTEGER,
         doc          TEXT,
         cause        TEXT
       )""",
    "CREATE INDEX IF NOT EXISTS ix_v_ct     ON vertex(ct)",
    # A typed listing paged by cursor in id order seeks this from the cursor (`vertex.typed_page`).
    # No index holds a time (`test_no_time_derived_column_or_index_anywhere`).
    "CREATE INDEX IF NOT EXISTS ix_v_ct_id  ON vertex(ct, id)",
    "CREATE INDEX IF NOT EXISTS ix_v_offer  ON vertex(offer)",
    "CREATE INDEX IF NOT EXISTS ix_v_leaf   ON vertex(_leaf)",
    "CREATE INDEX IF NOT EXISTS ix_v_origin ON vertex(_origin, _seq)",
    # The version lineage. Without this index a lineage walk is a full scan, which is the
    # difference between versioning being usable and being nominal.
    "CREATE INDEX IF NOT EXISTS ix_v_root_id ON vertex(root_id)",
    # The lineage in version order. A newest-first walk over a set of roots
    # (`newest_of_many`) finds each root's newest version with one seek at the end of its range.
    "CREATE INDEX IF NOT EXISTS ix_v_lineage ON vertex(root_id, _origin, _seq)",
    "CREATE INDEX IF NOT EXISTS ix_v_root   ON vertex(origin_root)",
    # Who still references a content blob. A delete erases a blob only when no row left in the
    # store names its address (`services/artifact_erasure`), and that question is asked once per
    # blob on every delete, so it is a seek rather than a scan. PARTIAL: rows with no addressed
    # content (containers, grants, the registry) are not in it.
    "CREATE INDEX IF NOT EXISTS ix_v_content_ref ON vertex(content_ref) "
    "WHERE content_ref IS NOT NULL",
    # ── the authorization plane: grants, by who holds one and what it reaches ──
    #
    # Every grant shares one `ct`, so `ix_v_ct` narrows a grant lookup to "all grants in the
    # store" and nothing further — the grantee and the resource are then sifted in Python.
    # That makes an authorization O(total active grants system-wide) rather than O(this
    # principal's grants), and it sits on `LightConeResolver.resolve`, i.e. on nearly every
    # authenticated request.
    #
    # Both fields live inside `doc`, so the predicate is an expression and the index has to be
    # one too. `json_extract` is deterministic, which is what makes it indexable at all.
    #
    # PARTIAL, on `IS NOT NULL`, for two reasons that both matter:
    #   * Size. Only grants carry these fields (`entities/grant.py` is the sole writer of
    #     either), so the index holds one entry per grant rather than one per vertex — it does
    #     not grow with a multi-million-row artifact corpus that has no grants in it.
    #   * It costs the caller nothing. `<expr> = ?` cannot be true when `<expr>` is NULL, and
    #     SQLite knows it: the planner discharges the partial-index WHERE from the equality
    #     term alone, so no query has to name the `IS NOT NULL` predicate to get the seek.
    #     Verified with `EXPLAIN QUERY PLAN`.
    #
    # `ct` is the second column so `WHERE ct = ? AND json_extract(...) = ?` — the shape
    # `LatticeArtifactStore.list_by_doc_field` emits — seeks on both terms, and `id` is third so
    # its `ORDER BY id` needs no temp b-tree and a keyset page (`AND id > ?`) stays an indexed
    # range. No `count(*)` and no `OFFSET` are introduced or implied.
    "CREATE INDEX IF NOT EXISTS ix_v_grantee ON vertex("
    "  json_extract(doc, '$.grantee_id'), ct, id"
    ") WHERE json_extract(doc, '$.grantee_id') IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS ix_v_resource ON vertex("
    "  json_extract(doc, '$.resource_id'), ct, id"
    ") WHERE json_extract(doc, '$.resource_id') IS NOT NULL",
    # The grants a sharing zone wrote (`services.zones`): changing or deleting the zone reads
    # them, so its cost is the zone's grants. Partial, so only zone grants are in it.
    "CREATE INDEX IF NOT EXISTS ix_v_via_zone ON vertex("
    "  json_extract(doc, '$.via_zone'), ct, id"
    ") WHERE json_extract(doc, '$.via_zone') IS NOT NULL",
    #
    # `collection_id` is one of the most-queried `doc` fields in the system and had no index:
    # `data_integrity_check`'s `artifacts_naming_a_missing_collection` and `orphan_content_roots`
    # both filter on it, and it is the field the collectionless-replication sweep turns on. Measured
    # 2026-08-25 on the live lattice, bounded probes over the same 200,000 rows: **0.22 s** for a
    # column-only `GROUP BY ct` against **9.34 s** once `json_extract(doc,'$.collection_id')` was in
    # the predicate. 42x, and all of it the JSON parse.
    #
    # The win is that it covers, not that it seeks. The plan is
    # `SCAN vertex USING COVERING INDEX` — SQLite answers from the index and never reads the
    # table, so the per-row JSON parse disappears entirely. That is why a scan-shaped query gets
    # faster at all.
    #
    # Deliberately not partial, unlike the two above: copying their `WHERE ... IS NOT NULL` shape
    # would build 64 MB of index that SQLite never uses, measured against the same rows:
    #
    #     index                      has a collection   has none     plan
    #     FULL                            0.03 s         0.03 s      COVERING INDEX
    #     PARTIAL (IS NOT NULL)           0.95 s         0.94 s      SCAN TABLE
    #
    # A partial index cannot cover a query whose result set may include the rows it excludes, and
    # "which artifacts have NO collection" is exactly such a query. The grantee/resource indexes are
    # partial because their queries only ever seek a present value; this one is asked both ways.
    #
    # An index, not a column, and the distinction is load-bearing: this store has a recorded case
    # of a column disagreeing with its own JSON field, `vertex.root_id` against
    # `json_extract(doc,'$.root_id')` differing on 2,169,111 of 2,169,683 rows (99.97%). An
    # expression index computes the identical expression, so it cannot diverge; it only makes the
    # same answer cheaper.
    #
    # Cost on first apply, measured at ~1.7 s and +5 MB per 200,000 rows: roughly 23 s and +64 MB
    # against the 2.66M-row store. It is a one-time build on the next schema application, not a
    # per-query cost.
    "CREATE INDEX IF NOT EXISTS ix_v_collection ON vertex("
    "  json_extract(doc, '$.collection_id')"
    ")",
    #
    # The principal a row's content key roots at, when the row carries one: how the owner-call
    # re-key finds a person's rows wherever their root is (`services/owner_rekey._rows_of`, review
    # 28). Partial, so rows that name none (most) cost nothing.
    "CREATE INDEX IF NOT EXISTS ix_v_ckp ON vertex("
    "  json_extract(doc, '$.content_key_principal')"
    ") WHERE json_extract(doc, '$.content_key_principal') IS NOT NULL",
]

#
# `origin_root` is the collection's immutable origin root: the top of the creation-lineage tree,
# fixed at creation and never moved thereafter. It does not depend on the observer, on a clock, on
# replication order, or on who is asking. Two nodes that replicate the same row compute the same
# root. That is precisely the property `created_time` lacked and `_origin`/`_seq` were built to
# supply.
#
# It is a column rather than derived on read because it is the key root for content encryption
# (`content_cache.collection_key(root_secret, origin_root)`). The grant gates whether a key is
# issued; this determines which key. Deriving it on read would put a lineage walk on every
# decrypt; deriving it lazily would mean a blob's key root could differ between two reads. Neither
# is acceptable for a value whose whole job is to never move.
#
# Today no collection nests: every collection artifact (`universe`, `ontology`, `stage.0..3`,
# `subjects`) has no parent, so `origin_root == collection_id` and the "walk" is depth-1. It is
# stored anyway because that is flat only today: GENESIS §5 designs for subject trees
# (`subject.math.topology.homotopy`), and if nesting arrives while content is keyed on the flat
# `collection_id`, every blob written under it would need re-keying. Storing `origin_root` now
# makes nesting free.

EDGE_DDL: List[str] = [
    """CREATE TABLE IF NOT EXISTS edge (
         edge_key   BLOB PRIMARY KEY,
         src        TEXT NOT NULL,
         dst        TEXT NOT NULL,
         label      TEXT NOT NULL,
         force      TEXT,
         propagate  TEXT,
         is_origin  INTEGER,
         order_key  TEXT,
         _origin    TEXT,
         _seq       INTEGER,
         _leaf      INTEGER,
         props      TEXT,
         cause      TEXT
       )""",
    "CREATE INDEX IF NOT EXISTS ix_e_src    ON edge(src, label)",
    "CREATE INDEX IF NOT EXISTS ix_e_dst    ON edge(dst, label)",
    # A container's members in walk order: one page is a seek from a cursor (`members_after`).
    "CREATE INDEX IF NOT EXISTS ix_e_order  ON edge(src, order_key, edge_key)",
    "CREATE INDEX IF NOT EXISTS ix_e_origin ON edge(_origin, _seq)",
    "CREATE INDEX IF NOT EXISTS ix_e_leaf   ON edge(_leaf)",
]

# ── tombstones ───────────────────────────────────────────────────────────────
# What an accounted delete leaves: the deleted row's identity at a fresh (_origin, _seq), as an
# update leaves its new version, so a reader of the change feed by (_origin, _seq) sees which row
# went. Held apart from `vertex` and `edge`, so no read of artifacts, edges, search or reach can
# return one. One row per deleted vertex id or edge key; a second delete of the same id replaces it
# (`seq.tombstone`). `kind` is 'vertex' or 'edge'; an edge's `id` is its `edge_key` in hex, with
# its `src`, `dst` and `label`, and `is_origin` 1 for a creation edge: the member it made is deleted
# at Origin, and the reach digest reads it so (`authority_ledger._gone_nodes`). A tombstone holds a
# seq, so it counts as a live row in `live_rows + vacated == last_seq`. No content and no content
# address.
TOMBSTONE_DDL: List[str] = [
    """CREATE TABLE IF NOT EXISTS tombstone (
         kind       TEXT NOT NULL,
         id         TEXT NOT NULL,
         root_id    TEXT,
         container  TEXT,
         src        TEXT,
         dst        TEXT,
         label      TEXT,
         _origin    TEXT NOT NULL,
         _seq       INTEGER NOT NULL,
         deleted_at REAL NOT NULL,
         cause      TEXT,
         is_origin  INTEGER NOT NULL DEFAULT 0,
         parent_origin TEXT,
         parent_seq    INTEGER,
         PRIMARY KEY (kind, id)
       )""",
    "CREATE INDEX IF NOT EXISTS ix_t_origin ON tombstone(_origin, _seq)",
]

# ── bookkeeping ──────────────────────────────────────────────────────────────
SUPPORT_DDL: List[str] = [
    # Proper time. One row per observer, and one per authority ledger cursor (`ledger:head`,
    # `ledger:applied`, `ledger:catchup-*`; `reach_journal.cursor`), whose `head` is the hash of
    # the entry it stands on, so the feed's chain is verified on from there.
    """CREATE TABLE IF NOT EXISTS seq_counter (
         origin   TEXT PRIMARY KEY,
         last_seq INTEGER NOT NULL,
         is_local INTEGER NOT NULL DEFAULT 0,
         head     TEXT
       )""",

    # Every count this store can answer. Maintained incrementally, in the write
    # transaction. A missing row means zero. Never backfilled with count(*).
    """CREATE TABLE IF NOT EXISTS counter (
         name TEXT PRIMARY KEY,
         n    INTEGER NOT NULL
       )""",

    # What moved the reach generation: one row per step of `c_reach_gen`, written in the same
    # transaction (`seq.reach_moved`). `kind` is add, change or remove for a containment edge,
    # remove_all for many containment edges out of `src` removed in one write,
    # context for a context edge, grant for a grant (`src` and `dst` are its new and prior
    # grantee, and `mask` the grant's id when it was written rather than deleted) and relabel
    # for a state relabel. A held light cone reads the rows since its own
    # generation and keeps or extends itself rather than walking again. The last
    # `seq.REACH_LOG_KEEP` rows are kept.
    """CREATE TABLE IF NOT EXISTS reach_change (
         gen    INTEGER PRIMARY KEY,
         kind   TEXT NOT NULL,
         src    TEXT,
         dst    TEXT,
         mask   TEXT,
         origin INTEGER
       )""",

    # Incremental merkle. `digest` is 8 raw bytes, not an INTEGER, because
    # row hashes are unsigned 64-bit and SQLite INTEGER is signed — storing them
    # as integers silently wraps half the key space negative and the XOR
    # round-trip stops being an identity.
    """CREATE TABLE IF NOT EXISTS leaf_digest (
         leaf   INTEGER PRIMARY KEY,
         digest BLOB NOT NULL
       )""",

    # Small key/value metadata that is not a counter and must not be recomputed by
    # the counter-drift audit. `merkle.leaves` lives here: the store's operating
    # Merkle resolution (the derived `natural_leaves(corpus)`), recorded so every
    # `open_lattice` resolves the same value and `reshard()` can move it in one place.

    # A widening of reach that arrived from a peer under threshold custody, held unwritten until a
    # person here accepts it (`services.held_reach`). Local, never replicated.
    """CREATE TABLE IF NOT EXISTS held_reach_change (
         id            INTEGER PRIMARY KEY AUTOINCREMENT,
         kind          TEXT NOT NULL,
         subject       TEXT NOT NULL,
         payload       TEXT NOT NULL,
         received_from TEXT,
         held_at       TEXT DEFAULT CURRENT_TIMESTAMP,
         resource_id   TEXT
       )""",
    "CREATE INDEX IF NOT EXISTS ix_held_reach_resource ON held_reach_change(resource_id)",

    """CREATE TABLE IF NOT EXISTS meta (
         k TEXT PRIMARY KEY,
         v TEXT
       )""",

    # The demand cache index (local, never replicated). One row per reached artifact,
    # carrying its accumulated `mass` and last-touch `ts`. Decay (demurrage) is applied
    # in the ember layer (which owns the one `prism.law` kernel); the store only holds
    # the raw scalar and its timestamp. A row here is an evictable cache copy; a held
    # row with no demand row is own-authored and is never evicted. This is what lets a
    # limited ember shed what it stops being asked for and stay within its envelope.
    """CREATE TABLE IF NOT EXISTS demand (
         id   TEXT PRIMARY KEY,
         mass REAL NOT NULL,
         ts   REAL NOT NULL
       )""",

    # A workflow `stays` rule armed on an artifact in the rule's state (`services.workflow`): when
    # it falls due, and whether it has been written for this entry into the state. Local, never
    # replicated: the store that writes the artifact runs its rules.
    """CREATE TABLE IF NOT EXISTS workflow_stay (
         root_id TEXT NOT NULL,
         rule    TEXT NOT NULL,
         due_at  REAL NOT NULL,
         fired   INTEGER NOT NULL DEFAULT 0,
         PRIMARY KEY (root_id, rule)
       )""",
    "CREATE INDEX IF NOT EXISTS ix_workflow_stay_due ON workflow_stay(fired, due_at)",
    # A workflow `due` rule armed at the time an artifact's own field holds (`services.workflow`).
    # Local, never replicated.
    """CREATE TABLE IF NOT EXISTS workflow_due (
         root_id TEXT NOT NULL,
         rule    TEXT NOT NULL,
         due_at  REAL NOT NULL,
         PRIMARY KEY (root_id, rule)
       )""",
    "CREATE INDEX IF NOT EXISTS ix_workflow_due_at ON workflow_due(due_at)",
    # Inbound challenges already used (`lattice_api.spend_challenge`): the digest of each signed
    # challenge, kept until its time window has closed. Local, never replicated: the store that
    # answers a request decides it, and every worker of the process shares the one file.
    """CREATE TABLE IF NOT EXISTS spent_challenge (
         digest TEXT PRIMARY KEY,
         until  REAL NOT NULL
       )""",
    "CREATE INDEX IF NOT EXISTS ix_spent_challenge_until ON spent_challenge(until)",

    # Work-pool coordination state. See the module docstring for why this is a
    # sidecar and not a `vertex` column.
    """CREATE TABLE IF NOT EXISTS task (
         id            TEXT PRIMARY KEY,
         ct            TEXT NOT NULL,
         status        TEXT NOT NULL,
         priority      INTEGER NOT NULL DEFAULT 0,
         operator      TEXT,
         task_key      TEXT,
         claimed_by    TEXT,
         claimed_at    TEXT,
         next_retry_at TEXT,
         completed_at  TEXT
       )""",
    # The claim scan: (ct, status) seeks the pending bucket, then priority/id are
    # already in index order — so `ORDER BY priority DESC, id LIMIT n` is a
    # bounded index walk with no sort. The legacy store materialised and sorted
    # the entire task history per worker per 5s, then shuffled the result away.
    "CREATE INDEX IF NOT EXISTS ix_t_pending  ON task(ct, status, priority DESC, id)",
    # The /status panel: bounded window off the indexed terminal buckets.
    "CREATE INDEX IF NOT EXISTS ix_t_terminal ON task(ct, status, completed_at DESC)",
    # The lapse sweep (`sweep_lapsed`): the claimed bucket of every pool, oldest lease first.
    "CREATE INDEX IF NOT EXISTS ix_t_claimed ON task(status, claimed_at)",

    # ── the keyed arm: multi-valued doc fields, discriminated by content type ──
    #
    # A dictionary lookup is keyed retrieval (word -> senses), not similarity, and a JSON list
    # cannot be indexed in place: SQLite indexes scalars, and `json_each` is a table-valued
    # function no index can cover. So the list is unrolled into rows here.
    #
    # `(field, value, ct)` is therefore the index key: "the wordnet senses of 'dog'" is one
    # index seek whose LIMIT is spent entirely on synsets. The leading `(field, value)` prefix
    # still serves an undiscriminated lookup, so `content_type=None` remains expressible for
    # callers that genuinely want every type (the browse UI).
    """CREATE TABLE IF NOT EXISTS listkey (
         aid   TEXT NOT NULL,
         field TEXT NOT NULL,
         value TEXT NOT NULL,
         ct    TEXT
       )""",
    "CREATE INDEX IF NOT EXISTS ix_lk_lookup ON listkey(field, value, ct)",
    # The maintenance side: an upsert deletes this artifact's old postings first.
    "CREATE INDEX IF NOT EXISTS ix_lk_aid    ON listkey(aid)",
]

PRAGMAS: List[str] = [
    "PRAGMA journal_mode=WAL",
    "PRAGMA synchronous=NORMAL",
    "PRAGMA foreign_keys=OFF",
    #
    # Without this, the WAL grows without bound and nothing reclaims it. Measured on a real node:
    # a 10.3 GB database beside a 32.7 GB write-ahead log, having doubled from 16.7 GB in a day of
    # bulk ingests. Every cold read scans that WAL — measured at >45 s cold against 6.28 s warm, a
    # 7x penalty paid once per session by every reader — and `du` over the directory stopped
    # returning at all, which is what hung the node's supervisor in its own preflight.
    #
    # This bounds future growth; it does not shrink what is there. `wal_autocheckpoint` runs
    # passive checkpoints, which fold committed frames back into the database and then reuse the
    # WAL from the start — the file stays at its high-water mark forever. Only
    # `wal_checkpoint(TRUNCATE)` resets it to zero, and that needs the node quiet because an active
    # reader's snapshot blocks it, so an existing oversized WAL is a separate, one-off maintenance
    # action.
    #
    # A bulk re-ingest that never checkpoints grows its own lattice WAL, and every read then scans
    # the whole thing, so a bulk writer calls TRUNCATE every N batches for the same reason.
    #
    # 2000 pages against SQLite's inherited default of 1000: this store's pages are 4 KB, so a
    # checkpoint is attempted roughly every 8 MB of WAL rather than every 4 MB. Doubling it halves
    # the checkpoint attempts on a write-heavy ingest while still keeping the WAL two orders of
    # magnitude below what it reached unattended. It is written out rather than inherited so that a
    # future SQLite changing its default cannot change this store's behaviour silently.
    "PRAGMA wal_autocheckpoint=2000",
    #
    # `wal_autocheckpoint` bounds the steady state; this bounds what is left after a blocked
    # period, and they are not the same guarantee. Measured on scratch stores, both pragmas held
    # constant except this one:
    #
    #     journal_size_limit  autocheckpoint=2000, steady-state WAL
    #     -1                  8,408,952
    #     65536               8,408,952      ← identical: with checkpoints RUNNING it changes nothing
    #
    # So it is not a steady-state fix. It matters when checkpoints are blocked — a reader holding
    # an older snapshot stops frames being reclaimed, the WAL grows past any threshold, and the
    # file then keeps that high-water mark forever:
    #
    #     journal_size_limit  after writes   after PASSIVE   after the NEXT write
    #     -1                   2,768,672      2,768,672       2,768,672   ← peak held
    #     65536                2,768,672      2,768,672          65,536   ← truncated
    #
    # The timing is counterintuitive: the truncation happens on the first write after a resetting
    # checkpoint, not at the checkpoint itself. A reader measuring the file immediately after
    # `wal_checkpoint(PASSIVE)` sees no change and would conclude the pragma does nothing.
    #
    # 64 MiB against an 8.19 MiB autocheckpoint threshold (2000 × 4 KiB pages) is eight times the
    # steady state, so a normal ingest burst never touches it, while the residual after a
    # reader-blocked stretch is bounded at 64 MiB rather than growing without limit. It is a
    # ceiling, not a target — nothing shrinks to it on a store that never exceeds it.
    "PRAGMA journal_size_limit=67108864",
    #
    # A replaced or deleted row's bytes are zeroed in the page SQLite writes next, rather than
    # left in the page's free space until reused (review 26, H2). The store holds key rows that a
    # split or a rollback replaces in place, and a whole KEK-wrapped key left in free space opens
    # with the KEK alone. Every connection sets it, so every replace or delete is covered without a
    # call site having to remember; `db/scrub.py::settle_replaced` then checkpoints the WAL so the
    # old page image leaves the main file and the log too.
    "PRAGMA secure_delete=ON",
    #
    # The reason it cannot help: these stages do a single-pass sequential scan. Each page is
    # read once and evicted, so a larger cache has nothing to re-serve, while `mmap` adds
    # per-page mapping overhead to every one of them. A page cache pays for repeated access,
    # which this workload does not have.
    #
    # The real cost is the scan itself, which grows with corpus size and can run for
    # many minutes on a large corpus. That is fixed by not scanning — an index on the
    # extracted JSON key — not by buffering.
]


# ── The grant reach index ─────────────────────────────────────────────────────────────────────
#
# One narrow row per grant: who holds it, on what, and with which actions. "What may this principal
# read" is asked on every signed-in request, and answered from grant docs it parsed every grant the
# principal holds: an account holding tens of thousands of grants paid seconds per request for it.
# This row is the part of a grant that question reads, so the answer is an index range over
# `(grantee_id, state)` rather than a parse of each doc.
#
# Kept by triggers on `vertex`, so every write of a grant, through any path (the API, provisioning,
# a mesh apply, a replayed co-signed write), updates it in the same transaction. Derived, never
# replicated: a peer derives its own from the grants it holds. `ensure_schema` fills it once for a
# store that held grants before it existed.
#
# `flags` folds the nine `can_*` booleans into the bits `attenuation.Mask` uses, read with the
# defaults `Grant.from_dict` applies to an absent field (`can_read` true, the rest false), so the
# row and the entity agree on every doc. `effect`, `state`, `grantee_type` and `expires_at` are
# the doc's own values: the reader judges them exactly as it judged the doc.

#: The grant docs' content type, as `lattice_api._GRANT_CT` names it.
GRANT_CT = "application/vnd.agience.grant+json"


def _truthy(row: str, path: str) -> str:
    """SQL for Python's truthiness of the JSON value at `path` in `row.doc` (absent: NULL)."""
    doc, at = row + ".doc", "'" + path + "'"
    val = "json_extract(%s, %s)" % (doc, at)
    return ("CASE json_type(%s, %s) " % (doc, at)
            + "WHEN 'true' THEN 1 WHEN 'false' THEN 0 WHEN 'null' THEN 0 "
            + "WHEN 'integer' THEN %s != 0 WHEN 'real' THEN %s != 0 " % (val, val)
            + "WHEN 'text' THEN length(%s) > 0 " % val
            + "WHEN 'array' THEN json_array_length(%s, %s) > 0 " % (doc, at)
            + "WHEN 'object' THEN %s != '{}' END" % val)


def _flags_sql(row: str) -> str:
    from mantle.attenuation import ACTIONS, FLAG_OF
    terms = []
    for i, action in enumerate(ACTIONS):
        flag = FLAG_OF[action]
        default = 1 if flag == "can_read" else 0
        terms.append("(CASE WHEN coalesce(%s, %d) THEN %d ELSE 0 END)"
                     % (_truthy(row, "$." + flag), default, 1 << i))
    return " + ".join(terms)


def _reach_select(row: str) -> str:
    """The `grant_reach` row of the vertex row named `row`, as a SELECT list."""
    def at(path):
        return "json_extract(%s.doc, '%s')" % (row, path)
    return ("SELECT %s.id, %s, %s, %s, %s, " % (row, at("$.grantee_id"), at("$.grantee_type"),
                                                at("$.resource_id"), at("$.state"))
            + "CASE WHEN json_type(%s.doc, '$.effect') IS NULL THEN 'allow' ELSE %s END, "
            % (row, at("$.effect"))
            + _flags_sql(row) + ", " + at("$.expires_at"))


GRANT_REACH_DDL: List[str] = [
    """CREATE TABLE IF NOT EXISTS grant_reach (
         grant_id     TEXT PRIMARY KEY,
         grantee_id   TEXT,
         grantee_type TEXT,
         resource_id  TEXT,
         state        TEXT,
         effect       TEXT,
         flags        INTEGER NOT NULL,
         expires_at   TEXT
       ) WITHOUT ROWID""",
    # Covering, so a principal's whole reach is read from the index alone.
    "CREATE INDEX IF NOT EXISTS ix_gr_grantee ON grant_reach("
    "grantee_id, state, grantee_type, resource_id, effect, flags, expires_at)",
    "CREATE INDEX IF NOT EXISTS ix_gr_resource ON grant_reach(resource_id, grantee_id)",
    "CREATE TRIGGER IF NOT EXISTS tr_grant_reach_insert AFTER INSERT ON vertex "
    "WHEN NEW.ct = '%s' BEGIN "
    "INSERT OR REPLACE INTO grant_reach %s; END" % (GRANT_CT, _reach_select("NEW")),
    "CREATE TRIGGER IF NOT EXISTS tr_grant_reach_update AFTER UPDATE ON vertex "
    "WHEN OLD.ct = '%s' OR NEW.ct = '%s' BEGIN "
    "DELETE FROM grant_reach WHERE grant_id = OLD.id; "
    "INSERT OR REPLACE INTO grant_reach %s WHERE NEW.ct = '%s'; END"
    % (GRANT_CT, GRANT_CT, _reach_select("NEW"), GRANT_CT),
    "CREATE TRIGGER IF NOT EXISTS tr_grant_reach_delete AFTER DELETE ON vertex "
    "WHEN OLD.ct = '%s' BEGIN DELETE FROM grant_reach WHERE grant_id = OLD.id; END" % GRANT_CT,
]

#: The `meta` key that certifies `grant_reach` holds a row for every grant in the store. In `meta`,
#: not `counter`: `counter` holds row counts the store verifies against its tables.
GRANT_REACH_BUILT = "grant_reach.built"


def build_grant_reach(conn: sqlite3.Connection) -> int:
    """Fill `grant_reach` from every grant in the store, and certify it. Returns the rows written.
    Idempotent: a row is replaced, never doubled."""
    cur = conn.execute("INSERT OR REPLACE INTO grant_reach %s FROM vertex v WHERE v.ct = ?"
                       % _reach_select("v"),
                       (GRANT_CT,))
    conn.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, '1')", (GRANT_REACH_BUILT,))
    return int(cur.rowcount or 0)


#: The table older stores kept the authority's receipts in, before each rode on the row it signs
#: (`reach_journal.put_receipt`); the schema steps read it once and the last drops it.
AUTHORITY_RECEIPT_DDL = """CREATE TABLE IF NOT EXISTS authority_receipt (
         subject    TEXT PRIMARY KEY,
         kind       TEXT NOT NULL,
         seq        INTEGER,
         entry_hash TEXT,
         signature  TEXT,
         kid        TEXT
       )"""


def _has_table(cur, name: str) -> bool:
    return cur.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                       (name,)).fetchone() is not None


def _drop_authority_due(conn: sqlite3.Connection) -> None:
    """Drop the tables that held owed confirmations and withdrawals: `reach_journal.reconcile` reads
    them back from Origin's list of this service's unconfirmed entries, so nothing in them is lost."""
    conn.execute("DROP TABLE IF EXISTS authority_compensation_due")
    conn.execute("DROP TABLE IF EXISTS authority_confirm_due")


def _ensure_grant_reach_built(conn: sqlite3.Connection) -> None:
    """A store that held grants before `grant_reach` existed gets its rows once; from then on the
    triggers keep them."""
    if conn.execute("SELECT 1 FROM meta WHERE k = ?", (GRANT_REACH_BUILT,)).fetchone():
        return
    build_grant_reach(conn)

def _ensure_tombstone_parent(conn: sqlite3.Connection) -> None:
    """A tombstone names the version it deleted (`parent_origin`, `parent_seq`), so a peer that
    reads it removes its copy only while it holds that version. A store whose tombstone table
    predates the two columns gets them, empty on the tombstones it already holds."""
    have = {r[1] for r in conn.execute("PRAGMA table_info(tombstone)")}
    for col, kind in (("parent_origin", "TEXT"), ("parent_seq", "INTEGER")):
        if col not in have:
            conn.execute("ALTER TABLE tombstone ADD COLUMN %s %s" % (col, kind))


from mantle.db.read_receipts import DDL as READ_RECEIPT_DDL  # noqa: E402

ALL_DDL: List[str] = (VERTEX_DDL + EDGE_DDL + TOMBSTONE_DDL + SUPPORT_DDL + GRANT_REACH_DDL
                      + READ_RECEIPT_DDL)

#: The `meta` key naming the release that applied the store's last schema step.
SCHEMA_RELEASE = "schema.release"

#: The schema steps, in order, each a change a store made before it needs: ``(step, name, run)``.
#: A step is added at the end and never renumbered or removed, since stores in the field record
#: the number. Release 0.3.3 recorded none, so its stores start at 0.
def _move_receipts_into_rows(conn: sqlite3.Connection) -> None:
    """Each receipt `authority_receipt` held for a grant or a containment edge, written into that
    row (`reach_journal.put_receipt`) and taken from the table; one whose row is gone goes with it.
    The table keeps the rest (`_move_cursors_into_seq_counter`)."""
    from mantle.db import reach_journal
    cur = conn.cursor() if isinstance(conn, sqlite3.Connection) else conn   # a cursor too
    if not _has_table(cur, "authority_receipt"):
        return
    rows = cur.execute(
        "SELECT subject, seq, entry_hash, signature, kid FROM authority_receipt "
        "WHERE subject LIKE 'grant:%' OR subject LIKE 'edge:%'").fetchall()
    for subject, seq, entry_hash, signature, kid in rows:
        if seq is not None:
            reach_journal.put_receipt(cur, subject, {"seq": seq, "entry_hash": entry_hash,
                                                     "signature": signature, "kid": kid})
    cur.execute("DELETE FROM authority_receipt WHERE subject LIKE 'grant:%' "
                "OR subject LIKE 'edge:%'")


def _move_cursors_into_seq_counter(conn: sqlite3.Connection) -> None:
    """The authority ledger's head and feed cursors (`ledger:*` in `authority_receipt`), each moved
    into its `seq_counter` row with the hash it stood on."""
    cur = conn.cursor() if isinstance(conn, sqlite3.Connection) else conn   # a cursor too
    if not _has_table(cur, "authority_receipt"):
        return
    for subject, seq, entry_hash in cur.execute(
            "SELECT subject, seq, entry_hash FROM authority_receipt "
            "WHERE subject LIKE 'ledger:%' AND seq IS NOT NULL").fetchall():
        cur.execute("INSERT INTO seq_counter(origin, last_seq, head) VALUES(?, ?, ?) "
                    "ON CONFLICT(origin) DO UPDATE SET last_seq = excluded.last_seq, "
                    "head = excluded.head", (subject, int(seq), entry_hash))
    cur.execute("DELETE FROM authority_receipt WHERE subject LIKE 'ledger:%'")


def _gone_into_tombstones(conn: sqlite3.Connection) -> None:
    """A removed creation edge is read from its tombstone (`is_origin`), not from a `gone:<dst>`
    receipt: the column is added to an older store, each `gone:` row marks the tombstone of the
    creation edge it names, and is dropped once one does. A `gone:` row with no such tombstone (a
    removal from before tombstones) is kept for `_receipts_table_dropped`."""
    cur = conn.cursor() if isinstance(conn, sqlite3.Connection) else conn   # a cursor too
    cols = {r[1] for r in cur.execute("PRAGMA table_info(tombstone)").fetchall()}
    if "is_origin" not in cols:
        cur.execute("ALTER TABLE tombstone ADD COLUMN is_origin INTEGER NOT NULL DEFAULT 0")
    if not _has_table(cur, "authority_receipt"):
        return
    for (subject,) in cur.execute(
            "SELECT subject FROM authority_receipt WHERE kind = 'gone'").fetchall():
        cur.execute("UPDATE tombstone SET is_origin = 1 WHERE kind = 'edge' AND dst = ? "
                    "AND label = 'contains'", (subject[len("gone:"):],))
        if cur.rowcount:
            cur.execute("DELETE FROM authority_receipt WHERE subject = ?", (subject,))


#: The origin of a tombstone `_receipts_table_dropped` writes for a removal from before tombstones:
#: reserved and local (`mesh.sync._LOCAL_ORIGIN`), one per tombstone, so it never replicates.
GONE_ORIGIN = "_local:gone:"


def _receipts_table_dropped(conn: sqlite3.Connection) -> None:
    """`authority_receipt` dropped, with what it still held moved out first: each key principal's
    origin-root receipt (`root:<id>`) into its key artifact's document (`reach_journal.put_receipt`),
    dropped with no such artifact, as nothing co-signs it again; and each `gone:<dst>` with no
    tombstone (a removal from before tombstones) as the tombstone of a removed creation edge
    (`is_origin`), on its own local origin (`GONE_ORIGIN`), so the digest reads it from tombstones
    alone."""
    from mantle.db import reach_journal
    from mantle.db import seq as _seq
    cur = conn.cursor() if isinstance(conn, sqlite3.Connection) else conn   # a cursor too
    if not _has_table(cur, "authority_receipt"):
        return
    for subject, seq, entry_hash, signature, kid in cur.execute(
            "SELECT subject, seq, entry_hash, signature, kid FROM authority_receipt "
            "WHERE subject LIKE 'root:%' AND seq IS NOT NULL").fetchall():
        reach_journal.put_receipt(cur, subject, {"seq": seq, "entry_hash": entry_hash,
                                                 "signature": signature, "kid": kid})
    for (subject,) in cur.execute(
            "SELECT subject FROM authority_receipt WHERE kind = 'gone'").fetchall():
        dst = subject[len("gone:"):]
        if cur.execute("SELECT 1 FROM tombstone WHERE kind = 'edge' AND dst = ? AND is_origin = 1",
                       (dst,)).fetchone():
            continue
        origin = GONE_ORIGIN + dst
        cur.execute("INSERT OR IGNORE INTO tombstone(kind, id, dst, label, _origin, _seq, "
                    "deleted_at, is_origin) VALUES('edge', ?, ?, 'contains', ?, 1, ?, 1)",
                    (subject, dst, origin, time.time()))
        if cur.rowcount:
            _seq.bump(cur, c_rows(origin), 1)
    cur.execute("DROP TABLE authority_receipt")


def _event_log_into_kept_event(conn: sqlite3.Connection) -> None:
    """The core writes' events `event_log` kept (origin `core`) copied into the row feed's
    `kept_event`, and `event_log` dropped: the feed reads every other event from the rows."""
    from mantle.events.row_feed import CORE_ORIGIN, KEPT_DDL
    cur = conn.cursor() if isinstance(conn, sqlite3.Connection) else conn   # a cursor too
    if not cur.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'event_log'"
                       ).fetchone():
        return
    cur.execute(KEPT_DDL)
    cur.execute("INSERT OR IGNORE INTO kept_event(_origin, _seq, event_id, name, ts, container_id, "
                "artifact_id, content_type, actor_id, containers, payload) "
                "SELECT _origin, _seq, event_id, name, ts, container_id, artifact_id, "
                "content_type, actor_id, containers, payload FROM event_log WHERE _origin = ?",
                (CORE_ORIGIN,))
    cur.execute("DROP TABLE event_log")


SCHEMA_STEPS: Tuple[Tuple[int, str, Callable[[sqlite3.Connection], None]], ...] = (
    (1, "grant_reach rows for the grants a store held before the index", _ensure_grant_reach_built),
    (2, "each grant's and containment edge's receipt moved into its row", _move_receipts_into_rows),
    (3, "the ledger head and feed cursors moved into seq_counter", _move_cursors_into_seq_counter),
    (4, "owed confirms and withdrawals reconcile against Origin, with no due tables",
     _drop_authority_due),
    (5, "a removed creation edge is read from its tombstone, not a gone: receipt",
     _gone_into_tombstones),
    (6, "core writes' events kept in kept_event, and event_log dropped",
     _event_log_into_kept_event),
    (7, "origin-root receipts on their key artifacts, and authority_receipt dropped",
     _receipts_table_dropped),
    (8, "each tombstone names the version it deleted", _ensure_tombstone_parent),
)
#: The last step this release knows.
SCHEMA_STEP = SCHEMA_STEPS[-1][0]


def apply_pragmas(conn: sqlite3.Connection) -> None:
    for p in PRAGMAS:
        conn.execute(p)


def wal_checkpoint(conn: sqlite3.Connection, mode: str = "TRUNCATE") -> tuple[int, int, int]:
    """Fold the write-ahead log back into the database and reset it. Returns SQLite's own triple.

    The counterpart of `agience-ember`'s `genesis.py::_wal_checkpoint`, in the same shape for the
    same reason: an uncheckpointed bulk write grows the WAL until every read scans the whole thing.
    `journal_mode=WAL` alone is not enough; this is the missing half.

    `TRUNCATE`, not `PASSIVE`, and the difference is the whole point. `PASSIVE` folds committed
    frames back and then reuses the WAL from its start — the file stays at its high-water mark
    forever, which is why `wal_autocheckpoint` alone never recovers a byte on its own. Only `TRUNCATE`
    resets the file to zero.

    AND IT CAN LEGITIMATELY DO NOTHING. A checkpoint cannot pass an active reader's snapshot: any
    connection holding an older view blocks the frames after it. SQLite reports that by returning
    `busy=1` rather than by raising, so a caller that ignored the return value would log a
    successful checkpoint that moved nothing. The triple is returned for that reason, and the
    return is `(busy, log_pages, checkpointed_pages)` exactly as SQLite defines it.

    Not called automatically from here. Where a bulk path should checkpoint is a decision about that
    path's batching - `genesis.py` does it every N batches and again after each pass - and guessing
    at it from the schema module would put the policy in the wrong place.
    """
    mode = mode.upper()
    if mode not in ("PASSIVE", "FULL", "RESTART", "TRUNCATE"):
        raise ValueError("unknown checkpoint mode %r - SQLite defines PASSIVE, FULL, RESTART, "
                         "TRUNCATE" % mode)
    row = conn.execute("PRAGMA wal_checkpoint(%s)" % mode).fetchone()
    # A connection with no WAL (an in-memory or journal-mode database) returns no row rather than
    # zeros. Reporting that as `(0, 0, 0)` would be indistinguishable from a checkpoint that ran and
    # found nothing to do.
    if row is None:
        return (0, -1, -1)
    return (int(row[0]), int(row[1]), int(row[2]))


class StoreTooNew(RuntimeError):
    """A store recorded at a schema step this release does not know: a newer release upgraded it,
    and this one would read it wrongly. The message names the release that wrote it."""

    def __init__(self, at: int, release: str):
        self.at, self.release = at, release
        super().__init__(
            "this data directory was upgraded by Mantle %s (schema step %d); this is Mantle %s, "
            "which knows schema steps up to %d. Run Mantle %s or later on it."
            % (release, at, mantle_release(), SCHEMA_STEP, release))


def mantle_release() -> str:
    """This install's release, as its package metadata names it."""
    from importlib import metadata
    try:
        return metadata.version("agience-mantle")
    except metadata.PackageNotFoundError:
        return "unknown"


def schema_step(conn: sqlite3.Connection) -> int:
    """The last schema step this store has applied (SQLite's ``user_version``); 0 before any."""
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def recorded_release(conn: sqlite3.Connection) -> str:
    """The release that applied this store's last schema step, as the store records it."""
    try:
        row = conn.execute("SELECT v FROM meta WHERE k = ?", (SCHEMA_RELEASE,)).fetchone()
    except sqlite3.OperationalError:
        return "unknown"
    return str(row[0]) if row else "unknown"


def refuse_if_too_new(conn: sqlite3.Connection) -> None:
    """StoreTooNew when a newer release has upgraded this store."""
    at = schema_step(conn)
    if at > SCHEMA_STEP:
        raise StoreTooNew(at, recorded_release(conn))


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Idempotent. Safe to call on every open, from every thread and process.

    Each schema step a store made before it needs (`SCHEMA_STEPS`) runs once and is recorded:
    `PRAGMA user_version` holds the last step applied, and `meta` holds `schema.step.N` (the step's
    name, the release that applied it and when) and `schema.release`. A store already at the last
    step applies none; a fresh store is built complete and records every step without running it.
    A store at a step newer than this release knows is refused (`StoreTooNew`)."""
    refuse_if_too_new(conn)
    fresh = not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'vertex'").fetchone()
    _migrate_vertex_columns(conn)
    _migrate_edge_columns(conn)
    _migrate_held_reach(conn)
    for stmt in ALL_DDL:
        conn.execute(stmt)
    _migrate_next_seq(conn)
    _mark_empty_store_indexed(conn)
    _mark_empty_store_edge_labels(conn)
    _apply_steps(conn, fresh=fresh)


def _apply_steps(conn: sqlite3.Connection, *, fresh: bool) -> List[int]:
    """Run and record each schema step after this store's last; answers the steps applied."""
    at = schema_step(conn)
    if at >= SCHEMA_STEP:
        return []
    release, now = mantle_release(), datetime.now(timezone.utc).isoformat()
    applied = []
    for step, name, run in SCHEMA_STEPS:
        if step <= at:
            continue
        if not fresh:
            run(conn)
        conn.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)",
                     ("schema.step.%d" % step, json.dumps(
                         {"name": name, "release": release, "at": now, "fresh": fresh})))
        applied.append(step)
    conn.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)", (SCHEMA_RELEASE, release))
    conn.execute("PRAGMA user_version = %d" % SCHEMA_STEP)
    return applied


# Columns added to `vertex` after stores already existed in the field, newest last.
# `CREATE TABLE IF NOT EXISTS` does not add columns to an existing table, so without
# this every pre-existing store fails to open with `no such column`.
#
# Live stores exist with `origin_root` and `listkey` missing, and some also lack
# `created_time` — this is a live migration path, not a defensive one.
#
# Every entry must be nullable with no default. A backfill is a separate, explicit pass:
# `origin_root` is derived from the creation lineage (`vertex._origin_root`), and silently
# defaulting it here would write a computed value that no observer agreed on — the exact
# sentinel-as-measurement failure the `ic = 0.0` comment in enrich_wordnet.py catalogues.
_VERTEX_ADDED_COLUMNS = (
    ("created_time", "TEXT"),
    ("origin_root", "TEXT"),
    ("root_id", "TEXT"),
    # The named event the write was made for (`seq.caused`), NULL for a plain create or update:
    # the change feed reads its event name from it (`events.row_feed`).
    ("cause", "TEXT"),
)


def _migrate_held_reach(conn: sqlite3.Connection) -> None:
    """`held_reach_change.resource_id` (the resource a held change would widen, indexed so the
    listing asks who manages each resource once) on a store made before it."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(held_reach_change)")}
    if cols and "resource_id" not in cols:
        conn.execute("ALTER TABLE held_reach_change ADD COLUMN resource_id TEXT")
        for rid, kind, payload in conn.execute(
                "SELECT id, kind, payload FROM held_reach_change").fetchall():
            import json as _json
            p = _json.loads(payload)
            res = p.get("resource_id") if kind == "grant" else p.get("src")
            conn.execute("UPDATE held_reach_change SET resource_id = ? WHERE id = ?", (res, rid))


def _migrate_vertex_columns(conn: sqlite3.Connection) -> None:
    """Add any `vertex` column introduced after this store was created.

    No-op on a fresh store (the table does not exist yet; `ALL_DDL` creates it complete)
    and on an up-to-date one."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(vertex)")}
    if not cols:                      # fresh store — nothing to migrate
        return
    for name, decl in _VERTEX_ADDED_COLUMNS:
        if name not in cols:
            conn.execute("ALTER TABLE vertex ADD COLUMN %s %s" % (name, decl))


# Columns added to `edge` after stores already existed. Same rule as the vertex list: nullable, no
# default, and a NULL value means "not yet backfilled" — never a silently-computed one.
_EDGE_ADDED_COLUMNS = (
    ("_leaf", "INTEGER"),
    ("cause", "TEXT"),
)


def _migrate_edge_columns(conn: sqlite3.Connection) -> None:
    """Add any `edge` column introduced after this store was created. No-op on a fresh or up-to-date
    store. Must run before `ALL_DDL` for the same reason as the vertex migration: `ix_e_leaf` indexes
    `_leaf`, and an index over a column a legacy edge table lacks aborts the whole open."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(edge)")}
    if not cols:                      # fresh store — nothing to migrate
        return
    for name, decl in _EDGE_ADDED_COLUMNS:
        if name not in cols:
            conn.execute("ALTER TABLE edge ADD COLUMN %s %s" % (name, decl))
    tomb = {r[1] for r in conn.execute("PRAGMA table_info(tombstone)")}
    if tomb and "cause" not in tomb:
        conn.execute("ALTER TABLE tombstone ADD COLUMN cause TEXT")


def _mark_empty_store_indexed(conn: sqlite3.Connection) -> None:
    """Certify `listkey` as built iff this store has no vertices yet.

    A store with zero vertices is trivially, exhaustively indexed, and every write from here on
    maintains `listkey` inside the same transaction as the vertex row — so the certificate stays
    true without anyone rescanning. This is what keeps the guard in `c_list_index_built` from
    firing on every newly-created store. A populated store is left uncertified:
    `rebuild_list_index()` is then the only way to earn the marker."""
    built = conn.execute("SELECT n FROM counter WHERE name = ?",
                         (c_list_index_built(),)).fetchone()
    if built is not None:
        return
    row = conn.execute("SELECT n FROM counter WHERE name = ?", (c_vertex_total(),)).fetchone()
    if row is None:
        # No vertex counter at all. On a genuinely fresh store this is the same instant the
        # tables were created, so fall back to the one question that is cheap and exact on an
        # empty table: does `vertex` hold a single row? `LIMIT 1` is a seek, not a scan — it is
        # not `count(*)`, and it stops after the first row on a 6M-row store just as fast.
        if conn.execute("SELECT 1 FROM vertex LIMIT 1").fetchone() is not None:
            return
    elif int(row["n"] if hasattr(row, "keys") else row[0]) != 0:
        return
    conn.execute("INSERT OR REPLACE INTO counter(name, n) VALUES(?, 1)",
                 (c_list_index_built(),))


def _mark_empty_store_edge_labels(conn: sqlite3.Connection) -> None:
    """Certify the per-label edge counters as complete iff this store has no edges yet.

    Exactly the argument `_mark_empty_store_indexed` makes, for `edge:label:*`: a store with no
    edge rows is trivially, exhaustively counted, and every `_add_one`/`delete_edge` from here on
    maintains the per-label counter in the same transaction as the row — so the certificate stays
    true without anyone rescanning.

    A populated store is left uncertified. Where this counter has not yet been computed for its
    edges, `counter_of` would read 0 for a relation holding a million edges — a fabricated
    measurement, which is worse than the slow query it replaced. Absent means not measured,
    `count_edges_by_label` returns `None` for it, and
    `LatticeGraphStore.backfill_edge_label_counters()` is the only way to earn the marker.

    The emptiness question is asked of the ROWS, not of `c_edge_total()`: `SELECT 1 ... LIMIT 1`
    stops at the first row, so it costs the same on an empty store and on a 6M-edge one, and it
    cannot be fooled by a total counter that has itself drifted."""
    if conn.execute("SELECT n FROM counter WHERE name = ?",
                    (c_edge_label_built(),)).fetchone() is not None:
        return
    if conn.execute("SELECT 1 FROM edge LIMIT 1").fetchone() is not None:
        return
    conn.execute("INSERT OR REPLACE INTO counter(name, n) VALUES(?, 1)",
                 (c_edge_label_built(),))


def _migrate_next_seq(conn: sqlite3.Connection) -> None:
    """Rename the legacy `seq_counter.next_seq` column to `last_seq` if present.

    No-op once a store already has `last_seq`. Nothing outside this package
    references `next_seq`; this exists only so an older store file does not
    become unreadable."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(seq_counter)")}
    if "next_seq" in cols and "last_seq" not in cols:
        conn.execute("ALTER TABLE seq_counter RENAME COLUMN next_seq TO last_seq")
    if cols and "head" not in cols:
        conn.execute("ALTER TABLE seq_counter ADD COLUMN head TEXT")


# ── counter names — the only sanctioned way to answer "how many" ─────────────
# Kept as functions so a typo is an AttributeError at import, not a silently
# wrong number at read time (a missing counter row reads as 0, which is exactly
# the wrong-answer-not-empty-answer failure class contract §5 catalogues).

def c_vertex_total() -> str:
    return "vertex"


def c_edge_total() -> str:
    return "edge"


def c_reach_gen() -> str:
    """The reach generation: moved in the writing transaction by every grant write and every
    containment or context edge added, changed or removed, each step logged in `reach_change`
    (`seq.reach_moved`). A light cone computed at generation N is carried forward over the
    logged steps (`search.mantle.lightcone`)."""
    return "reach:gen"


def c_edge_label(label: str) -> str:
    """Edges carrying one `label` — a relation's extent.

    `c_edge_total()` answers "how many edges", which is the wrong question for
    anything that reasons about one relation: `ontology.seed_lattice.
    _relation_signature` needs `hypernym`'s extent to decide whether the relation
    exists at all and to size its sample stride. Without this counter that needs
    `SELECT COUNT(*) FROM edge WHERE label=?`, and there is no index on `label`
    alone (the two edge indexes are `(src,label)` and `(dst,label)`), so that is a
    full scan of the edge table per relation — 85 of them per build. Exactly the
    6M-record dereference the module docstring bans, run 85 times.

    Maintained in the write transaction, beside `c_edge_total()`, at every site
    that changes the edge count. `label` is part of `edge_key`, so an upsert can
    never move an edge from one label to another — a re-add is the same row and
    bumps nothing, which is what keeps replay idempotent here too."""
    return "edge:label:" + label


def c_edge_label_built() -> str:
    """1 once `edge:label:*` covers every edge in this store; absent otherwise.

    The same two-state design as `c_list_index_built`, and for the same reason: a
    missing `counter` row reads as 0 through `counter_of`, so without a separate
    marker "nobody has ever counted this relation" and "this relation has exactly
    zero edges" would be the same answer. They are not the same answer. Reporting
    `edges: 0` for a relation holding a million edges is a fabricated measurement,
    and a fabricated measurement is worse than the slow query it replaced.

    So: absent -> `count_edges_by_label` returns `None` -> `_relation_signature`
    reports `measured: False` rather than putting a number on it. `ensure_schema`
    sets the marker on a store with no edges (trivially complete, and every write
    thereafter maintains it); `backfill_edge_label_counters()` sets it after a
    keyset-paged pass over the rows. A populated store that has had neither
    matches neither, which is exactly the state that must stay loud.

    Not spelled `edge:label:built`. That is precisely the counter name a relation
    literally called `built` would take, and the marker and that relation's extent
    would then be the same row — each silently overwriting the other. The marker
    lives outside the `edge:label:` namespace on purpose."""
    return "edgelabel:built"


def c_ct(ct: str) -> str:
    return "ct:" + ct


def c_collection(collection_id: str, *, committed_only: bool = False) -> str:
    return "col:" + collection_id + (":committed" if committed_only else "")


def c_task_status(ct: str, status: str) -> str:
    return "task:" + ct + ":" + status


def c_rows(origin: str) -> str:
    """Live rows currently carrying `origin`, across `vertex` and `edge`.

    The left-hand side of the allocation-accounting invariant. Because allocation
    is injective and each allocation writes exactly one row, this equals
    `COUNT(DISTINCT _seq)` for that origin — maintained incrementally so the
    invariant can be checked without a scan."""
    return "rows:" + origin


def c_vacated(origin: str) -> str:
    """Seqs whose row no longer exists by an accounted write — an update that
    superseded it, or a delete.

    Counting vacancies restores an exact invariant that holds in steady state and
    post-migration:

        live_rows + vacated == last_seq          (per origin, vertex ∪ edge)

    and it keeps the property that made the contiguity check worth having: a row
    lost outside the write path — a bad migration, corruption — decrements the
    left side without incrementing `vacated`, so the balance breaks and the loss
    is visible. An accounted removal stays distinguishable from an unaccounted
    one."""
    return "vacated:" + origin


def c_list_index_built() -> str:
    """1 once `listkey` is known to cover every vertex in this store; absent otherwise.

    The state is recorded explicitly, and a lookup made while it is absent carries no authority
    (see `vertex.ListIndexUnbuilt`). `ensure_schema` sets it on a store with no vertices — a fresh
    store is trivially fully indexed, and every write thereafter maintains it in the same
    transaction — and `rebuild_list_index()` sets it after a backfill. A populated store that
    has never been backfilled matches neither, which is exactly the state that must be loud."""
    return "listkey:built"


def c_missing(field: str, *, committed_only: bool = False) -> str:
    """Vertices whose audited provenance field is missing (falsy).

    Maintained incrementally because `<field> IS NULL` over the whole corpus is
    exactly the predicate shape that makes `count(*)` a 6M-record dereference —
    there is no index that turns it into a seek, so it is a scan or it is a
    counter, and a scan at production scale returns not measured."""
    return "missing:" + field + (":committed" if committed_only else "")
