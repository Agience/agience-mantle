"""Erase one artifact: every copy of what it holds, and nothing that another artifact still needs.

Every delete path ends here — `DELETE /artifacts/{id}` (`workspace_service.delete_artifact`), a
container and its cascaded members (`workspace_service.delete_workspace`), and a person's erasure
(`shard/erasure.erase`, behind `POST /system/erasure/{person_id}` and `manage_erasure.py`) — so a
delete removes the same things whichever door it came in by.

What an artifact holds, and where each copy lives:

  * **Versions.** Its rows in `vertex`: the live one and every archived snapshot an update left
    behind (`vertex._snapshot_prior`), found by `root_id`.
  * **Blobs.** Each version's body is in the content store at its `content_ref` (the row column)
    or `context.content_cas_ref` (an upload): the local CAS file `<store>/cas/<aa>/<bb>/<sha>`,
    and the mirror's copy when the node has one. The object-store copy under `content_key` too.
  * **Edges.** Every edge touching a version (`vertex.delete_artifact` retires them in the same
    transaction as the row).
  * **Search.** Its vector-cell chunks (embeddings) and its SSE posting entries, in every
    collection it was homed in or linked into and every index segment
    (`pipeline_unified.purge_artifact_from_index`).

A blob is erased only when no row left in the store names its address. Content is addressed by
hash, so two rows can name one blob — two ingested files with the same bytes
(`shard/content.put_content` addresses by the plaintext) or a version still live elsewhere in the
lineage — and erasing it would take the other artifact's body with it. The check runs after this
artifact's rows are gone, against the store itself (`ix_v_content_ref`); there is no reference
count to drift. A blob still named is counted in `kept.shared_blobs`.

What is kept, on purpose, carries no content: the change-feed event (an id and a verb, emitted by
the caller) and the tombstone (the row's vacated sequence number, `seq.vacate`, which is how the
mesh knows the row was deleted). Each event the feed keeps about the artifact (`kept_event`) stays, so every cursor still reads
the same sequence, but its payload is cut to the artifact's id and root id
(`_forget_events`): a created or updated descriptor names its version's content address, a hash of
the plaintext, which would confirm a guessed body.

A peer erases the same way when the tombstone reaches it over the mesh (`mesh/sync`), so a
delete leaves no copy on any shard it synced to. A backup taken before the erase still holds the
content.

The store's own file is settled after the erase (`db/scrub.settle_replaced`): `secure_delete` is
on for every connection, so the freed cells are zeroed, and a truncating checkpoint takes the old
page images out of the main file and the WAL.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

#: What a delete deliberately leaves, named in its answer. None of them holds content.
REMAINS = ("tombstone", "history", "change_feed")

#: The destroyed counts, in the order the response declares them.
DESTROYED_KEYS = ("members", "blobs", "versions", "embeddings", "edges", "index_entries")

_CAS = "cas/"
_HEX = set("0123456789abcdef")


def empty_counts() -> Dict[str, Any]:
    """``{"destroyed": {...0}, "kept": {"shared_blobs": 0}}`` — the shape :func:`erase_artifact`
    returns and :func:`add_counts` folds."""
    return {"destroyed": {k: 0 for k in DESTROYED_KEYS}, "kept": {"shared_blobs": 0}}


def add_counts(into: Dict[str, Any], more: Any) -> Dict[str, Any]:
    """Fold ``more`` into ``into`` and return it. Integers only cross: anything else counts 0."""
    if not isinstance(more, dict):
        return into
    for part in ("destroyed", "kept"):
        src = more.get(part)
        if not isinstance(src, dict):
            continue
        dst = into.setdefault(part, {})
        for k, v in src.items():
            if isinstance(v, int) and not isinstance(v, bool):
                dst[k] = int(dst.get(k, 0) or 0) + v
    return into


def _is_ref(ref: Any) -> bool:
    if not isinstance(ref, str) or not ref.startswith(_CAS):
        return False
    h = ref[len(_CAS):]
    return len(h) == 64 and set(h) <= _HEX


def _context(doc: Dict[str, Any]) -> Dict[str, Any]:
    ctx = doc.get("context")
    if isinstance(ctx, str):
        try:
            ctx = json.loads(ctx) if ctx else {}
        except (ValueError, TypeError):
            return {}
    return ctx if isinstance(ctx, dict) else {}


def _raw_root(db: Any, any_id: str) -> str:
    try:
        raw = db.artifacts.get_artifact(any_id)
    except Exception:  # noqa: BLE001 — unreadable: the id as given
        return any_id
    if not isinstance(raw, dict):
        return any_id
    return str(raw.get("root_id") or raw.get("id") or any_id)


def _lineage(db: Any, any_id: str) -> List[Dict[str, Any]]:
    """Every row of the lineage ``any_id`` belongs to, archived snapshots included."""
    root = _raw_root(db, any_id)
    try:
        rows = list(db.artifacts.versions_of(root) or [])
    except Exception:  # noqa: BLE001
        rows = []
    if not any(r.get("id") == any_id for r in rows):
        try:
            own = db.artifacts.get_artifact(any_id)
        except Exception:  # noqa: BLE001
            own = None
        if isinstance(own, dict):
            rows.append(own)
    return rows


def _containers(db: Any, root_id: str) -> Set[str]:
    """The collections linking this root in: its index entries are keyed under each of them.

    Every inbound edge is a membership, whatever its label, as every outbound edge of a container
    is (`lattice_api._membership_edges`): a named link indexes the artifact under the linking
    collection as `contains` does. All of them are read, never a bounded peek, so no linking
    collection keeps entries for an erased artifact."""
    try:
        edges = db.graph.edges_of(root_id, direction="in") or []
    except Exception:  # noqa: BLE001 — the collection deleted from is always among the homes
        logger.warning("could not read the collections linking %s; only its homes are purged",
                       root_id, exc_info=True)
        edges = []
    return {str(e.get("src")) for e in edges if isinstance(e, dict) and e.get("src")}


def _still_named(db: Any, ref: str, *, column_only: bool) -> bool:
    """Does any row left in the store name this blob? Fails CLOSED: a store that cannot be asked
    keeps the blob, because erasing another artifact's body is not recoverable.

    The `content_ref` column is a seek (`ix_v_content_ref`). A ref this lineage held only in its
    context (an upload's `content_cas_ref`, which the column does not carry) is also looked for in
    every row's document — a scan, paid only on erasing an upload."""
    lattice = getattr(getattr(db, "artifacts", None), "db", None)
    read = getattr(lattice, "read", None)
    if read is None:
        return True
    try:
        conn = read()
        if conn.execute("SELECT 1 FROM vertex WHERE content_ref = ? LIMIT 1", (ref,)).fetchone():
            return True
        if column_only:
            return False
        return conn.execute("SELECT 1 FROM vertex WHERE instr(doc, ?) > 0 LIMIT 1",
                            (ref[len(_CAS):],)).fetchone() is not None
    except Exception:  # noqa: BLE001
        logger.warning("could not ask whether %s is still referenced; keeping it", ref,
                       exc_info=True)
        return True


def _drop_blob(ref: str, tier: Any = None) -> bool:
    """Remove the blob from every content tier of `tier` (this node's local tier when None): its
    local copy and its mirror's. True when a copy was removed."""
    from mantle.services import content_service

    removed = False
    tier = tier if tier is not None else content_service.local_content_tier()
    cache = getattr(tier, "cache", None) if tier is not None else None
    if cache is not None:
        try:
            path = cache.path_of(ref)
        except ValueError:
            path = None
        if path and os.path.exists(path):
            try:
                os.unlink(path)
                removed = True
            except OSError:
                logger.warning("could not remove the local copy of %s", ref, exc_info=True)
    remote = getattr(tier, "remote", None) if tier is not None else None
    if remote is not None:
        try:
            if remote.exists(ref):
                remote.delete(ref)
                removed = True
        except Exception:  # noqa: BLE001
            logger.warning("could not remove the mirror's copy of %s", ref, exc_info=True)
    return removed


def _drop_objects(keys: Iterable[str]) -> None:
    """The object-store copies addressed by `content_key`, on a node that has an object store."""
    from mantle.services import content_service

    try:
        configured = content_service.edge_store_configured()
    except Exception:  # noqa: BLE001
        configured = False
    if not configured:
        return
    for key in keys:
        try:
            content_service.delete_object(key)
        except Exception:  # noqa: BLE001
            logger.warning("could not remove the stored object %s", key, exc_info=True)


def _content_key(ctx: Dict[str, Any], artifact_id: str) -> Optional[str]:
    """The row's object-store key, validated as `workspace_service._safe_content_key` validates
    it: it must name this artifact, or a caller-written context could erase another's object."""
    key = ctx.get("content_key")
    base = artifact_id.split("@", 1)[0]
    if isinstance(key, str) and key.endswith(f"/{base}.content"):
        return key
    return f"artifacts/{base}.content" if base else None


def erase_artifact(db: Any, artifact_id: str, *, collection_id: Optional[str] = None,
                   settle: bool = True,
                   tomb_at: Optional[Tuple[str, int]] = None) -> Dict[str, Any]:
    """Erase ``artifact_id`` and everything it holds. Returns
    ``{"destroyed": {members, blobs, versions, embeddings, edges, index_entries},
    "kept": {"shared_blobs"}}`` (``members`` is the caller's to fill: this erases one artifact).

    The whole lineage goes — the live row and every earlier version — unless another version of it
    is still live (a lineage can be current in more than one collection), in which case only the
    named row goes and the history stays with the version that is still live. ``collection_id`` is
    the container the caller deleted it from; the index entries under it are removed with the
    ones under every other collection the artifact was homed in or linked into.

    ``settle=False`` leaves the store file to the caller, which settles once after a batch.

    ``tomb_at`` is a peer's delete applied here (`mesh/sync._apply_tombstones`): only the version
    its tombstone names goes, its tombstone kept at the deleting node's ``(_origin, _seq)``, with
    every copy of what it held. Each other version the peer erased arrives with its own tombstone."""
    from mantle.db import lattice_api as _lattice
    from mantle.db.constants import state_of

    counts = empty_counts()
    destroyed = counts["destroyed"]
    rows = _lineage(db, artifact_id)
    if not rows:
        return counts
    root = str(rows[0].get("root_id") or rows[0].get("id") or artifact_id)
    others_live = [r for r in rows
                   if r.get("id") != artifact_id and state_of(r) != "archived"]
    doomed = [r for r in rows if r.get("id") == artifact_id] if others_live or tomb_at else rows
    from mantle.services import zones
    if not others_live and any(r.get("content_type") == zones.ZONE for r in rows):
        zones.dropped(db, root, by="zone-deleted")       # what came only through the zone goes with it

    # Read everything the rows say before they go.
    column_refs: Set[str] = set()
    context_refs: Set[str] = set()
    object_keys: Set[str] = set()
    homes: Set[str] = {collection_id} if collection_id else set()
    for r in doomed:
        if _is_ref(r.get("content_ref")):
            column_refs.add(r["content_ref"])
        ctx = _context(r)
        if _is_ref(ctx.get("content_cas_ref")):
            context_refs.add(ctx["content_cas_ref"])
        key = _content_key(ctx, str(r.get("id") or ""))
        if key:
            object_keys.add(key)
        if r.get("collection_id"):
            homes.add(str(r["collection_id"]))
    if not others_live:
        homes |= _containers(db, root)

    # The rows, and the edges with them.
    rows_gone, edges_gone = _lattice.erase_versions(db, [r.get("id") for r in doomed], tomb_at=tomb_at)
    destroyed["versions"] += rows_gone
    destroyed["edges"] += edges_gone
    if not others_live and not tomb_at and root not in {r.get("id") for r in doomed}:
        n = _lattice.remove_all_edges_for_root(db, root)
        destroyed["edges"] += n if isinstance(n, int) and not isinstance(n, bool) else 0

    # The search index, under every collection it was keyed in. With another version still live,
    # only under the collection a live row was deleted from: the index is keyed on the root, so the
    # entries elsewhere, and all of them when only an archived version went, are the live one's.
    if others_live:
        homes = ({collection_id} if collection_id and any(state_of(r) != "archived"
                                                          for r in doomed) else set())
    if homes:
        from mantle.search.ingest.pipeline_unified import purge_artifact_from_index
        for home in sorted(homes):
            got = purge_artifact_from_index(artifact_id, root, collection_id=home)
            destroyed["embeddings"] += int(got.get("embeddings") or 0)
            destroyed["index_entries"] += int(got.get("index_entries") or 0)

    # The blobs no row still names.
    for ref in sorted(column_refs | context_refs):
        if _still_named(db, ref, column_only=ref in column_refs):
            counts["kept"]["shared_blobs"] += 1
            continue
        if _drop_blob(ref):
            destroyed["blobs"] += 1
    if not others_live:
        _drop_objects(sorted(object_keys))

    _forget_events(db, root, [] if others_live else [root] + [str(r.get("id")) for r in doomed],
                   sorted(column_refs | context_refs) if others_live else [])

    if settle:
        settle_store(db)
    return counts


def prune_versions(db: Any, artifact_id: str, keep: int) -> Dict[str, Any]:
    """Erase the earlier versions of ``artifact_id`` beyond the newest ``keep``, and keep the
    artifact. Returns :func:`erase_artifact`'s counts with ``kept_versions``: the earlier versions
    left. The live version is never touched, so each erase takes one archived row, the edges on it
    and each blob no row still names; the index entries are the live version's and stay.

    Versions are ordered as ``versions_of`` orders them, oldest first, so the newest ``keep``
    archived rows are the last ones."""
    from mantle.db.constants import state_of

    if keep < 0:
        raise ValueError("keep must be 0 or more")
    rows = _lineage(db, artifact_id)
    counts = empty_counts()
    if not any(state_of(r) != "archived" for r in rows):
        counts["kept_versions"] = 0
        return counts
    earlier = [r for r in rows if state_of(r) == "archived" and r.get("id")]
    doomed = earlier[:len(earlier) - keep] if keep else earlier
    for r in doomed:
        add_counts(counts, erase_artifact(db, str(r["id"]), settle=False))
    if doomed:
        settle_store(db)
    counts["kept_versions"] = len(earlier) - len(doomed)
    return counts


def _forget_events(db: Any, root: str, artifact_ids: List[str], refs: List[str]) -> None:
    """Cut the kept events (`kept_event`) about an erased artifact to ``{"artifact": {"id", "root_id"}}``:
    every row naming one of ``artifact_ids``, and every row whose payload names one of ``refs``
    (the content addresses of versions pruned from an artifact that stays). The rows and their
    sequence numbers stay. Nothing to do for a store with no `kept_event`."""
    lattice = getattr(getattr(db, "artifacts", None), "db", None)
    if lattice is None or not hasattr(lattice, "write") or not (artifact_ids or refs):
        return
    import sqlite3
    try:
        with lattice.write() as cur:
            keys = []
            ids = sorted({a for a in artifact_ids if a})
            if ids:
                keys += cur.execute(
                    "SELECT _origin, _seq, artifact_id FROM kept_event WHERE artifact_id IN (%s)"
                    % ",".join("?" * len(ids)), ids).fetchall()
            for ref in refs:
                keys += cur.execute(
                    "SELECT _origin, _seq, artifact_id FROM kept_event WHERE instr(payload, ?) > 0",
                    (ref,)).fetchall()
            for origin, seq, aid in set(keys):
                cur.execute("UPDATE kept_event SET payload = ? WHERE _origin = ? AND _seq = ?",
                            (json.dumps({"artifact": {"id": aid or root, "root_id": root}}),
                             origin, seq))
    except sqlite3.OperationalError:
        logger.debug("no kept_event in this store: no kept events to cut", exc_info=True)


def settle_store(db: Any) -> bool:
    """Take the erased rows' old page images out of the store file and its WAL
    (`db/scrub.settle_replaced`). True when it completed, or when no SQLite file stands behind
    this store; False when it was recorded as due."""
    from mantle.db.seq import LatticeConn

    if not isinstance(getattr(getattr(db, "artifacts", None), "db", None), LatticeConn):
        return True
    try:
        from mantle.db import scrub
        return bool(scrub.settle_replaced(db))
    except Exception:  # noqa: BLE001 — the erase is done; the settle is recorded or retried
        logger.warning("could not settle the store after an erase", exc_info=True)
        return False


__all__ = ["DESTROYED_KEYS", "REMAINS", "add_counts", "empty_counts", "erase_artifact",
           "settle_store"]
