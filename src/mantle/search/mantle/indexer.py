"""MantleIndexer — commit-path AES-256-GCM cell encryption + S3 upload.

Combines:

- :class:`OracleService` — derives per-cell AES-256-GCM keys
- :func:`cell.pack_cell` / :func:`cell.unpack_cell` — round-trip crypto
- :class:`CellStore` — abstract storage

One cell per ``(principal_id, collection_id, cluster_id)`` where the cluster is the
routing anchor (canonical plan §5.1: the AnchorSet IS the partition). Every
chunk is routed to its nearest anchor — one path, no flat cell.

API:

- :meth:`index_artifact` — upsert chunks into the collection cell and write
- :meth:`remove_artifact` — strip an artifact's chunks from the cell
- :meth:`artifact_clusters` — the cells that hold an artifact's chunks, from its record

Each artifact has a sealed record of the cells that hold its chunks, beside the cells, so an edit
or a read of one artifact opens those cells and not every cell of the collection. A collection
whose every indexed artifact has a record carries a marker that says so; in a collection without
it, an artifact with no record is found by opening every cell, and that pass writes its record.

See `.dev/features/mantle-mvp.md` § Layer 2b.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
from typing import AbstractSet, Iterable, List, Optional, Set

from . import cell as cell_mod
from .oracle import KeyRequest, OracleService
from .sse.keys import each_version
from .stores import CellStore

logger = logging.getLogger(__name__)

# The label records are keyed and bound under, in place of a cluster id. Anchor ids never start
# with `~`, so no cell shares a record's key.
RECORD_LABEL = "~artifact-cells~"
# The record id of the collection's marker: every artifact indexed here has a record.
COLLECTION_MARKER = "collection"



def open_cell(oracle, principal_id: str, collection_id: str, cluster_id: str,
              request: KeyRequest, blob: bytes) -> List[dict]:
    """A cell's chunk records, under the version of the collection's key it was written with,
    tried newest first (`each_version`); a cell written again is written under the newest."""
    aad = cell_mod.cell_aad(collection_id, cluster_id)
    refused = None
    for key in each_version(oracle, collection_id, lambda **v: oracle.derive_cell_key(
            principal_id, collection_id, cluster_id, request, **v)):
        try:
            return cell_mod.unpack_cell(blob, key, collection_id=aad)
        except cell_mod.CellTampered as exc:
            refused = refused or exc
    raise refused

class MantleIndexer:
    """Commit-path indexer for MANTLE encrypted search."""

    def __init__(
        self,
        oracle: OracleService,
        cell_store: CellStore,
    ) -> None:
        self._oracle = oracle
        self._cells = cell_store

    # ------------------------------------------------------------------
    # Index
    # ------------------------------------------------------------------

    def index_artifact(
        self,
        principal_id: str,
        collection_id: str,
        artifact_chunks: Iterable[dict],
        request: KeyRequest,
        *,
        space_id: Optional[str] = None,
    ) -> int:
        """Upsert every chunk into the collection's cell and write.

        ``space_id`` names the embedding space the chunks' vectors are in, and so the AnchorSet
        that routes them; ``None`` is the node's default space.

        Each chunk dict must carry ``artifact_id``, ``chunk_id``, and an
        ``embedding`` (sequence of floats). Additional fields are preserved
        verbatim in the cell.

        Each chunk is routed to the cell of its nearest anchor, so an artifact's
        chunks may span several cells of the collection.

        Returns the number of cells touched, 0 if there were no chunks.
        """
        if not principal_id:
            raise ValueError("principal_id is required")
        if not collection_id:
            raise ValueError("collection_id is required")

        chunks = list(artifact_chunks)
        if not chunks:
            return 0

        # Validate every chunk before mutating the cell (fail-fast).
        for chunk in chunks:
            if not isinstance(chunk, dict):
                raise ValueError("each chunk must be a dict")
            if "artifact_id" not in chunk or "chunk_id" not in chunk:
                raise ValueError("each chunk must carry artifact_id and chunk_id")
            if "embedding" not in chunk:
                raise ValueError("each chunk must carry embedding")

        # Route each chunk to its nearest-anchor cell (canonical plan §5.1).
        #
        # The AnchorSet is mandatory and PROVISIONED — nothing derives one, here or on first
        # use — so on an unprovisioned node this raises `AnchorSetNotProvisioned` and no cell is
        # ever written. Routing has no flat fallback, and the caller
        # (`ingest.pipeline_unified`) checks the set before reaching this so a write is skipped
        # on the vector arm rather than failed. Re-routing after an AnchorSet change is handled
        # by a full reindex, not here.
        from mantle.search.anchors.routing import route_vector
        from mantle.search.anchors.store import record_indexed_geometry, require_live_anchorset

        # `require_live_anchorset` gates: it refuses a set that does not name the same space as
        # the one these cells were written under, and warns when the vocabulary moved within it.
        anchorset = require_live_anchorset(space_id)
        # This is the write that makes the claim, so this is where the claim is recorded. A read
        # never records — a query must not be able to make a store look indexed under whatever
        # set happens to be loaded.
        record_indexed_geometry(anchorset)
        groups: dict[str, List[dict]] = {}
        for chunk in chunks:
            cluster = route_vector(anchorset, chunk.get("embedding"))
            groups.setdefault(cluster, []).append(chunk)

        # Which artifacts each written cell held before this write, so a record names every cell
        # an artifact is known to be in, not only the ones written now.
        before: dict[str, Set[str]] = {}
        for cluster_id, records in groups.items():
            before[cluster_id] = self._upsert_into_cell(
                principal_id, collection_id, records, cluster_id, request
            )

        if self._has_records():
            from .sse.indexer import _atomic_slot_writes

            with _atomic_slot_writes(self._cells, principal_id):
                self._note_written(principal_id, collection_id, groups, before, request)
        return len(groups)

    def _upsert_into_cell(
        self,
        principal_id: str,
        collection_id: str,
        records: List[dict],
        cluster_id: str = "",
        request: KeyRequest = None,  # type: ignore[assignment]
    ) -> Set[str]:
        """Read-modify-write one (owner, collection, cluster) cell, inside the SSE arm's atomic
        section (`_atomic_slot_writes`): two jobs writing one cell would each read it as it was,
        and the later put would drop the earlier job's chunks. Returns the artifact ids it held
        before."""
        from .sse.indexer import _atomic_slot_writes

        key = self._oracle.derive_cell_key(
            principal_id, collection_id, cluster_id, request
        )
        aad = cell_mod.cell_aad(collection_id, cluster_id)
        with _atomic_slot_writes(self._cells, principal_id):
            existing_blob = self._cells.get(principal_id, collection_id, cluster_id)
            existing_chunks = (
                open_cell(self._oracle, principal_id, collection_id, cluster_id, request,
                          existing_blob) if existing_blob else []
            )
            held = {str(c.get("artifact_id")) for c in existing_chunks}
            for record in records:
                cell_mod.upsert_chunk(existing_chunks, record)
            new_blob = cell_mod.pack_cell(existing_chunks, key, collection_id=aad)
            self._cells.put(principal_id, collection_id, new_blob, cluster_id)
        return held

    # ------------------------------------------------------------------
    # Remove
    # ------------------------------------------------------------------

    def remove_artifact(
        self, principal_id: str, collection_id: str, artifact_id: str,
        request: KeyRequest,
        *,
        clusters: Optional[AbstractSet[str]] = None,
    ) -> int:
        """Strip every chunk record for ``artifact_id`` from the collection's cells.

        ``clusters`` limits it to those cells: one space's anchor ids, when an artifact's vector in
        that space is replaced and its vectors in other spaces stay. ``None`` strips it from every
        cell of every space, as an erase does. Returns how many cells were touched.
        """
        if not principal_id or not collection_id or not artifact_id:
            raise ValueError("principal_id, collection_id, artifact_id all required")

        # Each cell, and the record, in the same atomic section a write takes.
        from .sse.indexer import _atomic_slot_writes

        with _atomic_slot_writes(self._cells, principal_id):
            rkey = self._record_key(principal_id, collection_id, request) if self._has_records() else None
            held = (self._read_record(principal_id, collection_id, artifact_id, rkey)
                    if rkey is not None else None)
            scanned = held is None
            if scanned:
                # No record to trust: open every cell, and learn where the artifact is.
                candidates = list(self._cells.list_clusters(principal_id, collection_id))
            else:
                candidates = sorted(held if clusters is None else held & set(clusters))

            touched = 0
            found: Set[str] = set()
            for cluster_id in candidates:
                if not scanned and clusters is not None and cluster_id not in clusters:
                    continue
                blob = self._cells.get(principal_id, collection_id, cluster_id)
                if not blob:
                    continue
                key = self._oracle.derive_cell_key(
                    principal_id, collection_id, cluster_id, request
                )
                aad = cell_mod.cell_aad(collection_id, cluster_id)
                chunks = open_cell(self._oracle, principal_id, collection_id, cluster_id,
                                   request, blob)
                before = len(chunks)
                if scanned and any(c.get("artifact_id") == artifact_id for c in chunks):
                    found.add(cluster_id)
                if clusters is not None and cluster_id not in clusters:
                    continue
                chunks = cell_mod.remove_artifact_chunks(chunks, artifact_id)
                if len(chunks) == before:
                    continue
                if not chunks:
                    self._cells.delete(principal_id, collection_id, cluster_id)
                else:
                    self._cells.put(
                        principal_id, collection_id,
                        cell_mod.pack_cell(chunks, key, collection_id=aad),
                        cluster_id,
                    )
                touched += 1

            if rkey is not None:
                # The cells it is still in: none after an unfiltered strip, else the ones outside
                # `clusters`.
                left = set() if clusters is None else (found if scanned else held) - set(clusters)
                # An edit strips, then writes again: in a collection not marked as fully recorded,
                # an empty record keeps what this pass learned for the write that follows.
                keep = clusters is not None and not self._marked(principal_id, collection_id, rkey)
                self._write_record(principal_id, collection_id, artifact_id, left, rkey, keep=keep)
        return touched

    # ------------------------------------------------------------------
    # Records: the cells that hold each artifact
    # ------------------------------------------------------------------

    def artifact_clusters(
        self, principal_id: str, collection_id: str, artifact_id: str, request: KeyRequest,
    ) -> Optional[List[str]]:
        """The cells that hold ``artifact_id``'s chunks, from its record: ``[]`` when it has none
        and the collection's marker says every artifact has a record, ``None`` when that is not
        known (no record, no marker, or a store that keeps no records)."""
        if not self._has_records():
            return None
        rkey = self._record_key(principal_id, collection_id, request)
        held = self._read_record(principal_id, collection_id, artifact_id, rkey)
        return None if held is None else sorted(held)

    def artifact_chunks(
        self, principal_id: str, collection_id: str, artifact_id: str, request: KeyRequest,
    ) -> List[dict]:
        """``artifact_id``'s chunk records, from the cells its record names, or from every cell
        when it has no record."""
        clusters = self.artifact_clusters(principal_id, collection_id, artifact_id, request)
        if clusters is None:
            clusters = self._cells.list_clusters(principal_id, collection_id)
        return [
            c for cluster_id in clusters
            for c in self.chunks_in_cell(principal_id, collection_id, cluster_id, request)
            if c.get("artifact_id") == artifact_id
        ]

    def _has_records(self) -> bool:
        return callable(getattr(self._cells, "get_record", None))

    def _record_key(self, principal_id: str, collection_id: str, request: KeyRequest) -> bytes:
        return self._oracle.derive_cell_key(principal_id, collection_id, RECORD_LABEL, request)

    @staticmethod
    def _record_id(artifact_id: str, rkey: bytes) -> str:
        # Keyed, so the stored name says nothing about which artifact it is.
        return hmac.new(rkey, artifact_id.encode("utf-8"), hashlib.sha256).hexdigest()[:40]

    def _open(self, principal_id: str, collection_id: str, record_id: str,
              rkey: bytes) -> Optional[list]:
        blob = self._cells.get_record(principal_id, collection_id, record_id)
        if not blob:
            return None
        try:
            return cell_mod.unpack_cell(blob, rkey,
                                        collection_id=cell_mod.cell_aad(collection_id,
                                                                        RECORD_LABEL + record_id))
        except (cell_mod.CellTampered, cell_mod.CellMalformed):
            logger.warning("MANTLE: a cell record of collection %s does not open; it is read "
                           "as absent", collection_id)
            return None

    def _seal(self, principal_id: str, collection_id: str, record_id: str, rows: list,
              rkey: bytes) -> None:
        self._cells.put_record(
            principal_id, collection_id, record_id,
            cell_mod.pack_cell(rows, rkey,
                               collection_id=cell_mod.cell_aad(collection_id,
                                                               RECORD_LABEL + record_id)),
        )

    def _marked(self, principal_id: str, collection_id: str, rkey: bytes) -> bool:
        return self._open(principal_id, collection_id, COLLECTION_MARKER, rkey) is not None

    def _read_record(self, principal_id: str, collection_id: str, artifact_id: str,
                     rkey: bytes) -> Optional[Set[str]]:
        """The artifact's cells, or ``None`` when no record can be trusted to name them all."""
        rows = self._open(principal_id, collection_id, self._record_id(artifact_id, rkey), rkey)
        if rows:
            row = rows[0]
            if row.get("artifact_id") == artifact_id and row.get("complete"):
                return set(row.get("clusters") or ())
        elif rows is None and self._marked(principal_id, collection_id, rkey):
            return set()
        return None

    def _write_record(self, principal_id: str, collection_id: str, artifact_id: str,
                      clusters: AbstractSet[str], rkey: bytes, *, complete: bool = True,
                      keep: bool = False) -> None:
        record_id = self._record_id(artifact_id, rkey)
        if not clusters and complete and not keep:
            self._cells.delete_record(principal_id, collection_id, record_id)
            return
        self._seal(principal_id, collection_id, record_id,
                   [{"artifact_id": artifact_id, "clusters": sorted(clusters),
                     "complete": complete}], rkey)

    def _note_written(self, principal_id: str, collection_id: str,
                      groups: dict, before: dict, request: KeyRequest) -> None:
        """Add the cells an index write touched to each written artifact's record.

        A record is complete when it was complete, or the artifact had none in a marked
        collection. An unmarked collection is marked by a write that sees all of it: every cell
        it has was written now, and held nothing but the artifacts written. Otherwise a record
        names only what is known, and the next remove opens every cell and completes it."""
        rkey = self._record_key(principal_id, collection_id, request)
        written: dict[str, Set[str]] = {}
        for cluster_id, records in groups.items():
            for record in records:
                written.setdefault(str(record["artifact_id"]), set()).add(cluster_id)
        for cluster_id, held in before.items():
            for artifact_id in held & written.keys():
                written[artifact_id].add(cluster_id)

        marked = self._marked(principal_id, collection_id, rkey)
        saw_all = False
        if not marked:
            prior = set().union(*before.values()) if before else set()
            if (prior <= written.keys()
                    and set(self._cells.list_clusters(principal_id, collection_id)) <= groups.keys()):
                self._seal(principal_id, collection_id, COLLECTION_MARKER,
                           [{"complete": True}], rkey)
                marked = saw_all = True

        for artifact_id, clusters in written.items():
            record_id = self._record_id(artifact_id, rkey)
            rows = self._open(principal_id, collection_id, record_id, rkey)
            row = rows[0] if rows and rows[0].get("artifact_id") == artifact_id else None
            if row is not None:
                complete = bool(row.get("complete")) or saw_all
                clusters = clusters | set(row.get("clusters") or ())
            else:
                complete = marked
            self._write_record(principal_id, collection_id, artifact_id, clusters, rkey,
                               complete=complete)

    # ------------------------------------------------------------------
    # Inspection helpers (mainly for tests / admin)
    # ------------------------------------------------------------------

    def cells_for(self, principal_id: str) -> List[str]:
        """Return ``collection_id`` strings for each cell stored under
        ``principal_id``. Useful for tests + admin reports."""
        return self._cells.list_cells(principal_id)

    def chunks_in_cell(
        self, principal_id: str, collection_id: str, cluster_id: str = "",
        request: KeyRequest = None,  # type: ignore[assignment]
    ) -> List[dict]:
        """Decrypt a single (owner, collection, cluster) cell and return its
        chunk records. Convenience for tests + admin tooling; production callers
        go through :class:`MantleQueryEngine`.
        """
        blob = self._cells.get(principal_id, collection_id, cluster_id)
        if blob is None:
            return []
        return open_cell(self._oracle, principal_id, collection_id, cluster_id, request, blob)

    def collection_chunks(
        self, principal_id: str, collection_id: str,
        request: KeyRequest,
    ) -> List[dict]:
        """Decrypt every cell of a collection (all routing anchors) and return
        the union of chunk records. An artifact's chunks may span several anchor
        cells, so this is the way to read a whole collection. Admin / test
        convenience; production reads go through :class:`MantleQueryEngine`.
        """
        out: List[dict] = []
        for cluster_id in self._cells.list_clusters(principal_id, collection_id):
            out.extend(
                self.chunks_in_cell(principal_id, collection_id, cluster_id, request)
            )
        return out
