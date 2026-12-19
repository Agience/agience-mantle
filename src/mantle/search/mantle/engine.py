"""MantleQueryEngine — encrypted IVF search over authorized cells.

The query-time inverse of :class:`MantleIndexer`:

    query_vec ─► nearest_clusters ─► oracle.derive_cell_key ─► cell_store.get
                                                                     │
                                  unpack_cell ◄────────────────────────┘
                                       │
                                ANN within decrypted vectors
                                       │
                                dedup by (artifact_id, chunk_id)
                                       │
                                       ▼
                                    scored hits

Composes:

- :class:`OracleService` — derives cell keys; refuses keys for
  revoked grants
- :func:`cell.unpack_cell` — decrypts + deserializes
- :mod:`clustering` — routes the query to its nearest clusters
- :class:`CellStore` + :class:`CentroidStore` — opaque storage

Cell cache: an in-memory dict with TTL (configurable, default 60s) keeps
recently-decrypted cells around so repeat queries don't pay the crypto
cost twice. Plaintext is held only for the cache window.

See `.dev/features/mantle-mvp.md` § Layer 2c.
"""

from __future__ import annotations

import enum
import hashlib
import logging
import threading
import time
from dataclasses import dataclass
from typing import AbstractSet, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import cell as cell_mod
from . import proximity
from .oracle import KeyRequest, OracleService
from .stores import CellStore

#: How many cells one search reads at once (`MantleQueryEngine._load_cells`). Each is a store read and a
#: decrypt; this bounds what one search asks of the store at a time.
CELL_LOAD_CONCURRENCY = 16

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Where the result set stops
# ---------------------------------------------------------------------------
#
# `entroptics_context.cut.select` reads the query-relative multi-head screen at the modes the
# Entroptics instrument resolves, and cuts at the largest relative gap. It is parameter-free —
# no fixed k, no MAD multiple, no significance level, no keep-fraction — and it is the
# project's stated position on result cuts, which is why the arm takes it rather than a
# noise-floor z-score somebody chose.
#
# It applies HERE and to nothing else, and the reason is the shape of its input rather than a
# preference. `select` reads `(item_embs, query_emb)`: it needs a vector per
# candidate. Only this arm has those. The blind-token narrowing holds a SET and a pair of
# integer counts per artifact — no vectors at all — so there is nothing there for a silhouette
# to read, and `router_accessor._by_coverage` consequently takes no cut: a coverage-ordered
# recall returns the whole narrowed set.
#
# The rank fusion this cut was once at risk of being pointed at is gone with BM25, and the
# hazard is worth keeping written down because it is what a future fusion would walk back into:
# an RRF score is `Σ 1/(k + rank)`, so the consecutive ratios of a single arm's list are
# `(k+r+1)/(k+r)` — monotonically decreasing, largest at the very first pair, always cutting
# after one item. Those gaps are manufactured by `k`, not measured from the data, so reading a
# silhouette off them measures the fusion constant. The cut reads a ranked list that has a
# spectrum. `MANTLE_SEARCH_CUT=beacon` names it, as operators have set it.
CUT_BEACON = "beacon"
CUT_NONE = "none"
VALID_CUTS = (CUT_BEACON, CUT_NONE)


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


class SystemicKeyFailure(RuntimeError):
    """Every readable cell failed GCM authentication — the key is wrong, not the data.

    Raised instead of returning an empty result set, because "no results" and "your
    entire corpus is unreadable because the master key is gone" MUST NOT be the
    same observable outcome. See the raise site in :meth:`MantleQueryEngine.search`.
    """


class _CellOutcome(enum.Enum):
    """What happened when a cell was fetched — the evidence the caller reasons over."""

    OK = "ok"                # decrypted and authenticated
    TAMPERED = "tampered"    # GCM auth failed: evidence about the key
    MALFORMED = "malformed"  # unparseable blob: a storage defect, says nothing about the key

@dataclass(frozen=True)
class MantleHit:
    """One decrypted, scored hit from the MANTLE query path.

    ``score`` is cosine similarity in [-1, 1]; higher is closer. Nothing fuses it with
    anything: this arm is the only ranker, so the number the accessor puts on a
    ``SearchHit`` for a cosine-ordered recall IS this one.
    """
    artifact_id: str
    chunk_id: int
    score: float
    principal_id: str
    collection_id: str
    #: ``(start, end)`` of the passage this chunk is, when its writer named one.
    passage: Optional[Tuple[int, int]] = None


# ---------------------------------------------------------------------------
# Cell cache
# ---------------------------------------------------------------------------

@dataclass
class _CacheEntry:
    chunks: List[dict]
    expires_at: float
    #: A digest of the sealed cell the chunks were opened from: an entry serves only the cell as
    #: it is still stored.
    sealed: bytes = b""


def sealed_digest(blob: bytes) -> bytes:
    """A short digest of a sealed cell, so a cached entry is checked against the cell as stored."""
    return hashlib.blake2b(blob, digest_size=16).digest()


#: The most cells held opened at once; past it the soonest to expire are dropped.
CELL_CACHE_MAX = 4096


class _CellCache:
    """Thread-safe TTL cache of opened cells, keyed by ``(principal_id, collection_id, cluster)``.

    It saves the key derivation and the decryption, never the store read: each entry carries a
    digest of the sealed cell it was opened from, and `get` serves it only while the cell as
    stored has that digest. A write that re-seals a cell, or an erase that removes it, is seen on
    the next search, from any worker, with no eviction call on the write path. An entry lives at
    most the TTL (60 s by default, the grant-check cache's), and `put` drops every expired entry
    and holds at most `max_entries`, so plaintext does not outlive the TTL in memory.
    """

    def __init__(self, ttl_seconds: int = 60, max_entries: Optional[int] = None) -> None:
        self._ttl = ttl_seconds
        self._max = max_entries or CELL_CACHE_MAX
        self._lock = threading.RLock()
        self._entries: dict[tuple[str, str, str], _CacheEntry] = {}

    def get(
        self, principal_id: str, collection_id: str, cluster_id: str = "",
        sealed: Optional[bytes] = None,
    ) -> Optional[List[dict]]:
        """The opened chunks, while the entry is live and, when ``sealed`` is given, was opened
        from the cell whose digest it is; None otherwise (and a stale entry is dropped)."""
        key = (principal_id, collection_id, cluster_id)
        now = time.time()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if entry.expires_at < now or (sealed is not None and entry.sealed != sealed):
                self._entries.pop(key, None)
                return None
            return entry.chunks

    def put(
        self,
        principal_id: str,
        collection_id: str,
        chunks: List[dict],
        cluster_id: str = "",
        sealed: bytes = b"",
    ) -> None:
        key = (principal_id, collection_id, cluster_id)
        now = time.time()
        with self._lock:
            for k in [k for k, e in self._entries.items() if e.expires_at < now]:
                del self._entries[k]
            self._entries[key] = _CacheEntry(chunks=chunks, expires_at=now + self._ttl, sealed=sealed)
            if len(self._entries) > self._max:
                for k in sorted(self._entries, key=lambda k: self._entries[k].expires_at)[
                        :len(self._entries) - self._max]:
                    del self._entries[k]

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def evict(self, principal_id: str, collection_id: str, cluster_id: str = "") -> None:
        key = (principal_id, collection_id, cluster_id)
        with self._lock:
            self._entries.pop(key, None)

    def evict_context(self, principal_id: str, collection_id: str) -> None:
        """Evict every cached cluster of one ``(owner, collection)``."""
        with self._lock:
            stale = [
                k for k in self._entries
                if k[0] == principal_id and k[1] == collection_id
            ]
            for k in stale:
                self._entries.pop(k, None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


# ---------------------------------------------------------------------------
# MantleQueryEngine
# ---------------------------------------------------------------------------

class MantleQueryEngine:
    """Encrypted anchor-routed ANN query path."""

    def __init__(
        self,
        oracle: OracleService,
        cell_store: Optional[CellStore] = None,
        *,
        cell_cache_ttl_s: int = 60,
        nprobe: int = 8,
        cut: Optional[str] = None,
    ) -> None:
        self._oracle = oracle
        self._cells = cell_store
        self._cache = _CellCache(ttl_seconds=cell_cache_ttl_s)
        self._nprobe = nprobe
        # How the result set STOPS. See `_beacon_cut`. `MANTLE_SEARCH_CUT=none` returns the
        # whole scored set uncut.
        import os as _os
        if cut is None:
            cut = (_os.getenv("MANTLE_SEARCH_CUT", CUT_BEACON) or CUT_BEACON).strip().lower()
        if cut not in VALID_CUTS:
            logger.error(
                "MANTLE_SEARCH_CUT=%r is not one of %s — using %r rather than guessing.",
                cut, ", ".join(VALID_CUTS), CUT_BEACON,
            )
            cut = CUT_BEACON
        self._cut = cut

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query_embedding: Sequence[float],
        authorized_contexts: Iterable[Tuple[str, str]],
        request: "KeyRequest",
        *,
        authorized_artifacts: Optional[AbstractSet[str]] = None,
        space_id: Optional[str] = None,
        cut: bool = True,
    ) -> List[MantleHit]:
        """Run a vector search over the union of authorized cells.

        ``cut`` False returns every scored hit, uncut: the caller named how many it wants (a recall
        that names its size or page), so the count is theirs, not the spectrum's.

        ``space_id`` is the query vector's embedding space; its AnchorSet routes the query, so
        only that space's cells are opened. ``None`` is the node's default space.

        ``authorized_contexts`` is an iterable of ``(principal_id, collection_id)``
        tuples — the result of :class:`LightConeResolver`.resolve() filtered
        through the artifact ownership graph.

        ``authorized_artifacts`` is the artifact-granular set from that same
        resolve(). A cell is the unit of ENCRYPTION, not of authorization: holding
        the key to a cell means every chunk inside it decrypts, including chunks
        belonging to artifacts the requester was never granted. Scoring every
        decrypted chunk therefore turns a grant on one artifact into recall over
        its whole collection. When supplied, chunks outside this set are dropped
        before scoring — a meet over the cell-level cut, never a widening of it.
        ``None`` leaves the engine at cell granularity, which is the engine-level default for
        callers and tests; the production recall path
        (:meth:`~.sse.router_accessor.MantleSseSearchAccessor.search`) always passes a concrete
        set, so the fail-closed decision lives in one place rather than being re-derived here.

        ``request`` is the required :class:`~search.mantle.oracle.KeyRequest`
        identifying the principal on whose behalf the search runs. It is passed
        down to every cell-key derivation, so the oracle re-verifies the grant for
        each context rather than trusting that ``authorized_contexts`` was built
        honestly. That redundancy is the point: the caller computing the context
        list and the custodian issuing the keys check the same grants
        independently.

        For each context, fetch the routed cells, decrypt, run cosine ANN, and
        merge results. Deduplicates by ``(artifact_id, chunk_id)`` — when a
        chunk appears in multiple authorized contexts, the highest score wins.

        Returns hits sorted by descending score. There is no count to ask for: every chunk of
        the cone-confined routed set is scored, and how many of them belong to the answer is read
        off that set's own spectrum by :meth:`_beacon_cut`, so a query with three belonging
        answers returns three, whatever the size of the set around them.

        Raises :class:`ValueError` when ``query_embedding`` is empty or
        when the cell store isn't wired up.
        """
        if self._cells is None:
            raise ValueError(
                "MantleQueryEngine requires cell_store"
            )

        q = np.asarray(query_embedding, dtype=np.float32)
        if q.ndim != 1 or q.size == 0:
            raise ValueError("query_embedding must be a non-empty 1-D vector")
        # Normalize once — ANN uses the same metric as clustering (cosine).
        norm = float(np.linalg.norm(q))
        if norm == 0:
            raise ValueError("query_embedding has zero norm")
        q = q / norm

        contexts = list(authorized_contexts)
        if not contexts:
            return []

        # Empty-but-present is "the light cone authorized nothing" and must not be
        # read as "unspecified" — only `None` means that. Short-circuiting here also
        # avoids decrypting cells whose every chunk would be discarded.
        if authorized_artifacts is not None and not authorized_artifacts:
            return []

        # Route the query to its nearest-anchor clusters (canonical plan §5.1):
        # decrypt only those cells per authorized context, not the whole union.
        #
        # The AnchorSet is mandatory and PROVISIONED — nothing derives one, here or on first
        # use — so on an unprovisioned node this line raises `AnchorSetNotProvisioned` on every
        # query. There is one path and no flat fallback: without anchors this arm reads nothing,
        # and `unified` catches the raise so recall still answers from the lexical arm alone.
        from mantle.search.anchors.routing import route_query
        from mantle.search.anchors.store import require_live_anchorset

        clusters = route_query(require_live_anchorset(space_id), q, nprobe=self._nprobe)

        # Best-score-wins dedup.
        best: dict[Tuple[str, int], MantleHit] = {}
        # The unit vector behind each surviving hit, kept only when the cut will read it.
        # A cell's decrypted chunks are already resident in `_CellCache` for the TTL window,
        # so this holds one float32 row per DEDUPED hit on top of plaintext already in memory.
        vectors: Optional[dict[Tuple[str, int], np.ndarray]] = (
            {} if self._cut == CUT_BEACON and cut else None
        )

        # Systemic-fault bookkeeping — see `_load_cell` and the check below.
        attempted = 0
        failed_auth = 0
        make_probe = proximity.probe_factory()

        cells = [(p, c, k) for p, c in contexts if p and c for k in clusters]
        for (principal_id, collection_id, _cluster), (chunks, outcome) in zip(
            cells, self._load_cells(cells, request)
        ):
            # Only OK and TAMPERED are evidence about the key; MALFORMED and
            # absent cells are excluded from BOTH sides of the ratio so a
            # storage defect can neither trigger nor mask a key fault.
            if outcome is _CellOutcome.OK:
                attempted += 1
            elif outcome is _CellOutcome.TAMPERED:
                attempted += 1
                failed_auth += 1
            if chunks:
                self._score_chunks(
                    q, chunks, principal_id, collection_id, best,
                    authorized_artifacts=authorized_artifacts,
                    vectors=vectors,
                    probe_factory=make_probe,
                )

        #
        # One tampered cell must not fail a whole query, because then anyone who can
        # corrupt a single cell can deny the entire corpus. So the two conditions are
        # separated by the only signal that actually distinguishes them — the ratio,
        # not the event:
        #
        #   some cells decrypt, some don't  → per-cell corruption. Degrade.
        #   every cell we could read fails  → the key itself is wrong. Systemic; raise.
        #
        # A per-cell attacker cannot reach the second branch without already having
        # corrupted every cell in every authorized context, at which point the
        # corpus is gone anyway and saying so is the correct behaviour.
        #
        if attempted and failed_auth == attempted:
            raise SystemicKeyFailure(
                f"all {attempted} readable cell(s) across {len(contexts)} authorized "
                f"context(s) failed GCM authentication — this is a key fault "
                f"(wrong/rotated/destroyed master key), not an empty corpus; "
                f"refusing to report 'no results'"
            )

        # Sort by score descending.
        hits = sorted(best.values(), key=lambda h: h.score, reverse=True)

        # No horizon: the cut reads the whole scored set and decides how much of it belongs.
        if self._cut == CUT_BEACON and vectors is not None:
            hits = self._beacon_cut(q, hits, vectors)
        return hits

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _load_cells(self, cells, request: "KeyRequest"):
        """`_load_cell` of each `(principal, collection, cluster)` in cells, yielded in their order. Two or
        more are read side by side, at most `CELL_LOAD_CONCURRENCY` at once, so a search over many cells
        costs about its slowest reads, not their sum; the caller scores each as it arrives, in the same
        order as one after another, so its hits are the same. A refusal is raised at its cell, as it
        would be read alone."""
        if len(cells) < 2:
            for cell in cells:
                yield self._load_cell(*cell, request)
            return
        import contextvars
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(CELL_LOAD_CONCURRENCY, len(cells))) as pool:
            done = [pool.submit(contextvars.copy_context().run, self._load_cell, *cell, request)
                    for cell in cells]
            try:
                for f in done:
                    yield f.result()
            finally:
                for f in done:
                    f.cancel()

    def _load_cell(
        self,
        principal_id: str,
        collection_id: str,
        cluster_id: str,
        request: "KeyRequest",
    ) -> Tuple[List[dict], "Optional[_CellOutcome]"]:
        """Cache-aware cell fetch. **Authorizes before it serves anything.**

        Returns ``(chunks, outcome)``. ``outcome`` is ``None`` when no decryption
        was attempted (cache hit, or the cell is simply absent — absence is not a
        failure and must not count toward the systemic-fault ratio), otherwise the
        :class:`_CellOutcome` of the attempt.

        A cell that fails GCM authentication degrades to a miss here — the DoS argument
        for that is sound — and the outcome is reported to the caller, which can see the
        difference between one bad cell and a wholesale key fault.
        """
        #
        # This cache holds decrypted chunks keyed by (principal, collection,
        # cluster) with no requester component, so serving a hit grants exactly what
        # handing over the cell key would. Authorization therefore runs before the
        # cache is read: checking the cache first would serve an unauthorized caller
        # another principal's plaintext for the TTL window, since the oracle would
        # never be invoked on a hit.
        #
        # This mirrors what the SSE arm does (`sse/query.py`: derive the key first,
        # then let the loaders read their caches) and what this oracle's own
        # master-key cache does (`oracle.__init__`: authorize on every call, cached
        # or not) — the same pattern applied consistently. `authorize()` runs the
        # identical check without paying for a derivation on every hit.
        self._oracle.authorize(principal_id, collection_id, request)

        # The sealed cell is read first: the cache serves an opened cell only while the cell as
        # stored is the one it was opened from, so a re-indexed or erased cell is never served
        # from memory.
        blob = self._cells.get(principal_id, collection_id, cluster_id)
        if blob is None:
            self._cache.evict(principal_id, collection_id, cluster_id)
            return [], None
        sealed = sealed_digest(blob)

        cached = self._cache.get(principal_id, collection_id, cluster_id, sealed=sealed)
        if cached is not None:
            # A hit opens no key, so it would otherwise be served on Mantle's own walk alone:
            # under threshold custody Origin's verdict is asked as a key open asks it.
            verdict = getattr(self._oracle, "verdict", None)
            if verdict is not None:
                verdict(principal_id, collection_id, request)
            return cached, None

        aad = cell_mod.cell_aad(collection_id, cluster_id)
        try:
            key = self._oracle.derive_cell_key(
                principal_id, collection_id, cluster_id, request
            )
            chunks = cell_mod.unpack_cell(blob, key, collection_id=aad)
        except cell_mod.CellTampered:
            logger.warning(
                "Cell (%s, %s, %s) failed GCM auth — skipping in search",
                principal_id, collection_id, cluster_id,
            )
            return [], _CellOutcome.TAMPERED
        except cell_mod.CellMalformed:
            logger.warning(
                "Cell (%s, %s, %s) is malformed — skipping in search",
                principal_id, collection_id, cluster_id,
            )
            # Malformed ≠ wrong key: a truncated/garbage blob is a storage defect and
            # says nothing about key custody, so it does not count toward the
            # systemic-key ratio. Only GCM auth failure is evidence about the key.
            return [], _CellOutcome.MALFORMED

        self._cache.put(principal_id, collection_id, chunks, cluster_id, sealed=sealed)
        return chunks, _CellOutcome.OK

    def _beacon_cut(
        self,
        query: np.ndarray,
        hits: List[MantleHit],
        vectors: dict[Tuple[str, int], np.ndarray],
    ) -> List[MantleHit]:
        """Where this result set stops, read off its own spectrum. See the module header.

        ``hits`` is every scored chunk of the cone-confined routed set, in score order. The
        set is already bounded twice before it gets here — by the light cone and by routing to
        the query's nearest cells — so it is the candidate pool :func:`entroptics_context.cut.select` reads,
        with no count cut into it first. Order is preserved — beacon decides membership, cosine
        decides rank.

        Degrades to the uncut scored set on anything unexpected. A cut is a refinement of an
        answer that already exists; failing to take one must not cost the answer.
        """
        if len(hits) <= 2:
            # Two candidates have no spectrum to read — `select` would keep both anyway, and
            # a cut that never had a reading must not look like one that did.
            return hits
        try:
            from entroptics_context.cut import select

            pool = np.stack([vectors[(h.artifact_id, h.chunk_id)] for h in hits])
            keep = select(pool, query)
            cut = [hits[i] for i in sorted(int(i) for i in keep)]
        except Exception:
            logger.warning(
                "MANTLE: the beacon cut could not be taken over %d candidates; returning the "
                "uncut scored set", len(hits), exc_info=True,
            )
            return hits
        return cut or hits

    def _score_chunks(
        self,
        query: np.ndarray,
        chunks: List[dict],
        principal_id: str,
        collection_id: str,
        best: dict[Tuple[str, int], MantleHit],
        *,
        authorized_artifacts: Optional[AbstractSet[str]] = None,
        vectors: Optional[dict[Tuple[str, int], np.ndarray]] = None,
        probe_factory: Optional["proximity.ProbeFactory"] = None,
    ) -> None:
        """Cosine-score every AUTHORIZED chunk in a cell against ``query``; update ``best``.

        ``query`` is already L2-normalized. The unit rows are handed to the proximity probe
        (:mod:`.proximity`: the instrument's ``SpectrumProbe`` when a host registers the ``optics``
        seam, else a full scan with the same contract), which returns every row's L2 distance
        from the query; the cosine is ``1 - d^2 / 2``. Best score wins on a duplicate key, and
        rows with a missing field, the wrong dimension or zero norm are skipped.
        ``probe_factory`` is the one :meth:`search` resolved for the whole query.

        ``authorized_artifacts`` narrows "every chunk in the cell" to "every chunk
        of an artifact this principal may read". The cell's contents are wider than
        the grant whenever the grant is artifact-scoped, so this is the point where
        decryptability stops standing in for authorization.

        ``vectors``, when supplied, collects the unit vector behind each surviving hit for
        :meth:`_beacon_cut`. It is filled here rather than re-derived later because these are
        the rows already normalized for the cosine — recomputing them would mean holding the
        decrypted chunks past the point the scorer needs them.
        """
        ids, vecs = self._admit(chunks, query.size, authorized_artifacts)
        if not vecs:
            return
        M = np.stack(vecs)                          # [n, dim]
        norms = np.linalg.norm(M, axis=1)          # [n]
        keep = norms > 0                            # drop zero-norm vectors (parity)
        if not keep.any():
            return
        # Distance is asked of the probe; on unit rows and a unit query, cos = 1 - d^2 / 2.
        unit = M[keep] / norms[keep, None]
        make = probe_factory if probe_factory is not None else proximity.probe_factory()
        probe = make(unit.astype(np.float64))
        q64 = np.asarray(query, dtype=np.float64)
        hits = probe.within(q64, proximity.covering_radius(unit, q64))
        kept_ids = [ids[i] for i in np.nonzero(keep)[0]]
        spans = {(c.get("artifact_id"), c.get("chunk_id")): (int(c["start"]), int(c["end"]))
                 for c in chunks if "start" in c and "end" in c}
        for hit in hits:
            row = int(hit.index)
            artifact_id, chunk_id = kept_ids[row]
            score = 1.0 - float(hit.distance) ** 2 / 2.0
            key = (artifact_id, chunk_id)
            existing = best.get(key)
            if existing is None or score > existing.score:
                best[key] = MantleHit(
                    artifact_id=artifact_id,
                    chunk_id=chunk_id,
                    score=score,
                    principal_id=principal_id,
                    collection_id=collection_id,
                    passage=spans.get(key),
                )
                if vectors is not None:
                    vectors[key] = unit[row]

    @staticmethod
    def _admit(
        chunks: List[dict],
        dim: int,
        authorized_artifacts: Optional[AbstractSet[str]],
    ) -> Tuple[List[Tuple[str, int]], List[np.ndarray]]:
        """The rows the scorer sees: each chunk with an id, an artifact in the caller's cone
        and a vector of the query's dimension, as ``((artifact_id, chunk_id), vector)``.
        Nothing outside what this returns is ever scored."""
        ids: List[Tuple[str, int]] = []
        vecs: List[np.ndarray] = []
        for chunk in chunks:
            embedding = chunk.get("embedding")
            artifact_id = chunk.get("artifact_id")
            chunk_id = chunk.get("chunk_id")
            if embedding is None or artifact_id is None or chunk_id is None:
                continue
            if authorized_artifacts is not None and artifact_id not in authorized_artifacts:
                continue
            try:
                vec = np.asarray(embedding, dtype=np.float32)
            except (TypeError, ValueError):
                continue
            if vec.ndim != 1 or vec.size != dim:
                # Mismatched dimensions — skip silently rather than fail the query.
                continue
            ids.append((artifact_id, chunk_id))
            vecs.append(vec)
        return ids, vecs

    # ------------------------------------------------------------------
    # Cache management
    # ------------------------------------------------------------------

    def evict_cache(
        self,
        principal_id: Optional[str] = None,
        collection_id: Optional[str] = None,
    ) -> None:
        """Drop cached cells. With no args, clears the whole cache;
        with both args, evicts that one entry."""
        if principal_id is None and collection_id is None:
            self._cache.clear()
        elif principal_id and collection_id:
            self._cache.evict_context(principal_id, collection_id)
        else:
            raise ValueError(
                "evict_cache: pass either no args (clear all) or both principal_id and collection_id"
            )


__all__ = ["MantleHit", "MantleQueryEngine"]
