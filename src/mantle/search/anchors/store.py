"""Live AnchorSet store — load from the artifact-backed repo + process cache.

The AnchorSet is a **collection of anchor artifacts** (see :mod:`.repo`). This
module is the process-level cache around it:

- :func:`require_live_anchorset` — mandatory accessor for the index/query path; returns the
  seeded set or raises.

A node serves one AnchorSet per embedding space, keyed by the set's ``model_id`` (the
``space_id`` a writer or a reader names). The first set lives in the `agience-anchorset`
collection; each further one in a collection of its own, listed in the ``search.anchorset.spaces``
setting, up to ``MANTLE_MAX_SPACES`` (default 2: the old and the new space of a re-embed). A call
that names no space reads the default one: ``MANTLE_DEFAULT_SPACE`` when it names a served space,
else the first set. Cluster ids derive from each anchor's model, so two spaces never share a cell,
a cell key or a region.

The AnchorSet is loaded by a direct, non-authorizing read (canonical plan §1:
public geometry — no cell keys, no light-cone, no ledger).

**This module loads; it never derives.** A node that has not been seeded holds no AnchorSet,
and there is no code path here or anywhere else in Mantle that would give it one:
:func:`get_live_anchorset` answers ``None`` and :func:`require_live_anchorset` raises. That is
the semantic arm off — writes index lexically, recall answers lexically — until a client loads
a set with ``mantle-anchors load anchors.json``.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import Dict, List, Optional

from .anchorset import AnchorSet, AnchorSetCorrupt, anchorset_fingerprint
from .repo import AnchorRepo

logger = logging.getLogger(__name__)

#: Where the geometry this store's cells were written under is recorded. One row, one JSON
#: object — the same `platform_settings` surface `search.reindex.completed_at` uses, for the same
#: reason: it is a small durable fact about this deployment, not content.
_GEOMETRY_KEY = "search.anchorset.indexed_geometry"
_GEOMETRY_CATEGORY = "search"
#: The spaces served beyond the first set, as a JSON list of space ids; and the spaces dropped.
_SPACES_KEY = "search.anchorset.spaces"
_DROPPED_KEY = "search.anchorset.dropped"
#: The space a call that names none reads, when it names a served space.
DEFAULT_SPACE_ENV = "MANTLE_DEFAULT_SPACE"
#: How many spaces a node serves at once. Each one costs a full set of cells.
MAX_SPACES_ENV = "MANTLE_MAX_SPACES"
DEFAULT_MAX_SPACES = 2


class SpaceNotServed(RuntimeError):
    """A space this node holds no AnchorSet for, while it holds one for another."""


class TooManySpaces(RuntimeError):
    """Loading one more space would pass ``MANTLE_MAX_SPACES``."""


class AnchorSetDiverged(RuntimeError):
    """The live AnchorSet is not the coordinate system this store's cells were written under.

    Raised only when the two cannot be reconciled at all — a different model space or a
    different width. See :func:`_gate_geometry` for why growth within one space warns instead.
    """


class AnchorSetNotProvisioned(RuntimeError):
    """The AnchorSet is absent and cannot be manufactured locally.

    Lives here rather than beside the seed corpus because this is where the failure happens:
    the routed path asked for the set and there is none.

    This is the state of a node nobody has provisioned, so it is the FIRST state, not a rare
    one. It is not a fault in the caller and retrying cannot clear it: only an operator
    loading anchor artifacts can. The whole semantic arm is behind it — indexing skips the
    vector arm, and recall answers lexical-only — so callers that can survive without the arm
    (`ingest.pipeline_unified`, `init_search.reindex_all_artifacts`) catch this by name, log
    once, and continue.
    """


_lock = threading.RLock()
_sets: Dict[str, AnchorSet] = {}              # space_id -> its AnchorSet
_first_space: Optional[str] = None            # the space of the set in the first collection
_loaded = False
_repo_override: Optional[AnchorRepo] = None   # tests inject an InMemoryAnchorRepo: the first set
_space_repos: Dict[str, AnchorRepo] = {}      # tests: each further space's in-memory repo
_test_spaces: Dict[str, list] = {"served": [], "dropped": []}   # tests: the two settings
_fingerprints: Dict[str, str] = {}            # space_id -> fingerprint (computed once per load)
_warned_geometry: Optional[Dict[str, str]] = None   # space_id -> fingerprint already warned about


def _db_call(fn):
    """Run ``fn(db)`` on a store handle, closing the handle after."""
    from mantle.services.dependencies import get_store_db
    db_gen = get_store_db()
    db = next(db_gen)
    try:
        return fn(db)
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass


def _read_list(key: str) -> List[str]:
    if _repo_override is not None:
        return list(_test_spaces["served" if key == _SPACES_KEY else "dropped"])
    try:
        from mantle.db import identity_backend as identity_store
        row = _db_call(lambda db: identity_store.get_platform_setting(db, key))
        value = json.loads((row or {}).get("value") or "[]")
    except Exception:
        return []
    return [str(v) for v in value] if isinstance(value, list) else []


def _write_list(key: str, values: List[str]) -> None:
    values = sorted(set(values))
    if _repo_override is not None:
        _test_spaces["served" if key == _SPACES_KEY else "dropped"] = values
        return
    from mantle.db import identity_backend as identity_store
    _db_call(lambda db: identity_store.set_platform_setting(
        db, key=key, value=json.dumps(values), category=_GEOMETRY_CATEGORY))


def max_spaces() -> int:
    try:
        return max(1, int(os.environ.get(MAX_SPACES_ENV) or DEFAULT_MAX_SPACES))
    except ValueError:
        return DEFAULT_MAX_SPACES


def get_anchor_repo(space_id: Optional[str] = None) -> AnchorRepo:
    """The :class:`AnchorRepo` for one space's set — an injected one (tests) or the
    lattice-backed repo over the current request DB handle. ``None`` is the first set's."""
    if _repo_override is not None:
        if space_id is None:
            return _repo_override
        from .repo import InMemoryAnchorRepo
        return _space_repos.setdefault(space_id, InMemoryAnchorRepo())
    from mantle.services.dependencies import get_store_db
    from .repo import StoreAnchorRepo
    return StoreAnchorRepo(next(get_store_db()), space_id)


def set_anchor_repo(repo: Optional[AnchorRepo]) -> None:
    """Inject the AnchorRepo (tests). Pass ``None`` to restore the default
    (the lattice) repo. Resets the AnchorSet-derived caches."""
    global _repo_override
    with _lock:
        _repo_override = repo
        _space_repos.clear()
        _test_spaces["served"], _test_spaces["dropped"] = [], []
    reset_anchorset()


def _load() -> None:
    """Read every served space's set into the cache, once."""
    global _loaded, _first_space
    if _loaded:
        return
    with _lock:
        if _loaded:
            return
        sets: Dict[str, AnchorSet] = {}
        dropped = set(_read_list(_DROPPED_KEY))
        try:
            first = get_anchor_repo().load()
        except AnchorSetCorrupt:
            # NOT swallowed into `None`. `None` means "nobody provisioned this node", and
            # `require_live_anchorset` says so at length — which is the wrong answer, and an
            # actively misleading one, for a node somebody DID provision, incorrectly. A set
            # whose ids do not follow from its contents has no reading under which the semantic
            # arm is safe to run, and one command fixes it.
            raise
        except Exception:
            logger.warning("Failed to load AnchorSet from repo", exc_info=True)
            first = None
        _first_space = first.model_id if first is not None and len(first) else None
        if _first_space and _first_space not in dropped:
            sets[_first_space] = first
        for space in _read_list(_SPACES_KEY):
            if space in sets or space in dropped:
                continue
            try:
                aset = get_anchor_repo(space).load()
            except AnchorSetCorrupt:
                raise
            except Exception:
                logger.warning("Failed to load the AnchorSet of space %s", space, exc_info=True)
                aset = None
            if aset is not None and len(aset):
                sets[space] = aset
        for space, aset in sets.items():
            logger.info("Loaded live AnchorSet: %d anchors (%s)", len(aset), space)
        _sets.clear()
        _sets.update(sets)
        _loaded = True


def default_space() -> Optional[str]:
    """The space a call that names none reads, or ``None`` when no set is served."""
    _load()
    want = (os.environ.get(DEFAULT_SPACE_ENV) or "").strip()
    if want and want in _sets:
        return want
    if _first_space in _sets:
        return _first_space
    return sorted(_sets)[0] if _sets else None


def live_spaces() -> List[str]:
    """Every space this node serves, the default first."""
    _load()
    first = default_space()
    return ([first] if first else []) + sorted(s for s in _sets if s != first)


def get_live_anchorset(space_id: Optional[str] = None) -> Optional[AnchorSet]:
    """The live AnchorSet of ``space_id`` (the default space when ``None``), loading once.

    Read-only accessor for inspection. Returns ``None`` until a set is seeded, and for a space
    this node does not serve. Index and query callers MUST use :func:`require_live_anchorset`
    instead — the routed path needs the set to exist and never has a flat fallback.
    """
    _load()
    space = space_id if space_id is not None else default_space()
    return _sets.get(space) if space is not None else None


def save_live_anchorset(anchorset: AnchorSet, *, progress=None) -> None:
    """Persist every anchor of ``anchorset`` as its space's set, then refresh the cache.

    The whole-set path, and the only one: a set arrives whole, from a file the client authored.
    A set in the first collection's space (or the first set of all) goes there; a set in any
    other space goes to that space's own collection, and adds the space to those served, up to
    ``MANTLE_MAX_SPACES``.
    """
    _load()
    space = anchorset.model_id
    kw = {"progress": progress} if progress is not None else {}
    if _first_space is None or space == _first_space:
        get_anchor_repo().bulk_add(anchorset.anchors, **kw)
    else:
        served = _read_list(_SPACES_KEY)
        if space not in _sets and len(_sets) >= max_spaces():
            raise TooManySpaces(
                f"this node serves {len(_sets)} embedding spaces ({', '.join(live_spaces())}), "
                f"the most {MAX_SPACES_ENV} allows, so {space!r} is not added. Drop a space "
                f"(`mantle-anchors drop SPACE`) or "
                f"raise {MAX_SPACES_ENV}.")
        get_anchor_repo(space).bulk_add(anchorset.anchors, **kw)
        if space not in served:
            _write_list(_SPACES_KEY, served + [space])
    dropped = _read_list(_DROPPED_KEY)
    if space in dropped:
        _write_list(_DROPPED_KEY, [d for d in dropped if d != space])
    reset_anchorset()
    logger.info("Saved live AnchorSet: %d anchors (%s)", len(anchorset), space)


def drop_space(space_id: str) -> AnchorSet:
    """Stop serving ``space_id``: its set is no longer loaded and its geometry row goes. Returns
    the set that was dropped, whose anchor ids are the clusters of its cells. Refused for the
    default space, which a node always serves while it serves any."""
    _load()
    aset = _sets.get(space_id)
    if aset is None:
        raise SpaceNotServed(f"this node serves no space {space_id!r}; it serves "
                             f"{', '.join(live_spaces()) or 'none'}")
    if space_id == default_space():
        raise ValueError(
            f"{space_id!r} is the default space, so it is not dropped. Set "
            f"{DEFAULT_SPACE_ENV} to another served space first.")
    _write_list(_DROPPED_KEY, _read_list(_DROPPED_KEY) + [space_id])
    _write_list(_SPACES_KEY, [x for x in _read_list(_SPACES_KEY) if x != space_id])
    _forget_geometry(space_id)
    reset_anchorset()
    return aset


# ── the fingerprint gate ────────────────────────────────────────────────────────────────────────
#
# An anchor id is a cluster id, so the AnchorSet is not a parameter of the index — it is the
# address space the index is written in. Swap the set under an indexed store and every failure
# mode is silent: queries route to regions the writer never produced, cells miss, recall returns
# nothing, and every call still answers 200. These three functions are the check that says so.

def live_fingerprint(space_id: Optional[str] = None) -> Optional[str]:
    """:func:`anchorset_fingerprint` of the live set — computed once per load, ``None`` if none.

    Cached with the set: it is a hash over every anchor id, so recomputing it per request would
    be a six-figure loop on the query path for a value that cannot change without a reload.
    """
    aset = get_live_anchorset(space_id)
    if aset is None or len(aset) == 0:
        return None
    space = aset.model_id
    if space not in _fingerprints:
        with _lock:
            if space not in _fingerprints:
                _fingerprints[space] = anchorset_fingerprint(aset)
    return _fingerprints[space]


def _geometry_key(space_id: Optional[str]) -> str:
    """The first set's space keeps the one row it always had; each further space has its own."""
    if space_id is None or space_id == _first_space:
        return _GEOMETRY_KEY
    return "%s:%s" % (_GEOMETRY_KEY, space_id)


def _forget_geometry(space_id: str) -> None:
    try:
        from mantle.db import identity_backend as identity_store
        _db_call(lambda db: identity_store.set_platform_setting(
            db, key=_geometry_key(space_id), value="", category=_GEOMETRY_CATEGORY))
    except Exception:
        logger.warning("Could not clear the geometry row of space %s", space_id, exc_info=True)


def indexed_geometry(space_id: Optional[str] = None) -> Optional[dict]:
    """The geometry this store's cells were written under, or ``None`` if nothing was recorded.

    Read from the store, not from :mod:`platform_settings_service`'s process cache. The record is
    a fact about the cells in *this* store, and a cache is a claim about whichever store filled
    it — believing one store's cache about another store's cells is the same species of mistake
    this gate exists to catch.
    """
    try:
        from mantle.db import identity_backend as identity_store
        from mantle.services.dependencies import get_store_db
        db_gen = get_store_db()
        db = next(db_gen)
        try:
            row = identity_store.get_platform_setting(db, _geometry_key(space_id))
        finally:
            try:
                next(db_gen)
            except StopIteration:
                pass
    except Exception:
        return None
    raw = (row or {}).get("value")
    if not raw:
        return None
    try:
        rec = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


def _gate_geometry(aset: AnchorSet) -> None:
    """Compare the live AnchorSet against the geometry the cells were written under.

    REFUSE vs WARN. Changing the AnchorSet after indexing orphans every already-written cell, and
    there is no re-cell migration tool in the tree, so the temptation is to refuse any change. It
    is the wrong line: a client seeds a wider set than the one this node was indexed under, and a
    mesh peer syncing anchor artifacts in changes the set with no local operator action at all.
    Both change the fingerprint by construction. A hard refusal on any change would take the arm
    down for the cells that are still perfectly readable, converting stale coverage into no
    service.

    So the line is drawn where the old cells actually become unreachable rather than merely
    incomplete:

    same model_id and dim
        The vocabulary moved within one space. Every previously written cluster id is still a
        valid address, vectors still arrive in the same space, and what is lost is coverage of
        whatever the new anchors now attract. WARN, loudly, once, with both counts — the
        operator's move is a reindex, and they need to know it is owed, not to be locked out.

    a different model_id or dim
        The two sets do not name the same space. No cell written under the old one can be read
        under the new one, and no vector arriving now belongs to the geometry that wrote them.
        REFUSE — there is no partially-correct reading, and continuing writes a second private
        universe on top of the first.

    A store with nothing recorded is a store that has never indexed under any geometry, which is
    not a mismatch; :func:`record_indexed_geometry` claims it on the first cell write.
    """
    global _warned_geometry
    space = aset.model_id
    rec = indexed_geometry() if _geometry_key(space) == _GEOMETRY_KEY else indexed_geometry(space)
    if not rec:
        return
    fp = live_fingerprint(space)
    if fp is None or rec.get("fingerprint") == fp:
        return

    was_model, was_dim = rec.get("model_id"), rec.get("dim")
    if was_model != aset.model_id or int(was_dim or -1) != aset.dim:
        raise AnchorSetDiverged(
            f"this store's cells were written under AnchorSet {rec.get('fingerprint')} "
            f"(model {was_model!r}, dim {was_dim}, {rec.get('anchors')} anchors), and the live "
            f"set is {fp} (model {aset.model_id!r}, dim {aset.dim}, {len(aset)} anchors). Those "
            "are different spaces, so every existing cell is unreadable under the live geometry "
            "and every cell written now would be unreadable under the old — the semantic arm "
            "refuses rather than build a second private universe on top of the first. "
            "TO FIX: restore the AnchorSet this store was indexed under, or drop the cells and "
            "reindex against the new one. There is no in-place re-cell."
        )

    if (_warned_geometry or {}).get(space) != fp:
        with _lock:
            _warned_geometry = dict(_warned_geometry or {}, **{space: fp})
        logger.warning(
            "AnchorSet changed under an indexed store: cells were written under %s (%s anchors), "
            "the live set is %s (%d anchors), same model %s / dim %d. Already-written cells keep "
            "their cluster ids and stay readable, but nothing has been re-celled, so recall "
            "misses whatever the new anchors now attract. REINDEX to close the gap.",
            rec.get("fingerprint"), rec.get("anchors"), fp, len(aset), aset.model_id, aset.dim,
        )


def record_indexed_geometry(aset: AnchorSet) -> None:
    """Claim (or update) the geometry this store's cells are written under.

    Called from the cell-write path, never from a read: a query must not be able to make a store
    look like it was indexed under whatever set happens to be loaded. Cheap enough for that path —
    a cached fingerprint against one primary-key row read, and a write only when they differ.
    """
    space = aset.model_id
    fp = live_fingerprint(space)
    if fp is None:
        return
    key = _geometry_key(space)
    rec = indexed_geometry() if key == _GEOMETRY_KEY else indexed_geometry(space)
    if rec and rec.get("fingerprint") == fp:
        return
    payload = json.dumps({
        "fingerprint": fp,
        "model_id": aset.model_id,
        "dim": aset.dim,
        "anchors": len(aset),
    }, separators=(",", ":"))
    try:
        from mantle.db import identity_backend as identity_store
        from mantle.services.dependencies import get_store_db
        db_gen = get_store_db()
        db = next(db_gen)
        try:
            identity_store.set_platform_setting(
                db, key=key, value=payload, category=_GEOMETRY_CATEGORY,
            )
        finally:
            try:
                next(db_gen)
            except StopIteration:
                pass
    except Exception:
        # Loud, not fatal. Failing the write would take the arm down over a marker; staying
        # silent would leave the node permanently unable to notice its own geometry changing,
        # which is the failure this whole gate exists to remove. So it says so and indexes on.
        logger.warning(
            "Could not record the indexing geometry (%s): this node's cells are being written "
            "under AnchorSet %s and a later change to the set will not be detectable here.",
            _GEOMETRY_KEY, fp, exc_info=True,
        )
        return
    logger.info("Recorded indexing geometry: AnchorSet %s (%d anchors, model %s, dim %d)",
                fp, len(aset), aset.model_id, aset.dim)


def require_live_anchorset(space_id: Optional[str] = None) -> AnchorSet:
    """Return the live AnchorSet. Never returns ``None`` — the routed path is the only path.

    Reads the process cache, then the anchor repo. **Raises when the set is absent**: it cannot be
    manufactured here.

    On a node nobody has provisioned this raises every time, which is why the raise carries the
    operator's whole procedure rather than a name. Everything semantic sits on the other side of
    it: :mod:`mantle.search.mantle.indexer` (no cell is written) and
    :mod:`mantle.search.mantle.engine` (no cell is read).
    """
    aset = get_live_anchorset(space_id)
    if aset is not None and len(aset) > 0:
        _gate_geometry(aset)
        return aset
    with _lock:
        aset = get_live_anchorset(space_id)
        if aset is not None and len(aset) > 0:
            _gate_geometry(aset)
            return aset
        if space_id is not None and _sets:
            raise SpaceNotServed(
                f"this node serves no AnchorSet in space {space_id!r}; it serves "
                f"{', '.join(live_spaces())}. Send vectors in a served space, or load the set "
                f"for {space_id!r} (`mantle-anchors load anchors.json`) and reindex.")
        raise AnchorSetNotProvisioned(
            "No AnchorSet is present, so the semantic arm cannot run: artifact writes index "
            "lexically only and recall answers lexically only. This is the state of a node "
            "nobody has seeded yet, not a fault in this call — nothing here derives an "
            "AnchorSet and no later boot will. Anchors fitted to whatever corpus this node "
            "happens to hold would mint region ids no peer computes, so the index would look "
            "healthy and share with nobody; and anchors are vectors, which the no-models rule "
            "says this process never produces. "
            "TO FIX: seed the set your client authored with "
            "`mantle-anchors load anchors.json`, which "
            "preserves every anchor id and verifies each one against its own content. Do not "
            "post anchors through POST /artifacts: an anchor's id IS its cluster id and that "
            "path assigns a fresh uuid4, which routes this node into regions no peer computes "
            "while every call still answers 200. Read the current state with "
            "`mantle-anchors show`, and reindex afterwards "
            "so already-stored artifacts reach the vector cells. See README.md, "
            "'Semantic recall is inert until you seed an AnchorSet'."
        )


def reset_anchorset() -> None:
    """Drop the cached set and its fingerprint (admin reload / tests / after a set is loaded)."""
    global _loaded, _first_space
    with _lock:
        _sets.clear()
        _fingerprints.clear()
        _first_space = None
        _loaded = False
