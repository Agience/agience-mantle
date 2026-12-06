"""ERASURE — wipe everything attached to one higgs, and nothing else.

For a system whose whole ontology is grounding / grants / conscious observation (§13.11.7), being
able to remove your own portion is the same right as being able to add to it.

Two categories distinguish what erasure touches from what it leaves alone:

  * Grounded at you — you authored it, or it lives in your private collection. It is yours, and
    erasure removes it.
  * Reached by you — the commons you looked at. WordNet, Wikipedia, anything CC/OA. Observing a
    thing does not attach it to you, and deleting it would delete the training set.

Erasure is defined positively: it collects what is provably grounded at this person and removes
that. It never works by exclusion ("everything except the corpus"), because an exclusion list
misses whatever class nobody thought to name — that artifact would be destroyed silently.

`erase()` reports and changes nothing unless `apply=True` is passed explicitly. The inventory is
the product; the deletion is a separate decision made by a human who has read it.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Set

logger = logging.getLogger(__name__)


def _person_ids(store, person: str) -> Set[str]:
    """Every id this principal is known by — the raw claim AND its resolved person artifact.

    Both are needed: rows are stamped with the resolved uuid, while collections and grants are keyed
    on the raw principal string. Erasing on one alone leaves the other half attached."""
    ids = {str(person)}
    from mantle.system import runner_hooks     # author resolution lives here (mantle -> ember is a one-way street)
    try:
        ref = runner_hooks.author_ref(store, person)
    except Exception:
        ref = None
    if ref is not None:
        ids.add(str(ref))
    return {i for i in ids if i}


# The classes of thing a higgs is made of. Named explicitly so the inventory is readable — an
# erasure report that says "417 artifacts" tells its reader nothing about what they are losing.
CLASSES = (
    ("private", "artifacts in your private collection"),
    ("authored", "artifacts you authored"),
    ("conversation", "messages and conversations"),
    ("grants", "grants issued to you, by anyone"),
    ("collections", "collections you created, once nothing but what this erases is in them"),
    ("identity", "your person artifact itself"),
)

#
# This is the grounding question framed in §13.11.7: the operators are grounded at the foundation,
# the commons at ground zero, and only the observer's own work at the observer. So these are
# reported as `not_yours` rather than silently skipped — "I found these and they are not yours to
# erase" is a different and more useful statement than not mentioning them.
_REGISTRY_TYPES = ("operator+json", "vtype+json", "etype+json", "rung+json",
                   "content-type+json", "x-citation", "shard-done+json", "form-mesh+json")


def _is_registry(ct: str) -> bool:
    return any(ct.endswith(t) or ct == t for t in _REGISTRY_TYPES)


def attached(store, person: str, *, include_identity: bool = False) -> Dict[str, Any]:
    """INVENTORY — what is grounded at this higgs. Reads only; changes nothing.

    `include_identity` decides between a RESET (keep the person, drop everything they made) and a
    full erasure (the person goes too). They are genuinely different acts and the caller must say
    which, rather than one being a silent default.

    A grant is theirs when it is issued to them (`grantee_id`), whoever issued it. A container they
    created is theirs once all it holds is erased with it; one that holds anything else is reported
    under `refused` with why, as `scoped` refuses a container, and the erasure is not complete."""
    ids = _person_ids(store, person)   # author resolution lives in runner_hooks (mantle ↛ ember)
    private_ids = {"private.%s" % p for p in ids}
    found: Dict[str, List[str]] = {k: [] for k, _d in CLASSES}
    not_yours: List[str] = []
    unresolved: List[str] = []
    containers: List[str] = []
    homed: Dict[str, Set[str]] = {}
    scanned = 0

    conn = store.artifacts.db.read()
    import json
    for (doc,) in conn.execute("SELECT doc FROM vertex"):
        scanned += 1
        try:
            d = json.loads(doc)
        except Exception:
            continue
        aid = str(d.get("id") or "")
        ct = str(d.get("content_type") or "")
        coll = str(d.get("collection_id") or "")
        made_by = str(d.get("created_by") or "")
        if coll:
            homed.setdefault(coll, set()).add(str(d.get("root_id") or aid))

        if aid in ids:
            if include_identity and ct.endswith("person+json"):
                found["identity"].append(aid)
            continue
        if ct.endswith("grant+json") and str(d.get("grantee_id") or "") in ids:
            found["grants"].append(aid)
            continue
        if made_by in ids and _is_container(_type_of(d)):
            containers.append(aid)
            continue
        if coll in private_ids:
            found["private"].append(aid)
            continue
        if made_by in ids:
            if _is_registry(ct):
                not_yours.append(aid)          # the ontology: grounded at the foundation
                continue
            if d.get("cited_from") or str(coll).startswith("stage."):
                continue
            (found["conversation"] if "message" in ct or aid.startswith("convo.")
             else found["authored"]).append(aid)
    found["collections"], refused = _empty_after(store, containers, homed,
                                                 {a for v in found.values() for a in v})
    return {"person": person, "ids": sorted(ids), "scanned": scanned,
            "found": found,
            "counts": {k: len(v) for k, v in found.items()},
            "total": sum(len(v) for v in found.values()),
            "not_yours": not_yours,
            "refused": refused,
            "unresolved": unresolved}


def _empty_after(store, containers: List[str], homed: Dict[str, Set[str]],
                 taken: Set[str]) -> Any:
    """``(erasable, refused)`` of `containers`: those holding nothing but what `taken` names (or a
    container erasable before it), in an order that erases each after what it holds; and the rest,
    each with why. A member is an edge's (`iter_collection_artifacts`) or a row homed there."""
    from mantle.db.lattice_api import iter_collection_artifacts
    left: Dict[str, Set[str]] = {}
    for cid in containers:
        members = set(homed.get(cid, ()))
        try:
            members |= {str(m.get("root_id") or m.get("id") or "")
                        for m in iter_collection_artifacts(store, cid, include_archived=True,
                                                           decrypt=False)}
        except Exception:
            logger.debug("erasure: the members of %s could not be read", cid, exc_info=True)
            members.add("?")
        left[cid] = {m for m in members if m and m != cid}
    taken, order = set(taken), []
    while True:
        ready = [c for c in containers if c not in order and left[c] <= taken]
        if not ready:
            break
        order += ready
        taken |= set(ready)
    refused = [{"id": c, "reason": "a container that holds %d artifacts this does not erase: "
                                   "DELETE /artifacts/%s erases it and decides about what it holds"
                                   % (len(left[c] - taken), c)}
               for c in containers if c not in order]
    return order, refused


def _container_of(store, aid: str) -> str:
    """The collection an artifact is in, read BEFORE it is erased.

    Only the container is taken, and only so the event can be addressed. An event addressed to
    the artifact's own id reaches nobody watching the collection it lived in, which is precisely
    the subscriber that still holds state keyed on it."""
    try:
        return str((store.artifacts.get_artifact(aid) or {}).get("collection_id") or "")
    except Exception:
        return ""


def _announce_erased(aid: str, container_id: str) -> None:
    """Tell the change feed one artifact is gone.

    **The event carries an id and a delete verb and nothing else.** No field is read off the
    erased doc — not a title, not a content type, not an author. An erasure that announced what
    it erased would put the erased data on a feed every wildcard subscriber can read, and the
    announcement would outlive the thing it was announcing in every subscriber's log. What a
    subscriber needs in order to comply is exactly the id it must drop.

    Best-effort, like every emit on a write path: a feed that cannot be written to must never
    stop an erasure from completing. The deletion is the right being exercised; the event is
    only how derived state learns to follow.
    """
    try:
        from mantle.db.doc_boundary import DELETED, emit_artifact_change
        emit_artifact_change({"id": aid, "collection_id": container_id}, DELETED)
    except Exception:
        logger.debug("erasure event emit failed for %s", aid, exc_info=True)


def erase(store, person: str, *, apply: bool = False,
          include_identity: bool = False) -> Dict[str, Any]:
    """Remove everything grounded at this higgs. **DRY RUN unless `apply=True`.**

    Returns the inventory plus what was actually removed, so the report is the same shape either
    way and a caller can diff a dry run against the real one.

    Each removal is announced on the change feed, after the delete succeeds — a subscriber
    holding derived state keyed on these ids is the one place erased data can survive the
    erasure, so it is the one deletion where being told matters most. A row that failed to
    delete is not announced: an event for an artifact still present is a subscriber dropping
    state the store still has."""
    inv = attached(store, person, include_identity=include_identity)
    if not apply:
        inv["applied"] = False
        return inv
    out = _apply(store, inv)
    out["complete"] = out["complete"] and not out["refused"]   # a container of theirs is left
    return out


def _apply(store, inv: Dict[str, Any]) -> Dict[str, Any]:
    """Erase every id the inventory found, and report it in the inventory's own shape."""
    from mantle.services import artifact_erasure

    removed, failed = [], []
    erased = artifact_erasure.empty_counts()
    for _cls, ids in inv["found"].items():
        for aid in ids:
            container = _container_of(store, aid)
            try:
                # The same per-artifact erase every delete runs: the row, every earlier version,
                # the content blobs no other row names, the edges and the index entries. An id an
                # earlier erase in this loop already took (a version of a lineage erased through
                # its head) is gone, and counts as removed.
                artifact_erasure.add_counts(erased, artifact_erasure.erase_artifact(
                    store, aid, collection_id=container or None, settle=False))
                if store.artifacts.get_artifact(aid) is not None:
                    raise RuntimeError("still present after the erase")
                removed.append(aid)
                _announce_erased(aid, container)
            except Exception as e:
                failed.append("%s: %s" % (aid, type(e).__name__))
    artifact_erasure.settle_store(store)
    inv["applied"] = True
    inv["removed"] = len(removed)
    inv["failed"] = failed
    inv["destroyed"] = erased["destroyed"]
    inv["kept"] = erased["kept"]
    # A partial erasure that is reported is recoverable; one reported as complete is not.
    inv["complete"] = not failed and len(removed) == inv["total"]
    return inv


#: Content types that hold other artifacts. A scoped erasure leaves them: erasing a container
#: alone would leave what it holds behind with no home, and `DELETE /artifacts/{id}` (with
#: `cascade`) is the act that decides what happens to its members.
_CONTAINER_TYPES = ("collection+json", "workspace+json")


def _is_container(ct: str) -> bool:
    return any(ct.endswith(t) for t in _CONTAINER_TYPES)


def _type_of(doc: Dict[str, Any]) -> str:
    """A row's content type, from its context (kept in the open) or the row, without parameters."""
    import json
    ctx = doc.get("context")
    if isinstance(ctx, str):
        try:
            ctx = json.loads(ctx)
        except ValueError:
            ctx = {}
    ct = (ctx.get("content_type") if isinstance(ctx, dict) else None) or doc.get("content_type")
    return str(ct or "").split(";", 1)[0].strip().lower()


def scoped(store, *, artifact_id: str | None = None, collection_id: str | None = None,
           content_type: str | None = None) -> Dict[str, Any]:
    """The inventory of a scoped erasure: one artifact, or every artifact of one content type
    homed in one collection. Changes nothing.

    In a collection, only the members homed there are taken: a member linked in from another
    collection is that collection's, and is reported under `refused` with why. So is a container,
    whose members a delete decides about. Archived members are taken with the live ones, since an
    erasure that left the earlier copies would not be one."""
    if bool(artifact_id) == bool(collection_id or content_type) or (
            not artifact_id and not (collection_id and content_type)):
        raise ValueError("name one artifact_id, or a collection_id with a content_type")
    refused: List[Dict[str, str]] = []
    found: List[str] = []
    if artifact_id:
        doc = store.artifacts.get_artifact(artifact_id)
        candidates = [(doc, True)] if doc else []
    else:
        from mantle.db.lattice_api import iter_collection_artifacts
        wanted = str(content_type).split(";", 1)[0].strip().lower()
        candidates = [(d, bool(d.get("origin", True)))
                      for d in iter_collection_artifacts(store, collection_id,
                                                         include_archived=True, decrypt=False)
                      if _type_of(d) == wanted]
    for doc, homed in candidates:
        aid = str(doc.get("id") or "")
        if not aid:
            continue
        if _is_container(_type_of(doc)):
            refused.append({"id": aid, "reason": "a container: DELETE /artifacts/%s erases it "
                                                 "and decides about what it holds" % aid})
        elif not homed:
            refused.append({"id": aid, "reason": "linked in from another collection"})
        else:
            found.append(aid)
    scope = ({"artifact_id": artifact_id} if artifact_id
             else {"collection_id": collection_id, "content_type": content_type})
    return {"scope": scope, "found": {"scoped": found}, "total": len(found), "refused": refused}


def erase_scoped(store, *, apply: bool = False, artifact_id: str | None = None,
                 collection_id: str | None = None,
                 content_type: str | None = None) -> Dict[str, Any]:
    """Erase what `scoped` finds. **DRY RUN unless `apply=True`**, in the same report shape either
    way, through the same per-artifact erase as `erase` and `DELETE /artifacts/{id}`."""
    inv = scoped(store, artifact_id=artifact_id, collection_id=collection_id,
                 content_type=content_type)
    if not apply:
        inv["applied"] = False
        return inv
    return _apply(store, inv)


__all__ = ["CLASSES", "attached", "erase", "erase_scoped", "scoped"]
