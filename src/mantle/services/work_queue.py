"""A collection as a work queue: claim its top item under a role, hold it by a lease, give it back.

An item is any artifact in the collection whose doc records a work-item `status`
(`entities/artifact.WORK_ITEM_FIELDS`), or whose type's workflow declares a `queue`, which makes
the type's own state field its status (`services.workflow`: its open state is pending, its held
state claimed, its done state done, and every move here writes that field); the store keeps its
`task` row in step with that status, so the queue is the store's own work pool scoped by
membership. Its role is its `operator`: the id of
a Role artifact. A caller may take an item when it may update the collection and holds a grant on
the collection, allowing update, whose `name` is that Role id. An item that names no role needs
only the update.

    claim(db, auth, collection_id)   the top pending item it may take (priority, then age, then
                                     id), now claimed by it under a lease; None when there is none
    claim_item(db, auth, collection_id, artifact_id)
                                     that one item, now claimed by it; 409 naming the holder when
                                     another won it
    renew(db, auth, artifact_id)     move its own lease forward
    release(db, auth, artifact_id)   give its own claim back to the queue
    settle(db, auth, artifact_id, outcome)
                                     finish its own claim: `done` (with its result), or `failed`
                                     (back to `pending`, retried after `retry_after_s`)
    sweep(db)                        return every lapsed lease to the queue, and write the
                                     workflow `stays` and `due` rules that have fallen due

**Who holds a claim.** The principal, the machine acting for it when there is one, and the runtime
the caller names (`runtime`, the `X-Agience-Runtime` header): each start of an agent's process names
itself, so a restarted process, or a second one on the same key, neither renews nor settles the
claims of another. A runtime name only splits the caller's own claims; it grants nothing.

Claim, release and lapse are versioned writes (`LatticeArtifactStore._move`): each moves the
item's version tag and announces `artifact.updated`. A lapse also announces `queue.lease_lapsed`
to the collection the item was claimed from, naming the item, the former holder and when the lease
ended. A renewal moves `claimed_at` in place and announces nothing.

**One winner per item, on the store that holds the collection.** The pick and the claim are one
transaction under the store's single writer (SQLite), so of any number of concurrent claimers
exactly one takes each item. Claims are not coordinated across nodes, and need not be: a
collection's queue is claimed where the collection is written.

A lease lasts `lease_seconds()` (the renew interval times the lease factor) from its last
renewal. `sweep` runs on every claim and on its own loop (`run_sweep_loop`), every renew interval.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set

from fastapi import HTTPException

from mantle.db import doc_boundary as _boundary
from mantle.db.vertex import PINNED_ORIGIN_PREFIX, lease_seconds, renew_seconds

logger = logging.getLogger(__name__)

#: The event that says a lease ran out and its item is back on the queue.
LEASE_LAPSED = "queue.lease_lapsed"

_INTERNAL = ("_origin", "_seq", "_rev", "_fp", "_type", "_leaf")


def _now() -> datetime:
    return datetime.now(timezone.utc)


#: A runtime's name for itself: letters, digits and `._:-`, at most 80 characters.
_RUNTIME = re.compile(r"[A-Za-z0-9._:-]{1,80}")

#: The outcomes a holder settles its claim with.
OUTCOMES = ("done", "failed")


def runtime_of(value: Optional[str]) -> str:
    """The runtime a caller names, checked; "" for none (or a route's own header default, when a
    route is called as a function). 400 for a name that is not one."""
    value = value.strip() if isinstance(value, str) else ""
    if value and not _RUNTIME.fullmatch(value):
        raise HTTPException(status_code=400,
                            detail="the runtime is letters, digits and ._:- (at most 80)")
    return value


def holder_of(auth: Any, runtime: str = "") -> str:
    """The id a claim is held under: the principal, the machine acting for it when there is one,
    so two agents acting for one person hold their claims apart, and the runtime the caller names,
    so two starts on one key hold theirs apart too."""
    principal = str(getattr(auth, "principal_id", None) or getattr(auth, "user_id", None) or "")
    actor = getattr(auth, "actor", None)
    held = "%s via %s" % (principal, actor) if actor else principal
    return "%s #%s" % (held, runtime) if runtime else held


def roles_held(db: Any, auth: Any, collection_id: str) -> Set[str]:
    """The names of the grants `auth` holds on `collection_id` itself that allow update.

    A grant key's grants were resolved at authentication; anyone else's are the diamond resolver's,
    and a user who does not reach the collection for update in its cone (a deny on it or above it)
    holds no role. A grant's name is read from its own row, for the few grants on the collection."""
    from mantle.db import lattice_api
    from mantle.entities.grant import grant_is_allow, grant_is_deny, mask_of
    if getattr(auth, "principal_type", None) == "grant_key":
        grants = [g for g in (getattr(auth, "grants", None) or [])
                  if getattr(g, "resource_id", None) == collection_id]
        if any(grant_is_deny(g) and getattr(g, "can_update", False) for g in grants):
            return set()
        return {str(g.name) for g in grants
                if grant_is_allow(g) and getattr(g, "can_update", False) and getattr(g, "name", None)}
    user = getattr(auth, "user_id", None)
    if not user:
        return set()
    from mantle.search.mantle.lightcone import LightConeResolver
    resolver = LightConeResolver(db)
    if str(collection_id) not in resolver.visible_of(str(user), [str(collection_id)], "update"):
        return set()
    names = set()
    for g in resolver.grants_by_resource(str(user), "user").get(str(collection_id), ()):
        if not mask_of(g).allows("update"):
            continue
        row = lattice_api.get_grant_by_id(db, g.id)
        if row is not None and getattr(row, "name", None):
            names.add(str(row.name))
    return names


def _is_member(db: Any, collection_id: str, artifact_id: str) -> bool:
    """Whether `artifact_id` is a member of `collection_id`: one indexed read of the edges between
    them, not the collection's member list."""
    from mantle.db import lattice_api
    return bool(lattice_api._edges_between(db, str(collection_id), str(artifact_id)))


def _lease(doc: Dict[str, Any]) -> Dict[str, Any]:
    began = doc.get("claimed_at")
    ends = None
    try:
        ends = (datetime.fromisoformat(str(began)) + timedelta(seconds=lease_seconds())).isoformat()
    except (TypeError, ValueError):
        pass
    return {"claimed_by": doc.get("claimed_by"), "claimed_at": began, "lease_ends": ends,
            "claimed_in": doc.get("claimed_in"), "renew_every_s": renew_seconds()}


def _view(doc: Dict[str, Any]) -> Dict[str, Any]:
    """The item as its claimer reads it: the entity's own fields, its content opened."""
    from mantle.db import lattice_api
    from mantle.entities.artifact import Artifact
    entity = lattice_api.from_lattice_doc(doc, Artifact, strict=False)
    return entity.to_dict() if entity is not None else {}


def _announce(db: Any, doc: Dict[str, Any]) -> None:
    """`artifact.updated` for a work-item transition, inside the write that made it."""
    if str(doc.get("_origin") or "").startswith(PINNED_ORIGIN_PREFIX):
        return                                  # a per-box pool row: no one subscribes to it
    view = {k: v for k, v in doc.items() if k not in _INTERNAL}
    _boundary.emit_artifact_change(view, _boundary.UPDATED, conn=getattr(db, "conn", None))


def _change(db: Any, write) -> Optional[Dict[str, Any]]:
    """Run `write` (a store transition returning the doc it wrote, or None) and announce what it
    wrote, in one transaction. A move into a state that closes runs that state's rules once it
    commits, as the same move by PATCH does (`workflow.after_move`)."""
    from mantle.services import workflow

    def run() -> Optional[Dict[str, Any]]:
        doc = write()
        if doc is not None:
            _announce(db, doc)
            workflow.after_move(db, doc, workflow.queue_move(doc))
        return doc

    conn = getattr(db, "conn", None)
    if conn is None or not hasattr(conn, "write"):
        return run()
    with conn.write():
        return run()


def _check(auth: Any, artifact_id: str, action: str, db: Any) -> None:
    from mantle.services.dependencies import check_access
    check_access(auth, artifact_id, action, db)


def _limits() -> Dict[str, Any]:
    """The per-holder limit a claim is held to: each item type's ``per_holder`` (`workflow.per_holder`),
    counted over the claims whose lease is still live."""
    from mantle.services import workflow
    since = (_now() - timedelta(seconds=lease_seconds())).isoformat()
    return {"limit_of": workflow.per_holder, "held_since": since}


def _too_many(e: Any) -> HTTPException:
    return HTTPException(status_code=409, detail={
        "reason": "you already hold %d item%s here, the most this queue gives one holder"
                  % (len(e.held), "" if len(e.held) == 1 else "s"),
        "held": e.held, "per_holder": e.limit})


def claim(db: Any, auth: Any, collection_id: str, runtime: str = "") -> Optional[Dict[str, Any]]:
    """Claim the top pending item of `collection_id` that `auth` may take.

    Returns `{"artifact": ..., "lease": ...}`, or None when there is no item it may take. Refused
    (404, as every denial is) unless `auth` may update the collection; nothing about its items is
    read before that. 409, naming the items held, when the caller (`holder_of`) already holds as
    many live leases in the collection as the item type's queue allows (`per_holder`)."""
    from mantle.db.vertex import HoldsTooMany
    _check(auth, collection_id, "update", db)
    sweep(db)
    operators: List[Optional[str]] = sorted(roles_held(db, auth, collection_id))
    operators.append(None)
    now = _now().isoformat()
    try:
        doc = _change(db, lambda: db.artifacts.claim_next(
            str(collection_id), worker_id=holder_of(auth, runtime), now_iso=now,
            operators=operators, fields={"claimed_in": collection_id}, **_limits()))
    except HoldsTooMany as e:
        raise _too_many(e) from None
    if doc is None:
        return None
    return {"artifact": _view(doc), "lease": _lease(doc)}


def claim_item(db: Any, auth: Any, collection_id: str, artifact_id: str,
               runtime: str = "") -> Dict[str, Any]:
    """Claim the one item `artifact_id` of `collection_id`, the item a caller was shown.

    Returns `{"artifact": ..., "lease": ...}` when this caller won it. Refused as `claim` is (404)
    unless `auth` may update the collection, and 404 when the item is not a work item of the
    collection. 409 when it may not be taken now, naming why: another holder won it (named, with
    its lease), it is not pending, it waits on its retry, or its role is not one the caller holds.
    Of concurrent claimers of one item exactly one wins. 409, naming the items held, when the
    caller already holds as many live leases in the collection as the queue allows, as `claim`."""
    from mantle.db.vertex import HoldsTooMany
    _check(auth, collection_id, "update", db)
    sweep(db)
    if not _is_member(db, collection_id, artifact_id):
        raise HTTPException(status_code=404, detail="Not found")
    operators: List[Optional[str]] = sorted(roles_held(db, auth, collection_id))
    operators.append(None)
    now = _now().isoformat()
    lost: Dict[str, Any] = {}

    def write() -> Optional[Dict[str, Any]]:
        doc, row = db.artifacts.claim_item(
            str(artifact_id), worker_id=holder_of(auth, runtime), now_iso=now,
            operators=operators, fields={"claimed_in": collection_id}, collection_id=str(collection_id), **_limits())
        if row is not None:
            lost.update(row)
        return doc

    try:
        doc = _change(db, write)
    except HoldsTooMany as e:
        raise _too_many(e) from None
    if doc is not None:
        return {"artifact": _view(doc), "lease": _lease(doc)}
    if not lost:
        raise HTTPException(status_code=404, detail="Not found")
    raise HTTPException(status_code=409, detail=_why_not(lost, operators, now))


def _why_not(row: Dict[str, Any], operators: List[Optional[str]], now: str) -> Dict[str, Any]:
    """Why an item was not won: its holder and lease when it is claimed, else what keeps it."""
    status = row.get("status")
    if status == "claimed":
        return {"reason": "claimed", "message": "another holder has claimed this item",
                **_lease(row)}
    if status != "pending":
        return {"reason": "not_pending", "message": "the item is %s, not pending" % status,
                "status": status}
    if row.get("next_retry_at") and str(row["next_retry_at"]) > now:
        return {"reason": "retry", "message": "the item waits on its retry",
                "next_retry_at": row["next_retry_at"]}
    if row.get("operator") not in operators:
        return {"reason": "role", "message": "the item's role is not one the caller holds here",
                "operator": row.get("operator")}
    return {"reason": "taken", "message": "the item could not be claimed"}


def _held(db: Any, auth: Any, artifact_id: str, runtime: str = "") -> Dict[str, Any]:
    """The item `auth` holds the claim on, or 409; 404 when it may not read it."""
    from mantle.db.vertex import task_status
    _check(auth, artifact_id, "read", db)
    doc = db.artifacts.get_artifact(artifact_id)
    if (not doc or task_status(doc) != "claimed"
            or doc.get("claimed_by") != holder_of(auth, runtime)):
        raise HTTPException(status_code=409, detail="this caller holds no claim on the artifact")
    return doc


def renew(db: Any, auth: Any, artifact_id: str, runtime: str = "") -> Dict[str, Any]:
    """Move the caller's lease on `artifact_id` forward; its lease as it now stands. 409 when the
    caller does not hold the claim (it lapsed, or was never its). Not versioned, not announced."""
    _held(db, auth, artifact_id, runtime)
    if not db.artifacts.renew_lease(artifact_id, now_iso=_now().isoformat(),
                                    worker_id=holder_of(auth, runtime)):
        raise HTTPException(status_code=409, detail="this caller holds no claim on the artifact")
    return {"artifact_id": artifact_id, "lease": _lease(db.artifacts.get_artifact(artifact_id))}


def release(db: Any, auth: Any, artifact_id: str, runtime: str = "") -> Dict[str, Any]:
    """Give the caller's claim on `artifact_id` back to the queue (`pending`); the item as
    written. 409 when the caller does not hold the claim."""
    _held(db, auth, artifact_id, runtime)
    holder = holder_of(auth, runtime)

    def write() -> Optional[Dict[str, Any]]:
        if not db.artifacts.settle(artifact_id, worker_id=holder, to_status="pending"):
            return None
        return db.artifacts.get_artifact(artifact_id)

    doc = _change(db, write)
    if doc is None:
        raise HTTPException(status_code=409, detail="this caller holds no claim on the artifact")
    return {"artifact": _view(doc)}


def settle(db: Any, auth: Any, artifact_id: str, outcome: str, *, result: Any = None,
           retry_after_s: Optional[float] = None, runtime: str = "") -> Dict[str, Any]:
    """Finish the caller's claim on `artifact_id`, inside its lease; the item as written.

    `done`: status `done`, `completed_at` now, the claim cleared, `result` kept on the item.
    `failed`: back to `pending` for the next claim, not before `retry_after_s` from now (at once
    when none), `result` kept as the item's `last_error`. Either moves the version tag and announces
    `artifact.updated`. Lapsed leases are swept first, so a holder whose lease ran out is refused
    (409) like any caller that does not hold the claim. 422 for another outcome, a negative
    retry, or `done` on a type whose workflow queue names no done state."""
    if outcome not in OUTCOMES:
        raise HTTPException(status_code=422, detail="outcome is one of: " + ", ".join(OUTCOMES))
    if retry_after_s is not None and (outcome != "failed" or retry_after_s < 0):
        raise HTTPException(status_code=422,
                            detail="retry_after_s is for a failed outcome, and not negative")
    sweep(db)
    doc = _held(db, auth, artifact_id, runtime)
    if outcome == "done":
        from mantle.services.workflow import queue_patch
        try:
            queue_patch(doc, {"status": "done"})
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
    holder, now = holder_of(auth, runtime), _now()
    if outcome == "done":
        to, fields = dict(to_status="done", completed_at=now.isoformat()), {"result": result}
    else:
        later = (now + timedelta(seconds=retry_after_s)).isoformat() if retry_after_s else None
        to, fields = dict(to_status="pending", next_retry_at=later), {"last_error": result}

    def write() -> Optional[Dict[str, Any]]:
        kept = {k: v for k, v in fields.items() if v is not None}
        if not db.artifacts.settle(artifact_id, worker_id=holder, fields=kept or None, **to):
            return None
        return db.artifacts.get_artifact(artifact_id)

    doc = _change(db, write)
    if doc is None:
        raise HTTPException(status_code=409, detail="this caller holds no claim on the artifact")
    return {"artifact": _view(doc)}


def sweep(db: Any, *, content_type: Optional[str] = None,
          lease_s: Optional[float] = None) -> List[Dict[str, Any]]:
    """Return every lapsed lease in the store to `pending` (`LatticeArtifactStore.sweep_lapsed`),
    announcing each: `artifact.updated` for the item, and `LEASE_LAPSED` to the collection it was
    claimed from (its home collection when the claim named none), carrying the item, the former
    holder and when the lease ended. Each announcement commits with its return. A sweep of every
    pool (no `content_type`) also runs the workflow `stays` and `due` rules that have fallen due
    (`workflow.sweep_stays`, `workflow.sweep_due`). Never raises."""
    from mantle.events import event_bus

    conn = getattr(db, "conn", None)

    def announce(doc: Dict[str, Any], rec: Dict[str, Any]) -> None:
        if str(doc.get("_origin") or "").startswith(PINNED_ORIGIN_PREFIX):
            return
        _announce(db, doc)
        where = rec.get("claimed_in") or doc.get("collection_id") or doc.get("id") or ""
        try:
            event_bus.emit_artifact_event_sync(
                str(where), LEASE_LAPSED,
                {"artifact": {"id": rec["id"], "content_type": rec.get("content_type")},
                 "claimed_by": rec.get("claimed_by"), "claimed_at": rec.get("claimed_at"),
                 "lease_ends": rec.get("lease_ends")},
                conn=conn)
        except Exception:
            logger.debug("lease-lapsed emit failed for %s", rec.get("id"), exc_info=True)

    if content_type is None:
        from mantle.services import workflow
        try:
            workflow.sweep_stays(db)
            workflow.sweep_due(db)
        except Exception:
            logger.warning("the workflow rule sweep could not run", exc_info=True)
    try:
        return db.artifacts.sweep_lapsed(lease_s=lease_s, content_type=content_type,
                                         announce=announce)
    except Exception:
        logger.warning("the lease sweep could not run", exc_info=True)
        return []


async def run_sweep_loop(interval_s: Optional[float] = None) -> None:
    """Run :func:`sweep` now and then every renew interval, and the core's workflow rules
    (`Core.fire_rules`) beside it, until cancelled."""
    import asyncio
    from mantle.services.dependencies import get_store_db

    def _once() -> None:
        gen = get_store_db()
        db = next(gen)
        try:
            lapsed = sweep(db)
            if lapsed:
                logger.info("returned %d lapsed claim(s) to their queues", len(lapsed))
        finally:
            gen.close()
        from mantle.core.router import open_core
        core = open_core()
        if core is not None:
            written = core.fire_rules()
            if any(written.values()):
                logger.info("workflow rules on the core: %s", written)

    while True:
        try:
            await asyncio.to_thread(_once)
        except Exception:
            logger.error("lease sweep pass failed", exc_info=True)
        await asyncio.sleep(interval_s if interval_s is not None else renew_seconds())


__all__ = ["LEASE_LAPSED", "OUTCOMES", "claim", "claim_item", "holder_of", "release", "renew", "roles_held",
           "run_sweep_loop", "runtime_of", "settle", "sweep"]
