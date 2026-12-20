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

    claim(db, auth, collection_id, where=None)
                                     the top pending item it may take (priority, then age, then
                                     id), whose context holds each field of `where` at its value,
                                     now claimed by it under a lease; None when there is none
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

**The order and the narrowing.** A type's workflow queue may name an `order` and a `filter`
(`services.workflow`): its items are taken by the order's field in their context, its values first
to last, and a claimer narrows its claim by the filter fields (`where`, for example the item's
role). Both are read from the item; neither grants anything, so who may claim is decided as above.

A lease lasts as long as the item type's queue sets (`lease_s`), else `lease_seconds()` (the renew
interval times the lease factor), from its last renewal. `sweep` runs on every claim and on its own
loop (`run_sweep_loop`), every renew interval.

**A collection the core holds** is claimed there, by the same calls (`_on_core`): an item is a
member whose context records `status` (and, as above, `operator`, `priority`), and each move is one
versioned update of the item (`Session.update` with `if_match`), so of concurrent claimers exactly
one wins. A claim whose lease has run out is taken by the next claimer as a pending item is, so the
core's queue needs no sweep. Roles are the names of the caller's grants on the collection that
allow update, as above.
"""
from __future__ import annotations

import logging

from mantle.db import seq as _seq
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set

from fastapi import HTTPException

from mantle.db import doc_boundary as _boundary
from mantle.db.vertex import PINNED_ORIGIN_PREFIX, lease_factor, lease_seconds, renew_seconds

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
    from mantle.entities.grant import mask_of
    if getattr(auth, "principal_type", None) == "grant_key":
        return _key_roles(auth, collection_id)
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


def _key_roles(auth: Any, collection_id: str) -> Set[str]:
    """A grant key's roles on `collection_id`: its grants there were resolved at authentication."""
    from mantle.entities.grant import grant_is_allow, grant_is_deny
    grants = [g for g in (getattr(auth, "grants", None) or [])
              if getattr(g, "resource_id", None) == collection_id]
    if any(grant_is_deny(g) and getattr(g, "can_update", False) for g in grants):
        return set()
    return {str(g.name) for g in grants
            if grant_is_allow(g) and getattr(g, "can_update", False) and getattr(g, "name", None)}


def _is_member(db: Any, collection_id: str, artifact_id: str) -> bool:
    """Whether `artifact_id` is a member of `collection_id`: one indexed read of the edges between
    them, not the collection's member list."""
    from mantle.db import lattice_api
    return bool(lattice_api._edges_between(db, str(collection_id), str(artifact_id)))


def _lease(doc: Dict[str, Any]) -> Dict[str, Any]:
    """An item's lease: its holder, when it began and ends, and how often to renew it, by its type's
    queue `lease_s` (`workflow.lease_of`) or the server's lease."""
    from mantle.services import workflow
    own = workflow.lease_of(workflow._type_of_doc(doc))
    lease = float(own) if own else lease_seconds()
    began = doc.get("claimed_at")
    ends = None
    try:
        ends = (datetime.fromisoformat(str(began)) + timedelta(seconds=lease)).isoformat()
    except (TypeError, ValueError):
        pass
    return {"claimed_by": doc.get("claimed_by"), "claimed_at": began, "lease_ends": ends,
            "claimed_in": doc.get("claimed_in"),
            "renew_every_s": lease / lease_factor() if own else renew_seconds()}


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
    counted over the claims left once `sweep` has returned the lapsed ones."""
    from mantle.services import workflow
    return {"limit_of": workflow.per_holder}


def _where(where: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The fields a claim is narrowed by, checked: each a field name (`workflow.FIELD_NAME`) and a
    text, number or true/false value. 422 otherwise."""
    from mantle.services.workflow import FIELD_NAME
    where = where or {}
    if not isinstance(where, dict) or not all(
            isinstance(k, str) and FIELD_NAME.fullmatch(k) and isinstance(v, (str, int, float, bool))
            for k, v in where.items()):
        raise HTTPException(status_code=422, detail="where maps field names (letters, digits, _ "
                                                    "and -) to a text, number or true/false")
    return where


def _too_many(e: Any) -> HTTPException:
    return HTTPException(status_code=409, detail={
        "reason": "you already hold %d item%s here, the most this queue gives one holder"
                  % (len(e.held), "" if len(e.held) == 1 else "s"),
        "held": e.held, "per_holder": e.limit})


def claim(db: Any, auth: Any, collection_id: str, runtime: str = "",
          where: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Claim the top pending item of `collection_id` that `auth` may take, among those whose context
    holds each field of `where` at its value.

    Returns `{"artifact": ..., "lease": ...}`, or None when there is no item it may take. Refused
    (404, as every denial is) unless `auth` may update the collection; nothing about its items is
    read before that. 409, naming the items held, when the caller (`holder_of`) already holds as
    many live leases in the collection as the item type's queue allows (`per_holder`). 422 for a
    `where` that is not field names to values."""
    from mantle.db.vertex import HoldsTooMany
    where = _where(where)
    core = _core_holding(collection_id)
    if core is not None:
        return _CoreQueue(db, auth, core, runtime).claim(collection_id, where=where)
    _check(auth, collection_id, "update", db)
    sweep(db)
    operators: List[Optional[str]] = sorted(roles_held(db, auth, collection_id))
    operators.append(None)
    now = _now().isoformat()
    try:
        doc = _change(db, lambda: db.artifacts.claim_next(
            str(collection_id), worker_id=holder_of(auth, runtime), now_iso=now,
            operators=operators, fields={"claimed_in": collection_id}, where=where, **_limits()))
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
    core = _core_holding(collection_id)
    if core is not None:
        return _CoreQueue(db, auth, core, runtime).claim(collection_id, artifact_id)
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
    core = _core_holding(artifact_id)
    if core is not None:
        return _CoreQueue(db, auth, core, runtime).renew(artifact_id)
    _held(db, auth, artifact_id, runtime)
    if not db.artifacts.renew_lease(artifact_id, now_iso=_now().isoformat(),
                                    worker_id=holder_of(auth, runtime)):
        raise HTTPException(status_code=409, detail="this caller holds no claim on the artifact")
    return {"artifact_id": artifact_id, "lease": _lease(db.artifacts.get_artifact(artifact_id))}


def release(db: Any, auth: Any, artifact_id: str, runtime: str = "") -> Dict[str, Any]:
    """Give the caller's claim on `artifact_id` back to the queue (`pending`); the item as
    written. 409 when the caller does not hold the claim."""
    core = _core_holding(artifact_id)
    if core is not None:
        return _CoreQueue(db, auth, core, runtime).move(artifact_id, {"status": "pending"})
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
    core = _core_holding(artifact_id)
    if core is not None:
        now = _now()
        if outcome == "done":
            fields = {"status": "done", "completed_at": now.isoformat(), "result": result}
        else:
            later = (now + timedelta(seconds=retry_after_s)).isoformat() if retry_after_s else None
            fields = {"status": "pending", "next_retry_at": later, "last_error": result}
        return _CoreQueue(db, auth, core, runtime).move(
            artifact_id, {k: v for k, v in fields.items() if v is not None or k == "next_retry_at"})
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


def _core_holding(node_id: str) -> Any:
    """The core, when it holds `node_id`; else None, and the lattice store answers."""
    from mantle.core.router import open_core
    core = open_core()
    return core if core is not None and core.store.node(str(node_id)) is not None else None


class _CoreQueue:
    """The queue calls for a collection the core holds, as `auth`'s session there."""

    def __init__(self, db: Any, auth: Any, core: Any, runtime: str) -> None:
        from mantle.core.router import session_of
        self.db, self.auth, self.core = db, auth, core
        self.session = session_of(auth, core)
        self.holder = holder_of(auth, runtime)

    def roles(self, collection_id: str) -> Set[str]:
        """The names of the caller's grants on the collection that allow update."""
        from mantle.attenuation import Mask
        from mantle.db import lattice_api
        if getattr(self.auth, "principal_type", None) == "grant_key":
            return _key_roles(self.auth, collection_id)
        names = set()
        for g in self.core.store.grants_of_on(self.session.principal, [str(collection_id)]):
            row = lattice_api.get_grant_by_id(self.db, g.id) if Mask(g.mask).allows("update") else None
            if row is not None and getattr(row, "name", None):
                names.add(str(row.name))
        return names

    @staticmethod
    def _open(ctx: Dict[str, Any], operators: List[Optional[str]], now: str) -> bool:
        """Whether an item may be taken now by a holder of `operators`: pending and past its retry,
        or claimed under a lease that has run out."""
        if ctx.get("operator") not in operators:
            return False
        if ctx.get("status") == "pending":
            return not (ctx.get("next_retry_at") and str(ctx["next_retry_at"]) > now)
        return ctx.get("status") == "claimed" and str(_lease(ctx).get("lease_ends") or now) < now

    def claim(self, collection_id: str, item_id: Optional[str] = None,
              where: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """The top item the caller may take (or `item_id` alone) whose context holds each field of
        `where` at its value, claimed; None when none is open. 404 unless the caller may update
        the collection; 409 when `item_id` may not be taken."""
        from mantle.core.service import NotFound, Stale
        if not self.session.reach.can(str(collection_id), "update"):
            raise HTTPException(status_code=404, detail="Not found")
        operators: List[Optional[str]] = sorted(self.roles(collection_id))
        operators.append(None)
        now = _now().isoformat()
        items, after = [], ""
        while True:
            page = self.session.list(str(collection_id), after=after or "", limit=1000)
            items += [i for i in page["items"] if isinstance(i.get("context"), dict)
                      and "status" in i["context"] and (item_id is None or i["id"] == item_id)
                      and all(i["context"].get(k) == v for k, v in (where or {}).items())]
            if not page.get("next"):
                break
            after = page["next"]
        if item_id is not None and not items:
            raise HTTPException(status_code=404, detail="Not found")
        open_ = sorted((i for i in items if self._open(i["context"], operators, now)),
                       key=lambda i: (-int(i["context"].get("priority") or 0),
                                      str(i.get("created_at") or ""), i["id"]))
        for item in open_:
            ctx = {**item["context"], "status": "claimed", "claimed_by": self.holder,
                   "claimed_at": now, "claimed_in": str(collection_id)}
            try:
                got = self.session.update(item["id"], context=ctx, if_match=item["version"])
            except (Stale, NotFound):
                continue                                # another claimer won it
            return {"artifact": got, "lease": _lease(got["context"])}
        if item_id is not None:
            raise HTTPException(status_code=409, detail=_why_not(items[0]["context"], operators, now))
        return None

    def _held(self, artifact_id: str) -> Dict[str, Any]:
        """The item the caller holds a live claim on; 409 otherwise, 404 when it may not read it."""
        from mantle.core.service import NotFound
        try:
            item = self.session.read(str(artifact_id))
        except NotFound:
            raise HTTPException(status_code=404, detail="Not found") from None
        ctx = item.get("context") or {}
        if (ctx.get("status") != "claimed" or ctx.get("claimed_by") != self.holder
                or str(_lease(ctx).get("lease_ends") or "") < _now().isoformat()):
            raise HTTPException(status_code=409, detail="this caller holds no claim on the artifact")
        return item

    def renew(self, artifact_id: str) -> Dict[str, Any]:
        got = self.move(artifact_id, {"status": "claimed", "claimed_at": _now().isoformat()},
                        keep_claim=True)["artifact"]
        return {"artifact_id": artifact_id, "lease": _lease(got["context"])}

    def move(self, artifact_id: str, fields: Dict[str, Any], keep_claim: bool = False) -> Dict[str, Any]:
        """The caller's claim on the item moved to `fields`, the claim cleared unless kept; 409 when
        another write came first or the caller holds no claim."""
        from mantle.core.service import NotFound, Stale
        item = self._held(artifact_id)
        ctx = {**item["context"], **fields}
        if not keep_claim:
            for k in ("claimed_by", "claimed_at", "claimed_in"):
                ctx.pop(k, None)
        ctx = {k: v for k, v in ctx.items() if v is not None}
        try:
            return {"artifact": self.session.update(str(artifact_id), context=ctx,
                                                    if_match=item["version"])}
        except (Stale, NotFound):
            raise HTTPException(status_code=409,
                                detail="this caller holds no claim on the artifact") from None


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
        with _seq.caused(LEASE_LAPSED):                 # a sweep writes only the lapsed claims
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
