"""Sharing zones (architecture section 60): grants applied by rule when an object is written.

A zone's context is configuration kept in the open (`type_offers.own_readable_types`): Mantle reads
it inside the create of another artifact, under no key of the zone's.

A zone is an artifact (`application/vnd.agience.zone+json`) whose context holds its rule:

    scope       {"collection": id} (that collection and what is inside it), {"store": principal}
                (what that person creates), or {"authority": true} (everything here)
    receivers   [{"principal": id} | {"person": person id} | {"members": true}]; none makes the zone
                an exclusion, which stops every wider zone for what it covers
    members     [person id, ...], the receivers `{"members": true}` names
    actions     ["read", "update", ...] (CRUDEASIO), what each receiver is granted
    conditions  {"content_types": [...], "origin": "here" | "source", "after": iso, "before": iso,
                 "assurance": level}; a condition this node cannot read applies nothing

A zone makes no grant itself: it is a rule its maker set, the one who wrote it last (`maker`), and
each grant it owes is issued as its maker in their own session through the one path every direct
grant takes (`grants_router.issue`): refused unless the maker administers the object, and narrowed
to what they hold on it. A zone whose maker does not administer an object does not cover it, so it
neither grants there nor stops another zone. Since a zone acts as its maker's own session, a zone is written only as
a grant would be made: never by a narrowed delegation, and by an agent only on the person's
permission slip for that rule (`require_writer`).

Creating an object writes, for the narrowest zones that cover it and whose conditions it meets, one
plain grant per receiver principal, each naming the zone (`via_zone`). The nearest collection's
zone is narrowest, then the creator's store, then the authority; an exclusion among the narrowest
decides that nothing is granted. A person is reached through their verified sign-in handles
(`person_share`).

An object the creator opts out (`outside_zones` in its context) gets no zone grant. A credential gets
none, and an item a source brought in gets one only from a zone its source names in its own
`zones` (a person's mail is never widened by a wider rule).

Changing a zone re-applies it on what it already granted: on an object it no longer covers, and to
a principal it no longer names, the grants it made are revoked; a grant it made with an action it no
longer names is narrowed to those it does; a principal it now names gains one on each object it
still covers, except where a grant the zone made there was revoked by hand, which sticks. Deleting a
zone revokes every grant it made. A zone never revokes a grant it did not make.
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from mantle.db import seq as _seq
from mantle.db.backend import update_grant
from mantle.entities.grant import Grant

logger = logging.getLogger(__name__)

ZONE = "application/vnd.agience.zone+json"
CREDENTIAL = "application/vnd.agience.credential+json"
#: The conditions a zone may state; one this node does not know applies nothing.
CONDITIONS = frozenset({"content_types", "origin", "after", "before", "assurance"})
#: How narrow each scope is: a collection's by its distance from the object, then these.
_STORE, _AUTHORITY = 1_000_000, 2_000_000


def _ctx(doc: Dict[str, Any]) -> Dict[str, Any]:
    raw = doc.get("context")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw or "{}")
        except ValueError:
            return {}
    return raw if isinstance(raw, dict) else {}


def zones(db) -> List[Dict[str, Any]]:
    """Every live zone on this store."""
    return list(db.artifacts.list_artifacts(content_type=ZONE))


def _rank(zone: Dict[str, Any], ancestors: List[str], creator: str) -> Optional[int]:
    """How narrowly `zone` covers an object with these `ancestors` (nearest first) made by
    `creator`; None when it does not cover it."""
    scope = _ctx(zone).get("scope") or {}
    if not isinstance(scope, dict):
        return None
    if scope.get("collection"):
        where = str(scope["collection"])
        return ancestors.index(where) if where in ancestors else None
    if scope.get("store"):
        return _STORE if str(scope["store"]) == creator else None
    if scope.get("authority") is True:
        return _AUTHORITY
    return None


def _meets(zone: Dict[str, Any], doc: Dict[str, Any], assurance: Optional[str]) -> bool:
    """Whether the object meets every condition the zone states."""
    conditions = _ctx(zone).get("conditions") or {}
    if not isinstance(conditions, dict) or set(conditions) - CONDITIONS:
        return False
    ctx = _ctx(doc)
    if "content_types" in conditions and doc.get("content_type") not in (conditions["content_types"] or []):
        return False
    if "origin" in conditions and conditions["origin"] != ("source" if ctx.get("source") else "here"):
        return False
    made = str(doc.get("created_time") or datetime.now(timezone.utc).isoformat())
    if "after" in conditions and made < str(conditions["after"]):
        return False
    if "before" in conditions and made >= str(conditions["before"]):
        return False
    if "assurance" in conditions and (assurance is None or str(assurance) != str(conditions["assurance"])):
        return False
    return True


def _may_widen(db, zone: Dict[str, Any], doc: Dict[str, Any]) -> bool:
    """A credential is outside every zone, and a source's item is outside every zone its source
    does not name."""
    if doc.get("content_type") == CREDENTIAL:
        return False
    source = _ctx(doc).get("source")
    if not source:
        return True
    from mantle.db import lattice_api as la
    held = la.get_artifact(db, str(source), strict=False)          # opened for the creator
    named = _ctx({"context": getattr(held, "context", None) or "{}"}).get("zones") or []
    return zone.get("id") in named


def deciding(db, doc: Dict[str, Any], *, ancestors: List[str], creator: str,
             assurance: Optional[str] = None, candidates: Optional[Iterable[Dict[str, Any]]] = None
             ) -> List[Dict[str, Any]]:
    """The zones that decide for `doc`: those at the narrowest scope covering it whose conditions it
    meets and whose maker administers it. An exclusion there (no receivers) decides that nothing is
    granted, so then none decides."""
    from mantle.services.grant_service import can_admin
    if _ctx(doc).get("outside_zones"):
        return []
    ranked: List[Tuple[int, Dict[str, Any]]] = []
    for zone in zones(db) if candidates is None else candidates:
        rank = _rank(zone, ancestors, creator)
        if (rank is not None and _meets(zone, doc, assurance) and _may_widen(db, zone, doc)
                and can_admin(db, maker(zone), str(doc["id"]))):
            ranked.append((rank, zone))
    if not ranked:
        return []
    narrowest = min(r for r, _ in ranked)
    found = [z for r, z in ranked if r == narrowest]
    return [] if any(not _ctx(z).get("receivers") for z in found) else found


def maker(zone: Dict[str, Any]) -> str:
    """Who set the zone's rule: whoever wrote it last. An edit is made with the editor's own
    standing, so an editor who does not administer an object leaves the zone covering it no more."""
    return str(zone.get("modified_by") or zone.get("created_by") or "")


def principals(zone: Dict[str, Any]) -> Set[str]:
    """Each principal the zone's receivers name now."""
    from mantle.services import person_share
    ctx = _ctx(zone)
    owner = maker(zone)
    people: List[str] = []
    out: Set[str] = set()
    for r in ctx.get("receivers") or []:
        if not isinstance(r, dict):
            continue
        if r.get("principal"):
            out.add(str(r["principal"]))
        elif r.get("person"):
            people.append(str(r["person"]))
        elif r.get("members") is True:
            people += [str(m) for m in ctx.get("members") or []]
    for person in people:
        try:
            out |= {p for _, p in person_share.signed_in_principals(owner, person)}
        except Exception:                 # a person the owner cannot read, or no core here: no one
            logger.info("zones: zone %s names a person it cannot reach", zone.get("id"))
    return out


def _flags(zone: Dict[str, Any]) -> Dict[str, bool]:
    from mantle.attenuation import ACTIONS
    named = {str(a) for a in _ctx(zone).get("actions") or []}
    return {f"can_{a}": a in named for a in ACTIONS}


def _grant(db, zone: Dict[str, Any], resource_id: str, principal: str) -> Optional[Grant]:
    """The zone's grant of its actions on `resource_id` to `principal`, issued as its maker in their
    own session through the one grant path (`grants_router.issue`); None when that path refuses it."""
    from fastapi import HTTPException
    from mantle.routers.grants_router import issue
    from mantle.services.dependencies import AuthContext
    owner = maker(zone)
    session = AuthContext(principal_id=owner, principal_type="user", user_id=owner)
    try:
        return issue(db, session, Grant(
            id=str(uuid.uuid4()), resource_id=resource_id, grantee_type=Grant.GRANTEE_USER,
            grantee_id=principal, granted_by=owner, via_zone=str(zone["id"]), **_flags(zone)))
    except HTTPException as refused:
        logger.info("zones: zone %s grants nothing on %s: %s", zone.get("id"), resource_id, refused.detail)
        return None


def require_writer(db, zone: Dict[str, Any]) -> None:
    """Refuse (403) a write of `zone` by a caller who could not make its grants: a narrowed
    delegation, or an agent without the person's permission slip for this rule (`agent_slip`, on
    the collection the zone is written in), as `grant_issue` refuses them a grant. A write outside a
    request's create or update (`on_create.creating_as`) is its maker's own."""
    from fastapi import HTTPException
    from mantle.services import agent_slip, on_create
    from mantle.services.dependencies import is_narrowed
    auth = on_create._creator.get()
    if auth is None:
        return
    if is_narrowed(auth):
        raise HTTPException(status_code=403, detail="a narrowed delegation makes no grant, and so "
                            "no sharing zone")
    ctx = _ctx(zone)
    rule = {k: ctx.get(k) for k in ("scope", "receivers", "members", "actions", "conditions")}
    try:
        agent_slip.require(db, auth, str(zone.get("collection_id") or zone["id"]), "zone", rule,
                           getattr(auth, "permission_slip", None))
    except agent_slip.SlipRequired as refused:
        raise HTTPException(status_code=403, detail={"error": "slip_required", "message": str(refused),
                                                     "request": refused.request})


def _opened(doc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A copy of `doc` with its context opened for the creator; None when it cannot be opened, so
    an object whose opt-out or source cannot be read is granted by no zone."""
    if "sealed" not in _ctx(doc):
        return doc
    from mantle.db import doc_boundary
    copy = dict(doc)
    try:
        doc_boundary.unseal_artifact_fields(copy)
    except Exception:
        logger.info("zones: the context of %s cannot be opened here; no zone applies", doc.get("id"))
        return None
    return None if "sealed" in _ctx(copy) else copy


def _above(db, doc: Dict[str, Any]) -> List[str]:
    """The containers above `doc`, nearest first: its collection (`collection_id`), then every
    container above that."""
    from mantle.events.containment import ancestors as _ancestors
    home = str(doc.get("collection_id") or "")
    return ([home] + _ancestors(db, [home])) if home else _ancestors(db, [doc["id"]])


def apply_on_create(db, doc: Dict[str, Any], *, creator: str,
                    assurance: Optional[str] = None) -> List[Grant]:
    """Write the grants the zones deciding for the new object `doc` owe."""
    doc = _opened(doc)
    found = zones(db) if doc is not None else []
    if not found:                   # no zone here: no walk up the containers for every create
        return []
    made: List[Grant] = []
    with _seq.caused("grant.zone.applied"):
        for zone in deciding(db, doc, ancestors=_above(db, doc), creator=creator, assurance=assurance,
                             candidates=found):
            for principal in sorted(principals(zone)):
                grant = _grant(db, zone, doc["id"], principal)
                if grant is not None:
                    made.append(grant)
    return made


def _covers(db, zone: Dict[str, Any], resource_id: str) -> bool:
    """Whether `zone` still decides for the object `resource_id` on its own: its scope covers it,
    the object meets its conditions, and its maker administers it."""
    row = db.artifacts.get_artifact(resource_id)
    doc = _opened(row) if row else None
    return doc is not None and bool(deciding(db, doc, ancestors=_above(db, doc),
                                             creator=str(doc.get("created_by") or ""), candidates=[zone]))


def _made_by(db, zone_id: str) -> List[Dict[str, Any]]:
    """Every grant the zone made, in any state, sought by `via_zone` (`schema.ix_v_via_zone`)."""
    from mantle.db import lattice_api as la
    return la._grant_docs_by(db, "via_zone", zone_id)


def _revoke(db, docs: Iterable[Dict[str, Any]], by: str) -> List[Grant]:
    now = datetime.now(timezone.utc).isoformat()
    out = []
    for doc in docs:
        grant = Grant.from_dict(doc)
        grant.state, grant.revoked_by, grant.revoked_at, grant.modified_time = (
            Grant.STATE_REVOKED, by, now, now)
        out.append(update_grant(db, grant))
    return out


def reapply(db, zone: Dict[str, Any], *, by: str) -> Tuple[List[Grant], List[Grant]]:
    """After a change to `zone`: `(made, revoked)`. On each object it granted that it no longer
    covers (`_covers`), and to each principal it no longer names, the grants it made are revoked; a
    grant it made that holds an action it no longer names is narrowed to the actions it names, in
    place, or revoked when none is left; each principal it now names gains one on every object it
    still covers, except where a grant the zone made there to that principal was revoked by hand."""
    made_by = _made_by(db, str(zone["id"]))
    now, flags = principals(zone), _flags(zone)
    covered = {r for r in sorted({str(d.get("resource_id")) for d in made_by}) if _covers(db, zone, r)}
    with _seq.caused("grant.zone.changed"):
        active = [Grant.from_dict(d) for d in made_by if d.get("state") == Grant.STATE_ACTIVE]
        gone = {g.id for g in active if g.grantee_id not in now or g.resource_id not in covered
                or not any(getattr(g, f) and v for f, v in flags.items())}
        revoked = _revoke(db, [d for d in made_by if d.get("id") in gone], by)
        stamp = datetime.now(timezone.utc).isoformat()
        for grant in active:
            wider = [f for f, v in flags.items() if getattr(grant, f) and not v]
            if grant.id not in gone and wider:
                for f in wider:
                    setattr(grant, f, False)
                grant.modified_time = stamp
                update_grant(db, grant)
        had = {(d.get("resource_id"), d.get("grantee_id")) for d in made_by}
        made = []
        for resource in sorted(covered):
            for principal in sorted(now):
                if (resource, principal) not in had:
                    grant = _grant(db, zone, resource, principal)
                    if grant is not None:
                        made.append(grant)
    return made, revoked


def dropped(db, zone_id: str, *, by: str) -> List[Grant]:
    """After the zone is deleted: revoke every grant it made that is still active."""
    with _seq.caused("grant.zone.deleted"):
        return _revoke(db, [d for d in _made_by(db, zone_id) if d.get("state") == Grant.STATE_ACTIVE], by)
