"""A share to a person (architecture section 59), resolved when it is written.

A person is an artifact, and each channel's record of them a handle, joined to the person by a
same-as link (`application/vnd.agience.same-as+json`, linked `of` the handle and `to` the person).
A share to a person writes one plain grant to each principal that the person's verified sign-in
handles name, so reach, Origin's co-signed replica and the digest of reach stay principal-based.
Each grant names the person and the link it came through (`via_person`, `via_link`): removing the
link revokes the grants that came only through it and leaves the rest.

Only the sharer's own joins extend their share: a link counts when the sharer asserted it and may
update it. A join in someone else's collection never adds a grantee to it.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from mantle.db import seq as _seq
from mantle.db.backend import create_grant, update_grant
from mantle.entities.grant import Grant

SAME_AS = "application/vnd.agience.same-as+json"
HANDLE = "application/vnd.agience.handle+json"
#: The channel of a sign-in handle, whose value is the principal the sign-in identity names.
SIGN_IN = "sign-in"


def _session(principal: str):
    from mantle.core import router
    core = router.open_core()
    if core is None:
        raise LookupError("this node holds no core, where people and their handles are kept")
    return core.session(principal)


def joined_handles(sharer: str, person_id: str) -> List[Tuple[str, Dict]]:
    """`(link, handle context)` for each handle the sharer's own same-as links join to the person."""
    session = _session(sharer)
    found = []
    for end in session.links(person_id, "in"):
        ctx = end.get("context") or {}
        if (end.get("relationship") != "to" or end.get("content_type") != SAME_AS
                or ctx.get("relation") != "same-as" or ctx.get("asserted_by") != sharer
                or not session.reach.can(end["id"], "update")):
            continue
        found += [(end["id"], h.get("context") or {}) for h in session.links(end["id"], "out")
                  if h.get("relationship") == "of" and h.get("content_type") == HANDLE]
    return found


def signed_in(joined: List[Tuple[str, Dict]]) -> List[Tuple[str, str]]:
    """`(link, principal)` for each verified sign-in handle among `joined` (`joined_handles`)."""
    return [(link, str(h["value"])) for link, h in joined
            if h.get("channel") == SIGN_IN and h.get("verified") is True and h.get("value")]


def signed_in_principals(sharer: str, person_id: str) -> List[Tuple[str, str]]:
    """`(link, principal)` for each verified sign-in handle the sharer's joins give the person."""
    return signed_in(joined_handles(sharer, person_id))


def joined_on_claim(*, sharer: str, person_id: str, via_link: str, principal: str,
                    invite_id: str) -> Optional[str]:
    """The sign-in an invite's claim proves, joined to the person the sharer invited: a verified
    sign-in handle naming `principal`, and a same-as link asserted by the sharer, beside their join
    `via_link`, which the invite went out through. The sharer addressed the invite to that handle,
    so the join is theirs, and their later shares to the person reach this sign-in. None when
    `via_link` is not one of the sharer's own joins to the person."""
    session = _session(sharer)
    if via_link not in {link for link, _ in joined_handles(sharer, person_id)}:
        return None
    box = next((e.src for e in session.core.store.parents(via_link) if e.origin), None)
    handle = session.create(content_type=HANDLE, parent=box, context={
        "title": f"{SIGN_IN} {principal}", "channel": SIGN_IN, "value": principal, "verified": True})
    link = session.create(content_type=SAME_AS, parent=box, context={
        "title": "same person", "relation": "same-as", "evidence": f"claimed invite {invite_id}",
        "asserted_by": sharer})["id"]
    session.link(link, "of", handle["id"])
    session.link(link, "to", person_id)
    return link


def share_with_person(db, *, sharer: str, resource_id: str, person_id: str,
                      flags: Dict[str, bool]) -> List[Grant]:
    """Grant `flags` on `resource_id` to each principal the person's verified sign-in handles name,
    clamped to what the sharer holds, each grant naming the person and the link it came through.
    A principal the sharer's joins name twice gets one grant per link, so either link removed
    leaves the other's."""
    from mantle.services.grant_service import clamp_to_issuer

    granted = clamp_to_issuer(db, issuer_id=sharer, resource_id=resource_id, requested=dict(flags))
    if not any(granted.values()):
        return []
    made = []
    with _seq.caused("grant.person.shared"):
        for link, principal in signed_in_principals(sharer, person_id):
            made.append(create_grant(db, Grant(
                id=str(uuid.uuid4()), resource_id=resource_id, grantee_type=Grant.GRANTEE_USER,
                grantee_id=principal, granted_by=sharer, via_person=person_id, via_link=link,
                **{f: bool(granted.get(f, False)) for f in granted})))
    return made


def _active_to(db, principals) -> List[Dict]:
    """The active grants to these principals, sought by grantee (`lattice_api._grant_docs_by`),
    so the cost is their grants and not the store's."""
    from mantle.db import lattice_api as la
    found: Dict[str, Dict] = {}
    for principal in sorted(set(principals)):
        for doc in la._grant_docs_by(db, "grantee_id", principal):
            if doc.get("state") == Grant.STATE_ACTIVE:
                found[doc["id"]] = doc
    return list(found.values())


def owed(db, *, sharer: str, person_id: str) -> List[Dict]:
    """The grants the sharer's shares to the person do not yet hold: for each resource they shared
    to the person, each principal their joins now name by a verified sign-in that the share does
    not reach through that link, with the actions it gave. A handle verified, or a join made,
    after the share extends it this way, on the sharer's proof as for any grant."""
    from mantle.attenuation import ACTIONS
    from mantle.core.service import NotFound

    try:
        now = signed_in_principals(sharer, person_id)
    except NotFound:            # a person the caller cannot read was shared nothing by them
        return []
    shared: Dict[str, Dict[str, bool]] = {}
    held = set()
    for doc in _active_to(db, [principal for _, principal in now]):
        if doc.get("via_person") != person_id or doc.get("granted_by") != sharer:
            continue
        flags = shared.setdefault(doc["resource_id"], {})
        for action in ACTIONS:
            flags[f"can_{action}"] = flags.get(f"can_{action}", False) or bool(doc.get(f"can_{action}"))
        held.add((doc["resource_id"], doc.get("grantee_id"), doc.get("via_link")))
    return [{"resource_id": resource, "principal": principal, "via_link": link,
             "flags": {f: v for f, v in flags.items() if v}}
            for resource, flags in sorted(shared.items()) for link, principal in now
            if (resource, principal, link) not in held]


def unjoin(db, session, link_ids: List[str]) -> List[Grant]:
    """Revoke the grants that came through these same-as links, read as `session` while the links
    still stand: each link's sign-in handles name the principals its grants went to."""
    revoked: List[Grant] = []
    for link_id in link_ids:
        principals = [str((h.get("context") or {}).get("value"))
                      for h in session.links(link_id, "out")
                      if h.get("relationship") == "of" and h.get("content_type") == HANDLE
                      and (h.get("context") or {}).get("channel") == SIGN_IN]
        revoked += revoke_through(db, link_id=link_id, principals=principals, by=session.principal)
    return revoked


def revoke_through(db, *, link_id: str, principals: List[str], by: str) -> List[Grant]:
    """Revoke each active grant to `principals` that came through same-as link `link_id`, as its
    removal undoes the join; a grant to the same principal through another link stays."""
    now = datetime.now(timezone.utc).isoformat()
    revoked = []
    with _seq.caused("grant.person.unjoined"):
        for doc in _active_to(db, principals):
            if doc.get("via_link") != link_id:
                continue
            grant = Grant.from_dict(doc)
            grant.state, grant.revoked_by, grant.revoked_at, grant.modified_time = (
                Grant.STATE_REVOKED, by, now, now)
            revoked.append(update_grant(db, grant))
    return revoked
