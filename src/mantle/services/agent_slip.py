"""An agent's write that widens access goes through only on the person's permission slip.

A person sharing in their own session decides for themselves. An agent acting for them (a persona
or a workflow on their delegation, an MCP client, another issuer's token exchange: any caller with
an ``actor``) may have read text anyone can write, an email or an invite, so what it reads never
decides on its own what leaves the person's reach. Its grant or invite goes through only when it
carries a slip (`mantle.slip`) the person signed with their passkey: granted to that agent, on the
resource, for the ``share`` action, naming this very request (``does``: the operation and the
digest of its arguments).

Without one, nothing is written but the request: the unsigned slip, put in the person's Inbox,
where the app shows it as waiting on them and Origin's slip page signs it. The request reads in
words this server writes from the operation and its arguments, never the caller's. The agent is
refused with that request's id, and asks again with the signed slip once the person approves. The
same request asked again while one waits is that one, not a second.

A slip names its request (``does``) and answers the one this server put: its use is counted on that
request, so it permits as many writes as its ``uses`` and no more.
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional, Sequence

from fastapi import Request

from mantle import slip as slips

#: The action a slip grants for an agent's grant or invite.
ACTION = "share"
#: How long a request waits for the person.
WAITS = timedelta(days=1)
#: Requests kept for one agent, resource and request: each is used up or ended before the next.
_SERIES = 64

log = logging.getLogger(__name__)


class SlipRequired(PermissionError):
    """An agent's write that needs the person's slip, and has none that permits it. ``request`` is
    the id of the slip put in the person's Inbox to sign, when one was put."""

    def __init__(self, message: str, request: Optional[str] = None):
        super().__init__(message)
        self.request = request


def agent(auth) -> Optional[str]:
    """The agent acting for the person, when one is (`AuthContext.actor`); None in the person's own
    session."""
    return str(getattr(auth, "actor", None) or "") or None


def published(person: str) -> Dict:
    """The passkey keys Origin publishes for ``person``: ``{"rp_id", "keys"}``."""
    import httpx

    from mantle import config
    r = httpx.get(f"{config.ORIGIN_URI.rstrip('/')}/auth/passkey/keys/{person}", timeout=10)
    r.raise_for_status()
    return r.json()


def _chain(given) -> List[Dict]:
    if isinstance(given, str):
        given = json.loads(given)
    chain = given if isinstance(given, list) else [given]
    if not chain or not all(isinstance(s, dict) for s in chain):
        raise slips.SlipRefused("a permission slip is a slip, or a chain of them")
    return chain


def _ids(person: str, who: str, on: str, asked: Dict):
    """The ids the requests for this one request take, in order: one at a time is open."""
    key = json.dumps([person, who, on, asked], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return (str(uuid.uuid5(uuid.NAMESPACE_URL, f"agience:slip-request:{n}:{key}")) for n in range(_SERIES))


def _held(row) -> Dict:
    return json.loads(row.get("content") or "{}")


def _context(row) -> Dict:
    c = row.get("context") or {}
    return json.loads(c) if isinstance(c, str) else dict(c)


def _open(row, now: datetime) -> bool:
    """A request still waiting on the person, or signed and not used up."""
    held = _held(row)
    try:
        ended = slips._when(held.get("until")) <= now
    except slips.SlipRefused:
        return False
    return not ended and _context(row).get("used", 0) < (held.get("uses") or 1)


def _use(db, person: str, who: str, chain: List[Dict], now: datetime) -> bool:
    """Count one use of the person's slip on the request it answers: False when it answers none
    this server put, or is used up."""
    from mantle.db import doc_boundary, lattice_api as store
    first, last = chain[0], chain[-1]
    body = slips._body(first)
    limit = min(u for u in (s.get("uses") for s in chain) if u is not None) if any(
        s.get("uses") is not None for s in chain) else None

    def count() -> bool:
        with db.conn.write():
            for rid in _ids(person, who, last["on"], last["does"]):
                row = db.artifacts.get_artifact(rid)
                if row is None:
                    return False
                if slips._body(_held(row)) != body:
                    continue
                ctx = _context(row)
                used = int(ctx.get("used") or 0)
                if limit is not None and used >= limit:
                    return False
                counted = {**row, "context": json.dumps({**ctx, "used": used + 1})}
                db.artifacts.put_artifact(counted)
                doc_boundary.emit_artifact_change(counted, doc_boundary.UPDATED)
                return True
            return False
    return store.cosigned_write(db, count)


def permits(db, auth, on: str, op: str, args, given, *, keys: Optional[Callable[[str], Dict]] = None,
            now: Optional[datetime] = None) -> bool:
    """Whether ``given`` (a slip or a chain, as JSON or parsed) is the person's slip letting this
    agent do ``op`` with ``args`` on ``on``, naming this request, and not used up: a use is counted
    when it is. Origin unreachable permits nothing, and the request is asked again."""
    person, who = getattr(auth, "user_id", None), agent(auth)
    if not (given and person and who):
        return False
    now = now or datetime.now(timezone.utc)
    try:
        chain = _chain(given)
        if chain[0].get("grantor") != person:
            return False
        try:
            document = (keys or published)(person)
        except Exception:  # noqa: BLE001 - Origin down or refusing: no key, no slip
            log.warning("agent_slip: the person's passkey keys could not be read", exc_info=True)
            return False
        found = slips.published_keys(document)
        if not slips.allows(chain, lambda grantor, credential: found[credential], str(document.get("rp_id") or ""),
                            who, ACTION, on, now, request=slips.does(op, args)):
            return False
    except (slips.SlipRefused, ValueError, KeyError, TypeError):
        return False
    return _use(db, person, who, chain, now)


def describe(who: str, op: str, on: str, args) -> str:
    """How a request reads in the person's Inbox: written here from what it does."""
    shown = json.dumps(args, sort_keys=True, ensure_ascii=False)
    shown = shown if len(shown) <= 400 else shown[:399] + "…"
    return f"{who} asks to {op} on {on}: {shown}"


def request(db, auth, on: str, op: str, args, *, now: Optional[datetime] = None) -> Optional[str]:
    """Put the slip this request needs, unsigned, in the person's Inbox, reading as `describe`
    writes it: its id, or None when they have no Inbox. While one for the same request is open,
    that one's id, and nothing is written."""
    from mantle.db import doc_boundary, lattice_api as store
    from mantle.services.seed_provisioning.user_provisioning import inbox_of
    person, who = auth.user_id, agent(auth)
    inbox = inbox_of(db, person)
    if not inbox:
        return None
    now = now or datetime.now(timezone.utc)
    asked_does = slips.does(op, args)
    rid = None
    for candidate in _ids(person, who, on, asked_does):
        row = db.artifacts.get_artifact(candidate)
        if row is None:
            rid = candidate
            break
        if _open(row, now):
            return candidate
    if rid is None:
        return None
    until = (now + WAITS).strftime("%Y-%m-%dT%H:%M:%SZ")
    asked = slips.make(person, who, on, [ACTION], until, uses=1, does=asked_does)
    row = {"id": rid, "content_type": slips.SLIP_CONTENT_TYPE, "collection_id": inbox,
           "state": "live", "created_by": person, "content": json.dumps(asked),
           "context": json.dumps({"content_type": slips.SLIP_CONTENT_TYPE, "title": describe(who, op, on, args),
                                  "about": on, "asks": {"op": op, "args": args}})}
    db.artifacts.put_artifact(row)
    store.add_artifact_to_collection(db, inbox, row["id"], origin=True)
    doc_boundary.emit_artifact_change(row, doc_boundary.CREATED)
    return row["id"]


def require(db, auth, on: str, op: str, args, given, *,
            keys: Optional[Callable[[str], Dict]] = None) -> None:
    """Nothing in the person's own session. For an agent: nothing when ``given`` permits this
    request (counting its use), else the request is put in the person's Inbox and `SlipRequired`
    raised."""
    if agent(auth) is None:
        return
    if permits(db, auth, on, op, args, given, keys=keys):
        return
    raise SlipRequired(f"an agent's {op} needs the person's permission slip: they are asked in their Inbox",
                       request(db, auth, on, op, args))


def arguments(body, leave: Sequence[str]) -> Dict:
    """The request's arguments a slip names: the body's fields that are set, but ``leave`` (the
    proof, the slip itself, and what the request's own steps add)."""
    return {k: v for k, v in body.model_dump(exclude_none=True).items() if k not in set(leave)}


#: The header an agent sends the person's slip in, on a route that asks it (`needed`).
HEADER = "X-Permission-Slip"


def needed(op: str, on: str):
    """A route dependency: an agent's write here goes through only on the person's slip for this
    request, named by ``op`` and the route's path values and body; ``on`` names the path value (or,
    failing that, the body field) the slip is on. The person's own session passes. Without a slip
    that permits it, the request is put in the person's Inbox and the write refused (403
    ``slip_required``, naming it)."""
    from fastapi import Depends, HTTPException

    from mantle.services.dependencies import AuthContext, get_auth, get_store_db, offload_sync

    async def check(request: Request, auth: AuthContext = Depends(get_auth), store_db=Depends(get_store_db)) -> None:
        if agent(auth) is None:
            return
        try:
            body = await request.json() if await request.body() else {}
        except ValueError:
            body = {}
        args = {"path": dict(request.path_params), "body": body}
        target = request.path_params.get(on) or (body.get(on) if isinstance(body, dict) else None)
        try:
            await offload_sync(require, store_db, auth, str(target or ""), op, args,
                               request.headers.get(HEADER))
        except SlipRequired as refused:
            raise HTTPException(status_code=403, detail={"error": "slip_required", "message": str(refused),
                                                         "request": refused.request})
    return check

