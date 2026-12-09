"""/core: the core's read, list, search and write over HTTP, for a signed-in person.

A thin layer over `mantle.core.service`: the token is checked as everywhere else (`get_auth`),
and a node the person does not reach answers 404, the same as one that does not exist. Only a
person is served here; a grant key, a delegation and a service are not (`DEFERRED` in
`mantle.core`).

The core's file is `MANTLE_CORE_PATH`, by default `mantle-core.db` beside the node's lattice store
(`MANTLE_LATTICE_PATH`); its secret is `core.key` in the node's keys, made with a new store.
"""
from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field

from mantle.api.errors import ERROR_DESCRIPTIONS
from mantle.attenuation import ACTIONS
from mantle.core.seal import SealError, make_secret, read_secret
from mantle.core import grants as core_grants
from mantle.core.service import Core, NotFound, Session, Stale
from mantle.core.store import Store
from mantle.db import vertex
from mantle.db.reach_journal import GRANT_CT
from mantle.services.dependencies import AuthContext, get_auth

#: Every /core route needs a signed-in caller; `_session` then admits a person only.
router = APIRouter(prefix="/core", tags=["Core"], dependencies=[Depends(get_auth)])

#: What a /core route answers besides success and a malformed request: 401 credentials not valid,
#: 403 not a person, 404 absent or not reached.
_ERRORS = {c: {"description": ERROR_DESCRIPTIONS[c]} for c in (401, 403, 404)}

_core: Optional[Core] = None
_lock = threading.Lock()

#: A grant the current store commits is brought to the core's grants table (`grants.mirror`).
vertex.on_commit_of(GRANT_CT, core_grants.mirror, with_row=True)


def core_path() -> str:
    """`MANTLE_CORE_PATH`, else `mantle-core.db` beside the node's lattice store."""
    from pathlib import Path
    from mantle.config import DEFAULT_LATTICE_PATH
    lattice = Path(os.getenv("MANTLE_LATTICE_PATH") or DEFAULT_LATTICE_PATH)
    return os.getenv("MANTLE_CORE_PATH") or str(lattice.with_name("mantle-core.db"))


def get_core() -> Core:
    global _core
    if _core is None:
        with _lock:
            if _core is None:
                from mantle.config import keys_dir
                kd, path = str(keys_dir()), core_path()
                _core = Core(_open(path, kd), lambda: read_secret(kd))
    return _core


def open_core() -> Optional[Core]:
    """This node's core when it has one (open, or its file made), else None: nothing outside a
    /core request makes a core where there is none."""
    if _core is None and not os.path.exists(core_path()):
        return None
    return get_core()


def _open(path: str, kd: str) -> Store:
    """The core's store, and its secret made when both are new. A store that exists is never given
    a new secret: content sealed under a lost one would not open, so that is refused at the read."""
    fresh = not os.path.exists(path)
    store = Store(path)
    if fresh:
        try:
            read_secret(kd)
        except SealError:
            make_secret(kd)
    return store


#: The principal types that are their `user_id`'s person on the core: a person, and an OAuth MCP
#: client acting for one, whose reach the current store also takes as its person's.
_PEOPLE = frozenset({"user", "mcp_client"})


def session_of(auth: AuthContext, core: Core) -> Session:
    """The core's view for ``auth``: its person's, held to a credential's reach and actions when
    it carries them (a Key's), by the rule the current store applies (`reach_seeds`). A grant key
    acts for the person who issued it, held to its grants: an action starts only from a resource
    one of them allows it on."""
    from mantle.entities.grant import mask_of
    from mantle.services.dependencies import (job_reach_of, reach_actions_of, reach_by_of,
                                              reach_seeds)
    issuer = getattr(auth.bearer_grant, "granted_by", None)
    if auth.principal_type == "grant_key" and issuer:
        grants = [g for g in auth.grants or () if g.resource_id]
        return core.session(str(issuer), lambda action: frozenset(
            str(g.resource_id) for g in grants if mask_of(g).allows(action)))
    if auth.principal_type not in _PEOPLE or not auth.user_id:
        raise HTTPException(403, "the core serves a person, or a credential acting for one")
    reach = job_reach_of(auth)
    if reach is None:
        return core.session(auth.user_id)
    actions, by = reach_actions_of(auth), reach_by_of(auth)
    return core.session(auth.user_id, lambda action: reach_seeds(action, reach, actions, by))


def _session(auth: AuthContext = Depends(get_auth), core: Core = Depends(get_core)) -> Session:
    return session_of(auth, core)


def _found(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except NotFound:
        raise HTTPException(404, "not found") from None


class NodeIn(BaseModel):
    content_type: str = "text/markdown"
    context: Dict[str, Any] = Field(default_factory=dict)
    content: Any = None
    parent: Optional[str] = None
    before: Optional[str] = Field(None, description="Make it just before this member of parent.")


class LinkIn(BaseModel):
    relationship: str
    target: str


class PlaceIn(BaseModel):
    node: str
    before: Optional[str] = Field(None, description="Hold it just before this member.")


class OrderIn(BaseModel):
    ids: List[str] = Field(..., min_length=1, description="The members to move, in their order.")
    before: Optional[str] = Field(None, description="The member they go just before; last when "
                                  "absent.")
    order_version: Optional[int] = Field(None, description="The order version a listing "
                                         "answered; an order no longer at it is 412, unchanged.")


class MembershipIn(BaseModel):
    artifact_ids: List[str]
    add: List[str] = Field(default_factory=list)
    remove: List[str] = Field(default_factory=list)
    held: Optional[List[str]] = None
    cleared: List[str] = Field(default_factory=list)


class BatchIn(BaseModel):
    ids: List[str] = Field(max_length=500)


class NodeUpdate(BaseModel):
    context: Optional[Dict[str, Any]] = None
    content: Any = None


@router.get("/nodes/{node_id}", responses=_ERRORS)
def read_node(node_id: str, s: Session = Depends(_session)) -> Dict[str, Any]:
    return _found(s.read, node_id)


@router.get("/nodes/{node_id}/children", responses=_ERRORS)
def list_children(node_id: str, after: str = "", limit: int = Query(50, ge=1, le=200),
                  state: str = Query("live", pattern="^(live|archived)$",
                                     description="live members, or archived: those in Trash."),
                  s: Session = Depends(_session)) -> Dict[str, Any]:
    return _found(s.list, node_id, after=after, limit=limit, archived=state == "archived")


@router.get("/store-keys", responses=_ERRORS)
def store_keys(s: Session = Depends(_session)) -> Dict[str, List[str]]:
    """The context keys the store owns: a client's write never sets one, and an update keeps the
    stored value. An editor shows them read-only."""
    from mantle.services.mint_context import SERVER_OWNED_KEYS
    return {"keys": sorted(SERVER_OWNED_KEYS)}


@router.get("/roots", responses=_ERRORS)
def roots(content_type: Optional[str] = None,
          s: Session = Depends(_session)) -> Dict[str, List[Dict[str, Any]]]:
    return {"items": s.roots(content_type=content_type)}


@router.get("/visible", responses=_ERRORS)
def visible(content_type: List[str] = Query(..., min_length=1),
            action: str = Query("read", json_schema_extra={"enum": list(ACTIONS)},
                                description="The action the person may do to each node listed: "
                                + ", ".join(ACTIONS) + "."),
            s: Session = Depends(_session)) -> Dict[str, List[Dict[str, Any]]]:
    if action not in ACTIONS:
        raise HTTPException(422, f"action is one of {', '.join(ACTIONS)}")
    return {"items": s.visible(content_type, action=action)}


@router.post("/batch", responses=_ERRORS)
def batch(body: BatchIn, s: Session = Depends(_session)) -> Dict[str, List[Dict[str, Any]]]:
    return {"items": s.batch(body.ids)}


@router.get("/search", responses=_ERRORS)
def search(q: str = Query(..., min_length=1), limit: int = Query(20, ge=1, le=100),
           s: Session = Depends(_session)) -> Dict[str, List[Dict[str, Any]]]:
    return {"items": s.search(q, limit=limit)}


def _issuing(auth: AuthContext, fn, *args, **kwargs) -> Dict[str, Any]:
    """Run a write as ``auth``, so its type's stamps speak at its level, and answer a token it
    issued once, under ``issued`` (`services.on_create`)."""
    from mantle.services import on_create
    with on_create.creating_as(auth):
        out = _found(fn, *args, **kwargs)
        issued = on_create.issued_tokens()
    return {**out, "issued": issued} if issued else out


@router.post("/nodes", status_code=201, responses=_ERRORS)
def create_node(body: NodeIn, s: Session = Depends(_session),
                auth: AuthContext = Depends(get_auth)) -> Dict[str, Any]:
    try:
        return _issuing(auth, s.create, content_type=body.content_type, context=body.context,
                        content=body.content, parent=body.parent, before=body.before)
    except ValueError as bad:
        raise HTTPException(422, str(bad)) from None


@router.put("/nodes/{node_id}", responses={**_ERRORS, 412: {"description": ERROR_DESCRIPTIONS[412]}})
def update_node(node_id: str, body: NodeUpdate, s: Session = Depends(_session),
                auth: AuthContext = Depends(get_auth),
                if_match: Optional[str] = Header(None, description="The version a read answered; "
                                                 "a node no longer at it is 412, unchanged.")
                ) -> Dict[str, Any]:
    try:
        return _issuing(auth, s.update, node_id, context=body.context, content=body.content,
                        if_match=if_match.strip('"') if if_match else None)
    except Stale as exc:
        raise HTTPException(412, {"current": exc.current}) from None


@router.post("/nodes/{node_id}/children", status_code=201, responses=_ERRORS)
def place(node_id: str, body: PlaceIn, s: Session = Depends(_session)) -> Dict[str, Any]:
    """Hold ``body.node`` in this container as well; needs Create here and Read on it."""
    try:
        return _found(s.place, node_id, body.node, before=body.before)
    except ValueError as bad:
        raise HTTPException(409, str(bad)) from None


@router.put("/nodes/{node_id}/children/order",
            responses={**_ERRORS, 412: {"description": ERROR_DESCRIPTIONS[412]}})
def move(node_id: str, body: OrderIn, s: Session = Depends(_session)) -> Dict[str, Any]:
    """Move members, in the order given, to sit just before ``body.before`` (last when absent);
    needs Update on the container. Answers the order version a later move names."""
    try:
        return _found(s.move, node_id, body.ids, before=body.before, version=body.order_version)
    except Stale as exc:
        raise HTTPException(412, {"current": int(exc.current)}) from None
    except ValueError as bad:
        raise HTTPException(422, str(bad)) from None


@router.delete("/nodes/{node_id}/children/{child_id}", responses=_ERRORS)
def unplace(node_id: str, child_id: str, s: Session = Depends(_session)) -> Dict[str, Any]:
    """Take the member out of this container: Evict here, or Delete on it for the container it
    was made in, where it goes to Trash when nothing else holds it."""
    return _found(s.unplace, node_id, child_id)


@router.post("/memberships", responses=_ERRORS)
def memberships(body: MembershipIn, s: Session = Depends(_session)) -> Dict[str, Any]:
    """Read or change where nodes are held, as `/artifacts/memberships` does."""
    return s.memberships(body.artifact_ids, add=body.add, remove=body.remove, held=body.held,
                         cleared=body.cleared)


@router.get("/nodes/{node_id}/links", responses=_ERRORS)
def links(node_id: str, direction: str = Query("both", pattern="^(in|out|both)$"),
          s: Session = Depends(_session)) -> Dict[str, List[Dict[str, Any]]]:
    """The node's named links whose other end the person reads."""
    return {"items": _found(s.links, node_id, direction)}


@router.post("/nodes/{node_id}/links", status_code=201, responses=_ERRORS)
def link(node_id: str, body: LinkIn, s: Session = Depends(_session)) -> Dict[str, Any]:
    """Link ``target`` from the node under ``relationship``; needs Update here, Read there."""
    try:
        return _found(s.link, node_id, body.relationship, body.target)
    except ValueError as bad:
        raise HTTPException(422, str(bad)) from None


@router.delete("/nodes/{node_id}/links/{relationship}", responses=_ERRORS)
def unlink(node_id: str, relationship: str, s: Session = Depends(_session)) -> Dict[str, Any]:
    return _found(s.unlink, node_id, relationship)


@router.post("/nodes/{node_id}/trash", responses=_ERRORS)
def trash_node(node_id: str, s: Session = Depends(_session)) -> Dict[str, Any]:
    """Put the node in the person's Trash (archived); needs Delete."""
    return _found(s.trash, node_id)


@router.post("/nodes/{node_id}/untrash", responses=_ERRORS)
def untrash_node(node_id: str, s: Session = Depends(_session)) -> Dict[str, Any]:
    return _found(s.untrash, node_id)


@router.get("/trash", responses=_ERRORS)
def trash(s: Session = Depends(_session)) -> Dict[str, List[Dict[str, Any]]]:
    return {"items": s.trashed()}


@router.delete("/nodes/{node_id}", responses=_ERRORS)
def delete_node(node_id: str, s: Session = Depends(_session)) -> Dict[str, List[str]]:
    """Erase the node and every member reached only through it; needs Delete."""
    return _found(s.delete, node_id)


__all__ = ["core_path", "get_core", "router"]
