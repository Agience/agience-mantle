"""/core: the core's read, list, search and write over HTTP, for a signed-in person.

A thin layer over `mantle.core.service`: the token is checked as everywhere else (`get_auth`),
and a node the person does not reach answers 404, the same as one that does not exist. Only a
person is served here; a grant key, a delegation and a service are not (`DEFERRED` in
`mantle.core`).

The core's file is `MANTLE_CORE_PATH`, by default `mantle-core.db` beside the node's lattice store
(`MANTLE_LATTICE_PATH`); its secret is `core.key` in the node's keys, made with a new store.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from mantle.api.errors import ERROR_DESCRIPTIONS
from mantle.attenuation import ACTIONS, Mask
from mantle.core.generation import DESCRIPTION as GENERATION, Generation
from mantle.core.seal import SealError, make_secret, read_secret
from mantle.core import grants as core_grants, shard
from mantle.core.service import Core, NoBytes, NoStream, NotFound, Session, Stale, StreamFinal
from mantle.core.store import GrantRow, Store
from mantle.search.field_filters import QueryFilterError
from mantle.db import vertex
from mantle.db.reach_journal import GRANT_CT
from mantle.services.dependencies import (AuthContext, get_auth, offload_sync,
                                          is_relay_host, relay_core_allowed)

#: Every /core route needs a signed-in caller; `_session` then admits a person only.
router = APIRouter(prefix="/core", tags=["Core"], dependencies=[Depends(get_auth)])

#: What a /core route answers besides success and a malformed request: 401 credentials not valid,
#: 403 not a person, 404 absent or not reached.
_ERRORS = {c: {"description": ERROR_DESCRIPTIONS[c]} for c in (401, 403, 404)}

logger = logging.getLogger(__name__)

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


class _NodeKeyring:
    """The node's custody of people's master keys: the oracle's own store, read at each use, the
    oracle started at the first. A record is sealed under its owner's key, so it opens on every
    node that holds a custody of that key (`mantle.core.peer`). Where no oracle can run (setup,
    before the node's encryption key exists), it holds no key, and the core seals under
    `core.key` alone."""

    @staticmethod
    def _store():
        from mantle.search.mantle import wiring
        oracle = wiring._oracle_singleton or wiring._build_oracle()
        return getattr(oracle, "_store", None) if oracle is not None else None

    def get(self, principal: str):
        store = self._store()
        return store.get(principal) if store is not None else None

    def put(self, principal: str, key: bytes) -> None:
        store = self._store()
        if store is not None:
            store.put(principal, key)


def to_bus(event: str, node: Dict[str, Any], container: str, actor: str) -> None:
    """Announce a core write on the node's event bus, as the current store's boundary announces
    its own (`db.doc_boundary.emit_artifact_change`): the node's id, root and type, addressed to
    its container, with no record. Each subscriber is sent it only where it reads the node. The
node has no row in the current store, so the event is kept on the feed under `CORE_ORIGIN`."""
    from mantle.events import event_bus
    from mantle.events.row_feed import CORE_ORIGIN
    event_bus.emit_artifact_event_sync(container, event, {"artifact": node}, actor_id=actor,
                                       origin=CORE_ORIGIN)
    from mantle.mesh import rounds
    rounds.nudge()          # the mesh daemon's next round carries the write to the peers


def before_erase(session, nodes) -> None:
    """Before a delete erases a same-as link, the grants a share to a person made through it end
    (`services.person_share.unjoin`). A revoke that fails raises, so the delete is refused and the
    link stays until a delete revokes them."""
    from mantle.services import person_share
    links = [n for n, content_type in nodes if content_type == person_share.SAME_AS]
    if links:
        from mantle.services import authority_ledger
        person_share.unjoin(authority_ledger._store_db(), session, links)


def key_closed(request: Request, exc: Exception) -> JSONResponse:
    """A write the person's key must seal, made while it is closed (`principal_custody.KeyClosed`):
    409, as `/custody/open` answers, so the app asks the person to open it."""
    return JSONResponse(status_code=409, content={"detail": {"error": "key_closed", "message": str(exc)}})


def get_core() -> Core:
    global _core
    if _core is None:
        with _lock:
            if _core is None:
                from mantle.config import keys_dir
                kd, path = str(keys_dir()), core_path()
                core = Core(_open(path, kd), lambda: read_secret(kd), keyring=_NodeKeyring(),
                            on_change=to_bus, before_erase=before_erase)
                shard.ensure(core)
                _core = core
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


def with_inbox(core: Core, person: str) -> None:
    """Make ``person``'s Inbox on the core when they have none there, under the id the current
    store gives it (`inbox_workspace_id`), so making it twice makes one. Their Inbox is that node,
    else an own workspace named Inbox: an account made before the Inbox has workspaces of its own,
    named otherwise or not at all, and gets one here, as `inbox_of` reads it in the current store. Sign-in provisions the Inbox in the current store, and the core holds only
    what was migrated into it, so a person who signed up since has none on the core until this
    makes it. Checked once per person per core in this process."""
    seen = core.inboxed
    if person in seen:
        return
    from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
    from mantle.services.seed_provisioning.user_provisioning import INBOX_NAME, inbox_workspace_id
    session = core.session(person)
    named = any(r.get("created_by") == person
                and str((r.get("context") or {}).get("title") or "").strip().casefold()
                == INBOX_NAME.casefold()
                for r in session.roots(content_type=WORKSPACE_CONTENT_TYPE))
    nid = inbox_workspace_id(person)
    if not named and core.store.node(nid) is None:
        try:
            session.create(content_type=WORKSPACE_CONTENT_TYPE, context={"title": INBOX_NAME},
                           node_id=nid)
        except Exception:  # noqa: BLE001 — made meanwhile by another request: that one is kept
            if core.store.node(nid) is None:
                raise
    seen.add(person)


def session_of(auth: AuthContext, core: Core) -> Session:
    """The core's view for ``auth``: its person's, held to a credential's reach and actions when
    it carries them (a Key's), by the rule the current store applies (`reach_seeds`). A grant key
    acts for the person who issued it, held to its grants: an action starts only from a resource
    one of them allows it on. A new root the key makes is its issuer's, and the key holds it with
    its own bits, a row in the core beside the owner's grant, so the key reaches what it made and
    never more than it was given."""
    from mantle.entities.grant import mask_of
    from mantle.services.dependencies import (job_reach_of, reach_actions_of, reach_by_of,
                                              reach_seeds, scope_actions_of)
    issuer = getattr(auth.bearer_grant, "granted_by", None)
    if auth.principal_type == "grant_key" and issuer:
        key = auth.bearer_grant
        bits = mask_of(key)
        grants = [g for g in auth.grants or () if g.resource_id]
        # The roots this key made: held in the core beside their owner's grant, one row each
        # carrying the key's own bits, so the key reaches them on every request after.
        holder = f"key:{key.id}"
        made = {r.resource: Mask(r.mask) for r in core.store.grants_of_on(holder, core.store.held_by(holder))}

        def joins(root: str) -> None:
            core.store.put_grant(GrantRow(f"made:{key.id}:{root}", holder, root, bits.code, "active"))
            made[root] = bits

        return core.session(str(issuer), lambda action: frozenset(
            [str(g.resource_id) for g in grants if mask_of(g).allows(action)]
            + [r for r, m in made.items() if m.allows(action)]), made_root=joins)
    if auth.principal_type not in _PEOPLE or not auth.user_id:
        raise HTTPException(403, "the core serves a person, or a credential acting for one")
    reach, scoped = job_reach_of(auth), scope_actions_of(auth)
    if reach is None:
        with_inbox(core, auth.user_id)
        base = None
    else:
        actions, by = reach_actions_of(auth), reach_by_of(auth)
        told = _told(core, reach)
        base = lambda action: told(action, reach_seeds(action, reach, actions, by))  # noqa: E731
    if scoped is None:
        return core.session(auth.user_id, base)
    # An agent's provider token: the actions its scopes name, and no other.
    return core.session(auth.user_id, lambda action: (
        (base(action) if base else None) if action in scoped else frozenset()))


def _told(core: Core, reach):
    """How a held credential's Read reaches each of its collections' instructions artifacts too:
    whatever it may do in a collection, it may read how to (architecture section 58)."""
    from mantle.services.collection_instructions import FIELD
    named: list = []

    def told(action: str, seeds):
        if action != "read" or seeds is None:
            return seeds
        if not named:
            for r in reach or ():
                ctx = (core.document(str(r)) or {}).get("context")
                i = ctx.get(FIELD) if isinstance(ctx, dict) else None
                named.append(i.strip() if isinstance(i, str) and i.strip() else "")
        return frozenset(seeds) | {i for i in named if i}
    return told


#: The people this process has seen provisioned (`provisioned`).
_provisioned: set = set()


def _job_reach_of(auth: AuthContext):
    from mantle.services.dependencies import job_reach_of
    return job_reach_of(auth)


def _signed_in_as_themselves(auth: AuthContext) -> bool:
    """The person's own sign-in: no persona or agent acting for them, no key, no job."""
    return (auth.principal_type == "user" and bool(auth.user_id) and not auth.actor
            and not getattr(auth, "host_id", None) and not getattr(auth, "token_artifact", None)
            and _job_reach_of(auth) is None)


def provisioned(auth: AuthContext) -> None:
    """Provision the person's account on their own first request here, as their first listing
    through `/artifacts` does (`provision_user`): their Inbox, the seeded grants and the
    platform's operators. The web signs in through the core, so without this a person never
    listed through `/artifacts` was first provisioned under a persona's delegation, which Origin
    refuses. Once per person per process; a failure is tried again on their next
    request."""
    person = str(auth.user_id or "")
    if person in _provisioned or not _signed_in_as_themselves(auth):
        return
    from mantle.db import backend
    from mantle.services.seed_provisioning import account_made, provision_user
    try:
        db = backend.store_handle()
        if not account_made(db, person):
            provision_user(db, user_id=person, email=getattr(auth, "email", None),
                           name=getattr(auth, "name", None),
                           tenant=getattr(auth, "authority", None))
            logger.info("first core sign-in provisioned %s", person)
        _provisioned.add(person)
    except Exception:  # noqa: BLE001 — the request goes on; the next one tries again
        logger.warning("first core sign-in: provisioning %s failed", person, exc_info=True)


def _session(auth: AuthContext = Depends(get_auth), core: Core = Depends(get_core)) -> Session:
    provisioned(auth)
    return session_of(auth, core)


def _found(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except NotFound:
        raise HTTPException(404, "not found") from None


class VectorIn(BaseModel):
    values: List[float]
    space_id: str
    model_id: Optional[str] = Field(None, description="The model that made it; the space names it "
                                    "when omitted.")


#: A write's vectors: the writer's embeddings of what it stores, one or more in each space (the core
#: never embeds). A search with a vector in that space ranks the node at its nearest.
VECTORS = Field(None, description="The writer's embeddings of this content: one or more in "
                "each space, such as one per passage; a search ranks the node at its nearest.")


class NodeIn(BaseModel):
    content_type: str = "text/markdown"
    context: Dict[str, Any] = Field(default_factory=dict)
    content: Any = None
    parent: Optional[str] = None
    before: Optional[str] = Field(None, description="Make it just before this member of parent.")
    generation: Optional[Generation] = Field(None, description=GENERATION)
    vectors: Optional[List[VectorIn]] = VECTORS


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
    generation: Optional[Generation] = Field(None, description=GENERATION)
    vectors: Optional[List[VectorIn]] = VECTORS


#: The most segments one append carries.
APPEND_CHUNKS_MAX = 1000


class SegmentIn(BaseModel):
    text: Optional[str] = Field(None, description="The segment's text, added after the stream's last.")
    chunks: Optional[List[str]] = Field(
        None, max_length=APPEND_CHUNKS_MAX,
        description="Several segments' texts, added in order in one request: a stream sends what "
                    "it buffered in about a second as one append.")

    def texts(self) -> List[str]:
        """The segments this append adds: ``text``, then ``chunks``; at least one."""
        out = ([self.text] if self.text is not None else []) + list(self.chunks or [])
        if not out:
            raise HTTPException(422, "an append carries `text` or `chunks`")
        return out


@router.get("/nodes/{node_id}", responses=_ERRORS)
def read_node(node_id: str, s: Session = Depends(_session),
              auth: AuthContext = Depends(get_auth)) -> Dict[str, Any]:
    node = _found(s.read, node_id)
    relay_core_allowed(auth, node=node)
    return node


@router.get("/nodes/{node_id}/children", responses=_ERRORS)
def list_children(node_id: str, after: str = "", limit: int = Query(50, ge=1, le=200),
                  state: str = Query("live", pattern="^(live|archived)$",
                                     description="live members, or archived: those kept "
                                                 "archived (Trash is listed by GET /trash)."),
                  s: Session = Depends(_session)) -> Dict[str, Any]:
    return _found(s.list, node_id, after=after, limit=limit, archived=state == "archived")


@router.get("/store-keys", responses=_ERRORS)
def store_keys(s: Session = Depends(_session)) -> Dict[str, List[str]]:
    """The context keys the store owns: a client's write never sets one, and an update keeps the
    stored value. An editor shows them read-only."""
    from mantle.services.mint_context import SERVER_OWNED_KEYS
    return {"keys": sorted(SERVER_OWNED_KEYS)}


@router.get("/roots", responses=_ERRORS)
def roots(content_type: Optional[str] = None, s: Session = Depends(_session),
          auth: AuthContext = Depends(get_auth)) -> Dict[str, List[Dict[str, Any]]]:
    relay_core_allowed(auth, roots_of=content_type)
    return {"items": s.roots(content_type=content_type)}


@router.get("/visible", responses=_ERRORS)
def visible(content_type: List[str] = Query(..., min_length=1),
            action: str = Query("read", json_schema_extra={"enum": list(ACTIONS)},
                                description="The action the person may do to each node listed: "
                                + ", ".join(ACTIONS) + "."),
            named: Optional[str] = Query(None, description="Only the nodes whose title holds "
                                         "this text, case aside."),
            s: Session = Depends(_session)) -> Dict[str, List[Dict[str, Any]]]:
    if action not in ACTIONS:
        raise HTTPException(422, f"action is one of {', '.join(ACTIONS)}")
    return {"items": s.visible(content_type, action=action, named=named)}


@router.post("/batch", responses=_ERRORS)
def batch(body: BatchIn, s: Session = Depends(_session)) -> Dict[str, List[Dict[str, Any]]]:
    return {"items": s.batch(body.ids)}


@router.get("/search", responses=_ERRORS)
def search(q: str = Query(..., min_length=1), limit: int = Query(20, ge=1, le=100),
           s: Session = Depends(_session)) -> Dict[str, List[Dict[str, Any]]]:
    try:
        return {"items": s.search(q, limit=limit)}
    except QueryFilterError as e:
        raise HTTPException(400, str(e)) from None


class SearchIn(BaseModel):
    q: str = Field("", description="The query, in the search language.")
    limit: int = Field(20, ge=1, le=100)
    vector: Optional[List[float]] = Field(None, description="The query's embedding in "
                                          "`space_id`, which joins the vector arm to the words'.")
    space_id: Optional[str] = None


@router.post("/search", responses=_ERRORS)
def search_by(body: SearchIn, s: Session = Depends(_session)) -> Dict[str, List[Dict[str, Any]]]:
    """`GET /search` with a query vector: the union of the two arms (`Session.search`)."""
    from mantle.api.vectors import VectorIngressError
    try:
        return {"items": s.search(body.q, limit=body.limit, vector=body.vector,
                                  space_id=body.space_id)}
    except QueryFilterError as e:
        raise HTTPException(400, str(e)) from None
    except VectorIngressError as e:
        raise HTTPException(422, str(e)) from None


def _issuing(auth: AuthContext, fn, *args, **kwargs) -> Dict[str, Any]:
    """Run a write as ``auth``, so its type's stamps speak at its level, and answer a token it
    issued once, under ``issued`` (`services.on_create`)."""
    from mantle.services import on_create
    with on_create.creating_as(auth):
        out = _found(fn, *args, **kwargs)
        issued = on_create.issued_tokens()
    return {**out, "issued": issued} if issued else out


def _vectors_of(body: BaseModel) -> Optional[List[Dict[str, Any]]]:
    return [v.model_dump() for v in body.vectors] if body.vectors else None


@router.post("/nodes", status_code=201, responses=_ERRORS)
def create_node(body: NodeIn, s: Session = Depends(_session),
                auth: AuthContext = Depends(get_auth)) -> Dict[str, Any]:
    relay_core_allowed(auth, create=body.model_dump())
    try:
        return _issuing(auth, s.create, content_type=body.content_type, context=body.context,
                        content=body.content, parent=body.parent, before=body.before,
                        vectors=_vectors_of(body),
                        generation=body.generation.model_dump(exclude_none=True)
                        if body.generation else None)
    except ValueError as bad:
        raise HTTPException(422, str(bad)) from None


@router.put("/nodes/{node_id}", responses={**_ERRORS, 412: {"description": ERROR_DESCRIPTIONS[412]}})
def update_node(node_id: str, body: NodeUpdate, s: Session = Depends(_session),
                auth: AuthContext = Depends(get_auth),
                if_match: Optional[str] = Header(None, description="The version a read answered; "
                                                 "a node no longer at it is 412, unchanged.")
                ) -> Dict[str, Any]:
    if is_relay_host(auth):
        relay_core_allowed(auth, node=_found(s.read, node_id), update=body.model_dump())
    try:
        return _issuing(auth, s.update, node_id, context=body.context, content=body.content,
                        if_match=if_match.strip('"') if if_match else None,
                        vectors=_vectors_of(body),
                        generation=body.generation.model_dump(exclude_none=True)
                        if body.generation else None)
    except Stale as exc:
        raise HTTPException(412, {"current": exc.current}) from None
    except ValueError as bad:
        raise HTTPException(422, str(bad)) from None


@router.post("/nodes/{node_id}/segments", status_code=201,
             responses={**_ERRORS, 409: {"description": "The stream is finalised."}})
def append_segment(node_id: str, body: SegmentIn, s: Session = Depends(_session),
                   auth: AuthContext = Depends(get_auth)) -> Dict[str, Any]:
    """Add segments to the end of a node (Update): ``text``, or ``chunks`` in order in one
    request. Each is sealed, searchable at once, and kept apart from the node, so an append writes
    no version. A read joins the segments in order."""
    texts = body.texts()
    if is_relay_host(auth):
        relay_core_allowed(auth, node=_found(s.read, node_id),
                           update={"context": None, "content": "\n".join(texts)})
    try:
        return _found(s.append_many, node_id, texts)
    except StreamFinal:
        raise HTTPException(409, "the stream is finalised; it takes no appends") from None


@router.post("/nodes/{node_id}/finalise",
             responses={**_ERRORS, 409: {"description": "The node was never appended to."}})
def finalise_stream(node_id: str, s: Session = Depends(_session),
                    auth: AuthContext = Depends(get_auth)) -> Dict[str, Any]:
    """Join a stream's segments into its content, as one version, and stop its appends:
    ``stream`` answers ``{state: "final", segments, sha256}``. A finalised stream answers as it
    is; a node never appended to has no stream, and is refused."""
    if is_relay_host(auth):
        relay_core_allowed(auth, node=_found(s.read, node_id), update={"context": None, "content": None})
    try:
        return _found(s.finalise, node_id)
    except NoStream:
        raise HTTPException(409, "the artifact was never appended to; it has no stream to finalise") from None


@router.get("/nodes/{node_id}/versions", responses=_ERRORS)
def versions(node_id: str, s: Session = Depends(_session)) -> Dict[str, List[Dict[str, Any]]]:
    """The node's earlier versions, newest first: what History lists."""
    return {"items": _found(s.versions, node_id)}


@router.get("/nodes/{node_id}/versions/{version}", responses=_ERRORS)
def read_version(node_id: str, version: str, s: Session = Depends(_session)) -> Dict[str, Any]:
    """The node as it was at ``version``."""
    return _found(s.version, node_id, version)


@router.post("/nodes/{node_id}/versions/{version}/restore", responses=_ERRORS)
def restore_version(node_id: str, version: str, s: Session = Depends(_session),
                    auth: AuthContext = Depends(get_auth)) -> Dict[str, Any]:
    """Write ``version`` back as the node's newest version; needs Update on it."""
    return _issuing(auth, s.restore, node_id, version)


# -- a node's file: uploaded into a container, read back under the node's reach ---------

class UploadIn(BaseModel):
    filename: str = Field(..., min_length=1)
    content_type: Optional[str] = None
    size: Optional[int] = Field(None, ge=0)
    context: Dict[str, Any] = Field(default_factory=dict)
    before_id: Optional[str] = Field(None, description="Make it just before this member.")


class UploadStatusIn(BaseModel):
    status: Optional[str] = Field(None, pattern="^(pending|uploading|complete|failed)$")
    progress: Optional[float] = Field(None, ge=0, le=1)


def _file_url(node_id: str) -> str:
    return f"/core/nodes/{node_id}/content"


@router.post("/nodes/{node_id}/uploads", status_code=201, responses=_ERRORS)
def upload(node_id: str, body: UploadIn, s: Session = Depends(_session),
           auth: AuthContext = Depends(get_auth)) -> Dict[str, Any]:
    """Make a file's node inside ``node_id`` (needs Create there), its upload pending: the
    answer names where its bytes go, a ``PUT`` of them to ``url``."""
    made = _issuing(auth, s.upload, node_id, filename=body.filename, content_type=body.content_type,
                    size=body.size, context=body.context, before=body.before_id)
    return {"upload_id": made["id"], "mode": "proxied", "url": _file_url(made["id"]), "method": "PUT",
            "key": None, "artifact": made}


@router.patch("/nodes/{node_id}/upload", responses=_ERRORS)
def upload_status(node_id: str, body: UploadStatusIn, s: Session = Depends(_session),
                  auth: AuthContext = Depends(get_auth)) -> Dict[str, Any]:
    """Record an upload's progress or its end; needs Update."""
    return _issuing(auth, s.upload_status, node_id, status=body.status, progress=body.progress)


@router.put("/nodes/{node_id}/content", responses={**_ERRORS, 413: {"description": "Too large."}})
async def put_file(node_id: str, request: Request, s: Session = Depends(_session),
                   auth: AuthContext = Depends(get_auth)) -> Dict[str, Any]:
    """The node's file, as the raw body: sealed under its root and held by content address, which
    completes its upload. Needs Update."""
    from mantle.shard.content import max_content_bytes
    limit = max_content_bytes()
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise HTTPException(413, f"a file is at most {limit} bytes on this node")
    data = await request.body()
    if len(data) > limit:
        raise HTTPException(413, f"a file is at most {limit} bytes on this node")
    try:
        return await offload_sync(_issuing, auth, s.put_bytes, node_id, data)
    except NoBytes as exc:
        raise HTTPException(503, str(exc)) from None


@router.get("/nodes/{node_id}/content-url", responses=_ERRORS)
def file_url(node_id: str, s: Session = Depends(_session)) -> Dict[str, Any]:
    """Where the node's file is read from: a path on this node, never a signed link. 404 when the
    node holds no file, or is not read."""
    if not _found(s.has_bytes, node_id):
        raise HTTPException(404, "not found")
    return {"url": _file_url(node_id), "expires_in": None}


@router.get("/nodes/{node_id}/content", response_class=Response, responses=_ERRORS)
def read_file(node_id: str, request: Request,
              disposition: str = Query("attachment", pattern="^(attachment|inline)$"),
              s: Session = Depends(_session)) -> Response:
    """The node's file, opened on this node; needs Read. A node read that holds no file is 404,
    as one not read is."""
    from mantle.shard.content import content_disposition
    try:
        data, ctx, media = _found(s.bytes_of, node_id)
    except NoBytes:
        raise HTTPException(404, "not found") from None
    headers = {"Content-Security-Policy": "sandbox"}
    sha = ctx.get("content_sha256")
    if sha:
        headers["ETag"] = f'"{sha}"'
        if request.headers.get("if-none-match", "").strip() in (f'"{sha}"', sha, "*"):
            return Response(status_code=304, headers={"ETag": headers["ETag"]})
    if ctx.get("filename"):
        headers["Content-Disposition"] = content_disposition(disposition, str(ctx["filename"]))
    return Response(content=data, media_type=media or "application/octet-stream", headers=headers)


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


class VouchIn(BaseModel):
    parent: str = Field(..., description="The collection of the voucher's the vouch is kept in: it is "
                                         "as visible as that collection.")
    statement: Dict[str, Any] = Field(..., description="The vouch `{voucher, person, how, at}` signed by "
                                                       "the voucher's passkey (`sig.webauthn`), as `mantle.vouch` reads it.")


@router.post("/vouches", status_code=201, responses=_ERRORS)
def record_vouch(body: VouchIn, s: Session = Depends(_session)) -> Dict[str, Any]:
    """Record a vouch the caller's own passkey signed (architecture section 59). It is no grant."""
    from mantle.services import vouches
    from mantle.slip import SlipRefused
    try:
        return _found(vouches.record, s.principal, body.parent, body.statement)
    except SlipRefused as refused:
        raise HTTPException(422, str(refused)) from None


@router.get("/vouches/distance", responses=_ERRORS)
def trust_distance(of: str = Query(..., description="The sign-in principal to place in the caller's graph."),
                   s: Session = Depends(_session)) -> Dict[str, Any]:
    """How far ``of`` is from the caller, read from the vouches the caller can read: 1, 2 or null
    (unknown)."""
    from mantle.services import vouches
    return {"of": of, "distance": vouches.distance(s.principal, of)}


@router.post("/nodes/{node_id}/trash", responses=_ERRORS)
def trash_node(node_id: str, s: Session = Depends(_session)) -> Dict[str, Any]:
    """Put the node in the person's Trash (archived); needs Delete."""
    return _found(s.trash, node_id)


@router.post("/nodes/{node_id}/untrash", responses=_ERRORS)
def untrash_node(node_id: str, s: Session = Depends(_session)) -> Dict[str, Any]:
    return _found(s.untrash, node_id)


@router.post("/nodes/{node_id}/archive", responses=_ERRORS)
def archive_node(node_id: str, s: Session = Depends(_session)) -> Dict[str, Any]:
    """Keep the node archived for good, listed under its container's archived members and never
    purged; needs Update (and Delete when it is in Trash)."""
    return _found(s.archive, node_id)


@router.post("/nodes/{node_id}/unarchive", responses=_ERRORS)
def unarchive_node(node_id: str, s: Session = Depends(_session)) -> Dict[str, Any]:
    """Make a kept-archived node live again; needs Update."""
    return _found(s.unarchive, node_id)


@router.get("/trash", responses=_ERRORS)
def trash(s: Session = Depends(_session)) -> Dict[str, List[Dict[str, Any]]]:
    return {"items": s.trashed()}


@router.delete("/nodes/{node_id}", responses=_ERRORS)
def delete_node(node_id: str, s: Session = Depends(_session)) -> Dict[str, Any]:
    """Erase the node and every member reached only through it, every version and every file
    blob no other row names; needs Delete. Answers the ids `deleted`, the `blobs` removed and the
    `shared_blobs` kept because another row names them."""
    return _found(s.delete, node_id)


# -- a shard following a root ---------------------------------------------------------------
# What a shard reads of this core to follow one root it reaches (`mantle.core.peer`): the digest
# of that root's rows, a bucket's keys, the rows by key, and a wait on this core's change mark.
# The rows stay sealed; a grant is sent signed only by the node holding the mesh authority key.


class RowsIn(BaseModel):
    keys: List[str] = Field(default_factory=list, max_length=500)


def _peer_of(root_id: str, s: Session = Depends(_session),
             core: Core = Depends(get_core)):
    from mantle.core.peer import CorePeer
    node = core.store.node(root_id)
    if node is None or node.root_id != root_id:
        raise HTTPException(404, "not found")
    _found(s.read, root_id)
    return CorePeer.of(core.store, scope=root_id, core=core)


@router.get("/peer/{root_id}/digest", responses=_ERRORS)
def peer_digest(buckets: int = Query(256, ge=1, le=4096), peer=Depends(_peer_of)) -> Dict[str, Any]:
    """The digest of the root's rows: per bucket, the XOR of its rows' marks, in hex."""
    return {"buckets": [format(m, "x") for m in peer.digest(buckets)]}


@router.get("/peer/{root_id}/keys/{bucket}", responses=_ERRORS)
def peer_keys(bucket: int, buckets: int = Query(256, ge=1, le=4096),
              peer=Depends(_peer_of)) -> Dict[str, Any]:
    """The keys and fingerprints of the root's rows in one bucket."""
    return {"keys": peer.keys(bucket, buckets)}


@router.post("/peer/{root_id}/rows", responses=_ERRORS)
def peer_rows(body: RowsIn, peer=Depends(_peer_of)) -> Dict[str, Any]:
    """The root's rows by key, sealed as they are kept."""
    return {"rows": peer.rows(body.keys)}


class RowsApply(BaseModel):
    rows: List[Dict[str, Any]] = Field(default_factory=list, max_length=500)


@router.post("/peer/{root_id}/apply", responses=_ERRORS)
def peer_apply(root_id: str, body: RowsApply, s: Session = Depends(_session),
               peer=Depends(_peer_of)) -> Dict[str, Any]:
    """The rows the caller wrote under this root on a node of its own, applied here as its own
    writes (`mantle.core.peer.owners_writes`): a node it may update, or a new node of the root
    where it may create, with its versions, segments, stream, edges and links. A grant, a root's
    owner and a row outside the root are refused and counted."""
    from mantle.core.peer import owners_writes
    rows, refused = owners_writes(peer.store, root_id, body.rows, s.reach.can)
    return {"applied": peer.apply(rows) if rows else 0, "refused": refused}


@router.get("/peer/{root_id}/wait", responses=_ERRORS)
def peer_wait(mark: Optional[int] = Query(None), timeout: float = Query(25.0, ge=0, le=60),
              peer=Depends(_peer_of)) -> Dict[str, Any]:
    """This core's change mark: at once with no ``mark``, else once it is no longer ``mark``, or
    after ``timeout`` seconds."""
    return {"mark": peer.mark() if mark is None else peer.wait(mark, timeout)}


__all__ = ["core_path", "get_core", "router"]
