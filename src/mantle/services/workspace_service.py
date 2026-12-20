# services/workspace_service.py
#
# Unified Artifact Store service layer.
#
# In the unified model a "workspace" is just a Collection with
# `content_type == "application/vnd.agience.workspace+json"`. Artifacts live
# in a single `artifacts` table and carry a `state` in {live, archived}. Every write
# writes `live`; archiving is a state flip, and no data is copied.
#
# Consumers still call `workspace_service.*` with `workspace_id` — that id
# is the collection_id. `db` and `store_db` / `workspace_db` / `collection_db`
# parameters are all the same the lattice handle.

import json
import logging

from mantle.db import seq as _seq
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from mantle.db.store import Database
from fastapi import HTTPException, status

from mantle.entities.grant import Grant as GrantEntity
from mantle.entities.artifact import Artifact as ArtifactEntity
from mantle.entities.collection import (
    Collection as CollectionEntity,
    WORKSPACE_CONTENT_TYPE,
    COLLECTION_CONTENT_TYPE,
)

import mantle.db.backend as store
from mantle.db.backend import after_key, mid_key
from mantle.db.constants import state_of
from mantle.db import doc_boundary as _boundary
from mantle.services import mint_context as _mc
from mantle.services import storage_room as _room
import mantle.events.event_bus as event_bus
from mantle.services import artifact_erasure as _erasure
from mantle.services.artifact_erasure import erase_artifact

logger = logging.getLogger(__name__)


# Workspaces are collections with this content type.
WORKSPACE_MIME = WORKSPACE_CONTENT_TYPE



# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_json_str(d: Optional[dict]) -> str:
    return json.dumps(d or {}, separators=(",", ":"), ensure_ascii=False)


def _safe_parse_context(context_json: Optional[str]) -> Dict[str, Any]:
    if not context_json:
        return {}
    try:
        parsed = json.loads(context_json)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _emit_event(collection_id: str, name: str, payload: dict, *, actor_id: Optional[str] = None) -> None:
    # artifact.created / artifact.updated are emitted at the write chokepoint
    # (`db.doc_boundary.emit_artifact_change`), so every write — raw or service —
    # is covered exactly once. This helper only forwards events the db path
    # doesn't (deletes carry the container context the db delete path lacks).
    if name in ("artifact.created", "artifact.updated"):
        return
    try:
        event_bus.emit_artifact_event_sync(collection_id, name, payload, actor_id=actor_id)
    except Exception:
        logger.debug("event bus emit failed", exc_info=True)


def _deleted(artifact_id: str, doc: Any = None) -> dict:
    """The payload of an `artifact.deleted` event: the id, with the type and creator of the doc
    that went.

    A delete is announced after the doc is gone, so the service reads them from the doc it held
    before the delete. A subscriber that filters the feed by type, or keeps a record per creator,
    then sees the deletes of the artifacts it saw made. A doc the service never read leaves them
    out."""
    if doc is not None and not isinstance(doc, dict):
        doc = doc.to_dict() if hasattr(doc, "to_dict") else vars(doc)
    doc = doc or {}
    content_type = doc.get("content_type")
    if content_type is None:
        ctx = doc.get("context")
        if isinstance(ctx, str):
            try:
                ctx = json.loads(ctx)
            except ValueError:
                ctx = None
        if isinstance(ctx, dict):
            content_type = ctx.get("content_type")
    payload = {"artifact_id": artifact_id}
    if content_type:
        payload["content_type"] = content_type
    if doc.get("created_by"):
        payload["created_by"] = doc["created_by"]
    return payload


# ---------------------------------------------------------------------------
# Workspace (= collection) CRUD
# ---------------------------------------------------------------------------

def _mint_container_context(db, container_id, content_type, content, context, minted=None):
    """The db-level mint context for a container create. See `services/mint_context`.

    ``minted`` is the router's mint, handed over as a `mint_context.Minted`; it is used as is.
    Without one — an in-process caller that did not come through the router — this mints, with
    ``context``'s keys at the top level. ``context`` never decides whether a mint happened: its
    server-owned keys are a writer's claim and are removed (`mint_context.client_part`).

    A description must never fail a write, so a failed mint stores the writer's own keys, with
    the server-owned ones still removed, and the coverage gate reports the miss.
    """
    import json as _json
    if isinstance(minted, _mc.Minted):
        return _json.dumps(minted.context())
    try:
        made = _mc.mint(db, artifact_id=container_id, content_type=content_type,
                        content=content, collection_id=None,
                        caller=_mc.client_part(context, allow=_mc.CLAIMABLE_ON_CREATE) or None)
        return _json.dumps(made)
    except Exception:  # noqa: BLE001
        logger.warning("mint_context failed on a container create; the writer's own keys stand",
                       exc_info=True)
        return _mc.with_client_keys({}, _mc.client_part(context))


def _in_one_batch(fn):
    """One operation's changes to reach go to the authority as one batch, so a creation and its
    creation grant are co-signed together (`reach_journal.batch`)."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        from mantle.db import reach_journal as _rj
        with _rj.batch():
            return fn(*args, **kwargs)
    return wrapper


@_in_one_batch
def create_container(
    db: Database,
    user_id: str,
    content_type: Optional[str] = None,
    name: Optional[str] = None,
    context: str = "",
    content: str = "",
    description: Optional[str] = None,
    vector=None,
    artifact_id: Optional[str] = None,
    minted=None,
) -> CollectionEntity:
    """Create a TOP-LEVEL container artifact (no parent) and grant the creator
    full CRUDEASIO.

    This is Mantle's direct *container primitive* — the one create path that does
    NOT require an existing ``container_id`` (unlike ``POST /artifacts``, which
    inserts a child into a container). A container is just an artifact other
    artifacts can be added to; ``content_type`` is the opaque label that an
    application uses to distinguish workspace / collection / domain containers.
    The gateway routes ``native`` container-create operations here (Phase 5).

    ``vector`` is a validated:class:`api.vectors.SuppliedVector` when the writer sent
    one — it rides this write into the semantic arm. ``None`` is the ordinary case and
    changes nothing.

    ``artifact_id`` pins the new artifact's id instead of minting a ``uuid4``. The only
    supplier is the router's ``identity`` path (`services/artifact_identity`), which derives it
    from the acting principal and a caller-chosen natural key — so it is already bound to this
    caller and cannot name another principal's artifact. It is NOT a general "let the client
    choose an id" seam: a raw client-chosen id would be exactly the collision the derivation
    exists to make unconstructable.
    """
    container_id = artifact_id or str(uuid.uuid4())

    # The primitive stamps context too, because the router is not the only door.
    # `routers/artifacts_router` mints context for every external write and hands its mint over as
    # ``minted``. An in-process caller reaches this function directly and skips the router, which
    # is how a corpus gets bulk-ingested straight into the lattice and measures 0% context
    # afterwards, so without a ``minted`` this mints. The mint comes first and the content address
    # is recorded onto it below, so `content_key` and `content_cas_ref` sit at the top level where
    # the content routes and `mirror_drain` read them.
    context = _mint_container_context(db, container_id, content_type, content, context,
                                      minted=minted)

    # A collection is an artifact, so its body is addressed like any other: it goes through
    # `_store_content_in_s3` rather than being handed to the entity directly, which is what keeps
    # a collection from being the one kind of artifact still carrying bytes in its row.
    #
    # A container is self-rooted, so its own id is the collection its content key scopes to.
    cas_ref: Optional[str] = None
    if content:
        # `creator_id` is what authorizes the instant before this container's own owner grant
        # exists — see `oracle._authorize`'s create base case. The principal stays the CREATOR,
        # which is what `doc_boundary.decrypt_artifact_content` derives from on the way back out
        # (`content_key_principal or created_by`); keying to the container instead makes the write
        # succeed and the READ fail, which is how this was found.
        with _seal_for(container_id):
            _key, content, cas_ref = _store_content_in_s3(
                container_id, content, context or "", owner_id=user_id,
                collection_id=container_id, creator_id=user_id)
        context = _record_content_address(context or "", _key, cas_ref)

    # A self-rooted id comes into being at the authority by its root, made by its creator now,
    # and its creation grant goes in the same batch (architecture §51: all access, the
    # creator's included, is by explicit grant issued at creation time). The root is asked for
    # before the row is written, so a root Origin refuses leaves no row behind.
    from datetime import datetime as _dt, timezone as _tz

    from mantle.db import reach_journal as _rj
    with _rj.proof(created_by=str(user_id), created_at=_dt.now(_tz.utc).isoformat()):
        root = _rj.root_entry(container_id)
        root_receipt = _rj.submit(root)

    entity = CollectionEntity(
        id=container_id,
        name=name,
        description=description,
        created_by=user_id,
        content_type=content_type or COLLECTION_CONTENT_TYPE,
        state=CollectionEntity.STATE_LIVE,
        context=context or "",
        content=content or "",
        content_ref=cas_ref,
        created_time=_now_iso(),
        modified_time=_now_iso(),
    )
    store.create_collection(db, entity)
    _rj.confirm_submitted(root, root_receipt, db)            # the row is written now

    # Issue explicit full-CRUDEASIO grant to the creator.
    store.upsert_user_collection_grant(
        db,
        user_id=user_id,
        collection_id=container_id,
        granted_by=user_id,
        can_create=True,
        can_read=True,
        can_update=True,
        can_delete=True,
        can_evict=True,
        can_invoke=True,
        can_add=True,
        can_share=True,
        can_admin=True,
    )

    # The oracle memoizes light-cone decisions; without this, the creator keeps being
    # DENIED content keys on their brand-new container until the TTL lapses.
    try:
        from mantle.search.mantle.wiring import invalidate_grant_cache
        invalidate_grant_cache(user_id)
    except Exception:
        logger.debug("grant-cache invalidation failed", exc_info=True)

    # The container's own collection key, minted as it is created, after its creator's grant.
    from mantle.services.collection_service import ensure_collection_key
    ensure_collection_key(db, entity, user_id)

    # Index AFTER grant + cache-invalidation so the descriptor's cell encryption can mint
    # the container's DEK on the first attempt (see the ordering note above).
    _index_container(db, entity, vector=vector)

    return entity


def _index_container(db: Database, entity: CollectionEntity, *, vector=None) -> None:
    """Index a top-level container artifact, carrying a writer-supplied vector if there is one.

    ``ensure_collection_descriptor`` is the ordinary path and stays the ordinary path. It
    takes no vector, so a container written WITH one calls the same pipeline entry point
    directly rather than through it — one extra argument, not a second indexing path.
    """
    if vector is None:
        from mantle.services.collection_service import ensure_collection_descriptor
        ensure_collection_descriptor(db, entity)
        return
    try:
        from mantle.search.ingest.pipeline_unified import index_artifact
        index_artifact(entity, entity.id, is_head=True, vector=vector)
    except Exception:
        logger.warning("Failed to index container artifact %s", entity.id, exc_info=True)


from mantle.services.new_titles import DEFAULT_WORKSPACE_NAME  # noqa: E402


def create_workspace(
    db: Database,
    user_id: str,
    name: str,
    artifact_id: Optional[str] = None,
) -> CollectionEntity:
    """Create a new workspace (a top-level container with content_type=workspace).

    Thin convenience wrapper over:func:`create_container`. A workspace is a regular
    container artifact and gets a fresh UUID by default.

    ``artifact_id`` pins the id, passing straight through to:func:`create_container` —
    see that function for why this is not a client-chosen-id seam. ID-pinning is a property of
    the primitive, which takes ``artifact_id``, and not a guarantee this wrapper withholds.
    Reading it as a guarantee blocks the fix for a real race
    (`_ensure_inbox_workspace`), so it is corrected rather than worked around.
    """
    return create_container(
        db, user_id, content_type=WORKSPACE_CONTENT_TYPE,
        name=(name or "").strip() or DEFAULT_WORKSPACE_NAME,
        artifact_id=artifact_id,
    )


def list_workspaces(db: Database, user_id: str) -> List[CollectionEntity]:
    """Every workspace inside the user's read light-cone — the containers carrying the workspace
    content type that any active grant reaches.

    Reachability rather than authorship: a workspace shared with the user appears here, and one
    they created but hold no active grant on does not.
    """
    return store.get_collections_by_owner_and_type(db, user_id, WORKSPACE_CONTENT_TYPE)


def get_workspace(
    db: Database,
    user_id: str,
    workspace_id: str,
    required: str = "read",
    *,
    strict: bool = True,
) -> CollectionEntity:
    """Load a workspace, authorizing the caller for *required* (a CRUDEASIO verb).

    Answered by the diamond resolver's one rule: a grant on the workspace or above it on an edge
    that carries the verb, and no deny reaching it.

    Always a 404 (never 403) on refusal — not leaking existence is deliberate. ``strict=False``
    reads the header without its body when the body will not open here: a delete needs no content.
    """
    entity = store.get_collection_by_id(db, workspace_id, strict=strict)
    if not entity:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Workspace not found")
    if not _reaches_for(db, user_id, workspace_id, required):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Workspace not found")
    return entity


def _reaches_for(db: Database, user_id: Optional[str], node_id: str, action: str) -> bool:
    """Does `user_id` reach `node_id` for `action` in the diamond resolver's cone?"""
    if not user_id:
        return False
    from mantle.search.mantle.lightcone import LightConeResolver
    return str(node_id) in LightConeResolver(db).visible_of(str(user_id), [str(node_id)], action)


def get_workspace_unsafe(db: Database, workspace_id: str) -> Optional[CollectionEntity]:
    """The container entity for ``workspace_id`` with NO access check, or ``None`` if absent.

    ``unsafe`` is the whole contract: nothing here consults grants, so this belongs only on
    paths that have already authorized the caller.:func:`get_workspace` is the checked read.
    """
    return store.get_collection_by_id(db, workspace_id)


def update_workspace(
    db: Database,
    user_id: str,
    workspace_id: str,
    name: Optional[str],
    description: Optional[str],
    context: Optional[str] = None,
    vector=None,
    content: Optional[str] = None,
    content_type: Optional[str] = None,
    state: Optional[str] = None,
    caller_context: Optional[str] = None,
    verb: str = "update",
) -> CollectionEntity:
    """Update a top-level artifact's name, description, context, content and/or content_type;
    return the current entity.

    ``caller_context`` is a CLIENT's context, and what a client-facing door passes: it is merged
    over the stored context by `mint_context.merge_caller_update`, which keeps every server-owned
    facet (the mint, the rung, the content address) and replaces only the client's keys.
    ``context`` is the in-process form and is stored as given.

    ``None`` fields are left alone, and the store write plus reindex happen only if something
    actually moved — except that supplying ``vector`` is itself a change, since the writer is
    restating what the container means even when no scalar field differs.

    ``context`` replaces the stored context wholesale (see:func:`update_workspace_context`), and
    a string is parsed as JSON with an unparseable value read as ``{}``. Requires ``verb``:
    ``update``, or ``delete`` when moving to Trash archives through here. Raises
    ``HTTPException(404)`` for a missing workspace or a caller without that verb.

    ``content`` and ``content_type`` are here because a top-level artifact is not always a
    container. :func:`create_container` is the only create path that takes no parent, so every
    artifact written without a ``container_id`` — a note, a transcript, a file a hook captured —
    is created through it with content (see its ``content`` parameter), and lands here on the way
    back out. Without these two, `PATCH /artifacts/{id}` on such an artifact would accept a new
    body, return 200, and silently discard it: the router's top-level branch would have nothing to
    pass the content to. That would make every rewrite a fresh artifact instead of a new version of
    one, so the store would accumulate duplicate copies of the same thing with no way to tell which
    is current — the failure `tests/test_workspace_service.py::test_update_workspace_replaces_content`
    pins. Stored on the entity directly, exactly as ``create_container`` stores it, and
    reindexed through the same ``_index_container`` call the other fields use.

    ``state`` archives and unarchives, and is here for the same reason ``content`` is: it is what
    the router's top-level branch passes the caller's ``state`` to, which is what makes the archive
    mechanism reachable for an artifact created without a ``container_id`` — every note, transcript
    and captured file. Without it a superseded copy can only be deleted, never retired. Pinned by
    ``tests/test_workspace_service.py::test_update_workspace_archives_a_top_level_artifact``.

    Unarchiving returns the artifact to ``live``, whichever non-archived value ``state`` names.
    """
    ws = get_workspace(db, user_id, workspace_id, required=verb)

    # State transitions settle the artifact's segment and return; they never combine with a
    # content edit in one call, because the two answer different questions ("where does this
    # live" vs. "what does it say") and the index move has to be the whole of the write. A call
    # that asks for both is refused (`_refuse_a_combined_transition`) rather than half-applied.
    edits = (name, description, context, vector, content, content_type, caller_context)
    if state == CollectionEntity.STATE_ARCHIVED and ws.state != CollectionEntity.STATE_ARCHIVED:
        _refuse_a_combined_transition(edits)
        ws.state = CollectionEntity.STATE_ARCHIVED
        ws.modified_by = user_id
        ws.modified_time = _now_iso()
        store.update_collection(db, ws)
        _reindex_after_state_change(ws, user_id, vacate=["live"])
        return ws

    if ws.state == CollectionEntity.STATE_ARCHIVED:
        if state and state != CollectionEntity.STATE_ARCHIVED:
            _refuse_a_combined_transition(edits)
            _refuse_restoring_a_superseded_version(db, ws)
            ws.state = CollectionEntity.STATE_LIVE
            # A restore takes it out of Trash too (`services/trash.py`).
            ws.trashed_by = ws.trashed_time = ws.trashed_from = None
            ws.modified_by = user_id
            ws.modified_time = _now_iso()
            store.update_collection(db, ws)
            _reindex_after_state_change(ws, user_id, vacate=["archived"])
            return ws
        # Editing an archived artifact is refused rather than silently reviving it — the same
        # 409 `update_artifact` raises, for the same reason: an archived artifact has been
        # retired, and a write that quietly un-retired it would defeat the retirement.
        raise HTTPException(status.HTTP_409_CONFLICT, "Cannot edit an archived artifact")

    changed = False
    if name is not None and name != ws.name:
        ws.name = name
        changed = True
    if description is not None and description != ws.description:
        ws.description = description
        changed = True
    if content_type is not None:
        # The context's `content_type` key follows the field (`mint_context.with_content_type`),
        # before the bytes below are stored and typed by it.
        synced = _mc.with_content_type(ws.context, content_type)
        if synced != ws.context:
            ws.context = synced
            changed = True
        if content_type != ws.content_type:
            ws.content_type = content_type
            changed = True
    if content is not None and content != ws.content:
        # Addressed on the way in, exactly as a create does — a top-level artifact updated with
        # new content must not become the one row that carries its own bytes.
        with _seal_for(getattr(ws, "root_id", None) or ws.id):
            _key, content, cas_ref = _store_content_in_s3(
                ws.id, content, ws.context or "", owner_id=ws.created_by or user_id,
                collection_id=ws.collection_id or ws.id)
        ws.content = content
        ws.content_ref = cas_ref
        ws.context = _mc.readdressed(
            _record_content_address(ws.context or "", _key, cas_ref), content)
        changed = True
    # A re-supplied vector is itself a change worth reindexing for: the writer is saying
    # the container's meaning moved, even when none of its scalar fields did.
    if changed or vector is not None:
        ws.modified_time = _now_iso()
        store.update_collection(db, ws)
        _index_container(db, ws, vector=vector)

    if caller_context is not None:
        # Merged after the content write above, so a content address it just recorded is one of
        # the server-owned facets kept.
        context = _mc.merge_caller_update(ws.context, caller_context)
    if context is not None and content_type is not None:
        context = _mc.with_content_type(context, content_type)
    if context is not None:
        parsed = _safe_parse_context(context) if isinstance(context, str) else context
        update_workspace_context(db, user_id, workspace_id, parsed)
        ws = get_workspace(db, user_id, workspace_id, required="update")

    return ws


def _may_destroy_member(db: Database, container_id: str, root_id: str, auth: Any) -> bool:
    """May this caller DESTROY *root_id* as part of cascading a delete of *container_id*?

    Checks the member's own delete right only where this container is not its origin parent.

    The origin edge decides it. `check_access` takes the direct grant first, then walks origin
    edges upward checking propagated grants at each parent, and `get_origin_parent` returns a
    parent only where `is_origin` is set. A member whose origin parent is this container already
    inherits the caller's grant, so asking again is a read that can only say yes.

    A member linked in with `origin=False` inherits nothing, and that is deliberate:
    `_link_source_artifact` says an `origin=True` link *"would let the linking container be
    returned as the source's origin parent and confer grants over the whole subtree."* **So a link
    is prevented from conferring authority — and before this guard, a cascade destroyed through
    that same link once the artifact had no other container.** Linking needs only `read` on the
    source.

    Fails closed, including when `auth` is absent: `_may_delete_artifact` answers False on any
    uncertainty, and what is being decided is whether to destroy someone's artifact.
    """
    try:
        parent = store.get_origin_parent(db, root_id)
    except Exception:
        #: Not "assume yes". An unreadable origin edge is exactly the uncertainty this guard is
        #: for, and the caller keeps the artifact rather than losing it to a failed lookup.
        logger.warning("could not read the origin parent of %s; refusing to destroy it", root_id)
        return False
    if parent and parent[0] == container_id:
        return True
    return _may_delete_artifact(db, auth, root_id)


def _drop_index_under(art_id: str, root_id: str, container_id: str) -> None:
    """Take a member evicted by a cascade out of this container's search index."""
    try:
        from mantle.search.ingest.pipeline_unified import delete_artifact_from_index
        delete_artifact_from_index(art_id, root_id, collection_id=container_id)
    except Exception:
        # `warning`, not `debug`. A dropped index job is the kind nobody goes looking for, and
        # `debug` is below the default level, so the record exists and is not seen.
        logger.warning("index DELETE failed for %s — it left this container but its index"
                       " entry here did not, so searches here keep returning it", art_id,
                       exc_info=True)


def _delete_or_detach_members(
    db: Database, container_id: str, user_id: str, rows: list, *, cascade: bool,
    auth: Any = None,
) -> Dict[str, Any]:
    """The shared body of "what happens to a container's members when the container goes."

    ``cascade=False`` (the default everywhere this is called) DETACHES: each member is evicted
    from ``container_id`` — its edge to this container is dropped — and is otherwise untouched,
    exactly as:func:`remove_artifact_from_container` leaves it. Nothing is destroyed, so a
    member that was reachable only through this container becomes unreachable through it but
    still exists, findable by anyone still holding its id or a direct grant on it — recoverable,
    the way `rmdir` refusing a non-empty directory is recoverable and `rm -r` is not.

    ``cascade=True`` is the old unconditional behaviour, preserved verbatim: a member still
    linked into another container is evicted from this one only (the destroy would reach past
    what the caller has rights over); a member with nowhere else to be reached from is erased
    outright by :func:`artifact_erasure.erase_artifact` — every version, the blobs no other row
    names, its edges and its index entries. This is the only branch that can lose data, and only
    because the caller asked for exactly that. What the erases removed is returned under
    ``erased`` (``destroyed``/``kept``, the shape `artifact_erasure.empty_counts` names).

    One event per root either way, because a watcher of this container sees the same thing in
    both cases: the artifact is no longer in it. Which of "evicted" and "destroyed" happened is
    not this event's business — `tests/test_scoped_deletion_and_urls.py` is where that is
    decided and proven, not announced.
    """
    #: The counts are returned so the API can say what a delete did: a cascade over a 1.85M-member
    #: collection and deleting a note are otherwise the same three-word body, and "detached" and
    #: "destroyed" are the difference between recoverable and not.
    #:
    #: The annotation names the dict, because an annotation promising no value while the body
    #: hands one back describes a function that does not exist, and misleads a reader
    #: into writing code around a contract nothing honours. Three instances, all in this file,
    #: all from that one change.
    detached = destroyed = refused = 0
    erased = _erasure.empty_counts()
    # Members evicted from this container are unlinked together after the loop, in one write and
    # one reach step (`remove_artifacts_from_collection`); each is announced after that write.
    evict: List[str] = []
    announce: List[Tuple[str, dict]] = []
    for row in rows:
        art_id = row.get("id")
        root_id = row.get("root_id") or art_id
        if not art_id:
            continue

        if cascade:
            shared_elsewhere = store.count_other_containers_for_root(
                db, root_id, container_id
            ) > 0
            if shared_elsewhere:
                # Evict from THIS container only; the artifact survives elsewhere.
                _drop_index_under(art_id, root_id, container_id)
                evict.append(root_id)
                detached += 1
            elif not _may_destroy_member(db, container_id, root_id, auth):
                #: The caller asked to destroy and may not, so the member is evicted instead — what
                #: already happens to a member the destroy would reach past the caller's rights
                #: over. Counted separately and logged, because
                #: silently downgrading a destroy to an evict is the caller not getting what it
                #: asked for, which is the defect class this API keeps finding.
                logger.warning(
                    "cascade on %s refused to destroy %s: the caller has no delete right on it "
                    "and this container is not its origin parent (audit D4)",
                    container_id, root_id)
                _drop_index_under(art_id, root_id, container_id)
                evict.append(root_id)
                refused += 1
            else:
                # Erased, not only unlinked: every version, its blobs, its edges and its index
                # entries (`services/artifact_erasure`). The store file is settled once, by the
                # caller, after the whole batch.
                _erasure.add_counts(erased, erase_artifact(db, root_id, collection_id=container_id,
                                                           settle=False))
                destroyed += 1
                _emit_event(container_id, "artifact.deleted", _deleted(root_id, row),
                            actor_id=user_id)
                continue
        else:
            evict.append(root_id)
            detached += 1
        announce.append((root_id, row))

    if evict:
        store.remove_artifacts_from_collection(db, container_id, evict)
    for root_id, row in announce:
        _emit_event(container_id, "artifact.deleted", _deleted(root_id, row),
                    actor_id=user_id)

    erased["destroyed"]["members"] = destroyed
    return {"detached": detached, "destroyed": destroyed, "refused": refused, "erased": erased}


def delete_workspace(
    db: Database, user_id: str, workspace_id: str, *, cascade: bool = False,
    auth: Any = None,
) -> Dict[str, Any]:
    """Delete a workspace. Its members are DETACHED, not destroyed, unless ``cascade=True``.

    ``cascade=False`` (the default): each member is evicted from this workspace — its edge
    dropped — and otherwise left exactly as it was; nothing under it is deleted. ``cascade=True``
    recurses the old way: a member linked into no other container is destroyed outright (index,
    content, row); one still reachable elsewhere is evicted from this container only. See
    :func:`_delete_or_detach_members` for the shared logic either branch runs.

    Announced per root and then once for the workspace itself. A single event for the container
    would not be enough: a subscriber holds derived state keyed on artifact ids, and told only
    that the container went it has no way to name the ids it must drop. Emitted here rather than
    at the write boundary for the reason every delete is — by the time the db layer has an id the
    doc naming the container is gone, and the container is what the event is addressed to.

    Each emit follows the write it announces, so nothing is announced that did not happen, and
    `_emit_event` swallows its own failures — a feed that cannot be written to must not leave a
    workspace half-deleted."""
    # Its header only: deleting reads no content, so a body that will not open never stops it.
    workspace = get_workspace(db, user_id, workspace_id, required="delete", strict=False)

    rows = store.list_collection_artifacts(db, workspace_id, include_archived=True)
    counts = _delete_or_detach_members(db, workspace_id, user_id, rows, cascade=cascade,
                                       auth=auth)

    # The container itself, erased as any artifact is: its versions, blobs, edges and index entries.
    _erasure.add_counts(counts.setdefault("erased", _erasure.empty_counts()),
                        erase_artifact(db, workspace_id, settle=False))
    _erasure.settle_store(db)
    # The container itself. A subscriber watching it learns the subscription's subject is gone,
    # rather than going quiet and looking merely idle.
    _emit_event(workspace_id, "artifact.deleted", _deleted(workspace_id, workspace),
                actor_id=user_id)
    return counts


def get_workspace_context(db: Database, user_id: str, workspace_id: str) -> dict:
    """The workspace's parsed context, always carrying a ``collections`` list (empty if unset).

    A context that is absent or not valid JSON reads as ``{}`` rather than raising — context is
    caller-authored and a malformed one must not make the workspace unreadable. Mutating the
    result persists nothing;:func:`update_workspace_context` is what writes it back. Requires
    ``read``; raises ``HTTPException(404)`` otherwise.
    """
    ws = get_workspace(db, user_id, workspace_id, required="read")
    # Every client key at the top level, including one the stored context holds under `caller`
    # alone (`mint_context.client_view`), so an edit made here and written back with
    # `update_workspace_context` states the whole of it.
    raw = _safe_parse_context(ws.context) if isinstance(ws.context, str) else (ws.context or {})
    parsed = json.loads(_mc.with_client_keys(raw, _mc.client_view(raw)))
    parsed.setdefault("collections", [])
    return parsed


def update_workspace_context(
    db: Database, user_id: str, workspace_id: str, context: dict
) -> dict:
    """Replace the workspace's context with ``context`` and return what was stored.

    Whole-document replacement, NOT a merge: any key absent from ``context`` is dropped, so a
    caller doing a partial edit must read the current context first and pass it back complete.
    A non-dict argument is coerced to ``{}``, and a ``collections`` list is always present in
    what is stored. Requires ``update``; raises ``HTTPException(404)`` otherwise.
    """
    ws = get_workspace(db, user_id, workspace_id, required="update")
    if not isinstance(context, dict):
        context = {}
    context.setdefault("collections", [])
    # The top level of ``context`` is the client's whole statement — `get_workspace_context`
    # hands out every client key there — and it is stored there, with no `caller`
    # (`mint_context.with_client_keys`). The server-owned facets are the ones ``context``
    # carries, which are the stored ones it was read with.
    ws.context = _mc.with_client_keys(context, context)
    ws.modified_time = _now_iso()
    store.update_collection(db, ws)
    return json.loads(ws.context)


def apply_workspace_card_actions(
    db: Database, user_id: str, workspace_id: str, actions: List[dict]
) -> dict:
    """Apply ``attach_collection`` actions to the workspace context and return the stored context.

    Attaching a collection already listed updates its ``mode`` (``own`` / ``shared``) in place
    rather than appending a duplicate, which makes the call idempotent. Entries that are not
    dicts, carry an unrecognised ``type``, or omit ``collection_id`` are skipped in silence — a
    single bad action does not reject the batch. An unrecognised ``mode`` falls back to ``own``.

    Requires ``read`` and ``update``; raises ``HTTPException(404)`` otherwise.
    """
    current = get_workspace_context(db, user_id, workspace_id)
    coll_by_id = {c.get("collection_id"): c for c in current.get("collections", []) if isinstance(c, dict)}
    for act in actions or []:
        if not isinstance(act, dict):
            continue
        if act.get("type") == "attach_collection":
            cid = act.get("collection_id")
            if not cid:
                continue
            existing = coll_by_id.get(cid)
            if existing:
                mode = act.get("mode")
                if mode in ("own", "shared"):
                    existing["mode"] = mode
            else:
                item = {
                    "collection_id": cid,
                    "mode": act.get("mode") if act.get("mode") in ("own", "shared") else "own",
                }
                current["collections"].append(item)
                coll_by_id[cid] = item
    return update_workspace_context(db, user_id, workspace_id, current)


# ---------------------------------------------------------------------------
# Workspace Bindings — Cascade Resolution
# ---------------------------------------------------------------------------

def _extract_bindings(context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Read the ``bindings`` dict from a parsed context, returning ``{}`` if absent or invalid."""
    if not context or not isinstance(context, dict):
        return {}
    # Read through `client_view`: a stored context can hold its bindings under `caller` alone.
    bindings = _mc.client_view(context).get("bindings")
    if not isinstance(bindings, dict):
        return {}
    return bindings


def _user_can_read_collection(
    db: Database, user_id: str, collection_id: str
) -> bool:
    """Return ``True`` if *user_id* has at least read access to *collection_id*."""
    col = store.get_collection_by_id(db, collection_id)
    if not col:
        return False
    return _reaches_for(db, user_id, collection_id, "read")


def _user_can_add_to_collection(db: Database, user_id: str, collection_id: str) -> bool:
    """``True`` if *user_id* holds `add` on *collection_id* — the check `add_artifact_to_workspace`
    makes (`get_workspace(..., required="add")`), answered as a boolean."""
    try:
        get_workspace(db, user_id, collection_id, required="add")
    except HTTPException:
        return False
    return True


def _resolve_binding_from(
    bindings: Dict[str, Any], role: str,
) -> Optional[str]:
    """Extract the bound artifact id for *role* from a bindings dict, or ``None``."""
    entry = bindings.get(role)
    if isinstance(entry, dict):
        aid = entry.get("artifact_id")
        if isinstance(aid, str) and aid:
            return aid
    return None


def _resolve_binding_multi_from(
    bindings: Dict[str, Any], role: str,
) -> List[str]:
    """Extract a list of bound artifact ids for a multi-valued *role*."""
    entry = bindings.get(role)
    if isinstance(entry, dict):
        ids = entry.get("artifact_ids")
        if isinstance(ids, list):
            return [i for i in ids if isinstance(i, str) and i]
    return []


def resolve_binding(
    db: Database,
    user_id: str,
    workspace_id: str,
    role: str,
    *,
    transform_context: Optional[Dict[str, Any]] = None,
    step_context: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Resolve a binding role through the cascade: step → transform → workspace.

    Returns the artifact id of the first accessible binding found, or
    ``None`` if the role is unbound at every level.
    """
    # 1. Step-level
    cid = _resolve_binding_from(_extract_bindings(step_context), role)
    if cid and _user_can_read_collection(db, user_id, cid):
        return cid

    # 2. Transform-level
    cid = _resolve_binding_from(_extract_bindings(transform_context), role)
    if cid and _user_can_read_collection(db, user_id, cid):
        return cid

    # 3. Workspace-level
    ws_context = get_workspace_context(db, user_id, workspace_id)
    cid = _resolve_binding_from(_extract_bindings(ws_context), role)
    if cid and _user_can_read_collection(db, user_id, cid):
        return cid

    # 4. Platform defaults — not implemented in Phase 1
    return None


def resolve_all_bindings(
    db: Database,
    user_id: str,
    workspace_id: str,
    *,
    transform_context: Optional[Dict[str, Any]] = None,
    step_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Resolve all binding roles through the cascade.

    Returns ``{role: artifact_id}`` for every role that resolves to an
    accessible artifact.  Roles where the user lacks access are omitted.
    """
    ws_context = get_workspace_context(db, user_id, workspace_id)

    # Collect all role names across cascade levels.
    all_roles: set[str] = set()
    all_roles.update(_extract_bindings(ws_context).keys())
    all_roles.update(_extract_bindings(transform_context).keys())
    all_roles.update(_extract_bindings(step_context).keys())

    result: Dict[str, str] = {}
    for role in all_roles:
        # Inline cascade to avoid re-reading workspace context per role.
        cid = _resolve_binding_from(_extract_bindings(step_context), role)
        if cid and _user_can_read_collection(db, user_id, cid):
            result[role] = cid
            continue

        cid = _resolve_binding_from(_extract_bindings(transform_context), role)
        if cid and _user_can_read_collection(db, user_id, cid):
            result[role] = cid
            continue

        cid = _resolve_binding_from(_extract_bindings(ws_context), role)
        if cid and _user_can_read_collection(db, user_id, cid):
            result[role] = cid

    return result


# ---------------------------------------------------------------------------
# Workspace Bindings — Multi-valued Resolution
# ---------------------------------------------------------------------------

# Known binding roles and their cardinality.
SINGLE_BINDING_ROLES = {"memory", "tools", "resources", "ask_prompt", "engagement_channels"}
MULTI_BINDING_ROLES = {"target_collections"}
KNOWN_BINDING_ROLES = SINGLE_BINDING_ROLES | MULTI_BINDING_ROLES


def resolve_binding_multi(
    db: Database,
    user_id: str,
    workspace_id: str,
    role: str,
    *,
    transform_context: Optional[Dict[str, Any]] = None,
    step_context: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Resolve a multi-valued binding role through the cascade.

    Returns a list of artifact ids for which the user has read access.
    """
    for ctx in (step_context, transform_context):
        ids = _resolve_binding_multi_from(_extract_bindings(ctx), role)
        accessible = [i for i in ids if _user_can_read_collection(db, user_id, i)]
        if accessible:
            return accessible

    ws_context = get_workspace_context(db, user_id, workspace_id)
    ids = _resolve_binding_multi_from(_extract_bindings(ws_context), role)
    return [i for i in ids if _user_can_read_collection(db, user_id, i)]


# ---------------------------------------------------------------------------
# Workspace Bindings — Set / Clear
# ---------------------------------------------------------------------------

def set_binding(
    db: Database,
    user_id: str,
    workspace_id: str,
    role: str,
    *,
    artifact_id: Optional[str] = None,
    artifact_ids: Optional[List[str]] = None,
) -> dict:
    """Set a workspace binding for *role*.

    Single-valued roles accept ``artifact_id``; multi-valued roles accept
    ``artifact_ids``.  Raises ``ValueError`` on unknown role or cardinality
    mismatch.  Raises ``HTTPException(403)`` if the caller cannot update.
    """
    if role not in KNOWN_BINDING_ROLES:
        raise ValueError(f"Unknown binding role: {role}")

    if role in MULTI_BINDING_ROLES:
        if artifact_id is not None or artifact_ids is None:
            raise ValueError(f"Multi-valued role '{role}' requires artifact_ids, not artifact_id")
        value: Dict[str, Any] = {"artifact_ids": artifact_ids}
    else:
        if artifact_ids is not None or artifact_id is None:
            raise ValueError(f"Single-valued role '{role}' requires artifact_id, not artifact_ids")
        value = {"artifact_id": artifact_id}

    ctx = get_workspace_context(db, user_id, workspace_id)
    bindings = ctx.setdefault("bindings", {})
    bindings[role] = value
    with _seq.caused("workspace.binding.set"):
        update_workspace_context(db, user_id, workspace_id, ctx)

    event_bus.emit_artifact_event_sync(
        workspace_id,
        "workspace.binding.set",
        {"workspace_id": workspace_id, "role": role, "binding": value},
        actor_id=user_id,
    )
    return value


def clear_binding(
    db: Database,
    user_id: str,
    workspace_id: str,
    role: str,
) -> None:
    """Remove the binding for *role* from the workspace context."""
    ctx = get_workspace_context(db, user_id, workspace_id)
    bindings = ctx.get("bindings")
    if isinstance(bindings, dict) and role in bindings:
        del bindings[role]
        with _seq.caused("workspace.binding.cleared"):
            update_workspace_context(db, user_id, workspace_id, ctx)

    event_bus.emit_artifact_event_sync(
        workspace_id,
        "workspace.binding.cleared",
        {"workspace_id": workspace_id, "role": role},
        actor_id=user_id,
    )


# ---------------------------------------------------------------------------
# Artifact CRUD (collection-scoped)
# ---------------------------------------------------------------------------

def list_workspace_artifacts(
    db: Database,
    user_id: str,
    workspace_id: str,
) -> List[ArtifactEntity]:
    """The workspace's current members, ordered by ``order_key``, archived ones omitted.

    Edge-resolved: each membership edge contributes the current version of its root, which for a
    root linked in from elsewhere is a version whose own ``collection_id`` is another container.
    Requires ``read``; raises ``HTTPException(404)`` otherwise.
    """
    get_workspace(db, user_id, workspace_id, required="read")
    rows = store.list_collection_artifacts(db, workspace_id)
    return [ArtifactEntity.from_dict(r) for r in rows]


def get_workspace_artifact(
    db: Database,
    user_id: str,
    workspace_id: str,
    artifact_id: str,
    *,
    strict: bool = True,
) -> ArtifactEntity:
    """One artifact VERSION by id, confirmed to be homed in this workspace.

    ``artifact_id`` is a version id, not a root id, and the version's own ``collection_id`` must
    equal ``workspace_id`` — a root merely linked into the workspace by a membership edge does
    NOT resolve here, because this is the read the write paths authorize against.

    Requires ``read``. Raises ``HTTPException(404)`` for a missing workspace, a caller without
    read, a missing artifact, or one homed in a different container — all the same answer, so a
    refusal does not disclose which. ``strict=False`` reads both without a body that will not open
    here (a delete needs no content).
    """
    get_workspace(db, user_id, workspace_id, required="read", strict=strict)
    artifact = store.get_artifact(db, artifact_id, strict=strict)
    if not artifact or artifact.collection_id != workspace_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Artifact not found")
    return artifact


def get_artifact_unsafe_by_id(db: Database, artifact_id: str) -> Optional[ArtifactEntity]:
    """One artifact version by id with NO access check and no container check, or ``None``.

    ``unsafe`` is the whole contract: use:func:`get_workspace_artifact` on any path a caller
    can reach.
    """
    return store.get_artifact(db, artifact_id)


def get_workspace_artifacts_by_ids(
    db: Database,
    user_id: str,
    workspace_id: str,
    artifact_ids: List[str],
) -> List[ArtifactEntity]:
    """The named artifact VERSIONS that are homed in ``workspace_id``.

    Ids naming a missing artifact, or one homed in another container, are skipped, so the result
    may be shorter than the input. Repeated ids are read once and yielded once. Archived versions
    ARE included — the filter is containment, not state.

    Deliberately not named ``*_batch``: the store publishes no multi-get, so this is one point
    read per distinct id and there is no shared work to collapse. A batch name would invite
    callers to hand it ids by the thousand, which is the one thing this shape cannot absorb.
    Access is checked once for the workspace, not per artifact — every id that survives the
    containment filter is in the workspace the caller was just authorized for.

    Requires ``read``; raises ``HTTPException(404)`` otherwise.
    """
    get_workspace(db, user_id, workspace_id, required="read")
    out: List[ArtifactEntity] = []
    for aid in dict.fromkeys(artifact_ids or []):
        a = store.get_artifact(db, aid)
        if a and a.collection_id == workspace_id:
            out.append(a)
    return out


def get_workspace_artifacts_by_ids_global(
    db: Database,
    user_id: str,
    artifact_ids: List[str],
) -> List[ArtifactEntity]:
    """The named artifact VERSIONS homed in ANY workspace the user's grants reach.

    The reachable set is resolved once (see:func:`list_workspaces`) and each artifact's home is
    matched against it in memory, so the cost is one point read per distinct id rather than one
    per (id, workspace) pair. Ids naming a missing artifact, or one homed outside that set, are
    skipped; repeated ids are read once and yielded once.

    Not named ``*_batch`` for the same reason as:func:`get_workspace_artifacts_by_ids`: the
    per-id read is the store's floor here and the name should not promise otherwise.
    """
    workspaces = {w.id for w in list_workspaces(db, user_id)}
    out: List[ArtifactEntity] = []
    for aid in dict.fromkeys(artifact_ids or []):
        a = store.get_artifact(db, aid)
        if a and a.collection_id in workspaces:
            out.append(a)
    return out


def _safe_content_key(ctx: dict, artifact_id: str, *, default_prefix: str = "artifacts") -> str:
    """The object-store key for `artifact_id`, refusing any caller-supplied key that names a
    different artifact.

      • write — create an artifact in your own container with
        `context = {"content_key": "<victim>/<their-artifact>.content"}`; `_store_content_in_s3`
        then calls `put_text_direct` on the victim's key, overwriting their object with bytes
        encrypted under your master key. Their next read fails to decrypt. Unrecoverable.
      • delete — the same trick with a throwaway artifact: `delete_object(content_key)` removes
        the victim's object from both the edge and durable buckets.
      • read — a signed URL, or the content endpoint, minted for someone else's key.

    The binding: a legitimate key always ends `/{artifact_id}.content` — the server derives either
    `artifacts/{id}.content` (here) or `{tenant}/{id}.content` (`initiate_upload_and_create_artifact`).
    Tying the key to its own artifact id therefore accepts every legitimately-derived key, including
    every one already stored, and rejects exactly the cross-artifact case. A stored key that fails
    the check is discarded in favour of the derived one rather than honoured."""
    derived = f"{default_prefix}/{artifact_id}.content"
    claimed = ctx.get("content_key")
    if not claimed or not isinstance(claimed, str):
        return derived
    if claimed == derived or claimed.endswith(f"/{artifact_id}.content"):
        return claimed
    logger.warning(
        "refusing caller-supplied content_key %r on artifact %s — it names a different artifact; "
        "using the derived key instead", claimed, artifact_id,
    )
    return derived


def _record_content_address(context_str: str, content_key: Optional[str],
                            cas_ref: Optional[str]) -> str:
    """Stamp `content_key` and `content_cas_ref` onto a context JSON string; an absent one is
    removed.

    The ref goes in two places because two readers look in different ones:
    `routers/artifacts_router` serves `GET /artifacts/{id}/content` from
    `context["content_cas_ref"]` and `services/mirror_drain` reconciles against it, while
    `db/vertex.py` reads the DOC's `content_ref` column to tell a re-describe from a new version.
    Writing only one leaves the other blind, so they are set together, here, once.

    An absent ref pops the old one. A ref left behind by a write that produced none points the next
    read at bytes that are not this artifact's content — the same rule the upload route states
    where it does this.

    The client keys are stored at the top level with no `caller`
    (`mint_context.with_client_keys`), as on every write.
    """
    try:
        ctx = json.loads(context_str) if context_str else {}
        if not isinstance(ctx, dict):
            ctx = {}
    except (json.JSONDecodeError, TypeError):
        ctx = {}
    if content_key:
        ctx["content_key"] = content_key
    else:
        ctx.pop("content_key", None)
    if cas_ref:
        ctx["content_cas_ref"] = cas_ref
    else:
        ctx.pop("content_cas_ref", None)
    return _mc.with_client_keys(ctx, _mc.client_view(ctx))


def _seal_for(root_id: str):
    """Name the artifact a body is sealed for. A writer given no collection key (a narrowed
    delegation) seals to the collection's drop key, which is bound to that artifact."""
    from mantle.services import content_crypto as _cc

    return _cc.content_key_artifact(root_id)


def _sealed_to_drop() -> bool:
    """Does a write by the acting principal go to the drop key? A narrowed delegation is given no
    content key (`content_crypto._refuse_ember`), so what it writes is a drop until a reader opens it."""
    from mantle.services.acting_principal import current_acting_principal

    return bool(getattr(current_acting_principal(), "narrowed", None))


def _store_content_in_s3(
    artifact_id: str,
    content: str,
    context_str: str,
    owner_id: Optional[str] = None,
    collection_id: Optional[str] = None,
    creator_id: Optional[str] = None,
) -> Tuple[str, str, Optional[str]]:
    """Put an artifact's bytes in the CAS and return ``(content_key, content, cas_ref)``.

    One destination. Content lives at ``cas/<sha256 of the plaintext>``, envelope-encrypted for its
    owner, deduped by address, and drained to S3 by `shard/content_tier.promote_local_content` on a
    node that has a mirror. `put_bytes_encrypted(cas=True)` writes the local tier and mirrors in the
    same call, so there is no second leg to choose between: the object store is where the ref gets
    promoted to rather than an alternative place to put the bytes.

    The ``content`` that comes back is what the caller keeps on its in-memory entity, for indexing
    and for the API response. It does not reach storage: `db/doc_boundary.encrypt_artifact_content`
    drops the body and `decrypt_artifact_content` hydrates it from the ref, so the document carries
    the ADDRESS and the row never carries bytes.

    An owner is required to seal the envelope: an unenveloped object in one globally
    content-addressed space is reachable by anyone able to name its address.
    """
    from mantle.services.content_service import put_bytes_encrypted

    try:
        ctx = json.loads(context_str) if context_str else {}
        if not isinstance(ctx, dict):
            ctx = {}
    except (json.JSONDecodeError, TypeError):
        ctx = {}

    content_type = ctx.get("content_type") or "text/plain"
    content_key = _safe_content_key(ctx, artifact_id)

    cas_ref = put_bytes_encrypted(
        content_key, content.encode("utf-8"), content_type, owner_id,
        collection_id=collection_id, creator_id=creator_id, cas=True,
    )
    return content_key, content, cas_ref

def _mint_member_context(db, artifact_id, workspace_id, content_type, content, context) -> str:
    """The context an in-process member create stores: its writer's keys, minted.

    An in-process writer is the store's own code (the upload path records its bookkeeping, the
    webhook its source), so its keys stay at the top level where the store's readers look, as they
    always have. What it cannot supply is how the artifact was made: the mint's keys
    (`mint_context.MINT_KEYS`) always come from the mint, for the acting principal, whatever the
    writer's context says. A failed mint stores the writer's keys without them."""
    own = {k: v for k, v in _mc.parse_context(context).items() if k not in _mc.MINT_KEYS}
    try:
        made = _mc.mint(db, artifact_id=artifact_id, content_type=content_type,
                        content=content, collection_id=workspace_id)
    except Exception:  # noqa: BLE001 — a description must never fail a write
        logger.warning("mint_context failed on a member create; the writer's keys stand",
                       exc_info=True)
        return _mc.normalised(own)
    # The writer's client keys are stored at the top level (`mint_context.with_client_keys`).
    return _mc.normalised({**own, **made})


def _link_mask(db: Database, user_id: str, artifact_id: str) -> list:
    """`dependencies.link_mask` for *user_id*; a check that refuses conducts nothing."""
    from mantle.services.dependencies import AuthContext, link_mask
    try:
        return link_mask(AuthContext(principal_id=user_id, principal_type="user",
                                     user_id=user_id), artifact_id, db)
    except HTTPException:
        return []


def _link_to_target_collections(
    db: Database,
    user_id: str,
    workspace_id: str,
    artifact: ArtifactEntity,
) -> None:
    """Create ``collection_artifacts`` edges to each target collection bound to the workspace.

    Skips (logs at INFO) any target the caller cannot add to. Adding a member is the `add` right,
    the same one `add_artifact_to_workspace` requires: a binding is the caller's own statement in
    the workspace context, so it confers nothing, and read on a collection is not the right to put
    things in it.
    """
    try:
        target_ids = resolve_binding_multi(db, user_id, workspace_id, "target_collections")
    except HTTPException as exc:
        if exc.status_code != 404:
            raise
        return            # a create-only sender cannot read the workspace, nor its bindings
    for target_id in target_ids:
        try:
            if not _user_can_add_to_collection(db, user_id, target_id):
                logger.info(
                    "Skipping target_collection link: user %s lacks access to %s",
                    user_id, target_id,
                )
                continue
            # Secondary containment: the artifact's creation edge is in its own container. The
            # link conducts no more than its writer holds (`link_mask`).
            with _seq.caused("workspace.target_collection.linked"):
                store.add_artifact_to_collection(db, target_id, artifact.root_id, origin=False,
                                                 propagate=_link_mask(db, user_id, artifact.id))
            # Addressed to the target collection, not the workspace: a subscriber watching the
            # collection the artifact just entered is the one that needs to hear about it.
            event_bus.emit_artifact_event_sync(
                target_id,
                "workspace.target_collection.linked",
                {
                    "workspace_id": workspace_id,
                    "target_collection_id": target_id,
                    "artifact_id": artifact.id,
                },
                actor_id=user_id,
            )
        except Exception:
            logger.warning(
                "Failed to link artifact %s to target_collection %s",
                artifact.id, target_id, exc_info=True,
            )


def _write_content(target: ArtifactEntity, content: str) -> Tuple[Optional[str], bool]:
    """Set ``content`` as ``target``'s body, and return the CAS ref this stored (None when it
    stored none or the same one) and whether it sealed a credential's secret again.

    A credential's secret is sealed to its personas and stored nowhere else: no bytes, and no
    address an earlier write left in its context. Its new secret replaces the old sealed copy, so
    the old one is never served again (review 23, M3)."""
    stored_ref = None
    if content and not _boundary.is_credential_type(target.content_type):
        with _seal_for(target.root_id or target.id):
            content_key, stored_content, cas_ref = _store_content_in_s3(
                target.id, content, target.context, owner_id=target.created_by,
                collection_id=target.content_key_scope or target.collection_id)
        stored_ref = cas_ref if cas_ref != target.content_ref else None
        target.content_ref = cas_ref or target.content_ref
        target.context = _record_content_address(target.context, content_key, cas_ref)
        target.content_dropped = _sealed_to_drop() or None
        target.content = stored_content
    elif _boundary.is_credential_type(target.content_type):
        target.content, target.content_ref = "", None
        target.context = _record_content_address(target.context, None, None)
    else:
        target.content = content
    # The mint's `addressing` follows the bytes (`mint_context.readdressed`).
    target.context = _mc.readdressed(target.context, content)
    resealed = _persona_sealed(target.content_type, target.root_id or target.id, content,
                               getattr(target, "credential_endpoints", None))
    if resealed is None and not getattr(target, "persona_sealed", None):
        return stored_ref, False
    target.persona_sealed = resealed
    return stored_ref, True


def _record_seals(target: ArtifactEntity) -> None:
    """Send a credential's new seals to Origin on the writer's own credential. Origin keeps them
    from a subject who may update the credential now (review 24), so a writer Origin would refuse
    leaves no record that matches, and the credential gets no verdict until one who may writes it."""
    if target.persona_sealed:
        from mantle.services.credential_sealing import record_at_origin
        record_at_origin(target.root_id or target.id, target.persona_sealed,
                         getattr(target, "credential_endpoints", None))


def _persona_sealed(content_type: Optional[str], artifact_id: str, content: str,
                    endpoints: Optional[list] = None):
    """A credential's secret, sealed to the personas that use it, as it is written, with the
    endpoints it may be sent to: the persona sends it nowhere else (review 10, R1)."""
    from mantle.services.bootstrap_types import CREDENTIAL_CONTENT_TYPE

    if content_type != CREDENTIAL_CONTENT_TYPE or not content:
        return None
    from mantle.services.credential_sealing import seal_for_personas
    payload = json.dumps({"material": content, "endpoints": list(endpoints or [])},
                         separators=(",", ":"), ensure_ascii=False)
    return seal_for_personas(artifact_id, payload) or None


def credential_endpoints(content_type: Optional[str], context: Any) -> Optional[list]:
    """The endpoints a credential's writer names (`allowed_endpoints` in its context): https URLs,
    no query or fragment, as a list. None for anything but a credential; 400 for a malformed list.
    A credential that names none is used nowhere."""
    from urllib.parse import urlsplit

    from mantle.services.bootstrap_types import CREDENTIAL_CONTENT_TYPE

    if content_type != CREDENTIAL_CONTENT_TYPE:
        return None
    try:
        ctx = json.loads(context) if isinstance(context, str) and context.strip() else (context or {})
    except (TypeError, ValueError):
        ctx = {}
    raw = ctx.get("allowed_endpoints") if isinstance(ctx, dict) else None
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > 32:
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            "allowed_endpoints is a list of at most 32 https URLs")
    out = []
    for e in raw:
        p = urlsplit(str(e or "").strip()) if isinstance(e, str) else None
        if p is None or p.scheme != "https" or not p.hostname or p.query or p.fragment \
                or p.username or p.password:
            raise HTTPException(status.HTTP_400_BAD_REQUEST,
                                f"allowed_endpoints names {e!r}: each is an https URL with no "
                                "query, fragment or credentials")
        path = _decoded_path(p.path)
        if path is None:
            raise HTTPException(status.HTTP_400_BAD_REQUEST,
                                f"allowed_endpoints names {e!r}: its path decodes to a traversal, "
                                "a separator or a control character")
        out.append(f"https://{p.netloc.lower()}{path}")
    return sorted(set(out))


def _decoded_path(path: str) -> Optional[str]:
    """`path` percent-decoded until it no longer changes (review 12), or None when what it decodes
    to is not one plain path: a `.` or `..` segment, a backslash, or a control character."""
    from urllib.parse import unquote

    for _ in range(8):
        nxt = unquote(path)
        if nxt == path:
            break
        path = nxt
    else:
        return None
    if "\\" in path or any(ord(ch) < 0x20 or ord(ch) == 0x7f for ch in path):
        return None
    if any(seg in (".", "..") for seg in path.split("/")):
        return None
    return path


def _reach(db: Database, user_id: str, container_id: str) -> dict:
    """`{action: bool}` for every owner action and Read: what `user_id` reaches on
    `container_id` in the diamond resolver's cone, read once for a create, with the user's grants
    read once for every action (`one_read`)."""
    from mantle.attenuation import ACTIONS
    from mantle.search.mantle.lightcone import LightConeResolver
    from mantle.search.mantle.oracle import one_read

    resolver, node = LightConeResolver(db), str(container_id)
    with one_read():
        return {a: node in resolver.visible_of(str(user_id), [node], a)
                for a in ("read", *(a for a in ACTIONS if a != "read"))}


def _reads(db: Database, user_id: str, container_id: str, reach: Optional[dict] = None) -> bool:
    """Does `user_id` reach `container_id` for Read? Only then is a content key theirs."""
    return (reach if reach is not None else _reach(db, user_id, container_id))["read"]


def _holds_owners_rights(db: Database, user_id: str, container_id: str,
                         reach: Optional[dict] = None) -> bool:
    """Does `user_id` already reach every action an owner grant carries on `container_id`, by the
    light-cone walk? Only then does their creation carry a full owner grant; any other creator gets
    update alone (`create_workspace_artifact`). The same test Origin applies to a member's creator
    (reach plus update), so Mantle asks for no grant Origin refuses."""
    from mantle.attenuation import ACTIONS

    if not container_id:
        return True
    reach = reach if reach is not None else _reach(db, user_id, container_id)
    return all(reach[a] for a in ACTIONS)


def _searched_home(db: Database, container_id: str) -> bool:
    """Is ``container_id`` a workspace or a collection: a home recall searches for whoever reaches
    it (`lightcone._custody_contexts`), so a member made in it needs no grant of its own?"""
    from mantle.entities.artifact import COLLECTION_CONTENT_TYPE, WORKSPACE_CONTENT_TYPE

    doc = store.get_artifact(db, container_id)
    return getattr(doc, "content_type", None) in (COLLECTION_CONTENT_TYPE, WORKSPACE_CONTENT_TYPE)


def _key_before(db: Database, container_id: str, before_id: Optional[str]) -> str:
    """The order key that puts a new member just before ``before_id`` (version or root id), or at
    the end."""
    before = store.get_artifact(db, before_id) if before_id else None
    return store.key_before(db, container_id, before.root_id if before else None)


@_in_one_batch
def create_workspace_artifact(
    db: Database,
    user_id: str,
    workspace_id: str,
    context: str,
    content: str,
    root_id: Optional[str] = None,
    order_key: Optional[str] = None,
    enqueue_index: bool = True,
    name: Optional[str] = None,
    content_type: Optional[str] = None,
    index: Optional[str] = None,
    vector=None,
    description: Optional[str] = None,
    minted=None,
    auth: Any = None,
    before_id: Optional[str] = None,
) -> ArtifactEntity:
    """Create an artifact inside a container, at the end or just before ``before_id``.

    ``auth``, the caller's (the routes pass it), is authorized on the container through the light
    cone (`dependencies.check_access`): a grant on the workspace that holds a collection reaches
    into it, as every read and update does. Without one, an in-process writer, the container's own
    grant is asked (`get_workspace`). A Collaborator on a shared workspace
    was refused (404 "Workspace not found") creating in the collections it holds.

    ``minted`` is the router's mint (`mint_context.Minted`); when given it is the stored context,
    and ``context`` is ignored — the router's mint already holds the writer's keys.
    Without one — an in-process writer: the upload path, the webhook, a bulk load — this mints
    for the acting principal (`_mint_member_context`). The content address is recorded onto
    whichever context is stored.

    ``vector`` is a validated:class:`api.vectors.SuppliedVector` when the writer sent one;
    it rides the same index job as the rest of the write. Mantle produces no vector of its
    own, so ``None`` means the vector arm receives nothing for this artifact.

    ``description`` is carried here because this is the path an ordinary `POST /artifacts` with a
    `container_id` takes — the common create — and `description` is one of the three stated offer
    fields the lexical arm indexes (`pipeline_unified._STATED_OFFER_FIELDS`). The MCP
    `create_artifact` tool description recommends supplying it so the artifact can be found again,
    so a create that dropped it would return 200 and leave the artifact unfindable by its offer.

    The artifact is born ``live``, the segment `recall` reads by default. There is no promotion
    step between "saved" and "findable": `update_artifact` writes later edits to the same live
    version in place (pharos `design/architecture.md` §23, "The Commit boundary dissolves into
    mass").
    """
    _room.require_room(db)
    # Create, or Add (fire-and-forget intake: an inbox sender), each standing alone.
    if auth is not None:
        from mantle.services.dependencies import check_access
        try:
            check_access(auth, workspace_id, "create", db)
        except HTTPException:
            check_access(auth, workspace_id, "add", db)
    else:
        try:
            get_workspace(db, user_id, workspace_id, required="create")
        except HTTPException:
            get_workspace(db, user_id, workspace_id, required="add")

    now = _now_iso()
    # ── the FIRST version of a named lineage IS its root ─────────────────────────────────────
    # `Artifact` states the contract: "First version of an artifact: id == root_id. The root doc
    # persists forever and is the stable target of `collection_artifacts` edges." Minting a fresh
    # id here regardless left that root as a name nothing answered to, and `_place` then wrote the
    # containment edge to it -- `vertex.py::_place`: "The member is the ROOT, not the version."
    #
    # Measured on a real store: a capture collection held 97 containment edges of which 0 pointed
    # at an existing vertex, and 183 captures whose roots were all unmaterialised. Every hook
    # capture -- session transcripts, file mirrors, commits -- was
    # written, placed, and unreachable, because authorization walks edges and every edge ended
    # nowhere. The count was still climbing during the audit that found it (95 -> 99).
    #
    # Only when nothing answers to that id yet: a LATER version of the same lineage must keep its
    # own fresh id, or a rewrite would collide with the root it is a version of.
    artifact_id = str(uuid.uuid4())
    if root_id:
        try:
            # the RAW doc read: this asks only whether anything answers to that id, and must
            # not depend on hydration, grants or entity shape to answer it.
            existing = store.get_raw_artifact(db, root_id)
        except Exception:  # noqa: BLE001 -- an unreadable store must not block the create
            existing = None
        if existing is None:
            artifact_id = root_id

    if isinstance(minted, _mc.Minted):
        context = json.dumps(minted.context())
    else:
        context = _mint_member_context(db, artifact_id, workspace_id, content_type, content,
                                       context)
    # Where a credential's secret may be sent, as its writer names it: fixed now, sealed with it.
    endpoints = credential_endpoints(content_type, _mc.client_view(context))

    # A writer who holds Add or Create and not Read on the container is given no content key
    # (architecture §51): what they write is sealed to the container's drop key, and the first
    # reader re-keys it (`lattice_api.get_artifact`). The artifact is named while it is sealed,
    # since a drop binds its artifact.
    from mantle.services import content_crypto as _cc
    root = root_id or artifact_id
    from mantle.services.acting_principal import current_acting_principal as _acting_now
    _now_acting = _acting_now()
    _reach_now = _reach(db, user_id, workspace_id)
    dropped = (bool(getattr(_now_acting, "narrowed", None))
               or not _reads(db, user_id, workspace_id, _reach_now))

    # Store content in the CAS; update context with content_key.
    # A credential's secret is sealed to its personas below and stored nowhere else.
    resolved_content = "" if _boundary.is_credential_type(content_type) else content
    cas_ref: Optional[str] = None      # an artifact with no content has no bytes to address
    if resolved_content:
        with _cc.content_key_artifact(root):
            content_key, resolved_content, cas_ref = _store_content_in_s3(
                artifact_id, content, context, owner_id=user_id,
                collection_id=workspace_id, creator_id=user_id)
        context = _record_content_address(context, content_key, cas_ref)

    artifact = ArtifactEntity(
        id=artifact_id,
        content_ref=cas_ref,
        root_id=root_id or artifact_id,
        collection_id=workspace_id,
        context=context,
        content=resolved_content,
        state=ArtifactEntity.STATE_LIVE,
        created_by=user_id,
        modified_by=user_id,
        created_time=now,
        modified_time=now,
        name=name,
        description=description,
        content_type=content_type,
        content_dropped=dropped or None,
        persona_sealed=_persona_sealed(content_type, root, content, endpoints),
        credential_endpoints=endpoints,
    )
    with _cc.content_key_artifact(root):
        try:
            store.create_artifact(db, artifact)
        except BaseException:
            _room.undo_blob(db, cas_ref)
            raise

    # Insert the stable collection_artifacts edge pointing at root_id.
    if order_key is None:
        order_key = _key_before(db, workspace_id, before_id)
    store.add_artifact_to_collection(db, workspace_id, artifact.root_id, order_key)

    # Wire target_collections binding: create collection_artifacts edges to
    # each target collection so the artifact is associated immediately.
    _link_to_target_collections(db, user_id, workspace_id, artifact)

    # Ownership comes from containment (Pharos design/ownership-from-containment.md): a creator who
    # holds the owner's rights on the container reaches the new artifact through its creation edge,
    # so their create writes no grant, and their grant count does not grow with what they make. The
    # creation edge outlives any removal (`remove_artifact_from_container` refuses to take it while
    # another container holds the artifact, and archives in place when none does), so that reach is
    # never lost. Any other creator (an Inbox's create-only sender, a `contributor`) gets one
    # update-only grant, a share written on purpose: whoever creates an artifact may change it, and
    # what they can read still comes from the container, so a create-only sender opens nothing.
    # A create with no container is a root, and its one grant is its creator's.
    #
    # Only a workspace or a collection is such a container (`_searched_home`): recall searches the
    # homes of what a person reaches by those two (the collections listed, and each root held), so
    # a create inside any other artifact that holds members (a stream's segments) keeps its grant,
    # which is what puts its home in the creator's recall.
    owner = _holds_owners_rights(db, user_id, workspace_id, _reach_now)
    if workspace_id and owner and _searched_home(db, workspace_id):
        rights = None
    elif owner:
        rights = dict(can_create=True, can_read=True, can_update=True, can_delete=True,
                      can_evict=True, can_invoke=True, can_add=True, can_share=True, can_admin=True)
    else:
        rights = dict(can_read=False, can_update=True)
    try:
        if rights is not None:
            store.upsert_user_collection_grant(
                db, user_id=user_id, collection_id=artifact.root_id, granted_by=user_id, **rights)
    except Exception:
        # `warning`, not `debug`: this failure produces a durably unreachable artifact. Most
        # `logger.debug(... failed)` in this codebase are best-effort notifications — an event that
        # did not emit, a websocket send, a probe. This is not one of them. Authorization is
        # grant-based and `services/dependencies.py::check_access` walks grants — `created_by` is
        # never consulted — so a create whose owner grant failed leaves a row that EXISTS and that
        # no principal can read, update or contain anything in. Every API surface answers 404.
        #
        # An artifact in this state is one row of genuinely probed content answering 404 from
        # `get_artifact`, indefinitely, because nothing says anything. The 404 cannot tell you
        # which it is either: `check_access` returns the same code
        # for "absent" and "present but you hold no grant", deliberately, so it is not an existence
        # oracle. **This log line is the only place the difference would ever have been visible.**
        logger.warning("owner grant on create FAILED for %s — the artifact will exist and be "
                       "unreachable through every API surface", getattr(artifact, "id", "?"),
                       exc_info=True)

    if artifact.persona_sealed:
        # Origin keeps the digests of the copies its writer made (review 22, F2), from a subject
        # who may update the credential now (review 24), which Origin can tell only once the
        # creation edge and the owner grant are written, so they go after both.
        from mantle.services.credential_sealing import record_at_origin
        record_at_origin(root, artifact.persona_sealed, endpoints)

    # WHERE index: eager (default) or deferred to first access (lazy). A latent
    # write skips indexing and carries no materialization marker (WHO+WHEN only).
    from mantle.search.lazy import resolve_lazy
    # A drop is indexed by its first reader, as that reader: its writer cannot open it.
    if enqueue_index and not dropped and not resolve_lazy(index):
        try:
            from mantle.search.ingest.pipeline_unified import enqueue_index_artifact
            enqueue_index_artifact(
                artifact, artifact.collection_id, tenant_id=user_id, vector=vector,
            )
        except Exception:
            # `warning`, not `debug`: an artifact that is stored and never indexed is invisible to
            # search with nothing to show for it. All three enqueue sites log, and one logging
            # below the default level logs without being seen, which is the same as not logging.
            #
            # The distinction from the house pattern is the same as for the owner grant above:
            # this is the write path rather than a best-effort notification. The failure is
            # durable, silent, and observable later only as a search result that is not there.
            logger.warning("index enqueue FAILED for %s — the artifact is stored but will not be "
                           "searchable", getattr(artifact, "id", "?"), exc_info=True)

    _emit_event(workspace_id, "artifact.created", {"artifact": artifact.to_dict()}, actor_id=user_id)
    return artifact


def materialize_on_access(db, *, artifact_id, collection_id, tenant_id=None, artifact=None) -> None:
    """Lazy indexing: materialize a latent vertex on first authorized access —
    enqueue its WHERE index and mark it. No-op when lazy indexing is off or the
    vertex is already materialized. Best-effort; never raises into the read path."""
    from mantle.search.lazy import lazy_index_default
    if not lazy_index_default():
        return
    try:
        if not artifact_id or not collection_id or store.is_materialized(db, artifact_id):
            return
        if artifact is None:
            raw = store.get_artifact(db, artifact_id)
            if not raw:
                return
            artifact = ArtifactEntity.from_dict(raw) if isinstance(raw, dict) else raw
        from mantle.search.ingest.pipeline_unified import enqueue_index_artifact
        enqueue_index_artifact(artifact, collection_id, is_head=True, tenant_id=tenant_id)
    except Exception:
        logger.warning("materialize-on-access failed for %s", artifact_id, exc_info=True)


#: How many members one warm sweep will examine. The same ceiling as the router's page bound.
#:
#: The sweep enqueues and does not index, so the cost this caps is one `is_materialized` store
#: read plus one enqueue per member — cheap each, unbounded in total, and paid synchronously on a
#: request thread while the caller waits. The container's size is chosen by whoever chooses the
#: container, which is what makes "unbounded" a caller-controlled quantity rather than a scale
#: question.
WARM_SWEEP_LIMIT = 10_000


def warm_collection(db, collection_id, *, tenant_id=None, limit: int = WARM_SWEEP_LIMIT) -> dict:
    """Warm-sweep guardrail: materialize every latent artifact in a collection so
    it is searchable up front (for corpora that must not wait for first access).
    Idempotent — safe to re-run. (Whether re-running makes progress is a separate question; see
    ``truncated`` below.)

    Returns a dict rather than a count, because a count alone cannot separate the outcomes: `0`
    is produced by nothing needing warming, by the sweep failing and being swallowed to a
    `logger.warning`, and by stopping early, and a caller gets `200` for all three. That is the
    same
    confusion `_page`'s `total=None` exists to remove: **a reader must be able to tell "none" from
    "not counted"**, and here they could not.

    Keys:

    * ``materialized`` — members newly enqueued by this call.
    * ``examined`` — distinct members looked at, whether or not they needed warming.
    * ``failed`` — members whose enqueue raised. Counted rather than swallowed silently.
    * ``truncated`` — the sweep stopped at ``limit`` and more members remain. Re-running continues
      it only once the enqueued work has been indexed: `is_materialized` becomes true when the
      index job completes rather than when it is enqueued, so an immediate re-run walks the same
      members in the same order and reaches no further.
    * ``complete`` — the sweep ran to the end without the listing itself failing. `False` means
      every other number here is partial. It is the field that separates "nothing to do" from
      "could not tell", and it is the reason this returns a dict.
    """
    n = 0
    examined = 0
    failed = 0
    truncated = False
    complete = False
    seen: set = set()
    try:
        from mantle.search.ingest.pipeline_unified import enqueue_index_artifact
        # Every current (non-archived) member.
        items = []
        for raw in (store.list_collection_artifacts(db, collection_id) or []):
            items.append(ArtifactEntity.from_dict(raw) if isinstance(raw, dict) else raw)
        for art in items:
            aid = getattr(art, "id", None)
            if not aid or aid in seen:
                continue
            if examined >= limit:
                # Stop at the bound and record it: returning early without setting `truncated`
                # would silently claim completeness.
                truncated = True
                break
            seen.add(aid)
            examined += 1
            if store.is_materialized(db, aid):
                continue
            try:
                enqueue_index_artifact(art, collection_id, is_head=True, tenant_id=tenant_id)
                n += 1
            except Exception:
                failed += 1
                logger.warning("warm_collection: materialize %s failed", aid, exc_info=True)
        complete = True
    except Exception:
        logger.warning("warm_collection(%s) failed", collection_id, exc_info=True)
    return {"materialized": n, "examined": examined, "failed": failed,
            "truncated": truncated, "complete": complete}


def create_workspace_artifacts_bulk(
    db: Database,
    user_id: str,
    workspace_id: str,
    items: Sequence[Union[Tuple[str, str], Tuple[str, str, Optional[Sequence[str]]], Dict[str, Any]]],
) -> List[ArtifactEntity]:
    """Create several artifacts in one workspace, returned in input order.

    Each item is a mapping with ``context``/``content`` keys or a sequence of the two; non-string
    values are JSON-encoded first. Access is checked once up front, then every item goes through
    :func:`create_workspace_artifact` — so this is a convenience loop over the ordinary create
    path, not a bulk store write, and it is NOT atomic: a failure part-way leaves the artifacts
    already created in place.

    Raises ``ValueError`` for an item that is neither a mapping nor a sequence, and
    ``HTTPException(404)`` if the caller lacks ``create`` on the workspace.
    """
    get_workspace(db, user_id, workspace_id, required="create")

    out: List[ArtifactEntity] = []
    for raw in items:
        if isinstance(raw, dict):
            context_val = raw.get("context", "")
            content_val = raw.get("content", "")
        elif isinstance(raw, (list, tuple)):
            context_val = raw[0] if len(raw) >= 1 else ""
            content_val = raw[1] if len(raw) >= 2 else ""
        else:
            raise ValueError("Bulk item must be mapping or tuple")

        if not isinstance(context_val, str):
            context_val = json.dumps(context_val or {})
        if not isinstance(content_val, str):
            content_val = json.dumps(content_val)

        out.append(
            create_workspace_artifact(
                db,
                user_id,
                workspace_id,
                context=context_val,
                content=content_val,
                enqueue_index=True,
            )
        )
    return out


def _refuse_a_combined_transition(edits) -> None:
    """422 when a state change arrives with field edits.

    Refused rather than applied after the transition: the two would be two writes and two index
    jobs with nothing tying them together, and archiving an artifact while editing it asks for
    contradictory things (an archived artifact is not edited, `409`). A PATCH that names the
    state the artifact is already in is not a transition, and its edits apply as usual."""
    if any(e is not None for e in edits):
        raise HTTPException(
            422,
            "A state change cannot be combined with other fields. Send the state change and "
            "the edit as two requests.")


def _refuse_restoring_a_superseded_version(db: Database, target: ArtifactEntity) -> None:
    """409 unless restoring ``target`` brings back a retired lineage, at its newest row.

    A restore applies to a lineage whose every version is archived — an artifact a user retired.
    It is refused for any archived row whose root still has a live version (a content snapshot, or
    an older row a migration archived), and for any but the newest row of a retired lineage.
    Either restore would put a second live row under the root, or make older content the head,
    and readers resolve a lineage to its newest live row."""
    root = target.root_id or target.id
    versions = db.artifacts.versions_of(root) or []
    live = [v for v in versions
            if v.get("id") != target.id and state_of(v) != ArtifactEntity.STATE_ARCHIVED]
    if live:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "This lineage already has a live version (%s); an archived version of it cannot be "
            "restored beside it." % live[-1].get("id"))
    # Of a retired lineage, only its newest row is restorable — the last in `versions_of`, the
    # order head resolution reads. Restoring an older one would make older content the head.
    if versions and versions[-1].get("id") != target.id:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "A newer version of this lineage (%s) exists; restore that one."
            % versions[-1].get("id"))


def _reindex_after_state_change(
    artifact: ArtifactEntity, user_id: str, *, vacate: list[str],
) -> None:
    """After a state transition: (re)index the artifact into its new state's
    segment and remove its root from the segment(s) it left (``vacate``).

    The index is per-state (live and archived are separate trees);
    ``index_artifact`` routes by ``artifact.state`` and the same enqueued job
    vacates exactly the old segment — never a blanket purge, since a root may
    legitimately keep a live version while an archived one is also indexed.

    The container id is ``collection_id or id`` because **a top-level artifact is its own
    container** — the same identity ``_index_container`` passes when it indexes one at create
    time. Reading ``collection_id`` alone would hand the empty string to a segment move for
    every artifact written without a ``container_id``, which is the whole top-level population:
    the state on the row would change and the index would not follow it.
    """
    try:
        from mantle.search.ingest.pipeline_unified import enqueue_index_artifact
        enqueue_index_artifact(
            artifact, artifact.collection_id or artifact.id, tenant_id=user_id, vacate=vacate,
        )
    except Exception:
        # `warning`, not `debug`. A dropped index job is the kind nobody goes looking for, and
        # `debug` is below the default level, so the record exists and is not seen. Logged and
        # seen are different properties. The `mark_materialized` sibling
        # was promoted for this reason; these four were missed by that pass.
        logger.warning("reindex after state change FAILED — the index entry still describes"
                       " the artifact's previous state", exc_info=True)


def update_artifact(
    db: Database,
    user_id: str,
    workspace_id: str,
    artifact_id: str,
    context: Optional[str] = None,
    content: Optional[str] = None,
    state: Optional[str] = None,
    content_type: Optional[str] = None,
    reindex: bool = True,
    vector=None,
    name: Optional[str] = None,
    description: Optional[str] = None,
    auth: Any = None,
    caller_context: Optional[str] = None,
    verb: str = "update",
) -> ArtifactEntity:
    """Update an artifact in a container.

    ``caller_context`` is a CLIENT's context, merged over the context of the row actually written
    (`mint_context.merge_caller_update`): the stored server-owned facets stay, the client's keys
    are replaced. ``context`` is the in-process form and is stored as given.

    ``vector`` is a validated:class:`api.vectors.SuppliedVector`. Supplying one is itself a
    change: the writer is restating what this artifact means, so the update proceeds and
    reindexes even when no scalar field moved.

    ``name`` and ``description`` are taken here as well as by ``update_workspace``, the sibling
    this function mirrors for a top-level artifact, so `PATCH /artifacts/{id}` changes the same
    fields whether it names a collection member or a top-level artifact. The MCP `update_artifact`
    tool promises "only the fields you supply change", and a member that ignored them would return
    200 having changed less than that.

    Both are indexed fields — `title` in the lexical arm is this `name` — so a renamed member is
    findable under its new name.

    **An edit writes the live version in place and never forks a second version** — the rule
    `upsert_identity_member` applies to a mirror, applied here to every member. A fork would leave
    the previous row answering `recall` with the content from before the edit. Both search arms
    key on `root_id`, so reindexing the edited version into the live segment replaces the entry the
    previous content left there rather than adding a second one.

    The edit lands on the lineage's CURRENT version in this container — its newest non-archived
    row — whichever id the caller named: recall hydrates a hit as that row
    (`db/backend.find_newest_by_root`), so writing an older row in place would index the new text
    against a row recall never returns. A store that has not been migrated can hold an older
    legacy `draft` beside a newer `committed` row, or the reverse; both read as live, and the
    newer one takes the edit.

    Authorization is the caller's ``verb`` on the ARTIFACT, checked here (`_require`): the
    artifact's own grants, then its container's. ``verb`` is ``update`` for an edit or a restore;
    moving to Trash archives through this function and passes ``delete``, the right Trash asks.
    When the row written is a newer version than the one named, ``verb`` is checked on that row
    as well.
    """
    _room.require_room(db)
    if get_workspace_unsafe(db, workspace_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Workspace not found")

    target = store.get_artifact(db, artifact_id)
    if target is not None and target.collection_id != workspace_id:
        target = None
    if target is None:
        target = store.get_latest_live_artifact(db, artifact_id, workspace_id)
    if target is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Artifact not found")
    _require(db, user_id, auth, target.id, verb)

    # Archive toggle. A transition is the whole of its write (see `update_workspace`).
    edits = (context, content, content_type, name, description, vector, caller_context)
    if state == ArtifactEntity.STATE_ARCHIVED and target.state != ArtifactEntity.STATE_ARCHIVED:
        _refuse_a_combined_transition(edits)
        target.state = ArtifactEntity.STATE_ARCHIVED
        target.modified_by = user_id
        target.modified_time = _now_iso()
        #: No guard: `store.update_artifact` has one `return entity` and no error path, so testing
        #: its result for `None` can only ever be False. It would not cover the real failure
        #: either — the failure that reaches a client is `put_artifact` raising, which propagates
        #: past a guard regardless.
        store.update_artifact(db, target)
        # Archive: index into the archived segment and vacate the live one.
        if reindex:
            _reindex_after_state_change(target, user_id, vacate=["live"])
        _emit_event(workspace_id, "artifact.updated", {"artifact": target.to_dict()}, actor_id=user_id)
        return target

    if target.state == ArtifactEntity.STATE_ARCHIVED and state and state != ArtifactEntity.STATE_ARCHIVED:
        _refuse_a_combined_transition(edits)
        _refuse_restoring_a_superseded_version(db, target)
        # Unarchive: every state but `archived` is `live`.
        target.state = ArtifactEntity.STATE_LIVE
        # A restore takes it out of Trash too (`services/trash.py`).
        target.trashed_by = target.trashed_time = target.trashed_from = None
        target.modified_by = user_id
        target.modified_time = _now_iso()
        #: No guard, for the reason given above.
        store.update_artifact(db, target)
        # Unarchive: index into the live segment and vacate the archived one.
        if reindex:
            _reindex_after_state_change(target, user_id, vacate=["archived"])
        _emit_event(workspace_id, "artifact.updated", {"artifact": target.to_dict()}, actor_id=user_id)
        return target

    if target.state == ArtifactEntity.STATE_ARCHIVED:
        raise HTTPException(status.HTTP_409_CONFLICT, "Cannot edit an archived artifact")

    # Edit the lineage's current version in this container, in place (see the docstring). When
    # that is a different row from the one the caller named, the caller's ``verb`` is checked on
    # the row actually written as well.
    current = store.get_current_in_collection(db, workspace_id, target.root_id or target.id)
    if current is not None:
        if current.id != target.id:
            _require(db, user_id, auth, current.id, verb)
        target = current
    if caller_context is not None:
        context = _mc.merge_caller_update(target.context, caller_context)
    elif context is not None:
        # An in-process writer (the upload path, the content routes) sets keys at the top level,
        # and they are stored there, with no `caller` (`mint_context.normalised`).
        context = _mc.normalised(context)

    dirty = False
    if name is not None and name != target.name:
        target.name = name
        dirty = True
    if description is not None and description != target.description:
        target.description = description
        dirty = True
    resealed_now = False
    if context is not None and context != target.context:
        target.context = context
        dirty = True
    if content_type is not None:
        # The context's `content_type` key follows the field (`mint_context.with_content_type`),
        # before the bytes below are stored and typed by it.
        synced = _mc.with_content_type(target.context, content_type)
        if synced != target.context:
            target.context = synced
            dirty = True
        if content_type != target.content_type:
            target.content_type = content_type
            dirty = True
    stored_ref = None
    if content is not None and content != target.content:
        stored_ref, resealed_now = _write_content(target, content)
        dirty = True
    if not dirty and vector is None:
        return target

    target.modified_by = user_id
    target.modified_time = _now_iso()
    #: No guard: `store.update_artifact` has one `return entity` and no error path, so a branch
    #: testing its result is unreachable and the `500` behind it can never be produced.
    #:
    #: A failed persist still reaches the caller: `put_artifact` raises, after the blob this call
    #: stored is removed.
    try:
        store.update_artifact(db, target)
    except BaseException:
        _room.undo_blob(db, stored_ref)
        raise
    if resealed_now:
        _record_seals(target)

    if reindex:
        try:
            from mantle.search.ingest.pipeline_unified import enqueue_index_artifact
            enqueue_index_artifact(
                target, target.collection_id, tenant_id=user_id, vector=vector,
                # An in-place rewrite: the root's previous chunks in this segment are purged
                # before the new ones go in (`pipeline_unified._mantle_index_artifact`).
                replace=True,
            )
        except Exception:
            # `warning`, not `debug` — PUBLISHING §4.4. A dropped index job is exactly the kind nobody
            # goes looking for, and `debug` is below the default level: the record existed and was
            # INVISIBLE. Logs and IS SEEN are different properties. The `mark_materialized` sibling
            # was promoted for this reason; these four were missed by that pass.
            logger.warning("reindex after update FAILED — the artifact is written but its index"
                           " entry is stale", exc_info=True)

    _emit_event(workspace_id, "artifact.updated", {"artifact": target.to_dict()}, actor_id=user_id)
    return target


@_in_one_batch
def upsert_identity_member(
    db: Database,
    user_id: str,
    workspace_id: str,
    root_id: str,
    *,
    context: Optional[str] = None,
    content: Optional[str] = None,
    content_type: Optional[str] = None,
    name: Optional[str] = None,
    description: Optional[str] = None,
    vector=None,
    report: Optional[Dict[str, Any]] = None,
    minted=None,
) -> ArtifactEntity:
    """Create-or-overwrite the live member of ``workspace_id`` whose ROOT is ``root_id``.

    ``context`` is the writer's own context. On a create it is the router's ``minted`` context
    that is stored (`mint_context.Minted`); on an overwrite the stored server-owned facets are
    kept and the writer's keys replace the rest (`mint_context.merge_caller_update`), so a writer
    cannot restate how the artifact was minted.

    ``report``, when given, receives ``{"created": True|False}`` — which of the two things this
    upsert actually did. The return value cannot say: both branches return an ``ArtifactEntity``
    and they are indistinguishable.: without it the route answered ``201 Created``
    for an overwrite, and a caller that supplied ``identity`` precisely BECAUSE the write is an
    upsert had no way to learn which half it got.

    An identity-addressed artifact is a mirror rather than a document. The caller supplied an
    `identity` — "this is the same thing I stored before", a file on disk, a session, a commit — so
    there is one true version of it and the writer is restating it.

    It writes the live version in place and never forks a second one, which is the rule every
    member write follows (`create_workspace_artifact` is born live, `update_artifact` edits in
    place): a mirror of a file that just changed must answer `recall` with the new bytes. The
    version it overwrites is the newest non-archived one under the root, so a legacy `draft` row
    in a store that has not been migrated is overwritten like any other. What is particular to this
    path is the addressing — the caller names the thing, not a version id — and the restatement:
    every supplied field overwrites, with no comparison against what is stored.

    The root is the identity and the id is the version. A top-level artifact derives its `id` from
    the identity because there `id == root_id`; a member derives its root, because that is what
    edges, grants and both search arms are keyed on (`search/ingest/pipeline_unified` indexes by
    `root_id`). Deriving the version id would make every rewrite a new thing.
    """
    _room.require_room(db)
    get_workspace(db, user_id, workspace_id, required="create")

    target = store.get_latest_live_artifact(db, root_id, workspace_id)
    if target is None and store.get_raw_artifact(db, root_id) is not None and not any(
            (v.get("collection_id") == workspace_id) for v in (db.artifacts.versions_of(root_id) or [])):
        # The identity is a root that lives in another container: writing here would leave a
        # version row under a root this container does not hold.
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "this identity names an artifact in another container")

    if target is None:
        created = create_workspace_artifact(
            db=db, user_id=user_id, workspace_id=workspace_id,
            context=context or "", content=content or "",
            root_id=root_id, name=name, content_type=content_type,
            vector=vector, enqueue_index=False, minted=minted,
        )
        if description is not None:
            created.description = description
        created.modified_by = user_id
        created.modified_time = _now_iso()
        #: No guard, same as above.
        store.update_artifact(db, created)
        _index_identity_member(created, user_id, vector)
        _emit_event(workspace_id, "artifact.created",
                    {"artifact": created.to_dict()}, actor_id=user_id)
        if report is not None:
            report["created"] = True
        return created

    if context is not None:
        target.context = _mc.merge_caller_update(target.context, context)
    if content_type is not None:
        # The context's `content_type` key and the field, before the bytes below are stored and
        # typed by them (`mint_context.with_content_type`).
        target.context = _mc.with_content_type(target.context, content_type)
        target.content_type = content_type
    stored_ref, resealed = None, False
    if content is not None and content != target.content:
        stored_ref, resealed = _write_content(target, content)
    if name is not None:
        target.name = name
    if description is not None:
        target.description = description
    target.modified_by = user_id
    target.modified_time = _now_iso()
    #: No guard, same as above.
    try:
        store.update_artifact(db, target)
    except BaseException:
        _room.undo_blob(db, stored_ref)
        raise
    if resealed:
        _record_seals(target)
    _index_identity_member(target, user_id, vector, replace=True)
    _emit_event(workspace_id, "artifact.updated", {"artifact": target.to_dict()}, actor_id=user_id)
    if report is not None:
        report["created"] = False
    return target


def _index_identity_member(artifact: ArtifactEntity, user_id: str, vector, *,
                           replace: bool = False) -> None:
    """Index a mirror write. ``replace`` marks an overwrite of content already indexed; see
    `pipeline_unified.enqueue_index_artifact`.

    A failure here logs at warning. The sibling reindex calls swallow failures at `debug` because a
    missed reindex is recoverable; on this path the artifact is a mirror whose purpose is to be
    found, so an index that did not happen is the feature failing behind a successful-looking
    write, and it is reported at the level an operator reads.
    """
    try:
        from mantle.search.ingest.pipeline_unified import enqueue_index_artifact
        enqueue_index_artifact(
            artifact, artifact.collection_id, tenant_id=user_id, vector=vector,
            **({"replace": True} if replace else {}),
        )
    except Exception:
        logger.warning(
            "identity member %s indexed with no vector arm — recall will not find it "
            "semantically", artifact.id, exc_info=True,
        )


def delete_artifact(
    db: Database, user_id: str, workspace_id: str, artifact_id: str, *, cascade: bool = False,
    auth: Any = None,
) -> Dict[str, Any]:
    """Erase one artifact: every version of it, the content blobs they hold (unless another row
    still names one), its edges and its search-index entries (`services/artifact_erasure`).
    Returns the member counts and, under ``erased``, what the erase destroyed and kept.

    ``workspace_id`` is the containing collection and is REQUIRED, not optional. Both the
    S3 arm and the index arm are keyed on it, so a blank one deletes the row and leaves the
    plaintext chunks searchable — a delete that reports success and erases nothing that
    matters. Refuse the call instead: a caller that cannot name the container has not
    established which artifact it is deleting.

    This artifact may itself be a container — a sub-collection filed inside another one rather than
    a top-level workspace — in which case it can have members of its own. Those are handled exactly
    as:func:`delete_workspace` handles a top-level container's members: detached (evicted rather
    than destroyed) unless ``cascade=True``. Without the check a sub-collection would be unlinked
    while its own members' edges still pointed at a container id that resolves to nothing.

    Requires the caller's ``delete`` on the artifact (`_require`), checked here, so the trash
    purge, which deletes as the person who trashed it, is refused once that person may no longer
    delete it.
    """
    if not workspace_id:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "delete_artifact requires the containing collection id",
        )
    # Its header only: deleting reads no content, so a body that will not open never stops it.
    artifact = get_workspace_artifact(db, user_id, workspace_id, artifact_id, strict=False)
    _require(db, user_id, auth, artifact.id, "delete")

    children = store.list_collection_artifacts(db, artifact_id, include_archived=True)
    counts: Dict[str, Any] = {"detached": 0, "destroyed": 0, "refused": 0,
                              "erased": _erasure.empty_counts()}
    if children:
        counts = _delete_or_detach_members(db, artifact_id, user_id, children, cascade=cascade,
                                           auth=auth)

    # The artifact itself: every version, the blobs they hold, their edges and their index entries
    # (`services/artifact_erasure`). A blob another artifact still names is kept and counted.
    _erasure.add_counts(counts.setdefault("erased", _erasure.empty_counts()),
                        erase_artifact(db, artifact_id, collection_id=workspace_id, settle=False))
    _erasure.settle_store(db)

    _emit_event(workspace_id, "artifact.deleted", _deleted(artifact_id, artifact),
                actor_id=user_id)
    return counts


def _require(db: Database, user_id: str, auth: Any, artifact_id: str, verb: str) -> None:
    """Refuse unless the caller holds ``verb`` on ``artifact_id`` (``check_access``: its own grants,
    then the light cone above it). Each member write runs it itself, so a caller that is not a
    route (the trash purge, an operator) is checked exactly as a request is. ``auth`` is the
    request's when there is one, since a grant key's reach is its own; without one the check is
    the person ``user_id``'s. A refusal is the 404 ``check_access`` raises."""
    from mantle.services.dependencies import AuthContext, check_access

    if auth is None:
        auth = AuthContext(principal_id=user_id, principal_type="user", user_id=user_id)
    check_access(auth, artifact_id, verb, db)


def _raw_root_id(db: Database, any_id: str) -> str:
    """The root id of an artifact named by its root id or any of its version ids, read from the
    raw row (no decryption); an id with no row is its own."""
    try:
        raw = db.artifacts.get_artifact(any_id)
    except Exception:  # noqa: BLE001 — unreadable: the id as given
        return any_id
    if not isinstance(raw, dict):
        return any_id
    return str(raw.get("root_id") or raw.get("id") or any_id)


def _may_update_artifact(db: Database, auth: Any, artifact_id: str) -> bool:
    """May this caller change `artifact_id`? Fails closed, as `_may_delete_artifact` does."""
    if auth is None:
        return False
    try:
        from mantle.services.dependencies import check_access

        check_access(auth, artifact_id, "update", db)
        return True
    except Exception:
        return False


def _may_delete_artifact(db: Database, auth: Any, artifact_id: str) -> bool:
    """May this caller delete `artifact_id` in its own right — an owner grant or a delete grant?

    Fails CLOSED on every uncertainty — no `auth`, an unavailable check, an unexpected error.
    The thing being decided is whether to destroy someone's artifact; "could not tell" must never
    resolve to "yes".
    """
    if auth is None:
        return False
    try:
        from mantle.services.dependencies import check_access

        check_access(auth, artifact_id, "delete", db)
        return True
    except Exception:
        return False


def remove_artifact_from_container(
    db: Database,
    user_id: str,
    container_id: str,
    artifact_id: str,
    auth: Any = None,
) -> ArtifactEntity:
    """Remove an artifact from a container. Removing never destroys.

    Works on any container, not just workspaces. Authorized here: ``evict`` on the container for a
    secondary edge, since detaching is a container operation and the member survives it. Removing
    the member's creation edge deletes it at Origin, so that asks ``delete`` on the member. Admin on
    the container passes either. Both ids are read as root ids first, so a member or a container
    named by one of its version ids is the same edge.

    - **Another container still holds the root:** its edge here is detached and nothing else
      changes. An artifact HOMED here (its current version's `collection_id` is this container) is
      also taken out of the search index, in every state: recall reads an artifact's index entry
      from its home collection (`lightcone.resolve_authorized_scope`), so a homed row that kept its
      entry would still answer a recall scoped to the container it was removed from. It stays homed
      here, because the home is also the content-key scope (`db/doc_boundary.content_key_scope`).
    - **Nothing else holds it:** it is archived in place and keeps its edge here, so it leaves the
      container's live listing and recall and stays in the container's archived listing, where it
      can be restored or deleted. Detaching it would leave an artifact that nothing lists.
      Archiving changes the artifact, so it needs the caller's `update` on it as well as `evict` on
      the container; without that the removal is refused rather than orphaning the artifact.

    Returns the artifact: its `state` is `archived` when the removal archived it.
    """
    parent = store.get_origin_parent(db, _raw_root_id(db, artifact_id))
    creation = bool(parent) and parent[0] == _raw_root_id(db, container_id)
    try:
        _require(db, user_id, auth, *((artifact_id, "delete") if creation
                                      else (container_id, "evict")))
    except HTTPException:
        from mantle.services import grant_service
        if not grant_service.can_admin(db, user_id, container_id):
            raise

    # Resolve the root_id: the caller may pass a version id or a root_id.
    root_id = artifact_id
    artifact = store.get_artifact(db, artifact_id)
    if artifact:
        root_id = artifact.root_id or artifact.id

    # The edge is the canonical link. If there's no edge, the artifact
    # is not in this container.
    edge = store.get_edge(db, container_id, root_id)
    if not edge:
        # Naming which 404 this is: the artifact usually exists and simply is not in this
        # container, so a message that only names a missing artifact would read as "gone" for
        # the common case, when a caller could act on the more precise answer.
        #
        # Still a 404 and still safe: the caller already holds `evict` on the container, and
        # "not a member of this container" says strictly less about the artifact's global
        # existence than "not found" would appear to.
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            "That artifact is not a member of this container — nothing was detached. It may "
            "exist elsewhere, or not exist at all; this route cannot tell you which.")

    held_elsewhere = store.count_other_containers_for_root(db, root_id, container_id) > 0
    if held_elsewhere and _is_creation_edge(db, container_id, root_id):
        # 2026-11-14: removing the edge an artifact was made through, while it is held elsewhere,
        # left it with no home, and Origin then reads it as deleted for everyone but its owner.
        # Its content is keyed under the collection it was made in, so it stays here.
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "This was made here. Remove it everywhere, or keep it here and also show it there.")
    if not held_elsewhere:
        # Remove only unlinks. An artifact held nowhere else used to be destroyed.
        current = (store.get_current_in_collection(db, container_id, root_id)
                   or store.get_latest_live_artifact(db, root_id))
        if current is None:
            # Already archived: removing it again changes nothing.
            return artifact or ArtifactEntity(id=root_id, root_id=root_id)
        if not _may_update_artifact(db, auth, current.id):
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                "This is the only place that artifact is kept, and removing it would archive it; "
                "you are not permitted to change it. Ask its owner.")
        return update_artifact(db, user_id, current.collection_id or container_id, current.id,
                               state=ArtifactEntity.STATE_ARCHIVED, auth=auth)

    store.remove_artifact_from_collection(db, container_id, root_id)

    local = store.get_current_in_collection(db, container_id, root_id)
    if local is not None and local.collection_id == container_id:
        try:
            from mantle.search.ingest.pipeline_unified import delete_artifact_from_index
            # Every segment: `delete_artifact_from_index` purges live, archived and the legacy
            # draft segment.
            delete_artifact_from_index(local.id, root_id, collection_id=container_id)
        except Exception:
            logger.warning("index removal FAILED for %s — it was removed from %s and a recall "
                           "scoped there can still return it", root_id, container_id,
                           exc_info=True)

    _emit_event(container_id, "artifact.deleted", _deleted(artifact_id, artifact or local),
                actor_id=user_id)
    return artifact or ArtifactEntity(id=root_id, root_id=root_id)


def add_artifact_to_workspace(
    workspace_db: Database,
    collection_db: Database,
    user_id: str,
    workspace_id: str,
    artifact_root_id: str,
    grant_key: Optional[GrantEntity] = None,
) -> Optional[ArtifactEntity]:
    """
    Link an existing artifact (by root_id) into another collection via an edge.
    This is the "publish" action from the spec — it does not create a new
    artifact record.
    """
    get_workspace(workspace_db, user_id, workspace_id, required="add")

    # Must resolve to a live version somewhere.
    live = store.get_latest_live_artifact(workspace_db, artifact_root_id)
    if not live:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Artifact not readable")

    order_key = after_key(store.get_last_order_key(workspace_db, workspace_id))
    store.add_artifact_to_collection(workspace_db, workspace_id, artifact_root_id, order_key,
                                     origin=False,
                                     propagate=_link_mask(workspace_db, user_id, live.id))
    return live


def _is_creation_edge(db: Database, container_id: str, root_id: str) -> bool:
    """Is the edge `container_id` -> `root_id` the artifact's creation edge (`is_origin`)?"""
    return bool((store.get_edge(db, container_id, root_id) or {}).get("origin"))


def move_workspace_artifact(
    db: Database,
    user_id: str,
    workspace_id: str,
    artifact_id: str,
    before_id: Optional[str],
    after_id: Optional[str],
    expected_version: Optional[int] = None,
) -> int:
    """Reposition an artifact within its workspace by rewriting its membership edge's order key.

    ``before_id`` and ``after_id`` name the neighbours to land between; a fractional key between
    their two order keys is assigned, so no other edge is touched and concurrent moves elsewhere
    in the list do not collide. Either may be ``None`` for "at the start"/"at the end".

    Always returns ``0``: ordering is not versioned, edges are authoritative, and
    ``expected_version`` is accepted for call-site compatibility WITHOUT being enforced — this
    call has no optimistic-concurrency check and a caller must not read one into it.

    Requires ``update``; raises ``HTTPException(404)`` for a missing workspace or artifact.
    """
    get_workspace(db, user_id, workspace_id, required="update")
    artifact = store.get_artifact(db, artifact_id)
    if not artifact:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Artifact not found")
    root_id = artifact.root_id

    before_key = None
    after_key_str = None
    if before_id:
        before = store.get_edge(db, workspace_id, before_id) or {}
        before_key = before.get("order_key")
    if after_id:
        after_rec = store.get_edge(db, workspace_id, after_id) or {}
        after_key_str = after_rec.get("order_key")

    new_key = mid_key(before_key, after_key_str)
    store.set_edge_order_key(db, workspace_id, root_id, new_key)
    return 0


def get_artifacts_order_version(db: Database, user_id: str, workspace_id: str) -> int:
    """Always ``0``. Membership edges carry ordering directly, so there is no order counter to
    report; the call survives to give ordering clients a stable value to echo back, and the
    access check it performs is the part that still has an effect.

    Requires ``read``; raises ``HTTPException(404)`` otherwise.
    """
    get_workspace(db, user_id, workspace_id, required="read")
    return 0  # order is not versioned — edges are authoritative for ordering


# ---------------------------------------------------------------------------
# File upload helpers
# ---------------------------------------------------------------------------

def _tenant_prefix_for_workspace(db: Database, user_id: str, workspace_id: str) -> str:
    ws = get_workspace(db, user_id, workspace_id, required="read")
    return f"{ws.created_by}"


def initiate_upload_and_create_artifact(
    db: Database,
    user_id: str,
    workspace_id: str,
    filename: str,
    content_type: str,
    size: int,
    before_id: Optional[str] = None,
    context: Optional[dict] = None,
):
    """Create an artifact to receive a file upload; return ``(descriptor, artifact)``.

    The descriptor is ``{"upload_id", "mode", "url", "method", "key"}`` and always describes a
    proxied upload — the client PUTs bytes to Mantle, which envelope-encrypts them before they
    reach object storage. No presigned storage URL is ever handed out, so storage stays invisible
    to callers and never receives plaintext.

    ``size`` and ``content_type`` are the client's claim, recorded in context so the UI has
    something to show; the true values are read back from storage on completion. The artifact is
    created unindexed because it has no content yet —:func:`update_upload_status` indexes it
    once the bytes land. It is born ``live`` (:func:`create_workspace_artifact`) and every
    later write goes through `update_artifact` in place, so the completed upload is in the
    segment `recall` reads by default.

    Requires ``create`` on the workspace; raises ``HTTPException(404)`` otherwise.
    """
    _room.require_room(db)
    from mantle.services.content_service import get_content_storage_mode
    from mantle.services.ingest_runner_service import describe_content_processing

    tenant = _tenant_prefix_for_workspace(db, user_id, workspace_id)

    base_ctx: Dict[str, Any] = {
        "content_source": "agience-content",
        "access": "private",
        "filename": filename,
        "content_type": content_type,
        "size": size,
        "storage": {"mode": get_content_storage_mode()},
        "processing": describe_content_processing(content_type, upload_complete=False),
        "upload": {"status": "initiated", "progress": 0.0},
    }
    if context:
        base_ctx.update(context)

    # Typed as the file it receives, not left untyped: the type is what a reader renders it as and
    # what a `type:` filter matches. 2026-10-23, a tester: an uploaded Markdown file showed as a
    # generic card and `type:text/markdown` did not find it.
    artifact = create_workspace_artifact(
        db,
        user_id,
        workspace_id,
        context=_ensure_json_str(base_ctx),
        content="",
        before_id=before_id,
        enqueue_index=False,
        content_type=content_type or None,
    )

    key = f"{tenant}/{artifact.id}.content"

    patched_ctx = _safe_parse_context(artifact.context)
    patched_ctx["content_key"] = key
    up = patched_ctx.setdefault("upload", {})
    # Proxied upload: the client PUTs bytes to Mantle, which envelope-encrypts them on
    # the byte path before writing to the object store. No presigned S3 URL — storage
    # is invisible to callers and never receives plaintext.
    up["mode"] = "proxied"
    up["s3_key"] = key

    updated = update_artifact(
        db, user_id, workspace_id, artifact.id,
        context=_ensure_json_str(patched_ctx),
        reindex=False,
    )

    return (
        {
            "upload_id": updated.id,
            "mode": "proxied",
            "url": f"/artifacts/{updated.id}/content",
            "method": "PUT",
            "key": key,
        },
        updated,
    )


#: The upload statuses `update_upload_status` acts on. `uploading` and `failed` only record state;
#: `complete` finalises the write. This tuple is checked rather than implied, because any value
#: outside it would otherwise fall through every branch and return 200 having done nothing.
_UPLOAD_STATUSES = ("uploading", "failed", "complete")


def artifact_uploaded(ctx: Dict[str, Any]) -> bool:
    """Whether a context records a finished upload: its bytes are recorded and no upload is open."""
    return "upload" not in ctx and bool(ctx.get("content_sha256") or ctx.get("content_cas_ref"))


def update_upload_status(
    db: Database,
    user_id: str,
    workspace_id: str,
    upload_id: str,
    status_value: Optional[str] = None,
    progress: Optional[float] = None,
    parts: Optional[List[Dict]] = None,
    context_patch: Optional[Dict] = None,
):
    """Advance an in-progress upload and return the updated artifact.

    ``uploading`` and ``failed`` only record state in the artifact's context and return without
    touching storage; ``failed`` additionally marks every processing stage failed. ``complete``
    finalizes a multipart write if there is one, reads the object's TRUE size and content type
    back from storage (the values recorded at initiation were the client's claim), mirrors the
    object to durable storage, and drops the ``upload`` section — after which the artifact
    indexes on the ordinary update path.

    Raises ``HTTPException(400)`` for an unrecognised ``status_value``, for a ``complete`` whose
    context carries no key or mode, for a multipart completion missing its id or parts, and when
    the object is not in storage. Raises ``HTTPException(502)`` if the durable copy fails, which
    leaves the upload unfinished rather than reporting a success only the edge bucket can serve.

    Every unrecognised ``status_value`` must be refused rather than silently accepted: without the
    check, any string outside ``("uploading", "failed", "complete")`` would fall through every
    branch, change nothing, and return the artifact with 200 — a client that wrote ``"Complete"``
    or ``"completed"`` would be told it had succeeded while the upload never finalised: the object
    unmirrored, the ``upload`` section never dropped, and nothing anywhere recording that a status
    had been ignored.

    Nothing that worked before behaves differently: an unrecognised value already did nothing,
    so the only requests newly refused are ones that were silently no-ops.
    """
    # FIRST, before any store read. The branches below are the definition of this set and this
    # guard must keep naming exactly them. At the top deliberately: a request that cannot be acted
    # on should not cost an artifact lookup before it is refused.
    # `None` means 'leave the status alone'. It is not a synonym for `uploading`: sending
    # `body.status or "uploading"` would make an empty `PATCH {}` write `uploading` — and on an
    # upload that had already completed that would silently revert it, because the branch below
    # assigns whatever it is given. A PATCH that names no field must change no field; that is what
    # PATCH means.
    if status_value is not None and status_value not in _UPLOAD_STATUSES:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "Unknown upload status %r. Expected one of: %s."
            % (status_value, ", ".join(_UPLOAD_STATUSES)))

    from mantle.services.content_service import (
        complete_multipart,
        head_object,
        local_content_has,
        persist_object_to_durable,
    )
    from mantle.services.ingest_runner_service import describe_content_processing

    artifact = get_workspace_artifact(db, user_id, workspace_id, upload_id)
    ctx = _safe_parse_context(artifact.context)

    # A finished upload stays finished. The content PUT completes the upload itself, and the
    # client's progress reports are sent without waiting, so a report, a `complete` or a `failed`
    # can arrive after it: none of them reopens the upload, and each answers with the artifact.
    if artifact_uploaded(ctx):
        return artifact

    if context_patch:
        for k, v in context_patch.items():
            ctx[k] = v

    up = dict(ctx.get("upload") or {})
    if progress is not None:
        up["progress"] = max(0.0, min(1.0, progress))

    key = up.get("s3_key")
    mode = up.get("mode")

    if status_value is None:
        # Progress / parts / context only. The upload's own status is untouched.
        ctx["upload"] = up
        return update_artifact(
            db, user_id, workspace_id, upload_id,
            context=_ensure_json_str(ctx),
            reindex=False,
        )

    if status_value in ("uploading", "failed"):
        up["status"] = status_value
        ctx["upload"] = up
        if status_value == "failed":
            processing = dict(ctx.get("processing") or {})
            for k in ("asset_status", "content_status", "index_status", "status"):
                processing[k] = "failed"
            ctx["processing"] = processing
        return update_artifact(
            db, user_id, workspace_id, upload_id,
            context=_ensure_json_str(ctx),
            reindex=False,
        )

    if status_value == "complete":
        if not key or not mode:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Upload context missing key or mode")

        if mode == "multipart":
            multipart_id = up.get("multipart_id")
            if not multipart_id:
                raise HTTPException(status.HTTP_400_BAD_REQUEST, "Multipart requires multipart_id")
            effective_parts = parts
            if not effective_parts:
                head = head_object(key)
                if not head:
                    raise HTTPException(status.HTTP_400_BAD_REQUEST, "Multipart requires parts list")
                effective_parts = []
            normalized: List[Dict[str, Any]] = []
            for p in effective_parts or []:
                if not isinstance(p, dict):
                    continue
                part_num = p.get("PartNumber") or p.get("part_number") or p.get("partNumber") or p.get("part")
                etag = p.get("ETag") or p.get("etag") or p.get("e_tag")
                if not part_num or not etag:
                    continue
                try:
                    part_num_int = int(part_num)
                except Exception:
                    continue
                if isinstance(etag, str) and etag.startswith('"') and etag.endswith('"'):
                    etag = etag[1:-1]
                normalized.append({"PartNumber": part_num_int, "ETag": etag})
            if normalized:
                normalized.sort(key=lambda x: x["PartNumber"])
                complete_multipart(key, multipart_id, normalized)

        # ⛔ THE LOCAL CAS IS THE STORE; THE OBJECT STORE IS ITS MIRROR, AND THIS GATE HELD THE
        # MIRROR TO BE THE STORE. `head_object` asks S3/MinIO and nothing else, so on a node with
        # no object store — a configuration `PUT /artifacts/{id}/content` explicitly supports, in
        # its own words "a node with no object store is a complete configuration: the write
        # succeeds, nothing warns" — every upload wrote its bytes, verified them, and was then
        # refused completion because the mirror had never been asked to hold them. The artifact
        # stayed in `uploading` forever and the card never left Draft. Measured end to end
        # 2026-09-13.
        #
        # ⚠ ASK THE TIERS IN THE ORDER THE READ PATH ASKS THEM. `GET /artifacts/{id}/content`
        # resolves "local CAS first, object store behind it — the one tiered path, so this finds
        # what a write on this node stored, with or without a mirror". A completion check that
        # consults only the mirror can refuse content the very next read serves.
        head = head_object(key)
        local_ref = ctx.get("content_cas_ref")
        if not head and not (isinstance(local_ref, str) and local_content_has(local_ref)):
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "Upload content not found in this node's CAS or its object store",
            )

        # Only the mirror can restate these; absent a mirror the values the write set are kept.
        if head:
            ctx["size"] = head.get("ContentLength", ctx.get("size"))
            ctx["content_type"] = head.get("ContentType", ctx.get("content_type"))
        ctx["processing"] = describe_content_processing(ctx.get("content_type") or "", upload_complete=True)
        # The mint described the empty body the upload was initiated with; describe the bytes
        # that landed (`mint_context.readdressed`): the digest the content route recorded, and a
        # length the store measured — the mirror's, or the one the content route recorded
        # (`content_bytes`). Never `size`: that is a client key, which `context_patch` can set.
        measured = [n for n in ((head or {}).get("ContentLength"), ctx.get("content_bytes"))
                    if isinstance(n, int) and not isinstance(n, bool)]
        ctx = json.loads(_mc.readdressed(
            ctx, sha256=ctx.get("content_sha256"), nbytes=measured[0] if measured else None))

        try:
            if persist_object_to_durable(key):
                storage = dict(ctx.get("storage") or {})
                storage["durable_synced"] = True
                storage["durable_key"] = key
                ctx["storage"] = storage
        except Exception:
            logger.warning("Durable content sync failed for key=%s", key)
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Failed to persist upload to durable storage")

        ctx.pop("upload", None)

        # The artifact takes the type the bytes were stored under, which the mirror restates.
        result = update_artifact(
            db, user_id, workspace_id, upload_id,
            context=_ensure_json_str(ctx),
            content_type=ctx.get("content_type") or None,
        )
        _emit_event(workspace_id, "upload.complete", {"artifact": result.to_dict()}, actor_id=user_id)
        return result

    raise HTTPException(status.HTTP_400_BAD_REQUEST, "Invalid status")


# ---------------------------------------------------------------------------
# Artifact-scoped grant keys (inbound / stream)
# ---------------------------------------------------------------------------
#
# A card key is an ordinary grant key (services/grant_key_service) scoped to the one
# workspace the card lives in, so what the key may do is legible in the same CRUDEASIO
# bits as any other grant.

_KEY_CONTEXT_MAP: Dict[str, Tuple[str, str, str]] = {
    "stream":  ("stream",  "obs_grant_key_id", "Stream Source"),
    "inbound": ("inbound", "grant_key_id",     "Inbound Source"),
}

#: What a card key may do in its workspace: read the card and post messages back.
#: Deliberately not `can_delete`/`can_admin` — an inbound webhook URL is the most
#: exposed credential in the system and should not be able to destroy the workspace.
_CARD_KEY_FLAGS = {"can_read": True, "can_create": True, "can_update": True, "can_add": True}


def rotate_artifact_key(
    db: Database,
    user_id: str,
    workspace_id: str,
    artifact_id: str,
    store_db: Database,
    key_context: str,
) -> Dict[str, str]:
    """Issue a fresh card key for an artifact's ``stream`` or ``inbound`` endpoint, revoking the
    one it replaces, and record the new key's id in the artifact's context.

    Returns ``{"workspace_id", "artifact_id", "key_id", "key"}``. ``key`` is shaped
    ``"<artifact_id>:<secret>"`` because:func:`resolve_card_key` authenticates the pair, and
    this return is the ONLY time the secret is available — it is hashed at rest and cannot be
    recovered afterwards, so a caller that drops it must rotate again.

    The grant is scoped to the WORKSPACE, not to the artifact, carrying read/create/update/add
    and deliberately not delete or admin: an inbound webhook URL is the most exposed credential
    in the system and must not be able to destroy the workspace it posts into. Binding to the
    issuing artifact is enforced separately, by the ``key_id`` written into context here.

    The prior key is revoked rather than deleted so it stays visible in the grant ledger. A
    revocation that fails is logged and rotation proceeds — the replaced key can therefore
    outlive the rotation, and a caller rotating in response to a leak must confirm the old key
    is revoked rather than assume it.

    The only access this checks is ``read`` on the workspace, by way of the artifact lookup —
    while the key it mints carries create/update/add. Callers that expose this must gate it on
    the authority they intend to require; it does not gate itself.

    Raises ``HTTPException(400)`` for a ``key_context`` outside ``{"stream", "inbound"}`` and
    ``HTTPException(404)`` if the artifact is not readable in this workspace.
    """
    from mantle.services import grant_key_service
    binding = _KEY_CONTEXT_MAP.get(key_context)
    if not binding:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Unknown key_context: {key_context}")
    context_section, key_id_field, key_label_prefix = binding

    artifact = get_workspace_artifact(db, user_id, workspace_id, artifact_id)
    ctx = _safe_parse_context(artifact.context)
    section_cfg = dict(ctx.get(context_section) or {})

    # Rotation must invalidate the old credential. Revoked rather than deleted so the
    # replaced key stays visible in the grant ledger.
    old_key_id = section_cfg.get(key_id_field)
    if isinstance(old_key_id, str) and old_key_id.strip():
        try:
            old = store.get_grant_by_id(store_db, old_key_id.strip())
            if old is not None:
                grant_key_service.revoke(store_db, old, user_id)
        except Exception:
            logger.warning("card-key rotation: revoking prior key failed", exc_info=True)

    created, raw_key = grant_key_service.mint(
        store_db,
        user_id=user_id,
        name=f"{key_label_prefix} - {artifact_id}",
        resource_id=workspace_id,
        flags=_CARD_KEY_FLAGS,
        notes=f"card:{key_context}:{artifact_id}",
    )

    section_cfg[key_id_field] = created.id
    ctx[context_section] = section_cfg
    update_artifact(db, user_id, workspace_id, artifact_id, context=_ensure_json_str(ctx))

    return {
        "workspace_id": workspace_id,
        "artifact_id": artifact_id,
        "key_id": created.id,
        "key": f"{artifact_id}:{raw_key}",
    }


def resolve_card_key(
    db: Database,
    artifact_id: str,
    token: str,
    store_db: Database,
    key_context: Optional[str] = None,
) -> Tuple[ArtifactEntity, CollectionEntity, str]:
    """Authenticate a card key and return the artifact, its workspace, and the owner.

    Every failure is 404 regardless of cause, so a caller holding a wrong token cannot
    use the response to learn which artifact ids exist.
    """
    from mantle.services import grant_key_service

    artifact = store.get_artifact(db, artifact_id)
    if not artifact:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")

    workspace_id = artifact.collection_id
    root = grant_key_service.authenticate(store_db, token)
    if root is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid credentials")

    ws = store.get_collection_by_id(db, workspace_id)
    if not ws:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")

    # The key must actually reach THIS workspace and be able to write to it. Resolving
    # the bundle means a key that carries the workspace as a member works too, without
    # this path needing to know whether it was a bundle.
    effective = grant_key_service.resolve(store_db, root)
    if not any(
        g.resource_id == workspace_id and getattr(g, "can_create", False)
        for g in effective
    ):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")

    # Bind the key to the specific card that issued it: a stream key for one card must
    # not post as another card in the same workspace.
    ctx = _safe_parse_context(artifact.context)
    binding = _KEY_CONTEXT_MAP.get(key_context) if key_context else None
    if binding:
        section_cfg = ctx.get(binding[0]) or {}
        if isinstance(section_cfg, dict):
            expected = section_cfg.get(binding[1])
            if isinstance(expected, str) and expected.strip():
                if str(root.id or "") != expected.strip():
                    raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")

    return artifact, ws, ws.created_by


def receive_card_inbound_message(
    db: Database,
    artifact_id: str,
    token: str,
    text: str,
    channel: Optional[str] = None,
    context: Optional[dict] = None,
    metadata: Optional[dict] = None,
    store_db: Optional[Database] = None,
) -> Tuple[str, str]:
    """Record an inbound webhook message as a new artifact in the card's workspace.

    Authenticates ``token`` as that card's ``inbound`` key, then creates the message artifact as
    the workspace owner rather than as the credential: a webhook has no user behind it, and the
    owner is the principal accountable for what lands in their workspace. The originating card is
    kept in the new artifact's context as ``source_artifact_id``, so provenance survives even
    though the writer is recorded as the owner.

    Returns ``(message_artifact_id, workspace_id)``. Raises ``HTTPException(401)`` for a token
    that does not authenticate and ``HTTPException(404)`` for every other failure — including a
    valid token pointed at the wrong card — so a caller cannot use the response to probe which
    artifact ids exist.
    """
    source_artifact, ws, owner_id = resolve_card_key(
        db, artifact_id, token, store_db or db, key_context="inbound"
    )
    # A webhook body is a client: its server-owned keys are refused like any other door's, and
    # the provenance this function records — which card, which channel — is applied after the
    # body's keys, so the body cannot restate it.
    card_ctx: Dict[str, Any] = _mc.client_part(context) if isinstance(context, dict) else {}
    if isinstance(metadata, dict):
        card_ctx.setdefault("metadata", metadata)
    card_ctx["source_artifact_id"] = artifact_id
    card_ctx["inbound"] = {"channel": channel or "unknown", "via": "webhook"}

    msg = create_workspace_artifact(
        db=db, user_id=owner_id, workspace_id=ws.id,
        context=_ensure_json_str(card_ctx), content=text or "",
    )
    return msg.id or "", ws.id


# ---------------------------------------------------------------------------
# Native dispatch handlers — called by operation_dispatcher for type.json
# ``dispatch: { kind: "native", target: "workspace_service.<fn>" }``
# ---------------------------------------------------------------------------

async def dispatch_create_workspace(artifact: dict, body: dict, ctx: Any) -> dict:
    """Create a workspace via the ``create`` operation on workspace type."""
    name = (body or {}).get("name") or DEFAULT_WORKSPACE_NAME
    ws = create_workspace(ctx.store_db, ctx.user_id, name)
    return ws.to_dict()
