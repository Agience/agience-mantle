# routers/artifacts_router.py
#
# Unified Artifact API — single REST surface for all artifact operations.
#
# Replaces per-container endpoints (workspaces, collections, agents, inbound,
# search) with a container-agnostic set of verbs:
#
# POST /artifacts → Create (with `container_id` in the body, this
# IS the container Add — there is no separate
# add-to-container route)
# GET /artifacts/visible → List what the caller's light cone reaches
# GET /artifacts/{id} → Read
# GET /artifacts/{id}/children → List a container's members
# PATCH /artifacts/{id} → Update
# DELETE /artifacts/{id} → Delete
# DELETE /artifacts/{id}/children/{child_id}
# → Detach one member from a container (the root survives)
# POST /artifacts/recall → Recall (ordered + hydrated; `candidates: true` for the
# same narrowed set unordered — one handler, so both
# modes resolve authorization identically)
# POST /artifacts/batch → Batch fetch by IDs
#
# Specialized endpoints:
#   POST   /artifacts/{id}/upload-initiate      → Initiate an upload
#   PATCH  /artifacts/{id}/upload-status        → Update upload progress
#   GET    /artifacts/{id}/content-url          → Points at the proxied content route below
#   GET    /artifacts/{id}/content              → Proxied download (decrypts on the byte path)
#   PUT    /artifacts/{id}/content              → Proxied upload (encrypts on the byte path)
#   PATCH  /artifacts/{id}/children/order       → Reorder a container's children
#   POST   /artifacts/{id}/warm                 → Materialize a collection's latent artifacts
#   GET    /artifacts/store-keys                → The context keys the store owns
#
# There is no move verb: an artifact's home is its membership edges, so moving one is
# `POST /artifacts` (link into the target) plus `DELETE /artifacts/{artifact_id}/children/{child_id}`.
#
# Mantle stores artifacts as (content_type, context, content); content_type is a
# LABEL (not resolved to a type.json). Operation dispatch (/op) is an application
# concern and runs above this layer; one create-time dispatch remains here, for
# top-level container types.
#
# Real-time event subscription is handled by the unified /events WebSocket
# (see routers/events_router.py), not a per-container SSE endpoint.

import base64
import hashlib
import itertools
import json
import re
import logging
import time
import uuid
from datetime import datetime
from typing import (Annotated, Any, Dict, Iterable, Iterator, List, Literal, Optional, Set, Tuple,
                    Union)

#: `ACTIONS` is imported at MODULE scope so the `action` parameter can publish its own enum.
#: `attenuation` imports nothing but stdlib, so there is no cycle to defer around.
from mantle.attenuation import ACTIONS
from mantle.search.lazy import INDEX_HINTS
#: The artifact-state vocabulary, imported so `PATCH` can publish and enforce it. The entity is
#: the authority on what state an artifact is in. `search.mantle.wiring`'s `VALID_SEGMENTS` is the
#: index's own mirror of the same two states; reconciling the two reaches into the search arm and
#: is not this route's call to take.
from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE, Artifact as _ArtifactStates
from mantle.db.constants import LEGACY_LIVE_STATES as _LEGACY_LIVE_STATES
from mantle.db.doc_boundary import content_address, is_credential
from mantle.services.mint_context import client_part as _mc_client_part
from mantle.services import new_titles
from mantle.services import type_offers

from mantle.db.store import Database
from mantle.search.beacon.density import dense_excerpt, dense_windows
from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query, Request, Response, status
from mantle.core.generation import DESCRIPTION as GENERATION, Generation
from mantle.core.generation import checked as generation_checked, writing as generation_writing
from pydantic import (BaseModel, ConfigDict, Field, field_validator, model_serializer,
                      model_validator)
from pydantic.functional_serializers import SerializerFunctionWrapHandler

from mantle.services.dependencies import get_store_db
import mantle.db.backend as store
from mantle.db.backend import count_children as db_count_children
from mantle.services.dependencies import (
    get_auth,
    AuthContext,
    allowed_actions,
    check_access,
    job_reach_of,
    offload_search,
    offload_sync,
    prefetch_access,
)
from mantle.search.field_filters import filterable_field_names as _filterable_field_names
from mantle.search.mantle.sse.limit import SearchTimedOut
from mantle.api.errors import ERROR_DESCRIPTIONS as _ERROR_DESCRIPTIONS
from mantle.api.unknown_fields import CountsUnknownFields

#: Derived from the entity rather than restated — see the note above the import. Kept below the
#: import block: a statement between imports makes every later module-level import an `E402`.
_ARTIFACT_STATES = sorted(_ArtifactStates.VALID_STATES)
#: What `PATCH` accepts: the states, plus `committed` as a deprecated alias of `live`, which
#: clients still send to restore an archived artifact. `draft` is refused.
_PATCH_STATE_ALIASES = {"committed": _ArtifactStates.STATE_LIVE}
_PATCH_STATES = sorted(set(_ARTIFACT_STATES) | set(_PATCH_STATE_ALIASES))


def _public_state(doc: Any) -> Any:
    """Name an outgoing document's state as one that exists (`Artifact.VALID_STATES`), in place.

    A legacy stored `committed` or `draft` leaves as `live`, and so does a document with no state
    (`STATE_WHEN_ABSENT`): a client reads `live` or `archived` and never interprets either. A store
    that has not been migrated still holds the legacy values, and several routes return raw stored
    documents, so the rewrite happens where a document leaves. A value on another axis (a grant's
    lifecycle) is left alone."""
    if isinstance(doc, dict) and (not doc.get("state") or doc["state"] in _LEGACY_LIVE_STATES):
        doc["state"] = _ArtifactStates.STATE_LIVE
    return doc


logger = logging.getLogger(__name__)

# Every handler below is `async def`, and nothing in the store is awaitable — so a store call
# made directly from one holds the event loop for its whole duration. The list / read / search /
# create handlers and the byte path therefore run their store work through `offload_sync`, which
# hands a WHOLE operation to a worker thread (never half of one: a transaction may not span
# threads — see `db/seq.py`). Single indexed seeks are left on the loop; the hop costs
# more than the seek.


# =============================================================================
# Request / Response Models
# =============================================================================

#: The ceiling on any caller-supplied count. Ten times this router's own `le=1000` query idiom,
#: because the job is to remove the unbounded case rather than to tune a page size: a generous
#: ceiling refuses no plausible caller.
#:
#: It bounds what a single call can cost. `POST /artifacts/batch` authorizes and opens every id it
#: is given (see `_fetch_authorized_docs`), so an unbounded `artifact_ids` buys unbounded work
#: inside one request — and the per-client rate limiter in `main.py` counts that request once
#: against its 600/min, so it bounds arrival rate and not per-call cost. `recall.size` and
#: `candidate_budget` reach the search path through the same clamp.
_MAX_PAGE = 10_000

#: People whose Ember memory collection this process has already ensured (`list_visible`).
_EMBER_CHECKED: Set[str] = set()

#: Upload sizes are bounded by the CIPHER, not by a number chosen here. `PUT /artifacts/{id}/content`
#: already answers 413 above this: AES-GCM accepts at most 2**31 - 1 bytes per message and that
#: route encrypts the body whole, so it is the size at which the write stops being POSSIBLE rather
#: than merely large. `upload-initiate` declares the same bound instead of inventing a second one.
from mantle.shard.content import MAX_CONTENT_BYTES as _MAX_CONTENT_BYTES, max_content_bytes  # noqa: E402
from mantle.shard.content import content_disposition as _content_disposition  # noqa: E402


def _refuse_oversize_inline(content, where: str) -> None:
    """Refuse an inline body above this node's ceiling, raising 413.

    Called from the create path so the inline `content` field carries the same ceiling as
    `PUT /artifacts/{id}/content`: the same bytes cost the same whichever route they arrive on.

    Cheap first, exact second. UTF-8 is at least one byte per character, so a string longer than
    the limit in characters is over it in bytes and can be refused without encoding anything. Only
    a string that might still fit is encoded to get its true size — encoding a body to measure it
    is the cost the ceiling exists to avoid.
    """
    if not content:
        return
    limit = max_content_bytes()
    n = len(content) if len(content) > limit else len(content.encode("utf-8"))
    if n <= limit:
        return
    logger.info("refusing %d-byte inline content on %s (limit %d)", n, where, limit)
    raise HTTPException(
        status_code=413,
        detail=("Inline `content` of %d bytes exceeds this node's configured limit of %d "
                "(MANTLE_MAX_CONTENT_BYTES). Send the body to PUT /artifacts/{artifact_id}/content "
                "instead, which streams it rather than carrying it in the request." % (n, limit))
        if limit < _MAX_CONTENT_BYTES else
        ("Inline `content` of %d bytes exceeds what this node can encrypt in one envelope "
         "(AES-GCM accepts at most 2**31 - 1). Send the body to "
         "PUT /artifacts/{artifact_id}/content instead." % n))


class PassageVector(BaseModel):
    """One passage of a write's content and the writer's vector for it."""
    start: int = Field(..., ge=0, description="The passage's first character in `content`.")
    end: int = Field(..., gt=0, description="One past the passage's last character.")
    vector: List[float] = Field(..., description="The passage's vector, in `space_id`'s space.")


class CreateArtifactRequest(BaseModel):
    """Create an artifact.

    A collection is just an artifact with child edges, so there's one create path:
    with ``container_id`` the new artifact is also edged into that collection (the
    CRUDEASIO *Add*); without it, it's a top-level artifact. Either way the creator
    gets a direct owner grant — ownership is a grant on the artifact, not a function
    of where it lives.
    """
    #: An unknown field is refused: 422 naming it (pydantic's `extra_forbidden`, at
    #: `["body", FIELD]`), as the MCP tools refuse it (`"additionalProperties": False`). A typo'd
    #: `contentType` or a field this API has no place for (`tags`) is never accepted and dropped.
    #: Crystal's dispatcher posts a caller's body here verbatim, so its callers send only these
    #: fields (`beside`, the naming's own, is taken off before the post).
    model_config = ConfigDict(extra="forbid")

    container_id: Optional[str] = None   # optional: also add a membership edge into this collection
    tags: Optional[List[str]] = Field(None, description=(
        "Group artifacts to file the new artifact in as well: one membership edge from each, made "
        "with the artifact. A tag is a membership, so recall's `tag:<group id>` finds it. Every "
        "group must exist and the caller must be able to add to it, or nothing is created and "
        "the answer names the group (404, 403). The edge lists the artifact in the group and "
        "shares it with no one. Find or make a tag group as any artifact: list its type with "
        "`GET /artifacts/visible?content_type=...`, create one with `POST /artifacts`."))
    before_id: Optional[str] = Field(
        None,
        description=(
            "With `container_id`: place the artifact just before this member of the container. "
            "Omitted, or not a member, places it at the end. Mantle computes the order key."
        ),
    )
    source_artifact_id: Optional[str] = None  # link an existing artifact instead of creating one
    generation: Optional[Generation] = Field(None, description=GENERATION)
    #: With `source_artifact_id`: the link's relationship — what the linked artifact IS to the
    #: container (`step1.collection_id`, `authorizer`), rather than plain membership. A typed link
    #: confers nothing: no grant travels along it, like every link this call makes.
    relationship: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_.:-]{1,64}$")

    identity: Optional[str] = Field(
        None,
        description=(
            "A caller-chosen natural key for the thing this artifact is OF — `file:/repo/README.md`,"
            "`session:7c7bcb7b`. Supplying it makes the write **idempotent**: the id is derived from it"
            "(`services/artifact_identity`), so storing the same thing again UPDATES the artifact rather"
            "than creating a second one, and the caller keeps no id map to lose.\n\n"
            "Omit it and nothing changes — a fresh `uuid4`, exactly as before."
        ),
    )
    create_key: Optional[uuid.UUID] = Field(
        None,
        description=(
            "A UUID the client picks for this one create, so sending it again is safe. The id is "
            "derived from the caller and the key (`services/artifact_identity`). A create whose "
            "key already made an artifact answers `200` with that artifact, unchanged, and makes "
            "nothing. The first create is titled as a keyless one is. A create of the same key "
            "still in progress answers `409`, as does a key whose artifact the caller may not "
            "read. Not a UUID: `422`. Not with `identity` or `source_artifact_id`: `422`."
        ),
    )
    name: Optional[str] = None
    context: Optional[Union[Dict[str, Any], str]] = Field(
        None,
        description=(
            "Caller metadata about this artifact, as an OBJECT. A JSON STRING is still accepted "
            "and is deprecated: it exists because this field predates the object form, and 39 "
            "call sites across seven repos still send one. Both are normalised to the same "
            "stored shape, so the two forms cannot disagree.\n\n"
            "With an `identity` that names an existing artifact, the write is an update, and the "
            "context is handled as `PATCH` handles it: omitted (or null) keeps the stored context, "
            "and one you send, `\"\"` and `{}` included, replaces your keys. A `content_type` "
            "sent with it sets a `content_type` key the stored context carries, as `PATCH` does."
        ),
    )
    content: Optional[str] = None
    content_type: Optional[str] = None
    description: Optional[str] = None
    # WHERE-indexing hint (Information Gauge DB, Phase 1): "eager" indexes now,
    # "lazy" leaves the artifact latent (indexed on first access). None uses the
    # deployment default (MANTLE_LAZY_INDEX). Applies to content in a container;
    # top-level containers are always indexed eagerly (the navigable frame).
    index: Optional[str] = Field(
        None,
        #: The enum is derived from `search.lazy.INDEX_HINTS`, so the vocabulary is published in
        #: one place and a generated client cannot produce the typo the description warns about.
        #:
        #: Runtime acceptance is deliberately looser than the published enum: `resolve_lazy` falls
        #: an unrecognised value through to the deployment default rather than refusing it.
        #: Tightening that is one `field_validator` and is a product decision.
        #:
        #: The hint is read at exactly one call site. A top-level artifact is the navigable frame
        #: and is always eager; an `identity` member is always eager too, because
        #: `upsert_identity_member` calls `create_workspace_artifact(enqueue_index=False)` and then
        #: indexes synchronously — an identity artifact is a mirror whose purpose is to be found.
        #: On both of those branches the hint is ignored.
        description=(
            "When to index: `" + "` immediately, `".join(INDEX_HINTS)
            + "` deferred to first access. Unset uses the deployment default. "
            "Applies to a plain member of a collection only. A top-level artifact (the navigable "
            "frame) and an `identity` member (a mirror, whose purpose is to be found) are always "
            "indexed eagerly, and this hint is ignored on both. "
            "An unrecognised value is not refused: `search/lazy.py::resolve_lazy` returns the "
            "deployment default for anything that is neither, so a misspelling resolves to the "
            "default rather than raising."
        ),
        json_schema_extra={"enum": list(INDEX_HINTS)},
    )

    vector: Optional[List[float]] = Field(
        None,
        description=(
            "The semantic arm's ingress. Mantle never embeds, so the only way a vector reaches the vector"
            "arm is a writer handing one over on the write that produced the content it describes."
            "`space_id` is mandatory alongside it — see `api/vectors.py`. Omit both and the write behaves"
            "exactly as before: the vector arm receives nothing and the artifact is lexical-only."
        ),
    )
    space_id: Optional[str] = None
    passages: Optional[List[PassageVector]] = Field(
        None,
        description=(
            "The vector arm's ingress for a long text: one vector per passage of `content`, each "
            "with its `start` and `end` (character offsets), instead of one `vector` for the whole. "
            "Each passage is indexed as its own chunk under the artifact's grants and encryption, "
            "so recall matches the passage, and a vector hit names it (`passage`). "
            "`space_id` comes with it; `vector` and `passages` are one or the other."
        ),
    )

    @model_validator(mode="after")
    def _create_key_stands_alone(self) -> "CreateArtifactRequest":
        """A ``create_key`` names a new artifact, so it is refused (422) beside an ``identity``,
        which names one by what it is of, and beside a ``source_artifact_id``, which makes none."""
        if self.create_key is not None:
            if self.identity is not None:
                raise ValueError("create_key and identity are mutually exclusive: send one")
            if self.source_artifact_id:
                raise ValueError("create_key names a new artifact; a link (source_artifact_id) "
                                 "makes none")
        return self


#: Every settable PATCH field repeats this, because a caller reads one field's description and not
#: the class docstring. `null` is not a clear: `update_workspace` leaves `None` fields alone, so an
#: absent field and an explicit null are the same request, and a field can be set but never unset.
_PATCH_LEAVE = (" Omitted — or `null`, which is the same request — leaves it unchanged; there is "
                "no way to CLEAR a field.")


class MoveCheckRequest(CountsUnknownFields):
    """A move to ask about: the state to move to, and the context and content the write would send."""
    to: str = Field(..., min_length=1, description="The state the write would set the type's "
                    "workflow field to.")
    context: Optional[Union[Dict[str, Any], str]] = Field(
        None, description="The context the write would send, as `PATCH` takes it (your keys "
                          "replace your stored keys). Omitted: the stored context. `to` is set over "
                          "its workflow field either way.")
    content: Optional[str] = Field(None, description="The content the write would send. Omitted: "
                                   "the stored content.")


class MoveCheckResponse(BaseModel):
    allowed: bool
    field: Optional[str] = Field(None, description="The workflow's state field; null when the type "
                                 "has no workflow, so nothing guards the write.")
    current: Optional[Any] = Field(None, description="The state as stored.")
    to: str
    reason: Optional[str] = Field(None, description="The refusal the write would answer.")
    status: Optional[int] = Field(None, description="The status the write would answer it with.")


class UpdateArtifactRequest(CountsUnknownFields):
    """Fields to change on an artifact. Every field is optional; omitted means "leave alone".

    Concurrency is an `If-Match` header carrying the `ETag` a read or an earlier update returned.
    The check and the write are one transaction, so of two callers holding the same tag exactly
    one succeeds; the other gets 412 and the current `ETag`, and nothing it sent is written.
    Without the header the later write wins.

    `PATCH /artifacts/{id}/children/order` has its own token, `order_version`, over the child
    order rather than over the artifact's fields.
    """

    context: Optional[Union[Dict[str, Any], str]] = Field(
        None,
        description=(
            "Caller metadata about this artifact, as an OBJECT. A JSON STRING is still accepted "
            "and is deprecated: it exists because this field predates the object form, and 39 "
            "call sites across seven repos still send one. Both are normalised to the same "
            "stored shape, so the two forms cannot disagree.\n\n"
            "The context you send REPLACES your keys: a key you do not send is removed. Keys the "
            "store owns — the mint's record (`minted_by`, `minted`, `placement`, `addressing`, "
            "`screen`, `enriched`), the rung (`provenance`, `provenance_history`), the content "
            "address and the upload bookkeeping — are ignored and keep their stored values. "
            "`\"\"` and `{}` both state no keys, so both remove all of yours; omit `context` (or "
            "send null) to leave it as it is.\n\n"
            "Your keys are read from the top level, and stored there. `caller` is reserved: the "
            "store never writes it, and reads a `caller` object you send only when the top level "
            "holds none of your keys."
        ),
    )
    generation: Optional[Generation] = Field(None, description=GENERATION)
    content: Optional[str] = Field(
        None,
        description="Replace the artifact's stored content. A change re-stores the body and "
                    "re-indexes it, so this is the most expensive field to touch." + _PATCH_LEAVE,
    )
    state: Optional[str] = Field(
        None,
        #: Published and enforced, both derived from `Artifact.VALID_STATES`, matching the `400
        #: state must be one of …` that `recall` answers for the same mistake.
        #:
        #: Enforcement is load-bearing rather than cosmetic. `update_workspace` assigns `ws.state`
        #: directly and its only test is whether the artifact is archived, so on an archived
        #: artifact an accepted misspelling such as `"arcived"` would take the un-archive branch
        #: and move it to live — a state the caller never asked for, answered `200`. The validator
        #: below is what makes that unreachable.
        description="Move the artifact between index segments: "
                    + ", ".join("`%s`" % v for v in _ARTIFACT_STATES)
                    + ". Each is a separately keyed encrypted tree, so a state change re-indexes "
                      "rather than re-labels. `committed` is accepted as a deprecated alias of "
                      "`live`; `draft` is refused, since nothing is a draft.",
        #: OpenAPI has no per-value deprecation, so the alias is named in `x-deprecated-values`
        #: beside the enum as well as in the description.
        json_schema_extra={"enum": _PATCH_STATES,
                           "x-deprecated-values": sorted(_PATCH_STATE_ALIASES)},
    )

    @field_validator("state")
    @classmethod
    def _state_must_be_known(cls, v):
        if v is None:
            return v
        if v not in _PATCH_STATES:
            raise ValueError("must be one of %s" % ", ".join(_ARTIFACT_STATES))
        return _PATCH_STATE_ALIASES.get(v, v)
    content_type: Optional[str] = Field(
        None,
        description="The MIME-ish label carried with the artifact. Mantle treats it as an opaque "
                    "label and does not interpret it, so changing it re-labels the artifact and "
                    "converts nothing. A stored context that carries a `content_type` key takes "
                    "the same value." + _PATCH_LEAVE,
    )
    name: Optional[str] = Field(
        None, description="The artifact's display name." + _PATCH_LEAVE,
    )
    description: Optional[str] = Field(
        None, description="Prose about the artifact, for a reader rather than the index."
                          + _PATCH_LEAVE,
    )

    vector: Optional[List[float]] = Field(
        None,
        description=(
            "Re-supply the vector when the content it describes changes. Same contract as on create:"
            "optional, but `space_id` comes with it when present."
        ),
    )
    passages: Optional[List[PassageVector]] = Field(
        None,
        description=(
            "The vector arm's ingress for a long text: one vector per passage of `content`, each "
            "with its `start` and `end` (character offsets), instead of one `vector` for the whole, "
            "sent again when the content changes. "
            "Each passage is indexed as its own chunk under the artifact's grants and encryption, "
            "so recall matches the passage, and a vector hit names it (`passage`). "
            "`space_id` comes with it; `vector` and `passages` are one or the other."
        ),
    )
    space_id: Optional[str] = Field(
        None,
        description="Names the vector space `vector` belongs to. Supplying it without a `vector` "
                    "is a `400` — *“it names the space of a vector that is not here”* — rather "
                    "than being ignored.",
    )


class InvokeArtifactRequest(BaseModel):
    """Invoke an operator artifact."""
    name: Optional[str] = None              # tool name (for mcp_tool dispatch via $.body.name)
    arguments: Optional[Dict[str, Any]] = None  # tool arguments (for mcp_tool dispatch)
    workspace_id: Optional[str] = None
    artifacts: Optional[List[str]] = None   # context artifact IDs
    input: Optional[str] = None
    params: Optional[Dict[str, Any]] = None



#: What `candidates: true` overrides, said on each field it overrides. The exclusion is two-way and
#: is stated in both directions: `candidate_budget` says it is ignored for ordered recall, and every
#: field this string is appended to says it is ignored in candidates mode.
_IGNORED_IN_CANDIDATES = (
    " Ignored when `candidates: true`: that mode is budget-bounded and unordered, so this is"
    " replaced rather than applied. No error is raised; see `candidates`."
)

#: `query_text`'s own description, carrying the `field:value` grammar. It sits on the field rather
#: than in the handler docstring because a client building an input for `query_text` reads the
#: field, and the grammar is the one part of this API a caller cannot guess.
#:
#: The filterable field list comes from `filterable_field_names`, the same function the parser's
#: own error text uses, so the spec cannot teach a filter the parser would refuse.
_QUERY_TEXT_DESCRIPTION = (
    "What to search for. Required unless `vector` is supplied.\n\n"
    "**Query syntax:** `+term` (must appear), `!term` (exclude), `~term` (semantic),"
    " `=\"phrase\"` (exact).\n\n"
    "**Filters.** `field:value` narrows the recall by artifact metadata before either"
    " retrieval arm runs, so `total` and pagination count FILTERED matches. It can only"
    " ever narrow: the predicate sees authorized artifacts only, so no filter can"
    " surface, or hint at, an artifact you could not already read.\n\n"
    "Filterable: %s.\n\n"
    "Operators: `field:value` (case-insensitive; `a,b` is any-of),"
    " `field:=\"Exact Value\"` (case-sensitive, whole), `!field:value` (negated), and"
    " `field:>value` / `field:<value` on date fields only. Filters conjoin."
    " `field:~value` is not supported.\n\n"
    "`word:value` is a filter only when `word` is one of those fields. Any other word"
    " keeps its colon and searches as an ordinary term, so a URL, `meeting at 3:30` or"
    " `ratio 16:9` are ordinary queries rather than errors. A misspelled field therefore"
    " searches as literal text: `titel:foo` looks for that string."
) % ", ".join("`%s`" % f for f in _filterable_field_names())


class ArtifactRecallRequest(BaseModel):
    """Recall across accessible artifacts. ``query_text`` or ``vector`` is required.

    Unknown fields are ignored (the pydantic default) rather than rejected, so a client sending a
    retired field gets a normal search rather than a 422. The retired set is ``embedding``,
    ``aperture``, ``use_hybrid`` and ``content_types``; none is read on any path.

    This compatibility window has no closing date. Closing it makes an old client that works start
    getting 422s, which is a call about callers in the field rather than about this file. The
    validator below logs every unknown key by name at WARNING, so whether anyone is still sending
    ``use_hybrid`` is answered from the log — the same instrument `CreateArtifactRequest` uses, and
    for the same reason: characterise the population before migrating it.
    """
    model_config = ConfigDict(populate_by_name=True)

    @model_validator(mode="before")
    @classmethod
    def _warn_about_unknown_fields(cls, data):
        if isinstance(data, dict):
            #: `populate_by_name=True` means an alias is also a legal key, so both spellings count
            #: as known — `from_`/`from` must not be reported as a typo.
            known = set(cls.model_fields) | {
                f.alias for f in cls.model_fields.values() if f.alias}
            unknown = sorted(set(data) - known)
            if unknown:
                logger.warning(
                    "recall ignored %d unknown field(s): %s — accepted and dropped. The retired "
                    "set is embedding, aperture, use_hybrid, content_types (audit Q6)",
                    len(unknown), ", ".join(unknown))
        return data

    query_text: Optional[str] = Field(None, description=_QUERY_TEXT_DESCRIPTION)

    vector: Optional[List[float]] = Field(
        None,
        description=(
            "The semantic arm's query-side ingress, and the exact counterpart of `vector` on"
            "`CreateArtifactRequest`: a writer supplies the vector of what it stores, a reader supplies"
            "the vector of what it is looking for. Both are numbers computed elsewhere — Mantle stores,"
            "compares and ranks, and embeds neither of them — so both are validated by `api/vectors.py`"
            "and both require `space_id`.\n\n"
            "It ACCOMPANIES `query_text` rather than replacing it: the lexical arm reads the text, the"
            "semantic arm reads the vector, and RRF fuses whatever each returns. Either may be sent alone"
            "— text alone is lexical recall, a vector alone is kNN."
        ),
    )
    space_id: Optional[str] = Field(
        None,
        description=(
            "Names the embedding space `vector`'s components live in. Required alongside it for the same"
            "reason it is required on a write: it is what makes two vectors comparable, and Mantle cannot"
            "infer it from the numbers."
        ),
    )

    scope: Optional[List[str]] = Field(
        None,
        description=(
            "Restrict the recall to these containers, by id. Narrows by container where"
            " `field:value` narrows by metadata; both intersect the light cone before"
            " retrieval. Naming a container you cannot read narrows the search rather than"
            " widening it, since it reaches nothing you could not already read."
        ),
    )
    state: str = Field(
        "live",
        description=(
            "Which index SEGMENT to recall from — `live` (default) or `archived`. `committed` and"
            " `draft` are deprecated aliases of `live`.\n\n"
            "Each is a separately keyed encrypted tree under its own object-storage prefix"
            " (`search/mantle/wiring._segment_prefixes`), selected when the accessor is built and"
            " before any query runs. That is why there is no `state:` query filter: a filter narrows"
            " a set of retrieved artifacts, and no archived artifact is in the live tree to be"
            " narrowed out of. `state:archived` in `query_text` is a 400 pointing back at this field."
        ),
        json_schema_extra={"x-deprecated-values": ["committed", "draft"]},
    )
    # No `content_types` field: it would do nothing if present, since the handler never passes
    # it on and `SearchQuery` has nowhere to put it, so it would narrow no recall. The one way to
    # say it is the `content_type:` (alias `type:`) query filter, which does narrow. Omitting it
    # costs a client nothing: unknown fields are ignored, so a request sending `content_types`
    # gets exactly the same search either way.
    # No `aperture` field: it is never read; see mantle/search/types.py.
    # No `use_hybrid` field either, and for a sharper reason than "unread": there is nothing
    # left for it to switch. The lexical index NARROWS every recall and the cells RANK what
    # survives — neither is optional, so neither is selectable. What varies is whether a query
    # vector exists for the ranker, and ``vector`` says that already. ``ordering`` on the
    # response reports what actually happened.
    from_: int = Field(
        0,
        ge=0,
        description="How many hits to skip. Floored at 0 and left uncapped, matching the "
                    "`offset` query parameter on the sibling list endpoints.",
    )
    size: int = Field(
        20,
        ge=1,
        le=_MAX_PAGE,
        description="How many hits to return." + _IGNORED_IN_CANDIDATES
                    + " `candidate_budget` sets the size there.",
    )
    sort: Optional[Literal["relevance", "recency", "fused"]] = Field(
        None,
        description=(
            "Which ordering you want back.\n\n"
            "`fused` asks for both halves of the query, and needs both `query_text` terms and a "
            "`vector`: when the terms match anything you can read, the cosine order over "
            "everything you can read within the filters and scope, then what only the terms "
            "matched, in coverage order; when they match nothing, no hits. `relevance` gives the "
            "same order when both are sent. Each hit keeps its own arm's `score`, with "
            "`rank_lexical` and `rank_vector` beside it.\n\n"
            "`recency` asks for most-recently-updated first and gets it, vector or no vector — and gets"
            "it without decrypting a cell, since the ordering is decided before the ranker runs."
            "`relevance` (the default when unset) asks for the best ordering this recall can produce: "
            "the joined order when both terms and a vector are sent, a"
            "cosine when only a query vector reaches the ranker, otherwise the query's own coverage — how many"
            "of its stems each hit carries. This is a REQUEST and cannot promise an outcome; read"
            "`ordering` on the response for what you got."
        ),
    )
    highlight: bool = Field(
        True,
        description="Return matched-term highlights on each hit."
                    + _IGNORED_IN_CANDIDATES
                    + " Candidates are not hydrated, so there is no text to highlight.",
    )

    candidates: bool = Field(
        False,
        description=(
            "Return the NARROWED CANDIDATE SET instead of ordered, hydrated hits.\n\n"
            "This is the primitive external search flavors build on: they rank within the returned set"
            "and therefore can never widen access (MANTLE §1 holds by construction). It shares this"
            "endpoint rather than living at its own path because everything before the final call —"
            "light-cone resolution, grant-key scoping, segment validation, the `field:value` filter and"
            "the query's own terms — is identical for both. Same universe, no order and no hydration.\n\n"
            "Response shape is `{candidates, model_id}`, each candidate carrying `artifact_id`,"
            "`collection_id` and `principal_id`. THERE ARE NO SCORES ON IT. The former `sse_score` /"
            "`rrf_score` / `source` were a BM25 score, a rank-fusion constant's output and a which-arm-"
            "found-it flag; none of those quantities exists any more, so the keys are gone rather than"
            "null. `model_id` is `null`: nothing here retrieves by embedding."
        ),
    )
    with_links: bool = Field(
        False,
        description=(
            "Give each hit `links`: the typed links its artifact holds, each `{relationship, id}`, as"
            " `GET /artifacts/{id}/children?with_links=true` gives them. An end you may not read is"
            " left out. With `artifacts`, each artifact read whole carries the same `links`."
            + _IGNORED_IN_CANDIDATES
        ),
    )
    artifacts: bool = Field(
        False,
        description=(
            "Also return `artifacts`: the artifact each hit names, read whole, one per root in hit"
            " order, with the memberships a children listing carries. A version that several hits"
            " name, or two versions of one root, come back once, at the first hit's place. A display"
            " shows this list as it comes."
            + _IGNORED_IN_CANDIDATES
        ),
    )
    candidate_budget: int = Field(
        200,
        ge=1,
        le=_MAX_PAGE,
        description=(
            "Candidates only: how many to return. The cut is by recency — the query-independent order —"
            "because choosing which candidates a budget keeps by anything the query said would be the"
            "ranking decision this mode declines to make. Ignored for ordered recall, which paginates"
            "with `from`/`size`."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _accept_from_alias(cls, data):
        if isinstance(data, dict) and "from" in data and "from_" not in data:
            data = dict(data)
            data["from_"] = data.pop("from")
        return data


#: A recall hit's title when the artifact has none the caller can open.
UNTITLED = "Untitled"


class RecallHitResponse(BaseModel):
    """One recalled artifact, with content fields for downstream consumers."""
    id: str
    links: Optional[List[Dict[str, str]]] = Field(
        None,
        description="The typed links this artifact holds, each `{relationship, id}`, when the "
                    "request set `with_links`. An end the caller may not read is left out.")
    score: Optional[float] = Field(
        None,
        description=(
            "What put this hit where it is, as a number. READ `ordering` TO KNOW WHICH KIND.\n\n"
            "`ordering: \"semantic\"` — the cosine that ranked it. `ordering: \"reach\"` — how far this"
            "artifact's own position reached toward what the query is about, in spreads above what a"
            "candidate of its size would reach by nothing. Bigger is better and it can be negative, which"
            "is a reading and not an absence. Like the coverage count it is comparable across the hits of"
            "ONE response and across nothing else, because the spread it is measured in is this query's"
            "own. `ordering: \"coverage\"` — the INTEGER COUNT of distinct query stems this artifact"
            "carries. It is not a relevance score: nothing weights it by how rare a term is, how often it"
            "occurs, or how long the field is, and a 2 means \"two of these five stems\" on one query and"
            "\"two of these two\" on another. Compare it across the hits of one response, never across"
            "responses, and never against a fixed threshold. `ordering: \"recency\"` — `null`. Those"
            "results are ordered by when they were last updated, so no number measured them against the"
            "query, and a zero or a rank would be something a client could threshold or re-sort on that"
            "would mean nothing."
        ),
    )
    root_id: str
    version_id: str
    collection_id: Optional[str] = None
    title: str = Field(UNTITLED, description=(
        "The artifact's title, else its name. `Untitled` when it has neither that the caller can "
        "open (a title sealed under keys the caller does not hold), so a hit is never untitled."))
    description: Optional[str] = None
    content: Optional[str] = None
    tags: Optional[List[str]] = None
    highlights: Optional[Dict[str, List[str]]] = None
    created_by: Optional[str] = Field(None, description="Who created the artifact.")
    modified_time: Optional[str] = Field(None, description="When the artifact last changed.")
    rank_lexical: Optional[int] = Field(
        None, description="On `ordering: \"fused\"`: this hit's place in the coverage order"
                          " (1 is first), or null when the query's terms did not match it.")
    rank_vector: Optional[int] = Field(
        None, description="On `ordering: \"fused\"`: this hit's place in the cosine order"
                          " (1 is first), or null when the vector arm did not rank it.")
    passage: Optional[Dict[str, int]] = Field(
        None, description="The passage whose vector placed this hit, as `start` and `end` offsets"
                          " into its content, when its writer sent `passages`.")
    source_uri: Optional[str] = Field(
        None, description="Where the content lives, for an artifact that holds it by reference.")
    source_sha256: Optional[str] = Field(
        None, description="The SHA-256 of the referenced content, as the writer stated it.")
    content_locator: Optional[str] = Field(
        None, description="Where in `source_uri` the content is, when the writer named a part.")
    matched: Optional[List[str]] = Field(
        None,
        description="The query stems the narrowing found this artifact under, on every"
                    " ordering that had query terms. A caller that orders the hits itself reads"
                    " them; nothing here weights them.")


class RecallCandidate(BaseModel):
    """One member of the narrowed candidate set."""

    artifact_id: str = Field(description="The artifact this candidate names.")
    collection_id: Optional[str] = Field(
        None, description="The collection it was found in.")
    principal_id: Optional[str] = Field(
        None,
        description=("The CELL principal — the collection's origin root, which is what a content"
                     " key is derived per. A candidate names the same owner the index was"
                     " written under."))


class RecallCandidatesResponse(BaseModel):
    """What `candidates: true` returns — a different resource in everything but the URL.

    The operation has two 200 shapes and publishes both as a `oneOf`, because a caller chooses
    between them with `candidates` and needs to know what each looks like before sending.

    A candidate carries no score. This mode narrows and does not rank, so there is no ranking
    quantity to report and the keys are absent rather than null."""

    candidates: List[RecallCandidate] = Field(
        default_factory=list,
        description="The narrowed set, unranked and unhydrated. Rank within it; it cannot be"
                    " widened.")
    model_id: Optional[str] = Field(
        None,
        description="Always `null`: nothing on this path retrieves by embedding.")


class ArtifactRecallResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    hits: List[RecallHitResponse]
    total: int
    query_text: str
    parsed_query: Optional[str] = None
    applied_filters: List[str] = Field(
        default_factory=list,
        description=(
            "The `field:value` filters that narrowed this result, canonically spelled.\n\n"
            "`parsed_query` is the whole parse and still includes the inert `@name:value` controls; this"
            "is the narrower, load-bearing statement — every entry was compiled into the predicate that"
            "cut the authorized artifact set before either retrieval arm ran. Nothing parses into a"
            "filter and then quietly fails to appear here: a filter this node cannot apply is a 400, so"
            "an empty list on a query containing `field:value` is impossible."
        ),
    )
    corrections: List[str] = Field(default_factory=list)
    ordering: Literal["semantic", "reach", "coverage", "recency", "fused"] = Field(
        description=(
            "What ordered these hits — what happened, not what was asked for. `fused`: the caller "
            "asked for `sort: \"fused\"`, and each hit's `score` is its reciprocal rank fusion "
            "value over the coverage and cosine orders. `semantic`: a "
            "query vector reached the ranker, it ranked the narrowed set by cosine, and each "
            "hit's `score` is that cosine. `reach`: no cosine could, but this node has an "
            "ontology bound, so the hits were re-ordered by how far each one reaches toward "
            "what the query is about and CUT where that reach stops — the only text ordering "
            "that returns fewer hits than matched, so `total` counts what survived the cut "
            "rather than every narrowed match. `coverage`: no cosine could, so the hits are "
            "ordered by how much of the query each one matched, and each hit's `score` is the "
            "INTEGER COUNT of distinct query stems it carries — not a relevance score, not "
            "normalised, and not comparable across queries. `recency`: neither applied, so the "
            "hits are most-recently-updated first and every `score` is `null`; two causes reach "
            "it and this does not separate them — `sort: \"recency\"` was requested, or the "
            "request carried no query terms to cover. A single-term query orders by `coverage` "
            "and comes back in recency order, because every hit matched the one term there was."
        ),
    )
    from_: int = 0
    size: int
    artifacts: Optional[List[Dict[str, Any]]] = Field(
        None, description="The hits' artifacts, one per root in hit order, when the request asked for them.")

    @model_validator(mode="before")
    @classmethod
    def _accept_from_alias(cls, data):
        if isinstance(data, dict) and "from" in data and "from_" not in data:
            data = dict(data)
            data["from_"] = data.pop("from")
        return data

    @model_serializer(mode="wrap")
    def _emit_from_alias(self, handler: SerializerFunctionWrapHandler):
        data = handler(self)
        if isinstance(data, dict) and "from_" in data and "from" not in data:
            data["from"] = data.pop("from_")
        return data


# =============================================================================
# Helpers
# =============================================================================

# Unified artifact store: containers and artifacts both live in `artifacts`.
_COLL_ARTIFACTS = "artifacts"

def _artifact_exists(db: Database, artifact_id: str) -> bool:
    """Return True if artifact_id refers to an existing artifact document."""
    try:
        from mantle.db.backend import get_raw_artifact
        return get_raw_artifact(db, artifact_id) is not None
    except Exception:
        return False



def _find_artifact(db: Database, artifact_id: str) -> Optional[dict]:
    """Locate an artifact in the unified store by id.

    ``artifact_id`` is an id, never a name: an exact ``_key`` lookup first, then a
    ``root_id`` resolution to the newest non-archived version (operation routes commonly
    receive root ids). Nothing here maps a human-readable name onto an id — a caller that
    passes one matches neither read and gets ``None``, which every route turns into a 404
    rather than into some other artifact.

    Archived artifacts return None.
    """
    from mantle.db.backend import _decrypt_artifact_content as _decrypt_doc
    from mantle.db.backend import get_raw_artifact, find_newest_by_root
    from mantle.db.doc_boundary import ContentDecryptionError
    try:
        doc = get_raw_artifact(db, artifact_id)
        if doc and doc.get("state") != "archived":
            _decrypt_doc(doc)  # this raw-doc path bypasses the entity converters — decrypt here
            return doc
    except ContentDecryptionError as exc:
        # The read already said why the body did not open, once per body and reason.
        logger.info("_find_artifact: %r found, its content not opened: %s", artifact_id, exc)
    except Exception:
        logger.warning("_find_artifact: key lookup failed for %r", artifact_id, exc_info=True)

    # Resolve stable root IDs to the newest non-archived version row.
    try:
        doc = find_newest_by_root(db, artifact_id)
        if doc:
            _decrypt_doc(doc)
            return doc
    except ContentDecryptionError as exc:
        logger.info("_find_artifact: root %r found, its content not opened: %s", artifact_id, exc)
    except Exception:
        logger.warning("_find_artifact: root_id scan failed for %r", artifact_id, exc_info=True)

    return None


def _find_archived_artifact(db: Database, artifact_id: str) -> Optional[dict]:
    """The archived artifact ``artifact_id`` names — the row at that id, else the newest version
    under that root — or ``None``. The read a restore needs, since `_find_artifact` returns no
    archived artifact."""
    from mantle.db.backend import _decrypt_artifact_content as _decrypt_doc
    from mantle.db.backend import get_raw_artifact
    doc = get_raw_artifact(db, artifact_id)
    if not doc:
        versions = db.artifacts.versions_of(artifact_id) or []
        doc = versions[-1] if versions else None
    if not doc or doc.get("state") != "archived":
        return None
    _decrypt_doc(doc)
    return doc


def _normalize_artifact_doc(doc: Dict[str, Any], *, strict: bool = True,
                            decrypt: bool = True) -> Dict[str, Any]:
    """Normalize an artifact document for API responses.

    Sets defaults for missing fields and strips the lattice internal keys. `strict` is the
    decrypt's: a list page passes False, so a body it could not read stays dropped rather than
    being tried again strictly and failing the page (on staging, which holds
    none of production's bodies, every typed `/artifacts/visible` answered 500). `decrypt=False`
    is for a caller that has already decided the body (`_hydrate_batch`): a dropped body has its
    address and no content, which a second decrypt would fetch and be refused again.
    """
    normalized = dict(doc)

    # Defense-in-depth: decrypt inline content for any raw-doc path that reaches an
    # API response through here. Idempotent (flag-gated) — a no-op on docs already
    # decrypted by from_store_doc / _find_artifact / list_collection_artifacts.
    if decrypt:
        from mantle.db.backend import _decrypt_artifact_content as _decrypt_doc
        _decrypt_doc(normalized, strict=strict)

    artifact_id = normalized.get("id") or normalized.get("_key")
    if artifact_id and not normalized.get("root_id"):
        normalized["root_id"] = artifact_id

    if normalized.get("context") is None:
        normalized["context"] = ""

    _public_state(normalized)

    if normalized.get("content") is None:
        normalized["content"] = ""

    if "_key" in normalized:
        normalized.setdefault("id", normalized.pop("_key"))

    normalized.pop("_id", None)
    normalized.pop("_rev", None)

    return normalized


def _context_as_stored(context: Optional[Union[Dict[str, Any], str]]) -> Optional[str]:
    """Normalise either accepted `context` form to the one shape the write path stores.

    Context is an object. Both forms are accepted rather than the string being refused, because
    39 call sites across 31 files in 7 repos send `json.dumps(...)` — mantle's own
    `seed_provisioning` and `issuers`, every chorus persona, prism's CLI, crystal's push, cloud's
    `ci_runner`, and the Claude Code memory hooks. The object is preferred; the string is
    deprecated and retires when those callers move.

    Both forms normalise to the same stored shape, so the two cannot disagree. A context that names
    where its content lives (`source_uri`, `source_sha256`, `content_locator`) is checked here, for
    create and update alike (`_check_content_reference`).
    """
    if context is None:
        return None
    if isinstance(context, dict):
        _check_content_reference(context)
        return json.dumps(context)
    try:
        parsed = json.loads(context)
    except (TypeError, ValueError):
        parsed = None
    if isinstance(parsed, dict):
        _check_content_reference(parsed)
    return context


#: Schemes a `source_uri` may not use: each is content or script in its own right, not a place.
_REFUSED_SOURCE_SCHEMES = frozenset({"javascript", "data", "vbscript"})
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


def _check_content_reference(ctx: Dict[str, Any]) -> None:
    """An artifact may hold its content by reference, as its writer states it in `context`:
    `source_uri` names where the content lives (its system of record), `source_sha256` the hex
    SHA-256 of the bytes there, and `content_locator` (optional) a URI to fetch them by, such as a
    store that signs URLs. With no stored body, `GET /content` answers with this reference
    (`CONTENT_REFERENCE_TYPE`) rather than failing. `source_sha256` is the writer's claim about the
    source, kept apart from `content_sha256`, which only the server writes about bytes it stores.
    Each URI must be absolute (a scheme, then a place) and not one of `_REFUSED_SOURCE_SCHEMES`;
    `source_sha256` must be 64 lowercase hex digits. A wrong one is a 422, so a reference nobody can
    follow is never stored."""
    from urllib.parse import urlsplit
    for key in ("source_uri", "content_locator"):
        uri = ctx.get(key)
        if uri is None:
            continue
        parts = urlsplit(uri) if isinstance(uri, str) else None
        if (parts is None or not re.fullmatch(r"[a-z][a-z0-9+.-]*", parts.scheme or "")
                or parts.scheme in _REFUSED_SOURCE_SCHEMES or not (parts.netloc or parts.path)):
            raise HTTPException(status_code=422, detail=(
                "context.%s must be an absolute URI naming where the content lives, such as "
                "https://host/path; %r is not one" % (key, uri)))
    sha = ctx.get("source_sha256")
    if sha is not None and not (isinstance(sha, str) and _SHA256_HEX.match(sha)):
        raise HTTPException(status_code=422, detail=(
            "context.source_sha256 must be the source's SHA-256 as 64 lowercase hex digits"))


#: The media type of `GET /content`'s answer for an artifact that holds its content by reference.
CONTENT_REFERENCE_TYPE = "application/vnd.agience.content-reference+json"


#: Published to callers on the two parameter descriptions whose routes filter before paging:
#: `/visible` narrows on `ix_v_ct` and intersects id sets before taking the page, and
#: `list_children` filters the full child list, counts it, then slices. On both, a short page means
#: the filtered set really is that small.
#:
#: One case has no `total`: `/visible` on a truncated light cone never builds the authorized set,
#: so it reports `total: null` and page length is the only signal. That is why `has_more` is the
#: thing to read rather than arithmetic over `total`.
_FILTER_BEFORE_PAGE = (
    " The filter is applied before the page is taken, so `items` is a page of the filtered set "
    "and `total` is the filtered count. Decide whether to continue from `has_more` rather than "
    "from the number of items, since `total` is `null` where the count is genuinely unknown."
)

def _page(items: list, *, total: Optional[int], has_more: bool,
          next_cursor: Optional[str] = None) -> Dict[str, Any]:
    """The one list-response shape: `{items, total, has_more}`, on every list route.

    `total` is `None` where the count is genuinely unknown rather than zero. On `/visible` with a
    truncated light cone the authorized set is never built — that is what the truncation is for —
    so reporting `0` would be a measurement nobody took. A reader can tell "none" from "not
    counted" only while the two have different values.

    `has_more` is not `len(items)`. Both list routes filter before paging, so where `total` is
    known the caller's `has_more` is `offset + limit < total`; where `total` is `None` — `/visible`
    on a truncated cone — page length is the only signal left and is used instead.

    `next_cursor` is set only on a page read by cursor (`/visible?cursor=`), and null elsewhere.

    The items reach it already named by `_named`.
    """
    return {"items": items, "total": total, "has_more": has_more, "next_cursor": next_cursor}


def _named(items: list) -> list:
    """Name each row of a page as it is shown, and return the rows.

    A page is up to 1000 rows, so this is per-row work that callers run in a worker thread: on the
    event loop it would hold every other request behind it, and the bulk lane's give-way reaches
    only worker threads.
    """
    from mantle.services import thread_lanes
    for item in items:
        thread_lanes.checkpoint()
        new_titles.name_as_shown(_public_state(item))
    return items


def _strip_immutable_context_fields(
    doc: Dict[str, Any],
    context: Optional[str],
) -> Optional[str]:
    """A no-op: Mantle treats ``content_type`` as a label and does
    not resolve type definitions, so it does not enforce a type's
    ``context_schema`` mutability rules — field-mutability is an application
    concern, enforced above this layer. Returns the context unchanged."""
    return context


def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def _hydrate_batch(db: Database, artifact_ids: List[str], *, bodies: bool = True) -> Dict[str, dict]:
    """Load a page of artifacts by id — ``{id: normalized doc}``.

    Read through the one batch reader (`db.batch_read.read_many`): two store reads for the whole
    page, the keyed read for every distinct id and the lineage read for the ids it missed, and every
    body opened inside one ``one_read()`` scope, so the caller's grants are read once for the page.
    A body this caller cannot open is dropped from its row, and the page still answers.

    ``list_visible`` pages the authorized set before calling here, so the page size
    (at most 1000) bounds the work, not the caller's whole reach.

    Ids absent from the result did not resolve (or are archived); callers skip them.
    `bodies=False` reads no body: each doc comes back as `batch_read.without_body` leaves it.
    """
    from mantle.db.batch_read import read_many
    docs = read_many(db, artifact_ids, bodies=bodies)
    return {aid: _normalize_artifact_doc(doc, strict=False, decrypt=False)
            for aid, doc in docs.items()}


# =============================================================================
# Router
# =============================================================================

router = APIRouter(prefix="/artifacts", tags=["Artifacts"])


#: The error contract, declared once and referenced by every route below. `responses=` is
#: spec-only: it changes no runtime behaviour, only what the schema says.
#:
#: Each route's set is derived rather than typed — the transitive closure of `HTTPException` raises
#: reachable from its handler, through the helpers it calls (`get_auth` -> `resolve_auth` -> 401,
#: `check_access` -> 404/500). One code is subtracted from that closure: `check_access` also raises
#: `400 Unknown action`, and all 20 call sites pass a string literal ("read", "create", "update",
#: "delete", "evict"), so that 400 is a programming error in this repo rather than something a
#: client can provoke. Declaring it would tell every client to handle a response it cannot receive.
#:
#: The table itself lives in `mantle/api/errors.py`, because `/grants` needs the same codes and two
#: statements of what a `404` means is the thing that must not happen. The builder below stays here
#: because each surface assembles differently, and this one carries four success-shape keywords.


# ── response envelopes ───────────────────────────────────────────────────────────────────────
#
# Nine routes return a fixed envelope, and each declares it, so a generated client can name the
# keys it will be handed.
#
# Documented with `responses={200: {"model":...}}` rather than with `response_model=`, and the
# difference is deliberate. `response_model=` filters: FastAPI drops any key the model does not
# declare, so the day a handler adds a field and the model is not updated, that field silently
# stops reaching clients — a data-loss bug whose symptom is a missing key nobody can trace.
# `responses=` only describes: a handler returning an undeclared extra key still returns it, while
# the schema still resolves to a `$ref`.
#
# The drift that trade-off accepts — a schema that says one thing while the handler returns another
# — is caught by `tests/test_response_envelopes_match_the_handlers.py`, which compares each model's
# fields against the literal keys of its route's `return` and fails on either kind of mismatch.
#
# Nested payloads are `Any` on purpose. `artifacts` and `events` carry artifact documents, and an
# artifact document is open — a content type may add fields, measured on a real lattice. Typing them would be the same drop-what-you-did-not-anticipate bug one level down.
#
# `upload-initiate` is declared here too, as `UploadInitiateResponse`. Its key set is knowable
# because `initiate_upload_and_create_artifact` has exactly one return and it is a literal,
# `{upload_id, mode, url, method, key}`.


class WarmResponse(BaseModel):
    """What one warm sweep did, and what it could not do.

    `materialized: 0` alone is ambiguous — nothing needed warming, the sweep raised and was
    swallowed to a `logger.warning`, or it stopped early all produce it, and all three answer
    `200`. `examined`, `failed`, `truncated` and `complete` are what let a caller tell them apart,
    for the same reason `_page` reports `total: None` rather than `0`."""

    collection_id: str = Field(description="The container that was swept.")
    materialized: int = Field(
        description="Members newly enqueued for indexing by this call. Already-materialized "
                    "members are skipped, so a re-run reports only what it added.")
    examined: int = Field(
        description="Distinct members looked at, whether or not they needed warming.")
    failed: int = Field(
        description="Members whose enqueue raised. Non-zero with `complete: true` means the sweep "
                    "finished but did not warm everything it examined.")
    truncated: bool = Field(
        description="The sweep stopped at its bound and more members remain. Re-run once the "
                    "enqueued work has been indexed: a member counts as materialized when its "
                    "index job completes rather than when it is enqueued, so a sweep re-run "
                    "immediately examines the same members again and reaches no further.")
    complete: bool = Field(
        description="The sweep ran to the end without the member listing itself failing. `false` "
                    "means every other number here is partial, which is what separates 'nothing "
                    "to do' from 'could not tell'.")


def _delete_counts(counts: Any) -> "tuple[int, Dict[str, int], int, Dict[str, int]]":
    """`(detached, destroyed, refused, kept)` from whatever the delete service handed back.

    `detached` and `refused` are integers; `destroyed` is `{members, blobs, versions, embeddings,
    edges, index_entries}` and `kept` is `{shared_blobs}`, every value an integer, every key always
    present. Never the service's dict. One delete call path returns an artifact rather
    than counts, so spreading the return into the response body would put the whole artifact
    document in a delete response: the shape becomes whatever the callee returns that day, and
    nothing declares it.

    This sanitises and returns a tuple; the response literal stays at the return site. That split
    is what `test_response_envelopes_match_the_handlers` needs — it reads `return {...}` literals
    out of each handler and cannot check an envelope built somewhere else.
    """
    from mantle.services.artifact_erasure import DESTROYED_KEYS

    c = counts if isinstance(counts, dict) else {}

    def _n(src: Any, key: str) -> int:
        v = src.get(key, 0) if isinstance(src, dict) else 0
        return v if isinstance(v, int) and not isinstance(v, bool) else 0

    erased = c.get("erased") if isinstance(c.get("erased"), dict) else {}
    gone = erased.get("destroyed") if isinstance(erased.get("destroyed"), dict) else {}
    destroyed = {k: _n(gone, k) for k in DESTROYED_KEYS}
    # The members a cascade destroyed: the service's own count, which is what `destroyed` meant
    # before the erase reported anything else.
    destroyed["members"] = _n(c, "destroyed")
    kept = {"shared_blobs": _n(erased.get("kept"), "shared_blobs")}
    return _n(c, "detached"), destroyed, _n(c, "refused"), kept


#: What every delete leaves, by design (`services/artifact_erasure.REMAINS`).
_DELETE_REMAINS = ("tombstone", "history", "change_feed")


class CredentialUseResponse(BaseModel):
    """A credential's secret, sealed to the persona making the one call it is used in."""
    id: str
    sealed: Dict[str, str] = Field(description=(
        "The secret sealed to the persona's enrolled key (RSA-OAEP-256 + A256GCM), bound to the "
        "persona's key id and this credential's id. Only that persona can open it."))
    endpoints: List[str] = Field(default_factory=list, description=(
        "Where the secret may be sent: the endpoints the credential names, fixed when it was "
        "written and sealed with it. The persona sends it nowhere else."))
    verdict: str = Field(description=(
        "Origin's signed verdict that this persona may use this credential for this card, for "
        "this subject on this delegation (`prism.trust.use_verdict`). The persona opens nothing "
        "without it."))


class DeleteDestroyedCounts(BaseModel):
    """What a delete erased. Every count is exact for this node's store and content tiers."""
    members: int = Field(0, description=(
        "Members of a collection that a `cascade=true` delete erased (each one as below). `0` on "
        "an ordinary delete."))
    blobs: int = Field(0, description=(
        "Content blobs removed from this node's content store: the body of the current version "
        "and of every earlier one, unless another artifact still references it (`kept`)."))
    versions: int = Field(0, description=(
        "Rows removed: the current version and every earlier version an update kept."))
    embeddings: int = Field(0, description=(
        "Vector-index cells the artifact's embeddings were removed from."))
    edges: int = Field(0, description="Links and memberships removed with the artifact.")
    index_entries: int = Field(0, description=(
        "Search posting lists the artifact's entries were removed from."))


class DeleteKeptCounts(BaseModel):
    """What a delete left in place because something else still needs it."""
    shared_blobs: int = Field(0, description=(
        "Content blobs left in place because another artifact or version still references the "
        "same content. The deleted artifact no longer references them."))


class DeleteArtifactResponse(BaseModel):
    """What the delete did, not merely that it happened.

    `deleted: true` alone cannot distinguish a `cascade=true` over a 1.85M-member collection from
    deleting a note, and the difference a caller most needs is the one those counts carry:
    detached is recoverable, destroyed is not.
    """
    id: str
    deleted: bool = Field(description="`true`: the artifact is gone from every container and listing.")
    detached: int = Field(0, description=(
        "Members of a collection this delete took out of it and left in place: every member "
        "with `cascade=false`, and with `cascade=true` each one also reachable through another "
        "collection. Recoverable: each still exists. `0` on an ordinary delete."))
    destroyed: DeleteDestroyedCounts = Field(
        default_factory=DeleteDestroyedCounts,
        description=(
            "What was erased: the artifact's versions, the content blobs they held, its "
            "embeddings, its edges and its search-index entries, and with `cascade=true` the "
            "members erased with it (`members`). Not recoverable."))
    kept: DeleteKeptCounts = Field(
        default_factory=DeleteKeptCounts,
        description="Content left in place because another artifact still references it.")
    remains: List[str] = Field(
        default_factory=list,
        description=(
            "What a delete deliberately keeps, none of which holds content: `tombstone` (the "
            "record that the row was deleted, so replicas delete it too), `history` (the access "
            "log: who read which id, when) and `change_feed` (the delete event: an id and a "
            "verb)."))
    refused: int = Field(
        0,
        description=(
            "Members this cascade asked to destroy and could not, so they were evicted from this "
            "container instead and still exist. Non-zero means the call did less than it was "
            "asked to: the caller holds no delete right on those artifacts and this container is "
            "not their origin parent, so destroying them would reach past what the container "
            "grant covers. Always present; `0` on an ordinary delete."
        ),
    )


class PruneVersionsRequest(BaseModel):
    """How many earlier versions to keep."""
    model_config = ConfigDict(extra="forbid")
    keep: int = Field(ge=0, description=(
        "The number of earlier versions to keep, newest first. `0` erases every earlier version. "
        "The current version is always kept."))


class RetentionRequest(BaseModel):
    """When the artifact expires."""
    model_config = ConfigDict(extra="forbid")
    expires_at: Optional[datetime] = Field(description=(
        "The time (ISO-8601) the expiry run erases the artifact, as a delete erases it. `null` "
        "clears it. An artifact whose type declares `retention_days` also expires that many days "
        "after it was created; the earlier time holds."))


class RetentionResponse(BaseModel):
    """The artifact's expiry as set."""
    id: str
    expires_at: Optional[str] = Field(None, description="The expiry set, in UTC; `null` when cleared.")


class PruneVersionsResponse(BaseModel):
    """What a prune erased. The artifact and its current version stay."""
    id: str
    kept_versions: int = Field(description="Earlier versions left after the prune.")
    destroyed: DeleteDestroyedCounts = Field(
        default_factory=DeleteDestroyedCounts,
        description=(
            "What was erased: each pruned version's row, the edges on it and each content blob no "
            "version still references. Not recoverable. `members` is always `0`."))
    kept: DeleteKeptCounts = Field(
        default_factory=DeleteKeptCounts,
        description="Content left in place because a kept version or another artifact references it.")


class RemoveItemResponse(BaseModel):
    id: str
    removed: bool
    container_id: Optional[str] = None
    #: True when nothing else held the artifact, so the removal archived it in place: it is in the
    #: container's archived listing (`?state=archived`) rather than gone.
    archived: bool = False


class PageResponse(BaseModel):
    """The one list-response shape — `{items, total, has_more}` — for every list route.

    One model, not one per route. `_page` is the single producer, so a second model would be a
    second place for the shape to be stated and a second place for it to drift.

    `total` is `Optional` because `_page` sends `None` where the count is genuinely unknown rather
    than zero: on a truncated light cone the authorized set is never built, so `0` would be a
    measurement nobody took. Typing it `int` would erase that distinction.
    """

    items: List[Any]
    total: Optional[int] = None
    has_more: bool
    next_cursor: Optional[str] = Field(
        None, description="On a route paged by cursor: where the next page starts, passed back as "
                          "`cursor`. Null on the last page, and on a route paged by offset.")


class ArtifactResponse(BaseModel):
    """An artifact document, with a fixed key set: every declared key is always present.

    `Artifact.to_dict` omits unset fields, so a raw entity dict varies its key set with the data
    rather than with the branch — `content_type`, `description`, `name` and `origin_root` come and
    go, and `origin_root` appears only when `collection_id` does not. `_artifact_body` fills the
    declared keys so a caller can rely on them: absent means "this API might not send it", `null`
    means "there is none", and only the second can be programmed against.

    Declared here, not enforced with `response_model=`. Enforcing would filter, and a model falling
    behind its handler would then silently stop returning a field. The handler builds the body;
    this documents it.

    The schema is open — `extra="allow"`, publishing `additionalProperties: true`. An artifact
    document is open by design: `to_dict` emits up to eighteen keys, a task artifact carries
    seventeen store-level fields, and a content type may add more. A closed schema would be a
    documented promise that the API sends nothing else, which is false. Open tells the generated
    client both halves of the truth: these keys are always present, and more may arrive.
    """
    model_config = ConfigDict(extra="allow")

    id: str
    root_id: Optional[str] = None
    collection_id: Optional[str] = None
    state: Optional[str] = Field(
        None, description="`live` or `archived`. A stored legacy value is answered as `live`.")
    content: Optional[str] = None
    context: Optional[str] = None
    created_time: Optional[str] = None
    modified_time: Optional[str] = None
    #: Optional in the data and always present in the response, `null` when unset.
    name: Optional[str] = Field(None, description="`null` when the artifact has no name.")
    description: Optional[str] = Field(None, description="`null` when there is none.")
    content_type: Optional[str] = Field(None, description="`null` when none was supplied.")
    allowed_actions: Optional[List[str]] = Field(
        None,
        description=("What the caller may do with this artifact (`read`, `update`, `delete`, "
                     "`share`, `admin` and the rest of the action vocabulary). Answered on reads "
                     "and listings; a client shows only these controls."))
    origin_root: Optional[str] = Field(
        None,
        description=("The root this artifact's grants descend from. Present only for a top-level "
                     "artifact — one with no `collection_id` is its own origin root — and `null` "
                     "for a member, whose origin is reached through its container."))


#: The key set `ArtifactResponse` promises, derived from the model so the two cannot drift.
_ARTIFACT_KEYS: tuple = tuple(ArtifactResponse.model_fields)


def _without_seal(d: Dict[str, Any]) -> Dict[str, Any]:
    """The document without a sealed blob its reader could not open (`doc_boundary.unseal_content_fields`
    keeps it so a save does not erase what it seals); a response never carries it."""
    from mantle.db.doc_boundary import SEALED
    ctx = d.get("context")
    if isinstance(ctx, dict) and SEALED in ctx:
        d["context"] = {k: v for k, v in ctx.items() if k != SEALED}
    elif isinstance(ctx, str) and '"' + SEALED + '"' in ctx:
        try:
            parsed = json.loads(ctx)
        except ValueError:
            return d
        if isinstance(parsed, dict):
            parsed.pop(SEALED, None)
            d["context"] = json.dumps(parsed)
    return d


def _attach_allowed_actions(store_db: Database, auth: AuthContext, docs: List[dict]) -> None:
    """Give each document the actions the caller may take on it, one read memo per call, filled
    for the whole list first (`prefetch_access`)."""
    reads: Dict[str, dict] = {}
    prefetch_access(auth, [d.get("id") for d in docs], store_db, read_memo=reads)
    for doc in docs:
        aid = doc.get("id")
        if not aid:
            continue
        doc["allowed_actions"] = allowed_actions(auth, aid, store_db, read_memo=reads)


def _artifact_body(doc: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Fill the declared keys with `None` where absent, and drop nothing the document carries.

    Additive, never filtering. Selecting `_ARTIFACT_KEYS` out of the document instead would be a
    hand-written `response_model`, and it would drop every key the document carries that the model
    does not declare — `created_by`, `modified_by`, `content_ref`, `content_encrypted`, `lemmas`,
    `colimit_of`, and on a task artifact seventeen store-level fields at once.

    `to_dict` is what decides what a response carries, so the declared set is measured against the
    serialiser rather than against `Artifact(...)` constructor arguments: `created_by` is assigned
    as an attribute and never appears in a constructor sweep.

    The result is that every key the document carries survives, and the declared ones are
    guaranteed present so a caller can rely on them without testing for existence.
    """
    from mantle.said_outside import said_outside
    d = new_titles.name_as_shown(_without_seal(_public_state(dict(doc or {}))))
    for k in _ARTIFACT_KEYS:
        d.setdefault(k, None)
    channel = said_outside(d)
    if channel:
        d["said_outside"] = channel
    return d


class ArtifactDetailResponse(ArtifactResponse):
    """`GET /artifacts/{artifact_id}` — the artifact document plus what a read computes.

    The same fixed key set as every write, and two more. Neither is stored: both are resolved per
    read from the containment index, which is why they appear here and not on the model the writes
    return. The document is one shape whether it is written or read.
    """
    has_children: bool = Field(
        False, description="Whether this artifact holds any members. Computed per read.")
    child_count: int = Field(
        0, description="How many members it holds; `has_children` is whether this is above `0`. "
                       "Computed per read, by one count.")


#: The read side's key set, adding the two fields a read computes. Derived from the subclass the
#: same way, so adding a field to the model cannot leave the guarantee behind.
_ARTIFACT_DETAIL_KEYS: tuple = tuple(ArtifactDetailResponse.model_fields)


def _artifact_detail_body(doc: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """`_artifact_body`, plus the two fields a read computes. Drops nothing either.

    The guarantee is a function rather than a convention so that a static check can read it.
    `read_artifact` assigning `has_children` and `child_count` onto the document is correct at
    runtime but invisible to `test_response_envelopes_match_the_handlers`, which would then see a
    model promising two fields it cannot find. Deriving `_ARTIFACT_DETAIL_KEYS` from
    `ArtifactDetailResponse` guarantees a field added to the model on the same commit.
    """
    d = new_titles.name_as_shown(_without_seal(_public_state(dict(doc or {}))))
    for k in _ARTIFACT_DETAIL_KEYS:
        d.setdefault(k, None)
    return d


class UploadInitiateResponse(BaseModel):
    """The upload handshake.

    The key set is fixed here rather than spread from the service's return.
    `initiate_upload_and_create_artifact` has exactly one return and it is the literal
    `{upload_id, mode, url, method, key}`, so the shape is knowable and is declared. Spreading an
    internal return value into an API response makes the published shape whatever the callee
    happens to return that day, with nothing declaring it.
    """
    upload_id: str = Field(description="The artifact the bytes will be written to.")
    mode: str = Field(description="How to upload. `proxied` means PUT the bytes to `url` on this "
                                  "node; the decrypt and encrypt happen here, so there is no "
                                  "direct-to-object-store mode while content is encrypted at rest.")
    url: str = Field(description="Where to PUT the bytes — a path on THIS node, not a signed URL.")
    method: str = Field(description="The HTTP method to use against `url`.")
    key: Optional[str] = Field(None, description="The content key the bytes will be stored under.")
    artifact: Optional[Dict[str, Any]] = Field(
        None, description="The artifact created to receive the upload, or `null` if none was.")


class ContentUrlResponse(BaseModel):
    url: str


class PutContentResponse(BaseModel):
    stored: bool = Field(description="The bytes are durable on this node.")
    size: int = Field(description="Bytes stored, as received.")
    content_key: Any = Field(None, description="The envelope key this body was sealed under.")
    content_ref: Any = Field(None, description="Content-addressed ref for the stored object.")
    deduplicated: bool = Field(
        description="The identical bytes were already stored, so this call wrote nothing. "
                    "Not an error and not a different outcome — the artifact ends up in the "
                    "same state either way.")
    mirror_pending: bool = Field(
        False,
        description=(
            "A mirror this node is configured for could not be reached, so a mirror leg is"
            " still owed and has been queued. The write itself succeeded and the bytes are"
            " durable locally; until the queued task runs, this node is the only copy. A"
            " caller that cares about off-node durability reads `true` as 'not yet"
            " replicated'."
        ),
    )


class ReorderResponse(BaseModel):
    order_version: int


#: The two roles `{artifact_id}` plays. Every path parameter is spelled `{artifact_id}` and never
#: `{container_id}`, because the universal-container model says a container is an artifact and a
#: code generator seeing two templates emits two unrelated resources. The spelling therefore
#: carries no hint about which role the id plays on a given route, so the description carries it.
_ARTIFACT_PARAM = (
    "The artifact this operation acts on. Accepts a version id or a root id — a root id resolves "
    "to the current version."
)

#: On these routes the id names the container and the operation acts on what it holds. Same
#: parameter name, different subject: `POST /{artifact_id}/warm` materializes the container's
#: members and `PATCH /{artifact_id}/children/order` reorders its children, and neither touches
#: the artifact named in the path.
_CONTAINER_PARAM = (
    "The CONTAINER this operation acts on — every artifact can hold others, so this is an ordinary "
    "artifact id. The operation applies to what it holds, not to the artifact itself. Accepts a "
    "version id or a root id."
)


#: The member role, on `DELETE /{artifact_id}/children/{child_id}`. The container is the first
#: path segment and the member is the second, so the two ids read container-first like every other
#: two-id operation here, and the request carries no body.
_MEMBER_PARAM = (
    "The artifact to DETACH — the member. The container it is detached FROM is the first path"
    " segment, and `evict` is checked against that container rather than against this id:"
    " detaching is a container operation and the member survives it. Accepts a version id or a"
    " root id."
)

def _errors(*codes: int, ok: Optional[type] = None, created: Optional[type] = None,
            no_content: Optional[str] = None,
            updated: Optional[str] = None, binary: Optional[str] = None) -> dict:
    """`responses=` for one route. Declaration only — no runtime effect.

    `ok=` documents the 200 envelope. It is deliberately NOT `response_model=`: that filters, and a
    model which falls behind its handler would silently stop returning a field.

    `no_content=` declares a 204, which is a success rather than an error. It takes a sentence
    rather than a flag because the interesting part is never the code, it is which no-op the route
    is reporting, and it stays off the `*codes` list because those index `_ERROR_DESCRIPTIONS`."""
    out: dict = {c: {"description": _ERROR_DESCRIPTIONS[c]} for c in codes}
    if ok is not None:
        out[200] = {"model": ok}
    #: `updated=` declares a 200 on a route whose default is 201. It takes a sentence for the
    #: same reason `no_content=` does: the interesting part is which write turned out not to be a
    #: create.
    if updated is not None:
        #: A 200 carries both a description and a model where a route needs them: `POST
        #: /artifacts` says "nothing was created" and returns the artifact document.
        out[200] = dict(out.get(200) or {}, description=updated)
    #: `created=` documents the 201 body. `ok=` reaches only the 200, so a route whose success is
    #: a create needs this to declare what it returns.
    if created is not None:
        out[201] = {"model": created}
    if no_content is not None:
        out[204] = {"description": no_content}
    #: `binary=` declares a bytes 200. FastAPI infers `application/json` for every 200 it is not
    #: told otherwise about, and the content route returns `Response(content=…)`, so without this
    #: a generated client builds a JSON parser for a body that is never JSON.
    #:
    #: Published as `application/octet-stream` rather than the artifact's own media type, which is
    #: per-artifact and known only at request time. The response's `Content-Type` header carries
    #: the specific value, and that is what a client reads.
    if binary is not None:
        assert ok is None and updated is None, "the 200 is described once"
        out[200] = {
            "description": binary,
            "content": {"application/octet-stream":
                        {"schema": {"type": "string", "format": "binary"}}},
        }
    return out


# ---------- GET /artifacts/visible — list artifacts the caller can read ----------
#
# Browser UX needs "show me every workspace / collection I can see" without
# having to know a parent ID. /recall requires something to rank on — query text, a
# query vector, or both — and is for relevance-ranked queries; this is the flat-list
# affordance, scoped through the canonical
# LightConeResolver (same ACL path /recall uses internally).
def _ids_of_content_type(store_db, content_type: str) -> Dict[str, str]:
    """Every artifact id with this content type, from the `ix_v_ct` index.

    This is what makes filter-before-page affordable. The cost is proportional to how many
    artifacts carry the type rather than to how much the caller can see, so intersecting it with
    the authorized set replaces "hydrate everything the caller can read" with two set operations.

    Archived versions are excluded. A versioned artifact has one live row and N archived
    snapshots sharing its root, so including them would make a listing report the same thing once
    per past version. The sensor artifacts are exactly this shape: one per property, re-versioned
    on every real change.

    Each id maps to its `created_time`, read in the same pass, which is what `order=created`
    sorts by without hydrating anything. The lattice store answers from two columns without
    parsing a doc; a store without `typed_heads` streams its docs.
    """
    heads = getattr(store_db.artifacts, "typed_heads", None)
    if heads is not None:
        return heads(content_type)
    ids: Dict[str, str] = {}
    for doc in store_db.artifacts.list_artifacts(content_type=content_type):
        if doc.get("state") == "archived":
            continue
        aid = doc.get("id")
        if aid:
            ids[aid] = str(doc.get("created_time") or "")
    return ids


def _field_of_content_type(store_db, content_type: str, field: str) -> Dict[str, Any]:
    """Every live artifact id of this content type mapped to its value of `field` (its own, else its
    context's), for `sort`. The lattice store answers in one pass over the type's rows; a store
    without `typed_field` streams its docs."""
    read = getattr(store_db.artifacts, "typed_field", None)
    if read is not None:
        return read(content_type, field)
    out: Dict[str, Any] = {}
    for doc in store_db.artifacts.list_artifacts(content_type=content_type):
        if doc.get("state") == "archived" or not doc.get("id"):
            continue
        value = doc.get(field)
        if value is None:
            ctx = doc.get("context")
            if isinstance(ctx, str):
                try:
                    ctx = json.loads(ctx)
                except ValueError:
                    ctx = None
            value = ctx.get(field) if isinstance(ctx, dict) else None
        out[doc["id"]] = value
    return out


def _by_field(ids, values: Dict[str, Any], created: Dict[str, str], descending: bool = False) -> List[str]:
    """ids by their value in values (numbers before text, each in its own order; highest first when
    descending), then oldest first by created, then by id. An id with no value comes last."""
    def rank(v: Any):
        return (0, float(v), "") if isinstance(v, (int, float)) and not isinstance(v, bool) else (1, 0.0, str(v))
    out = sorted(ids, key=lambda a: (created.get(a, ""), a))
    have = [a for a in out if values.get(a) is not None]
    have.sort(key=lambda a: rank(values[a]), reverse=descending)
    return have + [a for a in out if values.get(a) is None]


def _cursor_text(paged_by: str, key: List[Any]) -> str:
    """A cursor: the order it pages by and the last item's key there (`vertex.typed_page`)."""
    raw = json.dumps({"by": paged_by, "key": key}, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _cursor_key(cursor: str, paged_by: str) -> List[Any]:
    """The key a cursor resumes after, refused (400) when it is not one this route wrote for the
    same order."""
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
        got = json.loads(raw.decode("utf-8"))
        by, key = got["by"], got["key"]
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        raise HTTPException(status_code=400, detail="cursor is not one this route answered")
    if by != paged_by or not isinstance(key, list):
        raise HTTPException(status_code=400,
                            detail="cursor pages by %s, not %s" % (by, paged_by))
    return key


async def _typed_page_by_cursor(store_db, types: List[str], paged_by: str,
                                after: Optional[List[Any]], limit: int, authorized: Set[str],
                                resolver, auth: AuthContext, action: str):
    """The page of a typed listing after the key `after`, and the cursor of the page after it (None
    on the last page).

    Rows are read from the type's index onward (`vertex.typed_page`) and only they are authorized:
    against `authorized` when the caller's cone is in hand, else (`resolver` given) through
    `visible_of` at those rows. The page is filled to `limit + 1` readable rows, as
    `_fill_readable_page` fills one, so a short page is only ever a last one and the rows the caller
    may not read are neither shown nor counted."""
    typed_page = getattr(store_db.artifacts, "typed_page", None)
    if typed_page is None:
        raise HTTPException(status_code=400, detail="this store pages a listing by offset only")
    if paged_by.startswith("sort:"):
        sort = paged_by[len("sort:"):]
        how = dict(order="field", field=sort.lstrip("-"), descending=sort.startswith("-"))
    else:
        how = dict(order=paged_by)
    from mantle.db.edge import EdgesTruncated
    visible_of = getattr(resolver, "visible_of", None) if resolver is not None else None
    held = None if visible_of is not None else authorized

    async def readable(ids: List[str]) -> Set[str]:
        nonlocal held
        if held is None:
            try:
                return (await offload_sync(visible_of, auth.user_id, set(ids), action)
                        | (authorized & set(ids)))
            except EdgesTruncated:
                logger.info("visible_of truncated for %s; paging by the cone instead", auth.user_id)
                held = authorized | await offload_sync(resolver.resolve, auth.user_id, action)
        return held & set(ids)

    rows: List[Tuple[str, List[Any]]] = []
    key = after
    while len(rows) <= limit:
        want = limit + 1 - len(rows)
        chunk = await offload_sync(typed_page, types, after=key, limit=want, **how)
        if not chunk:
            break
        key = chunk[-1][1]
        ok = await readable([aid for aid, _ in chunk])
        rows.extend(r for r in chunk if r[0] in ok)
        if len(chunk) < want:
            break
    page = rows[:limit]
    more = len(rows) > limit
    return [aid for aid, _ in page], (_cursor_text(paged_by, page[-1][1]) if more else None)


@router.get(
    "/trash",
    summary="List the caller's Trash",
    description=(
        "Every artifact the caller moved to Trash, most recently trashed first, each with "
        "`purge_after`: when it is deleted for good. Restore one with `POST /{id}/untrash`; "
        "delete one now with `DELETE`."
    ),
    responses=_errors(401, ok=PageResponse),
)
async def list_trash(
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    from mantle.services import trash
    docs = await offload_sync(trash.list_for, store_db, auth.user_id)
    items = []
    for doc in docs:
        body = _artifact_body(_normalize_artifact_doc(doc))
        body["trashed_time"] = doc.get("trashed_time")
        body["purge_after"] = trash.purge_after(doc.get("trashed_time"))
        items.append(body)
    return _page(await offload_sync(_named, items), total=len(items), has_more=len(docs) >= trash.LIST_LIMIT)


def _mark_needs(store_db: Database, principal: str, items: List[Dict[str, Any]]) -> None:
    """Give each row that waits on the person its reason under ``needs`` (`services.needs`): the
    feed's Needs you band, decided once here for the rows of both stores."""
    from mantle.services import needs
    from mantle.services.seed_provisioning.user_provisioning import inbox_of
    inbox = inbox_of(store_db, principal)
    for item in items:
        reason = needs.why(item, [principal], inbox)
        if reason:
            item["needs"] = reason


async def _changed_page(store_db: Database, auth: AuthContext, cursor: Optional[str], limit: int,
                        bodies: bool) -> Dict[str, Any]:
    """`/visible?order=changed`: one page of the feed, from both stores a node holds artifacts in:
    the current store's (`services.feed.page`, opened by the batch reader) and the core's
    (`Session.changed`), named as every list is, each row that waits on the person marked with its
    reason under ``needs``, and ordered as `services.feed.rank` orders it: each with its maker,
    the reader's trust distance and its prompt, Needs you first, a known maker before an unknown
    one, newest first. ``caught_up`` is true on the page after which nothing new is left. An
    artifact both hold is read from the current store, as `GET /artifacts/{id}` reads it. The
    cursor is urlsafe base64 JSON: the feed's `{origin: seq}`, with the core's `(updated_at, id)`
    under `core`."""
    from mantle.core import bridge
    from mantle.core.artifacts import as_artifact
    from mantle.services import feed

    if not auth.user_id:
        raise HTTPException(status_code=400, detail="order=changed lists a person's own light cone")
    try:
        after = json.loads(base64.urlsafe_b64decode(cursor.encode())) if cursor else {}
        core_after = after.pop("core", None) if isinstance(after, dict) else None
        core_after = (float(core_after[0]), str(core_after[1])) if core_after else None
        after = {str(k): int(v) for k, v in (after or {}).items()} or None
    except (ValueError, TypeError, AttributeError, IndexError):
        raise HTTPException(status_code=400, detail="cursor is not a feed cursor")
    fresh = cursor is None
    got = await offload_sync(feed.page, store_db, auth.user_id, cursor=after, limit=limit) \
        if fresh or after else {"items": [], "cursor": {}, "more": False}
    why = {i["id"]: i["why"] for i in got["items"]}
    docs = await offload_sync(_hydrate_batch, store_db, list(why), bodies=bodies)
    items = [dict(docs[i], why=w) for i, w in why.items() if i in docs]
    await offload_sync(_attach_allowed_actions, store_db, auth, items)
    core = await offload_sync(bridge._session, auth) if fresh or core_after else None
    on_core = (await offload_sync(core.changed, after=core_after, limit=limit)
               if core is not None else {"items": [], "next": None})
    items += [dict(as_artifact(n, n["why"]), why=n["why"]) for n in on_core["items"]
              if n["id"] not in why]
    await offload_sync(_mark_needs, store_db, auth.user_id, items)
    await offload_sync(_rank_feed, store_db, auth.user_id, core, set(why), items)
    more = got["more"] or on_core["next"] is not None
    state = dict(got["cursor"]) if got["more"] else {}
    if on_core["next"] is not None:
        state["core"] = list(on_core["next"])
    nxt = base64.urlsafe_b64encode(json.dumps(state).encode()).decode() if more else None
    return dict(_page(await offload_sync(_named, items), total=None, has_more=more, next_cursor=nxt),
                caught_up=not more)


def _rank_feed(store_db: Database, reader: str, core, in_store: set, items: List[Dict[str, Any]]) -> None:
    """Order a feed page for ``reader`` (`services.feed.rank`): the trust distance read once from
    the vouches the reader can read (`services.vouches.graph`), and each item's prompt from its
    ``prompted-by`` link, read in the store that holds the item."""
    from mantle import vouch
    from mantle.db import access
    from mantle.services import feed, vouches
    try:
        known = vouches.graph(reader)
    except Exception as exc:  # noqa: BLE001 - no graph ranks every maker unknown, never fails the page
        logger.warning("feed: no vouch graph for the reader (%s); every maker reads unknown",
                       type(exc).__name__)
        known = {}

    def prompt_of(item: Dict[str, Any]) -> Optional[str]:
        if item["id"] in in_store:
            ends = [e for e in store.list_links(store_db, item["id"], direction="out",
                                                relationship=feed.PROMPTED_BY)
                    if access.can_read(store_db, e, reader)]
        elif core is not None:
            ends = [e for e in core.links(item["id"], "out") if e.get("relationship") == feed.PROMPTED_BY]
        else:
            ends = []
        return str(ends[0]["id"]) if ends else None

    feed.rank(items, lambda who: vouch.trust_distance(reader, who, known), prompt_of)


@router.get(
    "/visible",
    summary="List artifacts the caller may act on",
    description=(
        "The flat-list affordance: everything reachable through the caller's light cone, "
        "without needing a parent id. Paginated over the authorized set in id order, and "
        "hydrated a page at a time — an unbounded list here grows with the caller's whole "
        "grant reach. An absent artifact may exist and simply not be visible."
    ),

    responses=_errors(400, 401, ok=PageResponse),
)
async def list_visible(
    content_type: Optional[List[str]] = Query(
        None,
        description="Filter by exact content_type (MIME); repeat it to list artifacts of any of "
                    "several types in one answer. Omit to list every accessible artifact."
                    + _FILTER_BEFORE_PAGE,
    ),
    action: str = Query(
        "read",
        #: The enum is derived from `ACTIONS`, so a caller learns the whole vocabulary from the
        #: spec rather than discovering it through a 400. A `Literal[...]` cannot be used here:
        #: `ACTIONS` is a runtime tuple, and restating it as literals would be a second home for
        #: the vocabulary that drifts silently.
        description=(
            "CRUDEASIO action to filter by. Returns only artifacts the caller may perform "
            "this action on. Defaults to 'read' (everything visible). Use 'create' to list "
            "collections an artifact may be assigned into — read-only platform collections "
            "are excluded. Permitted values, published as this parameter's enum: "
            + ", ".join(ACTIONS) + "."
        ),
        json_schema_extra={"enum": list(ACTIONS)},
    ),
    order: Literal["id", "created", "changed"] = Query(
        "id",
        description="`id` pages in id order. `created` pages oldest first, and needs "
                    "`content_type`: the typed index carries the time, so nothing is hydrated "
                    "to sort. `changed` is the feed: what changed in the signed-in person's light "
                    "cone, newest first, across every collection they reach, each item with `why`, "
                    "the collection that brings it in; page on with `cursor` (the `next_cursor` "
                    "before), with no `content_type` needed (Pharos design/feed.md).",
    ),
    sort: Optional[str] = Query(
        None,
        description="A field to page by, lowest first, then oldest first, then by id: the "
                    "artifact's own field, else its context's. `-field` pages it highest first. An "
                    "artifact without the field comes last. Needs `content_type`, and wins over "
                    "`order`.",
    ),
    limit: int = Query(100, ge=1, le=1000, description="Page size."),
    offset: int = Query(0, ge=0, description="How many authorized artifacts to skip."),
    cursor: Optional[str] = Query(
        None,
        description="Page by cursor: empty for the first page, then the `next_cursor` the page "
                    "before answered. Needs `content_type`, and wins over `offset`. The page is read "
                    "from the type's index onward and only it is authorized, so a deep page costs "
                    "what the first does; `total` is null.",
    ),
    bodies: bool = Query(
        True,
        description="`false` lists each artifact without its stored body: no body is read or "
                    "opened, and `content` comes back empty. For a caller that reads names and "
                    "context only.",
    ),
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    if not auth.user_id and not auth.bearer_grant:
        raise HTTPException(status_code=401, detail="Missing authorization")
    cursor = cursor if isinstance(cursor, str) else None  # a direct call passes the Query default
    if order == "changed":
        return await _changed_page(store_db, auth, cursor, limit, bodies)
    named = [content_type] if isinstance(content_type, str) else list(content_type or ())
    types = list(dict.fromkeys(t for t in named if t))
    content_type = types[0] if len(types) == 1 else None
    if order == "created" and not types:
        raise HTTPException(status_code=400, detail="order=created needs content_type")
    sort = sort if isinstance(sort, str) and sort else None  # a direct call passes the Query default
    by_field = (sort or "").lstrip("-")
    if sort and not types:
        raise HTTPException(status_code=400, detail="sort needs content_type")
    if sort and not by_field.replace("_", "").isalnum():
        raise HTTPException(status_code=400, detail=f"sort names no plain field: {sort}")
    paged_by = ("sort:" + sort) if sort else order
    if cursor is not None and not types:
        raise HTTPException(status_code=400, detail="cursor needs content_type")
    after = _cursor_key(cursor, paged_by) if cursor else None

    from mantle.entities.grant import mask_of

    if action not in ACTIONS:
        raise HTTPException(status_code=400, detail=f"Unknown action: {action}")

    from mantle.db.edge import EdgesTruncated
    from mantle.search.mantle.lightcone import LightConeResolver, visible_page

    resolver = LightConeResolver(store_db)

    # First-login provisioning is keyed on READ access (the baseline seed grant
    # set). A user with nothing readable has not yet been granted the platform
    # seed collections — provision them now (idempotent, safe on every startup
    # after a factory reset). Always resolved against "read", never the requested
    # action, so e.g. ?action=create does not retrigger provisioning for users
    # who legitimately have no create grants.
    # Each `resolve` is a light-cone BFS over the grant graph — the most expensive read this
    # router issues, and unbounded in the caller's reach — so it goes to a worker thread whole.
    # ── the cone may be too large to hold, and that must not be a 500 ──────────────────────
    # `resolve` walks down and materialises the whole cone. Measured on a principal granted on
    # `stage.0.lexicon` (1.85M members), it raises `EdgesTruncated` after 34-51s, and the raise
    # costs that principal this endpoint for every other collection it holds too.
    #
    # `visible_page` answers the same question a batch of ids at a time through `visible_of` —
    # the same rule, never the whole set. It is the fallback rather than the default because it scans, so
    # it is fast exactly when `resolve` is slow (a dense cone) and slow when `resolve` is fast.
    truncated_cone = False
    _t0 = time.perf_counter()
    # A timer's or a run's delegation lists only inside the reach it was approved for: its
    # candidates are what that reach conducts the action to, each checked against the person's
    # own cone at the candidate (`visible_of`), so the cost follows the reach, never the person's
    # whole cone, and nothing is provisioned for the person on a persona's behalf.
    from mantle.services.dependencies import job_reach_of
    job = job_reach_of(auth)
    _ta = _tb = _t0
    if job is not None:
        read_authorized: Set[str] = set()
    else:
        try:
            read_authorized: Set[str] = (
                await offload_sync(resolver.resolve, auth.user_id, "read") if auth.user_id else set()
            )
        except EdgesTruncated:
            logger.info("light cone too large to materialise for %s; paging by candidate instead",
                        auth.user_id)
            truncated_cone = True
            read_authorized = set()
        _ta = time.perf_counter()
        #: Whether the account is made is read from its own record (`account_made`), never from
        #: its cone: a person shared into before their first sign-in reads something, and a cone
        #: too dense to materialise reads as nothing, and neither says whether the account exists.
        from mantle.services.dependencies import is_narrowed
        from mantle.services.seed_provisioning import account_made
        first_login = bool(auth.user_id) and not await offload_sync(account_made, store_db,
                                                                     auth.user_id)
        _tb = time.perf_counter()
        if first_login and is_narrowed(auth):
            # A persona's delegation does not provision its person: Origin refuses it the root
            # changes provisioning makes. Their own first request does it, here or on the core.
            pass
        elif first_login:
            try:
                from mantle.services.seed_provisioning import provision_user
                # Capture profile + tenant from the token (external-IdP logins carry
                # email/name/issuer); platform users pass None and are unaffected.
                # Offloaded as ONE call: it is a multi-write provisioning transaction, and
                # splitting it across threads would break gap-free `_seq` allocation.
                await offload_sync(
                    provision_user,
                    store_db,
                    user_id=auth.user_id,
                    email=getattr(auth, "email", None),
                    name=getattr(auth, "name", None),
                    tenant=getattr(auth, "authority", None),
                )
                read_authorized = await offload_sync(resolver.resolve, auth.user_id, "read")
                logger.info("First-login provisioning completed for user %s", auth.user_id)
            except Exception:
                logger.warning(
                    "First-login provisioning failed for user %s (non-fatal)", auth.user_id, exc_info=True
                )
        elif auth.user_id and not truncated_cone and auth.user_id not in _EMBER_CHECKED:
            # A person who held grants before Ember's memory collection existed gets it at a later
            # sign-in, on their own token (review 11). Asked once per person per process, on the
            # first list call their own token makes, not on every GET.
            try:
                from mantle.services.dependencies import is_narrowed
                from mantle.services.seed_provisioning.user_provisioning import ensure_ember_memory_for
                made = await offload_sync(ensure_ember_memory_for, store_db, auth, read_authorized)
                if not is_narrowed(auth) and getattr(auth, "principal_type", "user") == "user":
                    _EMBER_CHECKED.add(auth.user_id)
                if made:
                    read_authorized = await offload_sync(resolver.resolve, auth.user_id, "read")
            except Exception:
                logger.warning("Ember's memory collection not made for %s (non-fatal)",
                               auth.user_id, exc_info=True)

    #: How the read cone was read, for the timing line: held, carried or rebuilt, at a reach generation.
    read_of = getattr(resolver, "read_of", None)
    cone_how, cone_gen = (read_of(auth.user_id, "read") if read_of and auth.user_id else None) or ("none", None)
    # A typed listing names its candidates, so where the cone is not already in hand (too large to
    # hold, or a second action to resolve) it is read at the candidates only: `visible_of` walks
    # down from the grants and up from the candidates and stops when either side closes.
    visible_of = getattr(resolver, "visible_of", None)
    by_target = bool(types and auth.user_id and visible_of is not None
                     and (truncated_cone or action != "read"))
    if job is not None:
        by_target = False
        authorized: Set[str] = await offload_sync(
            _visible_within_job_reach, store_db, resolver, auth, job, action)
    elif by_target:
        authorized = set()
    elif action == "read":
        authorized = set(read_authorized)
    else:
        authorized = (
            await offload_sync(resolver.resolve, auth.user_id, action) if auth.user_id else set()
        )
    # The bearer grant's own resource, if the grant actually authorizes this action.
    #
    # `mask_of(g).allows(action)` and not `getattr(g, flag_attr, False)`: the bare flag read
    # answers only "is the bit set", which is True for a DENY grant too — every deny grant
    # carries the bits naming what it denies. A deny-effect bearer key would therefore have
    # added its resource to the caller's visible set, which is in the listing path.
    # One call now asks the whole question, through the same operator the light cone above
    # resolved with, so the two cannot drift apart.
    if (auth.bearer_grant and auth.bearer_grant.resource_id
            and mask_of(auth.bearer_grant).allows(action)):
        authorized.add(auth.bearer_grant.resource_id)

    # Page over the authorized ids BEFORE hydrating them. The set is the caller's whole
    # grant reach, so hydrating it entirely is work proportional to how much someone can
    # see rather than to how much they asked for. A stable sort makes the page well-defined:
    # a set has no order, so offset would otherwise index into a different list each call.
    # The `content_type` filter is applied here, before paging, and the order is load-bearing.
    # Filtering within the hydrated page instead returns whichever artifacts of that type happen to
    # fall inside the first `limit` ids of a set sorted by id, which at scale is almost none of
    # them. Measured on a home node over 10,393 artifacts: `sensor+json` returned 0 of 4 matches
    # at `limit=3` and 1 of 4 at `limit=1000`, and `host.71` sits at offset ~10,300 because `h`
    # orders after every hex-leading UUID, so no reasonable page size reached it.
    #
    # Filtering first does not mean hydrating first. `vertex.list_artifacts(content_type=)` narrows
    # on the `ix_v_ct` index, so the candidate set is proportional to how many artifacts carry that
    # type rather than to how much the caller can see, and intersecting two id sets costs nothing.
    _t1 = time.perf_counter()
    typed: Dict[str, str] = {}
    next_cursor: Optional[str] = None
    if types and cursor is None:
        for t in types:
            typed.update(await offload_sync(_ids_of_content_type, store_db, t))
        if by_target:
            try:
                authorized |= await offload_sync(visible_of, auth.user_id, set(typed), action)
            except EdgesTruncated:
                # A node above a candidate with more origin parents than one read returns: the
                # walk up cannot finish, so the listing leaves by the path a truncated cone took
                # before it was read at its candidates.
                logger.info("visible_of truncated for %s; listing by the cone instead",
                            auth.user_id)
                by_target = False
                if not truncated_cone:
                    authorized |= await offload_sync(resolver.resolve, auth.user_id, action)
        authorized = authorized & typed.keys()
        if truncated_cone and not by_target:
            # The cone was truncated, so `authorized` is empty and so is the intersection above.
            # Fall back to the pager (`visible_page`): the same rule, a batch at a time.
            authorized = set()
    if by_target and cursor is None:
        truncated_cone = False

    if cursor is not None:
        page, next_cursor = await _typed_page_by_cursor(
            store_db, types, paged_by, after, limit, authorized,
            resolver if by_target or truncated_cone else None, auth, action)
        total = None
    elif truncated_cone and not types:
        # The set was never built, so there is nothing to sort: the page comes back already in id
        # order, which is the order `sorted(authorized)` produced.
        page = await offload_sync(
            visible_page, store_db, resolver, auth.user_id,
            action=action, offset=offset, limit=limit,
        )
        #: Unknown, and reported as unknown. Counting it means building the set the truncation
        #: exists to avoid, so the price of a `total` here is the price of not truncating.
        total: Optional[int] = None
    elif truncated_cone:
        page = await offload_sync(
            visible_page, store_db, resolver, auth.user_id,
            action=action, offset=offset, limit=limit,
        )
        total = None
    elif sort:
        values: Dict[str, Any] = {}
        for t in types:
            values.update(await offload_sync(_field_of_content_type, store_db, t, by_field))
        page = _by_field(authorized, values, typed, descending=sort.startswith("-"))[offset:offset + limit]
        total = len(authorized)
    elif order == "created":
        page = sorted(authorized, key=lambda a: (typed.get(a, ""), a))[offset:offset + limit]
        total = len(authorized)
    else:
        # The cone's own sorted list when `authorized` is that cone: sorted once per reach
        # generation, not once per request. It is used only when it holds exactly `authorized`.
        ordered = (resolver.sorted_last(auth.user_id, action)
                   if auth.user_id and not types else None)
        if (ordered is None or len(ordered) != len(authorized)
                or not authorized.issuperset(ordered)):
            ordered = sorted(authorized)
        page = list(ordered[offset:offset + limit])
        #: The filtered count. The intersection above has already narrowed `authorized`, so this
        #: counts what matches rather than everything the caller can reach.
        total = len(authorized)

    # One hop for the whole page: `_hydrate_batch` is up to `limit` store reads, which is the
    # largest single block of blocking work in this router.
    _t2 = time.perf_counter()
    hydrated = await offload_sync(_hydrate_batch, store_db, page, bodies=bodies)
    _t3 = time.perf_counter()
    logger.info("visible %s: cone %d %s at gen %s in %.0f ms (resolve %.0f, account %.0f, memory %.0f), "
                "typed %d in %.0f ms, page %d hydrated in %.0f ms",
                ",".join(types) or "*", len(read_authorized), cone_how,
                "-" if cone_gen is None else cone_gen, (_t1 - _t0) * 1000, (_ta - _t0) * 1000,
                (_tb - _ta) * 1000, (_t1 - _tb) * 1000, len(typed),
                (_t2 - _t1) * 1000, len(page), (_t3 - _t2) * 1000)

    # A safety net rather than the filter: the narrowing happened before paging, above. It is kept
    # because the two answers come from different places — an id set from the `ix_v_ct` index, and
    # the hydrated document — and the document is what the caller is handed. A row whose indexed
    # `ct` and stored `content_type` differ is a writer bug and is excluded rather than served.
    results: list = []
    for aid in page:
        doc = hydrated.get(aid)
        if not doc:
            continue
        if types and doc.get("content_type") not in types:
            continue
        results.append(doc)
    #: Computed from `total`, which is the filtered count: `page` is a slice of the filtered set,
    #: so `offset + limit < total` is exact. Page length is not — it reports `has_more: true` for
    #: a final page that happens to be exactly `limit` long, sending a caller after a page that
    #: does not exist. `list_children` uses the same arithmetic.
    #:
    #: The truncated-cone path has no `total`, because the set it would count is the one the
    #: truncation exists to avoid building, so page length is the only signal available there.
    await offload_sync(_attach_allowed_actions, store_db, auth, results)
    if cursor is not None:
        more = next_cursor is not None
    else:
        more = (offset + limit < total) if total is not None else (len(page) == limit)
    return _page(await offload_sync(_named, results), total=total, has_more=more,
                 next_cursor=next_cursor)



def _visible_within_job_reach(store_db: Database, resolver: Any, auth: AuthContext, job: tuple,
                              action: str) -> Set[str]:
    """What a delegation held to `job` (its `job_reach`) may list for `action`: the nodes its reach
    conducts the action to, as `dependencies.within_job_reach` decides one, that the person reaches
    too. Nothing when the reach conducts no such action or the person holds no id."""
    from mantle.services.dependencies import reach_actions_of, reach_by_of, reach_seeds
    from mantle.search.mantle.diamond import Reach
    seeds = reach_seeds(action, job, reach_actions_of(auth), reach_by_of(auth))
    if not seeds or not auth.user_id:
        return set()
    cone = set(Reach(store_db, sorted(seeds), action).closure())
    visible_of = getattr(resolver, "visible_of", None)
    if visible_of is not None:
        return set(visible_of(auth.user_id, cone, action))
    return cone & resolver.resolve(auth.user_id, action)


class PlatformOperator(BaseModel):
    id: str
    slug: str
    server: str = Field(..., description="The persona whose tool it runs.")
    tool: str
    arguments: Dict[str, str] = Field(
        ..., description=("How its inputs become the tool's arguments: name to `$.body.params.<input>` "
                          "path, as the operator's own `operator.arguments` says."))
    may_invoke: bool = Field(..., description="Whether the caller holds `invoke` on it.")


class PlatformOperatorsResponse(BaseModel):
    """Every operator the platform provides, and which of them the caller may invoke."""
    items: List[PlatformOperator]
    search: Optional[str] = Field(
        None, description=("The platform Search artifact: what a Chat runs when it links no Search. "
                           "Named only to a caller who may invoke it; null otherwise."))


@router.get(
    "/platform-operators",
    summary="Which operators the platform provides",
    description=(
        "Every operator the platform provides, by id and slug, with the persona tool it runs and "
        "whether the caller may invoke it. They are derived on this node, not read from any card, "
        "so an operator someone shares cannot pass for the platform's by what it says about "
        "itself; and a persona tool one of them runs is reached directly only by a caller who may "
        "invoke it (Crystal reads this to decide)."
    ),
    responses=_errors(401, ok=PlatformOperatorsResponse),
)
async def list_platform_operators(
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    # Any principal: a timer fires on a grant key, which carries no user id, and the gate in Crystal
    # asks this for every persona tool it reaches. `check_access` decides each one as it does anywhere.
    if not auth.user_id and auth.principal_type != "grant_key":
        raise HTTPException(status_code=401, detail="Authentication required")
    from mantle.services.seed_provisioning import platform_operators as platform_ops
    known = platform_ops.ids()
    items = []
    for op in platform_ops.OPERATORS:
        op_id = known.get(op["slug"])
        if not op_id:
            continue
        try:
            await offload_sync(check_access, auth, op_id, "invoke", store_db)
            may = True
        except HTTPException:
            may = False
        items.append({"id": op_id, "slug": op["slug"], "server": op["server"], "tool": op["tool"],
                      "arguments": platform_ops.arguments_of(op), "may_invoke": may})
    # The Search is named only to a caller who may run it, so a client never invokes one it is
    # refused (an account without the grant got a 404 on every search) and recalls instead.
    search = platform_ops.platform_search_id() or None
    if search:
        try:
            await offload_sync(check_access, auth, search, "invoke", store_db)
        except HTTPException:
            search = None
    return {"items": items, "search": search}


# ---------- POST /artifacts — Create ----------

def _generation_stated(value):
    """A store write's ``generation`` as kept (`core.generation.checked`): 422 naming the field a
    value gets wrong, so nothing is written."""
    try:
        return generation_checked(value)
    except ValueError as bad:
        raise HTTPException(status_code=422, detail=str(bad)) from None


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    summary="Create an artifact",
    description=(
        "One create path for everything, because a collection is just an artifact with child "
        "edges. Omit `container_id` for a top-level artifact; supply it to also edge the new "
        "artifact into that collection. A `vector` + `space_id` pair rides the write into the "
        "semantic arm."
    ),

    responses=_errors(
        400, 401, 403, 404, 409, 413, 500,
        updated=("NOTHING WAS CREATED — the write resolved to an existing artifact. Three "
                 "requests produce this. (1) An `identity` that already names an artifact makes "
                 "the write an UPDATE, which is the whole reason to supply one. (2) A "
                 "`source_artifact_id` LINKS an artifact that already exists into the collection: "
                 "a membership edge is created, no artifact is. (3) A `create_key` an earlier "
                 "create already used: the artifact it made is returned unchanged. In every case "
                 "the body is the artifact document, and only this status distinguishes it from "
                 "a `201`."),
        ok=ArtifactResponse, created=ArtifactResponse,
    ),
)
async def create_artifact(
    request: Request,
    response: Response,
    body: CreateArtifactRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Create a new artifact.

    If the resolved content type declares a ``create`` operation in its
    ``type.json``, dispatches through the operation dispatcher. Otherwise
    falls back to default artifact creation via ``workspace_service``.
    """
    if not auth.user_id and _key_issuer(auth, body.container_id) is None:
        raise HTTPException(status_code=401, detail="User identification required")
    # A delegation for Ember creates only in the caller's own memory collection (review 8, R3).
    from mantle.services.dependencies import ember_create_allowed, relay_write_allowed
    ember_create_allowed(auth, body.model_dump(exclude_none=True))
    relay_write_allowed(auth, body.model_dump(exclude_none=True))
    from mantle.core import bridge
    core = await offload_sync(bridge.core_session, auth, store_db, body.container_id)
    if core is not None:
        return await offload_sync(bridge.create, core, body.model_dump(exclude_none=True))
    made = _generation_stated(body.generation)

    # Mantle is the database layer — `create` is a plain insert; no operation
    # dispatch, no type resolution. content_type is an opaque label.
    #: The route's default is `201 Created`, and two paths through the create do not create
    #: anything: an `identity` that already names an artifact is an update, top-level or inside a
    #: collection. `_default_create_artifact` reports which it did through `report=`, because its
    #: return value is the artifact document either way and cannot carry the distinction.
    outcome: Dict[str, Any] = {}
    # A type whose fields are set on create checks Invoke on the artifact its collection is edged
    # to as this caller: 403 without it, 409 when none is found or its values are allocated on
    # another node.
    from mantle.services import on_create
    tags = await offload_sync(_tag_groups, store_db, auth, body)
    _t0 = time.perf_counter()
    with on_create.creating_as(auth), generation_writing(made):
        result = await _default_create_artifact(body, auth, store_db, report=outcome)
        issued = on_create.issued_tokens()
    if tags and not outcome.get("repeat"):
        await offload_sync(_file_in_tags, store_db, result, tags)
    _t1 = time.perf_counter()
    if outcome.get("created") is False:
        response.status_code = status.HTTP_200_OK

    #: The whole document, with the declared keys guaranteed present. `_artifact_body` fills every
    #: declared key from the document, `null` where there is none, and drops nothing else the
    #: document carries — `created_by`, `modified_by`, `content_ref`, and on a task artifact
    #: seventeen store-level fields. A type that issues a token answers it once, under `issued`
    #: (`services.on_create`); it is stored only as its hash.
    out = _artifact_body(result)
    if issued:
        out["issued"] = issued
    await offload_sync(_attach_allowed_actions, store_db, auth, [out])
    _t2 = time.perf_counter()
    # The timing line: the write, then the actions read for the answer.
    logger.info("create %s: %s in %.0f ms, actions in %.0f ms",
                "into a collection" if body.container_id else "top-level",
                "created" if outcome.get("created") is not False
                else "repeated" if outcome.get("repeat") else "updated",
                (_t1 - _t0) * 1000, (_t2 - _t1) * 1000)
    return out


async def _default_create_artifact(
    body: CreateArtifactRequest,
    auth: AuthContext,
    store_db: Any,
    report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create an artifact (:func:`_write_create`), once per ``create_key``.

    Without a ``create_key`` this is :func:`_write_create`. With one, the id is derived from the
    caller and the key (`services/artifact_identity.derive_create_key_id`), and:

    - an artifact already at that id that the caller may read is the answer, unchanged: nothing
      is written, and ``report`` gets ``created: False`` and ``repeat: True``;
    - one the caller may not read, or one archived, is a 409, so a key never reveals another
      caller's artifact;
    - another create of the same id still running is a 409 (`artifact_identity.claim_create`);
    - otherwise the create runs as a keyless one would, titling included, with the derived id.
    """
    if body.create_key is None:
        return await _write_create(body, auth, store_db, report)
    from mantle.services.artifact_identity import claim_create, derive_create_key_id

    owner_id = auth.user_id or _key_issuer(auth, body.container_id)
    keyed_id = derive_create_key_id(str(auth.principal_id or owner_id), str(body.create_key))
    with claim_create(keyed_id) as free:
        if not free:
            raise HTTPException(status_code=409, detail=(
                "a create with this create_key is still in progress; send it again once it "
                "has finished"))
        made = await offload_sync(_made_by_create_key, store_db, auth, keyed_id)
        if made is not None:
            if report is not None:
                report["created"] = False
                report["repeat"] = True
            return made
        return await _write_create(body, auth, store_db, report, keyed_id=keyed_id)


def _made_by_create_key(store_db: Any, auth: AuthContext, artifact_id: str) -> Optional[Dict[str, Any]]:
    """The artifact an earlier create with the same key made, or ``None`` when there is none.

    The caller must be able to read it: an artifact at that id the caller may not read (or one
    archived) answers 409, the same answer whatever the reason, so the key tells the caller
    nothing about an artifact it cannot open.
    """
    if not _artifact_exists(store_db, artifact_id):
        return None
    refused = HTTPException(status_code=409, detail=(
        "this create_key already names an artifact this caller cannot open; send a new key"))
    try:
        check_access(auth, artifact_id, "read", store_db)
    except HTTPException as exc:
        if exc.status_code in (401, 403, 404):
            raise refused from exc
        raise
    doc = _find_artifact(store_db, artifact_id)
    if not doc:
        raise refused
    return _normalize_artifact_doc(doc)


async def _write_create(
    body: CreateArtifactRequest,
    auth: AuthContext,
    store_db: Any,
    report: Optional[Dict[str, Any]] = None,
    keyed_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Create an artifact. One path for everything — a collection is just an
    artifact with child edges, so there's no separate container-create:

    - no ``container_id`` -> a TOP-LEVEL artifact (any authenticated user may create
      one they own). This subsumes the old POST /artifacts/containers.
    - with ``container_id`` -> also edge the new artifact into that collection (the
      caller must be able to Add to it). 404 if the collection doesn't exist.

    Either way the creator gets a direct owner grant (see workspace_service) — access
    is a grant on the artifact, independent of where it sits.

    ``keyed_id`` is the id a ``create_key`` derived (:func:`_default_create_artifact`): the new
    artifact takes it, top-level or as the first version of a member.
    """
    # The body is declared as `CreateArtifactRequest` on the route signature rather than taken as
    # a raw dict and parsed here. Three properties follow from that:
    #
    # 1. A validation failure is FastAPI's `RequestValidationError` and answers 422 naming the
    # field. Constructing the model inside the handler raises `ValidationError`, which
    # nothing converts, so it reaches `main.py`'s catch-all handler and answers 500 —
    # telling a caller who omitted a field that the server broke.
    # 2. The body is advertised with its field names, so a generated client can name them.
    # 3. `CreateArtifactRequest` reaches `components.schemas`, so the field documentation on it
    # is published rather than staying in the source.
    #
    # Acceptance is unchanged by the declaration: `CreateArtifactRequest(**body)` and
    # `CreateArtifactRequest.model_validate(body)`, which is what FastAPI calls, produce identical
    # results and both refuse an unknown key (`extra="forbid"`). Neither this function nor
    # `create_artifact` reads a raw key off the dict.
    parsed = body
    #: Who owns what this call creates: the caller, or for a grant key the person who issued it.
    owner_id = auth.user_id or _key_issuer(auth, parsed.container_id)

    #: Checked before anything is minted, hashed or encrypted, all of which scale with size.
    _refuse_oversize_inline(parsed.content, "POST /artifacts")

    #: Refuse the combinations that would drop `source_artifact_id` instead of honouring it.
    #: Two request shapes reach a branch that never reads the parameter:
    #:
    #: * without `container_id`, the top-level branch above returns first, so the caller would
    #: get a new empty artifact where it asked for a link to an existing one;
    #: * with `identity`, the identity branch inside the collection path returns first, so an
    #: identity-derived member would be written instead of the link.
    #:
    #: Both would be silent data loss on a write: the request succeeds and does something the
    #: caller did not ask for. A `400` naming the conflict is the only answer that cannot be
    #: mistaken for what the caller wanted.
    if parsed.source_artifact_id:
        if not parsed.container_id:
            raise HTTPException(
                status_code=400,
                detail="source_artifact_id links an existing artifact INTO a collection; "
                       "supply container_id. Without it this would have created a new empty "
                       "artifact and ignored the link.")
        if parsed.identity:
            raise HTTPException(
                status_code=400,
                detail="identity and source_artifact_id are mutually exclusive: identity derives "
                       "the id of an artifact this call writes, source_artifact_id links one that "
                       "already exists. Supply one.")
    if parsed.relationship and not parsed.source_artifact_id:
        raise HTTPException(status_code=400,
                            detail="relationship names a link; supply source_artifact_id, the artifact linked")

    sent_context = _context_as_stored(parsed.context)
    context_str = _merge_content_type_into_context(sent_context, parsed.content_type)
    #: A new empty artifact its writer named nowhere is titled here, numbered against what sits
    #: beside it (`new_titles`); its name is that title.
    new_name = parsed.name
    if (not parsed.identity and not parsed.source_artifact_id
            and new_titles.needs_title(context_str, parsed.name, parsed.content)):
        new_name = await offload_sync(_title_a_new_one, store_db, owner_id, parsed.content_type,
                                      parsed.container_id)
        context_str = new_titles.with_title(context_str, new_name)
    # Every create passes through here, top-level and child alike, so this is the one place the
    # store can guarantee an artifact is minted with the context it was minted in. See `_mint_context`.
    context_str, minted = _mint_context(
        context_str,
        db=store_db,
        artifact_id=_derived_identity_id(owner_id, parsed.identity) or keyed_id,
        content_type=parsed.content_type,
        content=parsed.content,
        container_id=parsed.container_id,
    )
    vector = _parse_supplied_vector(parsed.vector, parsed.space_id, parsed.passages, parsed.content)
    # What an identity that names an existing artifact updates the context with, decided by
    # `parsed.context` alone: a request that sent none states no context and the stored one is
    # kept, whatever else it sent. `content_type` is applied as its own field. A context it did
    # send, `""` included, replaces the client's keys, as `PATCH` does.
    update_context = (context_str or "") if sent_context is not None else None

    from mantle.services import workspace_service

    # Each service call below is offloaded WHOLE. A create is a multi-statement transaction
    # (artifact row, edges, owner grant, index) and the lattice's re-entrant write depth is
    # thread-local, so it must run start to finish in one thread — which is what handing the
    # top-level call across gives, and what wrapping anything inside it would take away.

    # Top-level: no parent to authorize against; the creator owns it.
    if not parsed.container_id:
        if job_reach_of(auth) is not None:
            # A timer's delegation creates only inside what it reaches, where `check_access`
            # decides: a top-level write has no container to hold it to.
            raise HTTPException(status_code=403, detail="a timer's delegation creates only "
                                "inside the items it was granted")
        derived_id = _derived_identity_id(owner_id, parsed.identity) or keyed_id

        # An `identity` that already names an artifact makes this write an UPDATE. That is the
        # whole point of supplying one — the caller is saying "this is the same thing I stored
        # before", and the alternative to honouring it is the duplicate root this parameter
        # exists to prevent. The update runs through the ordinary top-level path, so it takes
        # the same `update` grant check every other rewrite takes: a caller whose grant was
        # revoked gets that path's 404, not a silent second copy.
        if parsed.identity and await offload_sync(_artifact_exists, store_db, derived_id):
            updated = await offload_sync(
                workspace_service.update_workspace,
                store_db,
                owner_id,
                derived_id,
                name=parsed.name,
                description=parsed.description,
                # An identity that names an existing artifact is an update: the client's keys
                # are merged over the stored server-owned facets, and nothing is re-minted.
                caller_context=update_context,
                vector=vector,
                content=parsed.content,
                content_type=parsed.content_type,
            )
            #: 200 rather than the route's default 201. An `identity` naming an existing artifact
            #: makes this an update, which is the point of supplying one, and `201 Created` on an
            #: overwrite is a claim the response cannot support.
            if report is not None:
                report["created"] = False
            #: The identity-update path: nothing was created, and the body is the artifact
            #: document, so it owes the same declared keys every other write returns.
            #: `_artifact_body` guarantees those are present and drops nothing else the document
            #: carries. Returning it rather than a literal means this branch carries no
            #: statically documented envelope, which is the trade an open document requires.
            body = _artifact_body(updated.to_dict())
            return body

        entity = await offload_sync(
            workspace_service.create_container,
            db=store_db,
            user_id=owner_id,
            content_type=parsed.content_type,
            name=new_name,
            context=context_str or "",
            content=parsed.content or "",
            description=parsed.description,
            vector=vector,
            artifact_id=derived_id,
            minted=minted,
        )
        return entity.to_dict()

    # Into a collection — the caller needs create/Add permission on it.
    await offload_sync(check_access, auth, parsed.container_id, "create", store_db)
    #: Offloaded because `_artifact_exists` is a synchronous SQLite read, and this is on the create
    #: path, so every write to a collection pays it. Called directly from an `async def` handler it
    #: would hold the event loop for the whole read while every other in-flight request waits.
    if not await offload_sync(_artifact_exists, store_db, parsed.container_id):
        raise HTTPException(status_code=404, detail="Container not found")

    if parsed.identity:
        # Identity works inside a collection, and it names the root.
        #
        # `identity` names a mirror of something that lives outside the store — a file, a
        # session, a commit — which has exactly one true version because the writer is
        # restating it. Naming the ROOT is what makes that one row: the root is what edges,
        # grants and both search arms are already keyed on (`pipeline_unified` indexes by
        # `root_id`), and `upsert_identity_member` writes the live version in place. A
        # member created without `identity` takes `create_workspace_artifact` instead.
        #
        # Why this is worth supporting: without it every hook artifact is top-level, and a
        # top-level artifact is its own origin root — which is the SSE principal
        # (`search/mantle/principal.resolve_cell_principal`). 115 self-rooted artifacts are 115
        # separately keyed owners, and a recall must read every one of them. Containment collapses
        # that to one, so this parameter combination is the difference between recall
        # cost tracking the corpus and not.
        derived_root = _derived_identity_id(owner_id, parsed.identity)
        #: The upsert cannot say which half it did through its return value — both branches hand
        #: back an indistinguishable `ArtifactEntity` — so it reports into this dict instead. A
        #: member upsert that overwrites must not answer `201 Created`.
        upsert: Dict[str, Any] = {}
        entity = await offload_sync(
            workspace_service.upsert_identity_member,
            store_db,
            owner_id,
            parsed.container_id,
            derived_root,
            # ``None`` when the request sent no context: a re-capture that restates only the
            # body keeps the context it has. An explicit context replaces the client's keys.
            context=update_context,
            content=parsed.content or "",
            content_type=parsed.content_type,
            name=parsed.name,
            description=parsed.description,
            vector=vector,
            report=upsert,
            minted=minted,
        )
        if report is not None and upsert.get("created") is False:
            report["created"] = False
        return entity.to_dict()

    # source_artifact_id -> LINK an existing artifact in (edge only), no new artifact.
    if parsed.source_artifact_id:
        #: A link mints a membership edge and no artifact, and the body it returns is the source
        #: document — which existed before this call and is byte-identical after it. The 200 is
        #: what distinguishes a link from a create; `201 Created` with that body would tell a
        #: client "here is the artifact you just created".
        #:
        #: The body is the artifact rather than the edge, because the caller wants the artifact
        #: it just filed and no edge resource is addressable anywhere else in this API.
        if report is not None:
            report["created"] = False
        return await offload_sync(_link_source_artifact, store_db, parsed, auth)

    entity = await offload_sync(
        workspace_service.create_workspace_artifact,
        db=store_db,
        user_id=owner_id,
        workspace_id=parsed.container_id,
        context=context_str or "",
        content=parsed.content or "",
        root_id=keyed_id,
        content_type=parsed.content_type,
        name=parsed.name,
        description=parsed.description,
        index=parsed.index,
        vector=vector,
        minted=minted,
        auth=auth,
        before_id=parsed.before_id,
    )
    return entity.to_dict()



def _tag_groups(store_db: Any, auth: AuthContext, body: CreateArtifactRequest) -> List[str]:
    """The groups `body.tags` names, each checked before anything is written: the caller can add
    to it (`create`, as `container_id` needs: 403 naming it) and it exists (404 naming it). A
    link (`source_artifact_id`) takes no tags: it makes no artifact to file."""
    tags = list(dict.fromkeys(t for t in (body.tags or []) if t))
    if tags and body.source_artifact_id:
        raise HTTPException(status_code=400, detail="tags file a new artifact; a link "
                            "(source_artifact_id) makes none. Link it into each group instead.")
    for gid in tags:
        try:
            check_access(auth, gid, "create", store_db)
        except HTTPException as e:
            if e.status_code in (401, 403, 404):
                raise HTTPException(status_code=e.status_code, detail=(
                    "tag group %s: the caller cannot add to it, or it does not exist; nothing "
                    "was created" % gid)) from e
            raise
        if not _artifact_exists(store_db, gid):
            raise HTTPException(status_code=404, detail=(
                "tag group %s not found; nothing was created" % gid))
    return tags


def _file_in_tags(store_db: Any, created: Dict[str, Any], tags: List[str]) -> None:
    """One membership edge from each tag group to the new artifact's root. Not its creation edge,
    and it conducts nothing: a tag lists the artifact in the group and shares it with no one."""
    from mantle.db.backend import add_artifact_to_collection

    root = str((created or {}).get("root_id") or (created or {}).get("id") or "")
    for gid in tags:
        if root and gid != root:
            add_artifact_to_collection(store_db, gid, root, origin=False, propagate=[])


def _key_issuer(auth: AuthContext, container_id: Optional[str]) -> Optional[str]:
    """The person a grant key acts for when it creates inside a container (or updates the artifact
    named), else ``None``.

    A key is not a person and carries no ``user_id``, so it never receives its issuer's own reach:
    whether it may add to ``container_id`` is still decided by ``check_access`` on the key's own
    grants. What it creates there has to belong to someone, and it belongs to the person who issued
    the key, who could already administer what the key was granted (minting requires it). The mint
    context records the key as the principal that made the call. A key creates nothing top-level.
    2026-10-18: every create by a key answered 401 whatever its bits said, so an agent holding
    `can_create` on a collection could not record anything in it.
    """
    if auth.principal_type != "grant_key" or not container_id or auth.bearer_grant is None:
        return None
    # A key with no recorded issuer stays refused: nobody could own what it made.
    return getattr(auth.bearer_grant, "granted_by", None) or None


def _derived_identity_id(user_id: str, identity: Optional[str]) -> Optional[str]:
    """The derived artifact id for ``identity``, or ``None`` when the caller sent none.

    A malformed identity is a 400 for the same reason a malformed vector is: it is a statement
    about the request that the caller can fix, and the alternative — deriving from ``""`` —
    would give every identity-less write from this principal one id.
    """
    from mantle.services.artifact_identity import derived_id_for
    try:
        return derived_id_for(user_id, identity)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _cut_of(body: "ArtifactRecallRequest") -> bool:
    """Whether the vector arm's beacon cut decides how many hits this recall gets: only when the
    caller left the count to the recall. A caller that names its `size` or its page (`from`) gets
    the top of the cosine order, that many (B-9035)."""
    return not ({"size", "from_"} & body.model_fields_set)


def _parse_supplied_vector(values: Optional[List[float]], space_id: Optional[str],
                           passages: Optional[list] = None, content: Optional[str] = None):
    """Validate a writer-supplied vector, or the writer's vectors per passage of ``content``
    (``passages``, each inside it), or return ``None`` when none was sent.

    Malformed input is a 400 because the caller can fix it: an empty vector, a NaN, a
    zero norm, or a width the anchors cannot place are all statements about the request,
    not about this node's state. What is deliberately NOT checked is whether the vector
    is any *good* — that is a claim about someone else's model and Mantle does not make it.
    """
    if passages is not None:
        if values is not None:
            raise HTTPException(status_code=400, detail="send `vector` or `passages`, not both")
        from mantle.api.vectors import VectorIngressError, validate_passages
        try:
            return validate_passages([(p.start, p.end, p.vector) for p in passages], space_id,
                                     None if content is None else len(content))
        except VectorIngressError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    if values is None:
        if space_id:
            raise HTTPException(
                status_code=400,
                detail="space_id was supplied without a vector — it names the space of a "
                       "vector that is not here.",
            )
        return None
    from mantle.api.vectors import VectorIngressError, validate_vector
    try:
        return validate_vector(values, space_id)
    except VectorIngressError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _placed_before(store_db: Database, container_id: str, before_id: Optional[str]) -> str:
    """The order key that puts a member just before `before_id` (any version id or root id)."""
    before = store.get_artifact(store_db, before_id) if before_id else None
    return store.key_before(store_db, container_id, before.root_id if before else None)


def _link_source_artifact(
    store_db: Any,
    parsed: CreateArtifactRequest,
    auth: Any,
) -> Dict[str, Any]:
    """Link an existing artifact into a container instead of creating a duplicate.

    Linking a source artifact requires:

      1. The source must be authorized for `read` before anything about it is
         returned or referenced. The read choke point in `db.store.from_store_doc`
         selects the decryption key from the stored document's `created_by`, so an
         unauthorized caller must never learn the source's content this way — the
         authorization check has to happen before the source is touched at all.

      2. The link is written with `origin=False`, so it never becomes the source's
         creation edge: its creation lineage, and the key it is held under, stay where it was
         made.
      3. What the link conducts: every `contains` edge conducts by
         its mask, so a link that propagates shares the source with everyone who reaches the
         container. Its mask is `dependencies.link_mask`: what the caller holds on the source,
         less Share and Admin, and only when the caller holds Share, since linking it is then the
         share they could make anyway. Otherwise it is written blocked (`propagate=[]`): the
         source is listed in the container and opens only for those who already reach it. A link
         is never written with no mask, which would conduct every action. A link that names a
         relationship (an operator, an authorizer) stays blocked: relationship edges conduct
         nothing yet.
    """
    from mantle.db.backend import (
        get_artifact as _get_artifact,
        get_latest_live_artifact,
        add_artifact_to_collection,
    )

    # Authorize BEFORE loading: the load decrypts, and the 404-vs-403 distinction
    # would otherwise confirm the artifact's existence to a caller with no read.
    check_access(auth, parsed.source_artifact_id, "read", store_db)

    # A link writes an edge and needs no body. A caller who may read the artifact but holds no
    # key to its body (a persona's delegation) still links it, as it links a collection, which
    # has no body. The returned document then has no content, as on a list page.
    source = _get_artifact(store_db, parsed.source_artifact_id, strict=False)
    if not source:
        source = get_latest_live_artifact(store_db, parsed.source_artifact_id, strict=False)
    # An archived artifact is linked nowhere new: default listings read past it, so the link would
    # succeed and show nothing in the destination. 2026-10-13, a tester dragged one into a
    # container and it vanished from both with no error.
    if (source and source.state == _ArtifactStates.STATE_ARCHIVED) or (
            not source and _find_archived_artifact(store_db, parsed.source_artifact_id)):
        raise HTTPException(status_code=409,
                            detail="That artifact is archived. Restore it before adding it to "
                                   "another workspace or collection.")
    if not source:
        raise HTTPException(status_code=404, detail="Source artifact not found")
    root_id = source.root_id or source.id
    from mantle.services.dependencies import link_mask
    propagate = [] if parsed.relationship else link_mask(auth, parsed.source_artifact_id, store_db)
    add_artifact_to_collection(
        store_db,
        parsed.container_id,
        root_id,
        _placed_before(store_db, parsed.container_id, parsed.before_id),
        origin=False,
        propagate=propagate,
        relationship=parsed.relationship or None,
    )
    return source.to_dict()


def _merge_content_type_into_context(
    context_str: Optional[str],
    content_type: Optional[str],
) -> Optional[str]:
    """Merge content_type into a context JSON string if provided."""
    if not content_type:
        return context_str
    if context_str:
        try:
            ctx = json.loads(context_str)
            ctx.setdefault("content_type", content_type)
            return json.dumps(ctx)
        except (json.JSONDecodeError, TypeError):
            return context_str
    return json.dumps({"content_type": content_type})


def _title_a_new_one(db: Any, owner_id: Optional[str], content_type: Optional[str],
                     container_id: Optional[str]) -> str:
    """The first free title for a new artifact of `content_type`: among the members of
    `container_id`, or for a top-level workspace among the owner's workspaces."""
    from mantle.services import workspace_service
    if container_id:
        from mantle.db.lattice_api import list_collection_artifacts
        beside = [new_titles.shown_title(d) for d in list_collection_artifacts(db, container_id)]
    elif content_type == WORKSPACE_CONTENT_TYPE and owner_id:
        beside = [new_titles.shown_title(e.to_dict())
                  for e in workspace_service.list_workspaces(db, owner_id)]
    else:
        beside = []
    return new_titles.next_free(new_titles.base_title(content_type), beside)


def _mint_context(
    context_str: Optional[str],
    *,
    db: Any,
    artifact_id: Optional[str],
    content_type: Optional[str],
    content: Optional[str],
    container_id: Optional[str],
) -> Tuple[Optional[str], Any]:
    """Mint the db-level context for a create. The thin arm; see `services/mint_context`.

    Returns ``(caller_context, minted)``: the client's own context as JSON with its server-owned
    keys removed (`mint_context.client_part`), and the mint as a `mint_context.Minted`, which is
    what the service stores. The mint travels as an object rather than as JSON so that nothing a
    client sends can be taken for one. ``minted`` is ``None`` when the mint failed; the service
    then mints for itself (a container) or stores the client's keys (a member).

    On the write path rather than in an ingest service, because a caller can always write around
    an ingest service and context is not derivable from a row afterwards: a mint that does not
    record it loses it permanently. `pipeline_unified` treats `doc['context']` as the offer, so a
    namespace ingested without one has no offer and recall answers it from a fallback heading.
    Bulk-ingesting straight into the lattice is how that happens. The store's own create path is
    the only place the store can guarantee it.

    In this repo rather than in a tekton, because mantle ships Apache so a store can be taken,
    built on and shipped by anyone, and chorus is AGPL: a mint that needed a tekton would put an
    AGPL service on the critical path of an Apache store.

    The caller's keys are stored at the top level beside the facets the store observed, and never
    replace one: a caller may assert any `sha256` it likes, and the store's own must stay evidence
    about the bytes it actually holds. A non-JSON context is kept whole under `_opaque`: it is the
    caller's statement about its own artifact and this function is not entitled to discard it.
    """
    from mantle.services import mint_context as _mc

    caller_ctx = _mc.client_part(context_str, allow=_mc.CLAIMABLE_ON_CREATE)
    own = _mc.client_part(context_str)
    caller_json = json.dumps(own) if context_str else None
    try:
        minted = _mc.mint(
            db,
            artifact_id=artifact_id or "",
            content_type=content_type,
            content=content,
            collection_id=container_id,
            caller=caller_ctx or None,
        )
    except Exception:  # noqa: BLE001
        # A description must never fail a write. The client's own keys stand, its server-owned
        # ones still removed, and the coverage gate reports the miss.
        logger.warning("mint_context failed; the write proceeds with the caller's own keys only",
                       exc_info=True)
        return caller_json, None
    return caller_json, _mc.Minted(minted)


# ---------- GET /artifacts/{artifact_id} — Read ----------

def _decrypted_for_use(db: Database, artifact_id: str) -> Optional[dict]:
    """A document with its content decrypted for use. The key goes by Read alone (architecture
    §51): Invoke gates the use, and opens no content key."""
    return _find_artifact(db, artifact_id)


def _use_verdict_custodian():
    """The Origin client that answers for a secret's use: the ledger's own when it is installed,
    else one on `ORIGIN_URI`, else None (no Origin, so no secret is used)."""
    from mantle.db import reach_journal
    held = getattr(getattr(reach_journal, "_authority", None), "custodian", None)
    if held is not None and hasattr(held, "use_verdict"):
        return held
    from mantle.clients.origin_key_share_client import OriginShareCustodian
    try:
        return OriginShareCustodian()
    except ValueError:
        return None


class CredentialUseRequest(CountsUnknownFields):
    for_: str = Field(alias="for", description="The card the secret is used for (an LLM connection, an authorizer).")
    nonce: str = Field(min_length=16, max_length=128, description=(
        "The persona's fresh nonce for this one use, which Origin signs into its verdict "
        "(review 22)."))
    model_config = ConfigDict(populate_by_name=True)


@router.post("/{artifact_id}/use",
    responses=_errors(401, 403, 404, 500, ok=CredentialUseResponse),
)
async def use_credential(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    body: CredentialUseRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """A credential's secret, handed to the persona that will use it, sealed to that persona's key.

    Use is Invoke, and it takes two ordinary grants:

    - **The caller holds Invoke** on the credential (and on the card it is used for). Invoke
      releases no key.
    - **The persona's own principal holds Read** on its credential, granted by the collection's
      Admin when the credential is shared with the persona.

    The secret was sealed to the persona's enrolled key when it was written (`persona_sealed`),
    bound to the credential's id. Mantle hands that sealed copy over without opening anything: it
    checks both grants by grant alone, reads the card and the credential as stored for their type
    and id only, acts as no persona, mints no delegation for one, and opens no key. The persona
    opens it with its own key; which card it serves, and that the card names this credential, is
    the persona's own reading of the card.

    The request is the persona's own: a delegation it obtained signing with its own enrolled key
    (`act.iss`), whose subject is the caller. A person's own token, a grant key, an MCP client, or
    a delegation the shared `chorus` identity asked for is refused.

    Mantle's checks are its own word, and a persona opens nothing on that alone (review 21, F1):
    the answer also carries Origin's signed verdict (`verdict`), which Origin gives after its own
    walk of its replica, on the persona's delegation as the acting credential. It binds the persona,
    the subject, the delegation's `jti`, the credential, the card and the grants that decided it
    (`prism.trust.use_verdict`). No Origin, or Origin's refusal, and no sealed copy is returned.
    """
    actor, signer = auth.actor or "", auth.actor_signer or ""
    if auth.principal_type != "user" or not signer or actor != f"agience-server-{signer}":
        raise HTTPException(status_code=403,
                            detail="a secret is released only to a persona that proved who it is")
    # On a delegation Origin signed, and no other (review 19, H2): Mantle mints none, and a
    # delegation any other key signed names a person nobody handed it.
    from mantle import config as _config
    if not auth.authority or auth.authority != _config.AUTHORITY_ISSUER:
        raise HTTPException(status_code=403,
                            detail="a secret is released only on a delegation Origin signed")
    card_id = body.for_
    # 1. The caller's Invoke, on the card and the credential: no key is released by it.
    await offload_sync(check_access, auth, card_id, "invoke", store_db)
    await offload_sync(check_access, auth, artifact_id, "invoke", store_db)
    from mantle.db import backend as _backend
    from mantle.services.bootstrap_types import CREDENTIAL_CONTENT_TYPE
    card = await offload_sync(_backend.get_raw_artifact, store_db, card_id)
    # What a secret may be used FOR: a card whose type names the one persona that serves it and may
    # receive the secret (`type_offers.secrets_used_by`). Which secret a card names is the persona's
    # own reading of the card (its context is sealed, and Mantle opens no key here); where the
    # secret may go is the credential's own (`credential_endpoints`).
    persona = type_offers.secrets_used_by((card or {}).get("content_type"))
    if not card or persona is None:
        raise HTTPException(status_code=404, detail="Not found")
    if persona != signer:
        raise HTTPException(status_code=403, detail=f"this card's secrets are used by {persona} only")
    doc = await offload_sync(_backend.get_raw_artifact, store_db, artifact_id)
    if not doc or doc.get("content_type") != CREDENTIAL_CONTENT_TYPE:
        raise HTTPException(status_code=404, detail="Not found")
    # 2. The persona's own Read on its credential, by grant: decided on the store's co-signed
    #    grants (this request holds no credential of the persona's to show Origin), opening nothing.
    persona_auth = AuthContext(principal_id=actor, principal_type="user", user_id=actor)
    try:
        await offload_sync(check_access, persona_auth, artifact_id, "read", store_db,
                           consult_origin=False)
    except HTTPException:
        from mantle.db.lattice_api import get_grants_for_collection
        waiting = [g.id for g in await offload_sync(get_grants_for_collection, store_db, artifact_id)
                   if g.grantee_id == actor and g.state == "requested" and g.can_read]
        if waiting:
            raise HTTPException(status_code=403, detail=f"the credential's Admin has not approved "
                                f"{signer}'s Read on it yet: grant request {waiting[0]} waits")
        raise HTTPException(status_code=403, detail=f"{signer} holds no Read on this credential: "
                            "the collection's Admin grants it when sharing the credential")
    sealed = (doc.get("persona_sealed") or {}).get(signer)
    if not sealed:
        raise HTTPException(status_code=403, detail=f"this credential is not sealed for {signer}; "
                            "write it again with the persona enrolled")
    # Origin's verdict, on the persona's own delegation (review 21, F1).
    from mantle.clients.origin_key_share_client import AuthorityRefused, CustodianUnavailable
    from mantle.services.acting_principal import current_acting_principal
    acting = current_acting_principal()
    held = getattr(getattr(acting, "credential", None), "token", "") if acting else ""
    custodian = _use_verdict_custodian()
    if custodian is None:
        raise HTTPException(status_code=503, detail="a secret is used only on Origin's verdict, "
                            "and no Origin is configured (ORIGIN_URI)")
    try:
        verdict = await offload_sync(custodian.use_verdict, artifact_id, card_id, body.nonce,
                                     credential=held)
    except AuthorityRefused as exc:
        # Any refusal by Origin is a refusal here; anything else is Origin failing to answer.
        raise HTTPException(status_code=403 if 400 <= exc.status < 500 else 502,
                            detail=f"Origin gave no verdict for this use: {exc.detail}")
    except CustodianUnavailable as exc:
        raise HTTPException(status_code=503, detail=f"Origin gave no verdict: {exc}")
    # Where the secret may go is the credential's own, fixed when it was written and sealed with
    # it; the persona refuses this list if it differs from the sealed one (review 10, R1).
    return {"id": doc.get("id") or artifact_id, "sealed": sealed,
            "endpoints": list(doc.get("credential_endpoints") or []), "verdict": verdict}


class StoreKeysResponse(BaseModel):
    """The context keys the store writes and a client never does."""
    keys: List[str] = Field(..., description="Sorted. A write that names one is refused or has it removed.")


@router.get("/store-keys",
    responses=_errors(401, 500, ok=StoreKeysResponse),
)
async def store_keys(auth: AuthContext = Depends(get_auth)):
    """The context keys the store owns: the mint's record, the rung, the content address and the
    upload bookkeeping. An editor shows them read-only. Declared before `/{artifact_id}` so the
    path is not read as an id."""
    from mantle.services.mint_context import SERVER_OWNED_KEYS
    return {"keys": sorted(SERVER_OWNED_KEYS)}


@router.get("/{artifact_id}",
    responses=_errors(401, 404, 500,
        ok=ArtifactDetailResponse,
    ),
)
async def read_artifact(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    response: Response = None,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Read a single artifact by ID.

    The first authorized read can index the artifact: under `MANTLE_LAZY_INDEX` a latent vertex is
    materialized on first genuine access, so the read that finds it is the write that makes it
    searchable. A no-op once materialized, and a no-op with lazy indexing off.

    The response also carries two computed fields that are not stored: `has_children` and
    `child_count`, resolved per read from the containment index."""
    from mantle.core import bridge
    core = await offload_sync(bridge.core_session, auth, store_db, artifact_id)
    if core is not None:
        return await offload_sync(bridge.read, core, artifact_id)
    await offload_sync(check_access, auth, artifact_id, "read", store_db)

    doc = await offload_sync(_find_artifact, store_db, artifact_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Not found")

    # The shared normaliser, so this route answers with the same shape as every other route that
    # returns an artifact document (`_hydrate_batch` ×2, which is what `/visible` pages through;
    # `list_children`; `_fetch_authorized_docs`, which is `/batch`).
    #
    # Inlining the `_id`/`_rev`/`_key` half of it here instead omits the second half: an artifact
    # stored without `context` or `content` then comes back from `/batch` as `context: ""` and
    # `content: ""` and from here with those keys absent, so a client reading `doc["content"]`
    # works against one endpoint and raises KeyError against the other.
    doc = _normalize_artifact_doc(doc)

    # Inject computed child-containment fields. Left on the loop: both are single index seeks on
    # `ix_e_src` (the first with `LIMIT 1`), which is cheaper than the thread hop that would
    # wrap them.
    root_id = doc.get("root_id") or doc.get("id") or artifact_id
    doc["child_count"] = db_count_children(store_db, root_id)
    doc["has_children"] = doc["child_count"] > 0

    # Lazy indexing: first genuine (authorized) access materializes a latent vertex.
    # No-op unless MANTLE_LAZY_INDEX is on and the vertex isn't already materialized —
    # but when it is not a no-op it indexes the artifact, so it goes off the loop whole.
    try:
        from mantle.services import workspace_service as _ws
        from mantle.entities.artifact import Artifact as _Artifact
        await offload_sync(
            _ws.materialize_on_access,
            store_db,
            artifact_id=doc.get("id") or artifact_id,
            collection_id=doc.get("collection_id"),
            tenant_id=auth.user_id,
            artifact=_Artifact.from_dict(doc),
        )
    except Exception:
        # Non-fatal and not silent. A materialization that fails leaves the artifact latent, and
        # nothing on any schedule looks for one, so a bare `pass` here would mean the vertex
        # never becomes searchable with nothing recorded anywhere.
        #
        # Swallowed on purpose: the read is the fact and indexing is the announcement of it, so a
        # failed announcement must not fail the read. Logged at WARNING so it is not also silent.
        logger.warning("lazy materialization failed for %s; it stays latent",
                       doc.get("id") or artifact_id, exc_info=True)

    #: The fixed key set, plus the two fields a read computes, so the same artifact comes back in
    #: the same shape from a `GET` as from a `POST`.
    body = _artifact_detail_body(doc)
    await offload_sync(_attach_allowed_actions, store_db, auth, [body])
    #: The version a `PATCH` names in `If-Match`, taken after any materialization above.
    _set_etag(response, await offload_sync(store.version_tag, store_db, doc.get("id") or artifact_id))
    #: The whole document. `_artifact_body` guarantees the declared keys are present and drops
    #: nothing else the document carries. Returning it rather than a key literal means this
    #: route carries no statically documented envelope, which is the trade an open document
    #: requires: it cannot be declared as a closed one without becoming one.
    return body


# ---------- POST /artifacts/{artifact_id}/warm — Warm-sweep (lazy indexing) ----------

@router.post("/{artifact_id}/warm",
    responses=_errors(401, 404, 500, ok=WarmResponse),
)
async def warm_collection_endpoint(
    artifact_id: Annotated[str, Path(description=_CONTAINER_PARAM)],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Warm-sweep guardrail: materialize every latent artifact in a collection so
    it is searchable up front, rather than waiting for each to be accessed. For
    corpora that must be searchable immediately.

    Requires `update` on the container rather than `read`. This is a write sweep: it materializes
    every latent member, enqueueing an index job for each, and the number of them is the
    container's size, chosen by the caller when they choose the container. Gating it on `read`
    would let a read grant buy an unbounded number of writes.

    Synchronous, and bounded rather than backgrounded. The sweep only enqueues — the indexing is
    already asynchronous — so what the request holds a worker for is one `is_materialized` read
    plus one enqueue per member, capped at `WARM_SWEEP_LIMIT`. A sweep that stops there reports
    `truncated: true`. Backgrounding the route itself would need a job handle this service does
    not have, and would trade a bounded wait for an unfinishable one.

    Re-running continues the sweep only once the enqueued work has been indexed. A member counts
    as materialized when its index job completes rather than when it is enqueued, so an immediate
    re-run examines the same members and reaches no further."""
    await offload_sync(check_access, auth, artifact_id, "update", store_db)
    from mantle.services import workspace_service as _ws
    # A sweep over every latent member — the longest-running WRITE in this router. Bounded
    # at `WARM_SWEEP_LIMIT`, and it reports `truncated` when it stops there.
    out = await offload_sync(_ws.warm_collection, store_db, artifact_id, tenant_id=auth.user_id)
    # Spelled out rather than `**out`. `test_response_envelopes_match_the_handlers` reads this
    # return statically to check the declared model against what is sent, and a spread is opaque
    # to it: a documented envelope nothing can check is worse than an undocumented one.
    return {
        "collection_id": artifact_id,
        "materialized": out["materialized"],
        "examined": out["examined"],
        "failed": out["failed"],
        "truncated": out["truncated"],
        "complete": out["complete"],
    }


# ── No GET /artifacts/{id}/embedding ──────────────────────────────────────────
# An observer does not offer "embed this" or "score this" as a service — serving
# raw vectors would hand out bge-m3 output (trained weights) with no text
# attached. Absent entirely rather than answering 404/501, the same standing
# ruling as `/coherence` and `/embed`: the no-models rule.



# ---------- GET /artifacts/{artifact_id}/children — List children ----------

@router.get(
    "/{artifact_id}/children",
    summary="List a container's members",
    description=(
        "Universal container model: any artifact may have children. Paginated — a collection "
        "has no bounded size, and the per-child membership enrichment below costs a query each. "
        "`total` is always `null` here. The authorized count is knowable only by authorizing "
        "every member, and each authorization is several queries, "
        "so reporting a number would make one page of an N-member collection cost N of them "
        "whatever `limit` said. Page with `has_more` rather than by arithmetic on `total`. "
        "Cost scales with how much of this container you may read rather than with its size: "
        "members are authorized a page at a time until the page is full. `has_more` means "
        "another member you may read exists, rather than merely that more members exist, so a "
        "page is short only when it is genuinely the last one. Both follow from the same rule: "
        "a short page would let you count, by arithmetic, the members you are not permitted to "
        "see. "
        "Order is the container's own child order — the ascending `order_key` on each "
        "membership edge, which is what `PATCH /artifacts/{artifact_id}/children/order` writes. "
        "It is stable across calls while nobody reorders. There is no `sort` parameter because "
        "the order is a property of the container rather than of the query. "
        "Page by `cursor`: each page of members returns `next_cursor`, and sending it back "
        "starts the next page right after the last member shown, so a page deep in a large "
        "container costs what the first one does. `offset` still works and costs every member "
        "before it."
    ),

    responses=_errors(401, 404, 500, ok=PageResponse),
)
async def list_children(
    artifact_id: Annotated[str, Path(description=_CONTAINER_PARAM)],
    request: Request,
    content_type: Optional[str] = Query(
        None,
        description="Filter the children by exact content_type (MIME). Omit to list "
                    "every child." + _FILTER_BEFORE_PAGE,
    ),
    workspace_id: Optional[str] = Query(
        None,
        description="Deprecated and ignored: there are no draft children to include. Accepted "
                    "so a client that still sends it gets the same listing.",
        deprecated=True,
    ),
    state: Literal["live", "archived"] = Query(
        "live",
        description="`live` (the default) lists the members a reader works with. `archived` lists "
                    "only the archived ones, homed here or linked in, so they can be found and "
                    "restored: default views and recall read past them.",
    ),
    limit: int = Query(100, ge=1, le=1000, description="Page size."),
    offset: int = Query(0, ge=0, description="How many children to skip."),
    cursor: Optional[str] = Query(
        None, max_length=2048,
        description="The `next_cursor` of the page before: the next page starts right after the "
                    "last member that page showed. Not with `offset` or `links`."),
    links: Optional[str] = Query(
        None, pattern=r"^(\*|[A-Za-z0-9_.:-]{1,64})$",
        description="Deprecated: use `GET /artifacts/{artifact_id}/links?direction=out`, which "
                    "returns the same items. List the artifact's typed links instead of its "
                    "members: `*` for every link, or a relationship's name (a name followed by "
                    "`.` matches its sub-names, so `step1` lists `step1.collection_id`). Each item "
                    "carries its `relationship`. Each linked artifact is shown only to a reader "
                    "who may read it.",
        deprecated=True),
    with_links: bool = Query(
        False,
        description="Give each item `links`: the typed links it holds, each `{relationship, id}` "
                    "with the id of the artifact at the other end. A link whose other end the "
                    "reader may not read is left out. One read for the page, so a client that "
                    "follows links across a collection lists it once."),
    store_db: Database = Depends(get_store_db),
    auth: AuthContext = Depends(get_auth),
):
    """List children of any artifact (universal container model).

    The cost and ordering statements a caller needs live in the decorator's `description=` rather
    than here, because an explicit `description=` overrides the docstring and this route sets
    one: text added here would reach no caller.

    Optional filters:

    - content_type: filter children by their content_type

    `workspace_id` is accepted and ignored.

    Each child is enriched with `committed_collection_ids` — the set of containers it currently
    appears in. It is a membership list: it says nothing about any row's state.
    """
    from mantle.core import bridge
    core = await offload_sync(bridge.core_session, auth, store_db, artifact_id)
    if core is not None:
        return await offload_sync(bridge.children, core, artifact_id, content_type=content_type,
                                  limit=limit, cursor=cursor, archived=state == "archived",
                                  links=links)
    await offload_sync(check_access, auth, artifact_id, "read", store_db)

    archived = state == "archived"
    members = not (isinstance(links, str) and links)  # called directly, an unset Query is its default
    after = None
    if isinstance(cursor, str) and cursor:
        if not members or offset:
            raise HTTPException(status_code=400,
                                detail="cursor pages members alone, and not with offset")
        after = _member_position(cursor)
    if not members:
        # The typed links, through the one path `GET /{artifact_id}/links?direction=out` takes.
        listed = await offload_sync(store.list_links, store_db, artifact_id, direction="out",
                                    relationship=links, include_archived=archived)
    else:
        # Members only (relationship == null is containment), walked lazily in order from the
        # cursor: the page fill below reads lineages only as far as the page needs, and their
        # bodies stay sealed until the page is known.
        listed = store.iter_collection_artifacts(store_db, artifact_id, include_archived=archived,
                                                 relationship=lambda r: not r, decrypt=False,
                                                 after=after, positions=True)
    # Archived, not trashed: an artifact in Trash is listed in its owner's Trash instead.
    children = ((c for c in listed if c.get("state") == "archived" and not c.get("trashed_by"))
                if archived else listed)

    # Optional content_type filter
    if isinstance(content_type, str) and content_type:
        children = (c for c in children if c.get("content_type") == content_type)

    # Every member is authorized separately: `_fill_readable_page` says why the page is filled.
    children, has_more = await _fill_readable_page(children, offset, limit, auth, store_db)
    next_cursor = None
    if members:
        # The position of the last member shown: the next page resumes right after it, so a
        # member the fill read past it (the one that proves `has_more`) is shown on that page.
        positions = [c.pop(store.WALK_POSITION, None) for c in children]
        if has_more and positions and positions[-1] is not None:
            next_cursor = _cursor_text("members", list(positions[-1]))
    # Bodies stay sealed until the page is known: only the rows shown are opened.
    await offload_sync(_decrypt_page, children)

    #: `total` is `null` here by design. The authorized count is only knowable by authorizing
    #: every member, which is the cost the per-page authorization above avoids, so reporting a
    #: number would put it straight back. It is passed inline at the `_page` call below so the
    #: value is visible where the promise is made.

    # Memberships (structural — pure edge traversal): a membership query per child on the page,
    # the keyed batch, offloaded whole.
    await offload_sync(_attach_memberships, store_db, auth, children)
    await offload_sync(_attach_allowed_actions, store_db, auth, children)
    if with_links is True:  # called directly, an unset Query is its default
        await offload_sync(_attach_out_links, store_db, auth, children)

    if not members:
        return _page(await offload_sync(_named, children), total=None, has_more=has_more)
    return _page(await offload_sync(_named, children), total=None, has_more=has_more,
                 next_cursor=next_cursor)


def _member_position(cursor: str):
    """The member walk position a `members` cursor names (`_cursor_key`), refused (400) when it is
    not one."""
    key = _cursor_key(cursor, "members")
    order, edge = key if len(key) == 2 else (None, None)
    try:
        if (order is not None and not isinstance(order, str)) or not isinstance(edge, str):
            raise ValueError
        bytes.fromhex(edge)
    except (ValueError, TypeError):
        raise HTTPException(status_code=400, detail="cursor is not one this route answered")
    return (order, edge)


# ---------- PATCH /artifacts/{artifact_id} — Update ----------

def _write_if_match(store_db: Database, artifact_id: str, header: Optional[str], fn, *args, **kw):
    """Run the update `fn` in one transaction with the `If-Match` check on `artifact_id`, and
    return `(entity, its ETag after the write)`. A tag that does not hold is 412; nothing is
    written. The 412 carries the current `ETag` and, as `detail.current`, the artifact at that
    version: the change that landed first is what the late editor sees before anything of theirs
    is applied.

    With a tag, the check and the update are one transaction, co-signed as one store call
    (`store.cosigned_write`): when what it changes moved while Origin was asked, the check and the
    update run again. Without one, each store call the update makes is its own."""
    def write():
        with store.if_match(store_db, artifact_id, header):
            out = fn(*args, **kw)
            return out, store.version_tag(store_db, getattr(out, "id", None) or artifact_id)

    try:
        return write() if header is None else store.cosigned_write(store_db, write)
    except store.VersionMismatch as e:
        detail: Dict[str, Any] = {"message": "The artifact changed since that version."}
        current = _find_artifact(store_db, artifact_id)
        if current:
            detail["current"] = _artifact_body(_normalize_artifact_doc(current))
        raise HTTPException(status_code=412, detail=detail,
                            headers={"ETag": e.current} if e.current else None) from None


def _set_etag(response: Optional[Response], tag: Optional[str]) -> None:
    if tag and response is not None:
        response.headers["ETag"] = tag


@router.patch(
    "/{artifact_id}",
    summary="Update an artifact",
    description=(
        "Partial update. Re-supply `vector` + `space_id` when the content the vector "
        "describes has changed — the vector arm reindexes with the rest of the write."
    ),

    responses=_errors(400, 401, 404, 412, 413, 500,
        ok=ArtifactResponse,
    ),
)
async def update_artifact(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    body: UpdateArtifactRequest,
    response: Response = None,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
    if_match: Annotated[Optional[str], Header(
        alias="If-Match",
        description="Write only if the artifact is still at this `ETag` (from a read or an "
                    "earlier update); 412 otherwise.")] = None,
):
    """Partially update an artifact or container.

    An artifact created without saying what its token is gets it on the first update that says
    so; that update answers the token once, under `issued` (`services.on_create`)."""
    #: Whose the new version is: the caller, or for a grant key the person who issued it. The key's
    #: own grants still decide whether it may update this artifact (`check_access` below).
    owner_id = auth.user_id or _key_issuer(auth, artifact_id)
    if not owner_id:
        raise HTTPException(status_code=401, detail="User identification required")

    if body.state is not None and job_reach_of(auth) is not None:
        # A timer writes what it runs; archiving or restoring is its owner's, never its own.
        raise HTTPException(status_code=403, detail="a timer's delegation does not archive or "
                            "restore")
    from mantle.services.dependencies import relay_write_allowed
    relay_write_allowed(auth, body.model_dump(exclude_none=True), artifact_id)
    from mantle.core import bridge
    core = await offload_sync(bridge.core_session, auth, store_db, artifact_id)
    if core is not None and body.state is None:
        return await offload_sync(bridge.update, core, artifact_id,
                                  body.model_dump(exclude_none=True), if_match)
    made = _generation_stated(body.generation)
    await offload_sync(check_access, auth, artifact_id, "update", store_db)

    doc = await offload_sync(_find_artifact, store_db, artifact_id)
    if not doc and body.state == _ArtifactStates.STATE_LIVE:
        # A restore (`live`, or its deprecated alias `committed`) names an archived artifact,
        # which `_find_artifact` does not return. The update below takes the un-archive branch.
        doc = await offload_sync(_find_archived_artifact, store_db, artifact_id)
    if not doc and body.state == _ArtifactStates.STATE_ARCHIVED and body.model_fields_set <= {"state"}:
        # Archiving is idempotent: a second archive of the same artifact (two copies of one card on
        # a screen, a double click) answers with the archived artifact rather than 404, which read
        # as a failure while the first request had already done the work. Any other change to an
        # archived artifact is still refused below; it must be restored first.
        archived = await offload_sync(_find_archived_artifact, store_db, artifact_id)
        if archived:
            again = _artifact_body(_normalize_artifact_doc(archived))
            await offload_sync(_attach_allowed_actions, store_db, auth, [again])
            return again
    if not doc:
        raise HTTPException(status_code=404, detail="Not found")

    # Strip immutable fields from context updates (schema-driven mutability)
    #: — the same ceiling as create. A PATCH can replace the whole body, so an
    #: unbounded update is the same gap by another verb.
    _refuse_oversize_inline(body.content, "PATCH /artifacts/{artifact_id}")

    context = _strip_immutable_context_fields(
        doc, _context_as_stored(body.context))
    # A blank title is saved as the content's first line, else the title it had.
    context = new_titles.title_on_save(context, body.content, doc)
    vector = _parse_supplied_vector(body.vector, body.space_id, body.passages, body.content)

    from mantle.services import on_create, workspace_service

    container_id = doc.get("collection_id")
    if not container_id:
        # Top-level artifact — no parent collection_id. NOT necessarily a container: every
        # artifact created without a `container_id` (a note, a transcript, a captured file)
        # goes through `create_container` WITH content, so `content`/`content_type` have to be
        # passed here too. Omitting them is what made a rewrite silently return 200 and change
        # nothing, which in turn forced writers to create a second artifact instead of a new
        # version of the same one.
        #
        # `state` is passed for the same reason: without it, archiving a top-level artifact
        # answers 200 and does nothing, leaving deletion as the only way to retire a superseded
        # copy — and deleting destroys the record it was retiring.
        with on_create.creating_as(auth), generation_writing(made):
            updated, tag = await offload_sync(
                _write_if_match, store_db, doc.get("id") or artifact_id, if_match,
                workspace_service.update_workspace,
                store_db,
                owner_id,
                artifact_id,
                name=body.name,
                description=body.description,
                # The client's context is merged over the stored server-owned facets, never
                # stored as sent (`mint_context.merge_caller_update`).
                caller_context=context,
                vector=vector,
                content=body.content,
                content_type=body.content_type,
                state=body.state,
            )
            issued = on_create.issued_tokens()
        _set_etag(response, tag)
        body = _artifact_body(updated.to_dict())
        if issued:
            body["issued"] = issued
        #: The whole document. `_artifact_body` guarantees the declared keys are present and drops
        #: nothing else the document carries. Returning it rather than a key literal means this
        #: route carries no statically documented envelope, which is the trade an open document
        #: requires: it cannot be declared as a closed one without becoming one.
        await offload_sync(_attach_allowed_actions, store_db, auth, [body])
        return body

    # `name` and `description` are passed here for the same reason the top-level branch above
    # passes them, and their absence was the same bug one branch over: a member update returned 200
    # and changed neither, while the identical call on a top-level artifact worked. Both are indexed
    # (`title` in the lexical arm IS `name`), so a renamed member also stayed findable only under
    # its old name.
    with on_create.creating_as(auth), generation_writing(made):
        updated, tag = await offload_sync(
            _write_if_match, store_db, doc.get("id") or artifact_id, if_match,
            workspace_service.update_artifact,
            store_db,
            owner_id,
            container_id,
            artifact_id,
            name=body.name,
            description=body.description,
            caller_context=context,
            content=body.content,
            state=body.state,
            content_type=body.content_type,
            vector=vector,
            auth=auth,
        )
        issued = on_create.issued_tokens()
    _set_etag(response, tag)
    #: Through `_artifact_body`, because a raw `to_dict` omits unset fields and this route
    #: declares `ok=`: without it the response shape would vary with the data while the spec
    #: promises the declared keys are always present.
    out = _artifact_body(updated.to_dict())
    if issued:
        out["issued"] = issued
    await offload_sync(_attach_allowed_actions, store_db, auth, [out])
    return out


# ---------- POST /artifacts/{artifact_id}/move-check ----------

@router.post(
    "/{artifact_id}/move-check",
    summary="Ask whether a workflow move would be allowed",
    description=(
        "Answers whether `PATCH /artifacts/{artifact_id}` setting the type's workflow field to "
        "`to` would be allowed, and the refusal it would answer when not, from the same guard code "
        "the write runs. Nothing is written and no event is sent. Asked with the same rights the "
        "write needs (update on the artifact)."
    ),
    responses=_errors(401, 403, 404, 500, ok=MoveCheckResponse),
)
async def move_check(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    body: MoveCheckRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    owner_id = auth.user_id or _key_issuer(auth, artifact_id)
    if not owner_id:
        raise HTTPException(status_code=401, detail="User identification required")
    await offload_sync(check_access, auth, artifact_id, "update", store_db)
    doc = await offload_sync(_find_artifact, store_db, artifact_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Not found")

    def ask() -> dict:
        import copy as _copy
        from mantle.services import mint_context, on_create, workflow
        target = store.get_artifact(store_db, doc.get("id") or artifact_id)
        if target is None:
            raise HTTPException(status_code=404, detail="Not found")
        if target.collection_id:
            # The write edits the lineage's current version in its collection; so does the ask.
            current = store.get_current_in_collection(store_db, target.collection_id,
                                                      target.root_id or target.id)
            target = current or target
        entity = _copy.deepcopy(target)
        if body.context is not None:
            context = _strip_immutable_context_fields(doc, _context_as_stored(body.context))
            entity.context = mint_context.merge_caller_update(target.context, context)
        if body.content is not None:
            entity.content = body.content
        with on_create.creating_as(auth):
            return workflow.ask_move(store_db, entity, body.to)

    verdict = await offload_sync(ask)
    return {"allowed": verdict["allowed"], "field": verdict["field"],
            "current": verdict["current"], "to": verdict["to"], "reason": verdict["reason"],
            "status": verdict["status"]}


# ---------- POST /artifacts/{artifact_id}/trash ----------

@router.post("/{artifact_id}/trash", status_code=status.HTTP_200_OK,
    summary="Move an artifact to Trash",
    description=(
        "Archive the artifact and put it in the caller's Trash, where it stays for "
        "`RETENTION_DAYS` (30) and is then deleted. Needs `delete`. An artifact that is already "
        "archived goes to Trash as it is, and its restore returns it archived. Restore it with "
        "`POST /{id}/untrash`."
    ),
    responses=_errors(401, 404, 409, 500, ok=ArtifactResponse),
)
async def trash_artifact(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    await offload_sync(check_access, auth, artifact_id, "delete", store_db)

    from mantle.services import trash, workspace_service
    doc = await offload_sync(_find_artifact, store_db, artifact_id)
    if doc:
        # Archived through the same path `PATCH {"state": "archived"}` takes, so the index and
        # the change feed move exactly as an archive does.
        container_id = doc.get("collection_id")
        if container_id:
            await offload_sync(workspace_service.update_artifact, store_db, auth.user_id,
                               container_id, artifact_id, state="archived", auth=auth,
                               verb="delete")
        else:
            await offload_sync(workspace_service.update_workspace, store_db, auth.user_id,
                               artifact_id, name=None, description=None, state="archived",
                               verb="delete")
    elif not await offload_sync(_find_archived_artifact, store_db, artifact_id):
        raise HTTPException(status_code=404, detail="Not found")

    marked = await offload_sync(trash.mark, store_db, auth.user_id, artifact_id,
                                was_archived=not doc)
    if marked is None:
        # The lineage has a newer live version than the one named: it was not archived.
        raise HTTPException(status_code=409, detail="A newer version of this artifact is live")
    body = _artifact_body(_normalize_artifact_doc(marked))
    body["trashed_time"] = marked.get("trashed_time")
    body["purge_after"] = trash.purge_after(marked.get("trashed_time"))
    return body


# ── a collection as a work queue (`services/work_queue`) ─────────────────────────────────────

class QueueLease(BaseModel):
    """A claim's lease: who holds it, since when, when it ends, and how often to renew it."""
    claimed_by: Optional[str] = None
    claimed_at: Optional[str] = None
    lease_ends: Optional[str] = None
    claimed_in: Optional[str] = None
    renew_every_s: Optional[float] = None


class QueueClaim(BaseModel):
    """The item claimed, as its claimer reads it, and its lease."""
    artifact: Dict[str, Any]
    lease: QueueLease


class QueueRenewal(BaseModel):
    """The item whose lease moved, and the lease as it now stands."""
    artifact_id: str
    lease: QueueLease


class QueueRelease(BaseModel):
    """The item, back on its queue."""
    artifact: Dict[str, Any]


class QueueSettle(BaseModel):
    """How the holder finishes its claim."""
    outcome: Literal["done", "failed"] = Field(
        description="done: the item is finished; failed: back on its queue for another try.")
    result: Optional[Any] = Field(default=None, description=(
        "done: the item's result, kept on it; failed: why, kept as its `last_error`."))
    retry_after_s: Optional[float] = Field(default=None, ge=0, description=(
        "failed only: seconds before the item may be claimed again; at once when none."))


class QueueSettled(BaseModel):
    """The item as settled."""
    artifact: Dict[str, Any]


#: The runtime a queue call names: each start of an agent's process names itself, so its claims are
#: its own and not those of another start on the same key (`work_queue.holder_of`).
_RUNTIME_HEADER = Header(default=None, alias="X-Agience-Runtime", description=(
    "The caller's runtime: letters, digits and ._:- (at most 80). A claim taken under it is "
    "renewed, released and settled only under it."))



@router.post("/{artifact_id}/claim", status_code=status.HTTP_200_OK,
    summary="Claim the next item of a collection's queue",
    description=(
        "Take the top pending item of the collection the caller may work (highest `priority`, "
        "then oldest) and hold it under a lease. Needs `update` on the collection; an item "
        "whose `operator` names a Role artifact needs a grant on the collection, allowing "
        "update, named for that Role. Answers the item and its lease, or 204 when there is "
        "none. Of concurrent claimers exactly one takes each item, on the node that holds the "
        "collection. Renew the lease with `POST /{id}/lease` before it ends; one that ends "
        "returns the item to the queue and announces `queue.lease_lapsed`."
    ),
    responses=_errors(401, 404, 500, ok=QueueClaim,
                      no_content="No item the caller may take is pending."),
)
async def claim_next(
    artifact_id: Annotated[str, Path(description=_CONTAINER_PARAM)],
    response: Response = None,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
    runtime: Optional[str] = _RUNTIME_HEADER,
):
    got = await queue_claim(store_db, auth, artifact_id, runtime)
    if got is None:
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    _set_etag(response, got["version"])
    return {"artifact": got["artifact"], "lease": got["lease"]}


async def _queue_version(store_db: Database, artifact: Dict[str, Any]) -> Optional[str]:
    """A queue item's version: the one a core item carries, else the current store's tag."""
    return artifact.get("version") or await offload_sync(store.version_tag, store_db, artifact.get("id"))


async def queue_claim(store_db: Database, auth: AuthContext, collection_id: str,
                      runtime: Optional[str] = None, item_id: Optional[str] = None,
                      where: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """The item the caller takes from the collection's queue (`item_id` alone, when named; else
    the top one whose context holds each field of `where`), its lease and its version; None when
    none is pending. The ops `POST /{id}/claim` and `POST /{id}/claim/{item_id}` and the
    `claim_next` and `claim_item` tools all call."""
    from mantle.services import work_queue
    if item_id is not None:
        got = await offload_sync(work_queue.claim_item, store_db, auth, collection_id, item_id,
                                 work_queue.runtime_of(runtime))
    else:
        got = await offload_sync(work_queue.claim, store_db, auth, collection_id,
                                 work_queue.runtime_of(runtime), where)
    if got is None:
        return None
    return {"artifact": got["artifact"], "lease": got["lease"],
            "version": await _queue_version(store_db, got["artifact"])}


@router.post("/{artifact_id}/claim/{item_id}", status_code=status.HTTP_200_OK,
    summary="Claim one named item of a collection's queue",
    description=(
        "Take this item of the collection's queue, the one the caller was shown, and hold it "
        "under a lease. Needs what `POST /{id}/claim` needs. 404 when the item is not a work "
        "item of the collection. 409 when it may not be taken now; the detail says why "
        "(`reason`): `claimed` names the holder and its lease, `not_pending`, `retry` or "
        "`role`. Of concurrent claimers of one item exactly one wins."
    ),
    responses=_errors(401, 404, 409, 500, ok=QueueClaim),
)
async def claim_item(
    artifact_id: Annotated[str, Path(description=_CONTAINER_PARAM)],
    item_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    response: Response = None,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
    runtime: Optional[str] = _RUNTIME_HEADER,
):
    got = await queue_claim(store_db, auth, artifact_id, runtime, item_id=item_id)
    _set_etag(response, got["version"])
    return {"artifact": got["artifact"], "lease": got["lease"]}


@router.post("/{artifact_id}/lease", status_code=status.HTTP_200_OK,
    summary="Renew the caller's lease on a claimed item",
    description=(
        "Move the lease the caller holds on this item forward. 409 when the caller does not "
        "hold it (it lapsed, or another claimer holds it). A renewal does not change the "
        "item's version and is not announced."
    ),
    responses=_errors(401, 404, 409, 500, ok=QueueRenewal),
)
async def renew_lease(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
    runtime: Optional[str] = _RUNTIME_HEADER,
):
    got = await queue_renew(store_db, auth, artifact_id, runtime)
    return {"artifact_id": got["artifact_id"], "lease": got["lease"]}


async def queue_renew(store_db: Database, auth: AuthContext, artifact_id: str,
                      runtime: Optional[str] = None) -> Dict[str, Any]:
    """The caller's lease on the item, moved forward: the op `POST /{id}/lease` and the
    `renew_lease` tool both call."""
    from mantle.services import work_queue
    got = await offload_sync(work_queue.renew, store_db, auth, artifact_id,
                             work_queue.runtime_of(runtime))
    return {"artifact_id": got["artifact_id"], "lease": got["lease"]}


@router.post("/{artifact_id}/release", status_code=status.HTTP_200_OK,
    summary="Give a claimed item back to its queue",
    description=(
        "Return the item the caller holds to `pending`, so the next claim may take it. 409 "
        "when the caller does not hold it."
    ),
    responses=_errors(401, 404, 409, 500, ok=QueueRelease),
)
async def release_claim(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    response: Response = None,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
    runtime: Optional[str] = _RUNTIME_HEADER,
):
    out = await queue_release(store_db, auth, artifact_id, runtime)
    _set_etag(response, out["version"])
    return {"artifact": out["artifact"]}


async def queue_release(store_db: Database, auth: AuthContext, artifact_id: str,
                        runtime: Optional[str] = None) -> Dict[str, Any]:
    """The item the caller held, back in its queue, and its version: the op `POST /{id}/release`
    and the `release_claim` tool both call."""
    from mantle.services import work_queue
    out = await offload_sync(work_queue.release, store_db, auth, artifact_id,
                             work_queue.runtime_of(runtime))
    return {"artifact": out["artifact"], "version": await _queue_version(store_db, out["artifact"])}


@router.post("/{artifact_id}/settle", status_code=status.HTTP_200_OK,
    summary="Finish a claimed item: done, or failed back to its queue",
    description=(
        "The holder finishes its claim, inside its lease. `done` marks the item done and keeps "
        "its `result`; `failed` returns it to `pending`, claimable again after `retry_after_s`, "
        "and keeps the `result` as its `last_error`. Both move the item's version and announce "
        "`artifact.updated`. 409 when the caller does not hold the claim, or its lease ran out."
    ),
    responses=_errors(400, 401, 404, 409, 500, ok=QueueSettled),
)
async def settle_claim(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    body: QueueSettle,
    response: Response = None,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
    runtime: Optional[str] = _RUNTIME_HEADER,
):
    out = await queue_settle(store_db, auth, artifact_id, body, runtime)
    _set_etag(response, out["version"])
    return {"artifact": out["artifact"]}


async def queue_settle(store_db: Database, auth: AuthContext, artifact_id: str,
                       body: QueueSettle, runtime: Optional[str] = None) -> Dict[str, Any]:
    """The item the caller held, settled, and its version: the op `POST /{id}/settle` and the
    `settle_claim` tool both call."""
    from mantle.services import work_queue
    out = await offload_sync(work_queue.settle, store_db, auth, artifact_id, body.outcome,
                             result=body.result, retry_after_s=body.retry_after_s,
                             runtime=work_queue.runtime_of(runtime))
    return {"artifact": out["artifact"], "version": await _queue_version(store_db, out["artifact"])}


class AdoptNumbersRequest(BaseModel):
    """Give the artifacts in a collection the numbers their titles already carry."""
    collection_id: str = Field(description="The collection whose artifacts are numbered.")
    pattern: str = Field(description="A regular expression with a group `n` (the number) and, "
                                     "optionally, a group `prefix` that must match the "
                                     "provider's.")
    field: str = Field(default="number", description="The field the rule sets.")
    strip: bool = Field(default=True, description="Remove the matched text from each title.")
    dry_run: bool = Field(default=True, description="List the changes and write nothing.")


class AdoptedNumber(BaseModel):
    """One artifact and the number it takes from its title."""
    id: str = Field(description="The artifact version that is updated.")
    root_id: str = Field(description="The artifact's root id.")
    number: int = Field(description="The number its title carries.")
    title: str = Field(description="Its title after the run.")
    key: Optional[str] = Field(default=None, description="Its key, when the rule sets one.")


class AdoptNumbersResult(BaseModel):
    """What an adopt run changes (or, on a dry run, would change)."""
    changes: List[AdoptedNumber] = Field(description="One entry per artifact that takes a number.")
    last: int = Field(description="The provider's `last` after the run.")
    dry_run: bool = Field(description="True when nothing was written.")


@router.post("/{artifact_id}/adopt", status_code=status.HTTP_200_OK,
    response_model=AdoptNumbersResult,
    summary="Adopt the numbers in a collection's titles",
    description=(
        "For an import into a collection numbered by this provider: each artifact whose ruled "
        "field is empty and whose title matches `pattern` takes the number in its title, and the "
        "provider's `last` becomes the highest. Two artifacts with one number refuse the whole "
        "run (409, listing them). `dry_run` (the default) returns the changes and writes nothing. "
        "Needs `update` on the provider and on the collection."
    ),
    responses=_errors(400, 401, 404, 409, 500),
)
async def adopt_numbers(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    body: AdoptNumbersRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    await offload_sync(check_access, auth, artifact_id, "update", store_db)
    await offload_sync(check_access, auth, body.collection_id, "update", store_db)
    from mantle.services import on_create
    return await offload_sync(lambda: on_create.adopt(
        store_db, artifact_id, body.collection_id, body.pattern, field=body.field,
        strip=body.strip, dry_run=body.dry_run))


@router.post("/{artifact_id}/untrash", status_code=status.HTTP_200_OK,
    summary="Restore an artifact from Trash",
    description=(
        "Undo a move to Trash: the artifact returns to the state it had before, live or "
        "archived, and leaves the Trash. Needs `update`. 409 when it is not in Trash."
    ),
    responses=_errors(401, 404, 409, 500, ok=ArtifactResponse),
)
async def untrash_artifact(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    await offload_sync(check_access, auth, artifact_id, "update", store_db)

    from mantle.services import trash, workspace_service
    head = await offload_sync(trash.head_of, store_db, artifact_id)
    if not head:
        raise HTTPException(status_code=404, detail="Not found")
    if not trash.is_trashed(head):
        raise HTTPException(status_code=409, detail="This artifact is not in Trash")
    if head.get("trashed_from") == "archived":
        restored = await offload_sync(trash.unmark, store_db, auth.user_id, artifact_id)
        return _artifact_body(_normalize_artifact_doc(restored))
    # It was live: the ordinary restore, which takes it out of Trash as it moves the index.
    container_id = head.get("collection_id")
    if container_id:
        await offload_sync(workspace_service.update_artifact, store_db, auth.user_id,
                           container_id, artifact_id, state="live", auth=auth)
    else:
        await offload_sync(workspace_service.update_workspace, store_db, auth.user_id,
                           artifact_id, name=None, description=None, state="live")
    return _artifact_body(_normalize_artifact_doc(await offload_sync(trash.head_of, store_db, artifact_id)))


# ---------- DELETE /artifacts/{artifact_id} ----------

@router.delete("/{artifact_id}", status_code=status.HTTP_200_OK,
    responses=_errors(401, 404, 500, ok=DeleteArtifactResponse),
)
async def delete_artifact(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    cascade: bool = Query(
        False,
        description=(
            "Destroy members instead of detaching them. Defaults to `false`, which evicts the "
            "members of a collection — they survive, detached. With `true`, a member reachable "
            "only through this collection is destroyed outright, while one also reachable "
            "through another collection is evicted from this one. `rmdir` refuses a non-empty "
            "directory by default; `rm -r` does not."
        ),
    ),
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Delete an artifact — destroying or detaching what it contains.

    The artifact is erased, not hidden: its current version and every earlier one, the content
    blob each held, its embeddings, its edges and its search-index entries
    (`services/artifact_erasure`). A blob another artifact still references is kept and counted
    in `kept.shared_blobs`. What stays is named in `remains` and holds no content.

    This route does not archive. `STATE_ARCHIVED` is set in exactly one place,
    `update_workspace`, so archiving an artifact is `PATCH {"state": "archived"}`.

    If this artifact is a collection (top-level or nested) with members, those members are
    DETACHED — evicted, not destroyed — unless ``cascade=true`` is passed, in which case a
    member reachable only through this collection is destroyed outright and one still reachable
    through another collection is evicted from this one only. Same rule either way: `rmdir`
    refuses a non-empty directory by default, `rm -r` does not.
    """
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")

    await offload_sync(check_access, auth, artifact_id, "delete", store_db)

    # An archived artifact can be deleted: deleting is how a user discards what they archived.
    # 2026-10-13, a tester: deleting an archived artifact answered 404 from every control, because
    # the lookup reads past archived rows the way the default listings do.
    doc = (await offload_sync(_find_artifact, store_db, artifact_id)
           or await offload_sync(_find_archived_artifact, store_db, artifact_id))
    if not doc:
        raise HTTPException(status_code=404, detail="Not found")

    from mantle.services import workspace_service

    container_id = doc.get("collection_id")
    if not container_id:
        # Top-level container artifact (workspace/collection) — no parent collection_id.
        # `delete_artifact` is keyed on the containing collection for both its S3 arm and
        # its index arm and refuses a blank one, so the top-level case takes the container
        # primitive instead: `delete_workspace` walks the members, drops each one's index
        # docs and edges, and then removes the container itself. Same split as PATCH.
        counts = await offload_sync(
            workspace_service.delete_workspace, store_db, auth.user_id, artifact_id,
            cascade=cascade, auth=auth,
        )
        detached, destroyed, refused, kept = _delete_counts(counts)
        return {"id": artifact_id, "deleted": True,
                "detached": detached, "destroyed": destroyed, "refused": refused,
                "kept": kept, "remains": list(_DELETE_REMAINS)}

    counts = await offload_sync(
        workspace_service.delete_artifact, store_db, auth.user_id, container_id, artifact_id,
        cascade=cascade, auth=auth,
    )
    detached, destroyed, refused, kept = _delete_counts(counts)
    return {"id": artifact_id, "deleted": True,
            "detached": detached, "destroyed": destroyed, "refused": refused,
            "kept": kept, "remains": list(_DELETE_REMAINS)}


@router.delete("/{artifact_id}/children/{child_id}", status_code=status.HTTP_200_OK,
    summary="Remove a member from a container",
    responses=_errors(401, 500, ok=RemoveItemResponse) | {
        # Overridden because this route's 404 also covers "not a member of this container", which
        # is an answer about the membership edge rather than about the artifact.
        404: {"description":
              "Either the container does not exist — or exists and you are not permitted to "
              "evict from it; those two are deliberately indistinguishable, so a stranger "
              "cannot enumerate ids. OR the artifact is simply NOT A MEMBER of this container, "
              "in which case nothing was detached and `detail` says so. A caller must not read "
              "this as \"the artifact is gone\"."},
    },
)
async def remove_child_from_container(
    #: `artifact_id` names the container here, by the surface's convention: the first path
    #: parameter carries one name everywhere, and `GET /artifacts/{artifact_id}/children` uses
    #: it the same way in the same position. The second segment is named for its role.
    artifact_id: Annotated[str, Path(description=_CONTAINER_PARAM)],
    child_id: Annotated[str, Path(description=_MEMBER_PARAM)],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Detach a member from a container without hard-deleting the root.

    Both ids are in the path, container first, so the request carries no body. HTTP gives a
    `DELETE` body no defined semantics and intermediaries are permitted to drop it, so naming the
    container in the body would put a required field on a carrier that may not arrive.

    Authorizes `evict` on the container rather than `delete` on the member for a secondary edge:
    detaching is a container operation and the member survives it. Detaching a member from the
    container it was created in removes its creation edge, which deletes it at Origin, so that asks
    `delete` on the member (or Admin on the container), as a cascade delete does. The check is the
    write's own (`workspace_service.remove_artifact_from_container`).
    """
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")

    from mantle.services import workspace_service

    artifact = await offload_sync(
        workspace_service.remove_artifact_from_container,
        store_db,
        auth.user_id,
        artifact_id,
        child_id,
        auth,
    )
    #: The RESPONSE still says `container_id`, because there the name describes the value rather
    #: than a path position, and a caller reading the body should not have to know the URL shape.
    return {"id": artifact.id, "removed": True, "container_id": artifact_id,
            "archived": getattr(artifact, "state", None) == _ArtifactStates.STATE_ARCHIVED}


@router.get(
    "/{artifact_id}/links",
    summary="List an artifact's links, both ways",
    description=(
        "The typed links at an artifact: `out` lists the links it holds, `in` the links that "
        "point at it, `both` (the default) the two. Each item is the artifact at the other end, "
        "with `relationship` (the link's name) and `direction` (`in` or `out`). Containment and "
        "`context` are not links and are not listed; archived and trashed ends are not listed. "
        "Results are filtered by read: an artifact you may not read is neither shown nor counted, "
        "so `total` is always `null` and the page is filled as `children` fills it; page with "
        "`has_more`. A link grants nothing: listing one gives no access to the artifact at its "
        "other end. Ordered by direction, then relationship, then id, so pages are stable."
    ),
    responses=_errors(401, 404, 500, ok=PageResponse),
)
async def list_links(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    direction: Literal["in", "out", "both"] = Query(
        "both", description="`out`: links this artifact holds. `in`: links that point at it. "
                            "`both`: the two."),
    relationship: Optional[str] = Query(
        None, pattern=r"^(\*|[A-Za-z0-9_.:-]{1,64})$",
        description="Only links with this name, or `*` (the default) for every link. A name "
                    "followed by `.` matches its sub-names, so `step1` lists `step1.collection_id`."),
    limit: int = Query(100, ge=1, le=1000, description="Page size."),
    offset: int = Query(0, ge=0, description="How many links to skip."),
    store_db: Database = Depends(get_store_db),
    auth: AuthContext = Depends(get_auth),
):
    await offload_sync(check_access, auth, artifact_id, "read", store_db)
    rows = await offload_sync(store.list_links, store_db, artifact_id, direction=direction,
                              relationship=relationship)
    items, has_more = await _fill_readable_page(rows, offset, limit, auth, store_db)
    # Bodies stay sealed until the page is known: only the rows shown are opened, as `children`
    # opens them, and each carries what the caller may do with it.
    await offload_sync(_decrypt_page, items)
    await offload_sync(_attach_memberships, store_db, auth, items)
    await offload_sync(_attach_allowed_actions, store_db, auth, items)
    return _page(await offload_sync(_named, items), total=None, has_more=has_more)


class LinksRemovedResponse(BaseModel):
    """How many of the artifact's links were removed."""
    id: str
    relationship: str
    removed: int


@router.delete("/{artifact_id}/links/{relationship}", status_code=status.HTTP_200_OK,
    summary="Remove an artifact's typed links",
    description=(
        "Removes the artifact's links named `relationship`, and those under it (`step1` removes "
        "`step1.collection_id`). Only links: no member is detached and nothing linked is archived, "
        "since a link is not a home. Needs `evict` on the artifact, as detaching a member does."
    ),
    responses=_errors(401, 404, ok=LinksRemovedResponse),
)
async def remove_links(
    artifact_id: Annotated[str, Path(description="The artifact the links hang from.")],
    relationship: Annotated[str, Path(pattern=r"^[A-Za-z0-9_.:-]{1,64}$",
                                      description="The links' relationship, or a prefix of their names.")],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    await offload_sync(check_access, auth, artifact_id, "evict", store_db)
    removed = await offload_sync(store.remove_links, store_db, artifact_id, relationship)
    return {"id": artifact_id, "relationship": relationship, "removed": removed}


# ---------- POST /artifacts/recall — Recall ----------

def _search_timed_out() -> HTTPException:
    """The answer to a search that ran past its time limit (`thread_lanes.SEARCH_LIMIT_S`): it stopped
    rather than hold the store for minutes, and a narrower query, or the same one later, may answer."""
    return HTTPException(
        status_code=503,
        detail="The search ran past its time limit. Narrow the query or try again shortly.",
        headers={"Retry-After": "30"},
    )


# `response_model` is declared per-branch rather than on the decorator: the two modes
# return different shapes, and a single declared model would coerce one into the other
# — silently dropping every candidate field. The ranked branch still builds an
# `ArtifactRecallResponse`, so it stays validated at construction; the candidates branch
# returns the accessor's `{candidates, model_id}` verbatim.
@router.post(
    "/recall",
    response_model=None,
    summary="Recall artifacts",
    description=(
        "The one retrieval surface. Ordered and hydrated by default; `candidates: true` returns "
        "the same narrowed candidate set instead, unordered and unhydrated, for an external "
        "flavor to rank within. Both modes share this handler so authorization AND narrowing "
        "resolve identically. `query_text` NARROWS — its terms select which artifacts carry "
        "them — and `vector` + `space_id` RANKS what survives, by cosine. Either alone is a "
        "complete request. Text with no vector returns the narrowed set ordered by how much of "
        "the query each hit matched, with `ordering: \"coverage\"` and an integer stem count as "
        "each `score`; a cosine also needs a provisioned AnchorSet, so a node without one "
        "answers the same way. `field:value` in `query_text` narrows the result before "
        "retrieval, for a known filterable field only — any other word searches as an ordinary "
        "term. A known field carrying an operator it cannot take is a 400 naming it."
    ),

    # Both 200 shapes are declared. A `Union` rather than one model, because the shape switches on
    # `candidates` and a caller picks between them before sending. Both are known: the ordered
    # branch constructs `ArtifactRecallResponse` itself, and every one of the accessor's three
    # returns is a `{candidates, model_id}` literal, which a test checks rather than assumes.
    responses=_errors(400, 401, 403, 500, 503,
                      ok=Union[ArtifactRecallResponse, RecallCandidatesResponse]),
)
async def recall_artifacts(
    body: ArtifactRecallRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
) -> Union[ArtifactRecallResponse, dict]:
    """Recall across accessible artifacts — the one retrieval surface.

    Query syntax: +term (AND), !term (exclude), ~term (semantic), ="phrase" (exact).

    ``field:value`` NARROWS the recall, and ``scope`` (container IDs) narrows it too — the
    first by artifact metadata, the second by container. A filter is resolved to a set of
    artifact ids and intersected with the light cone BEFORE retrieval, alongside the query's
    own terms, so ``total`` and pagination count filtered matches. It can only ever narrow:
    the predicate is shown docs of authorized artifacts only, so no filter can surface, or
    hint at, an artifact you could not already read.

    Filterable: ``id``, ``root_id``, ``collection_id``, ``content_type`` (alias ``type``),
    ``owner_id``, ``title``, ``description``, ``tags`` (alias ``tag``), ``created_at``,
    ``updated_at``. Operators: ``field:value`` (case-insensitive; ``a,b`` is any-of),
    ``field:="Exact Value"`` (case-sensitive, taken whole), ``!field:value`` (negated), and
    ``field:>value`` / ``field:<value`` on ``created_at`` / ``updated_at`` only. Filters
    conjoin. ``field:~value`` is not supported.

    ``word:value`` is a filter only when ``word`` is one of those fields. Any other word keeps
    its colon and searches as an ordinary term, so ``https://example.com``, ``meeting at 3:30``,
    ``C:/example`` and ``ratio 16:9`` are ordinary queries rather than 400s. The cost is
    deliberate and worth stating to a caller: a misspelled field is a search term, not an error
    — ``titel:foo`` searches for that text and finds nothing rather than naming ``titel``. Check
    the field list above when a ``field:value`` query comes back empty.

    A word that IS a field and cannot be honoured is still a 400 naming it, never a silent drop:
    an unsupported operator (``field:~value``, a range on an unordered field), and ``state:`` and
    ``content:`` specifically — ``state`` selects the index segment and is the ``state`` request
    field's job, ``content`` is encrypted at rest. A query of nothing but filters is a listing:
    the artifacts the caller can read that the filters name, newest first (``ordering:
    "recency"``, no score), as ``/artifacts/visible`` lists a type. ``candidates: true`` still
    refuses one, since a listing has nothing for a flavor to rank within. ``owner_id:me`` names
    the caller: it keeps what the caller made and leaves out what the platform seeded and others
    shared (``!owner_id:me`` keeps only those).

    Filter tokens do not reach the index. Retrieval sees the query's terms only, so
    ``budget type:pdf`` searches for ``budget`` and filters on the type, rather than
    scoring documents that happen to contain the word "type". ``applied_filters`` on the
    response lists what actually narrowed the result.

    Text narrows, a vector ranks. The query's terms decide which authorized artifacts come
    back — membership, read off the blind-token index — and ``vector`` + ``space_id`` decide
    what order they come back in, by cosine, cut where the ranking's own spectrum stops. They
    are answers to two different questions, so they compose rather than compete, and either
    alone is a complete request.

    No query syntax turns ranking on or off. ``~term`` selects which text is sent for
    embedding, and that is the whole of its effect. Ranking happens when a query vector exists
    and this node has a provisioned AnchorSet — a request fact and a node fact, neither of them
    spellable in the query string.

    A text query with no vector is not an error. It narrows to a real set, and the narrowing
    knows how much of the query each member of it matched — so the set comes back with the
    fullest matches first: ``ordering`` is ``"coverage"`` and each hit's ``score`` is the
    integer count of distinct query stems it carries, ties broken most-recently-updated first.
    A caller that cannot embed — a shell script, a webhook — searches this way and gets an
    answer. A single-term query is exactly recency order, since every hit matched the one term
    there was; the count says so, and does not pretend otherwise.

    That count is not a relevance score. Nothing weights it by term rarity, term frequency or
    field length; it is a count of which of your stems were found. Do not threshold on it and
    do not compare it between queries.

    A node with an ontology bound answers the same request with ``ordering: "reach"``. The
    coverage order is what it re-ranks, so nothing about narrowing or authorization changes; what
    changes is that the hits come back ordered by how far each one reaches toward what the query
    is about, and cut where that reach stops. It is the one text ordering that returns fewer hits
    than matched — ``total`` then counts what survived the cut — so a caller that needs every
    match rather than the answer should read ``ordering`` and page a coverage-ordered node, or
    ask for ``sort: "recency"``, which is honoured before any of this runs. Binding the ontology
    is the host's business and not the query's: no syntax reaches this arm, exactly as none
    reaches the cosine.

    A vector query with no AnchorSet is a 400, and it is the same 400 a foreign ``space_id``
    gets. Ranking answers only on a node with a provisioned AnchorSet; a node nobody has
    provisioned ranks in no space, so a supplied ``vector`` names a space that does not exist
    here and cannot be placed. Answering it anyway returned 200 over everything the caller can
    read, in an order nothing in the body distinguishes from the order a query carrying no
    vector at all comes back in. The message names both ways out: seed the set, or send the
    same recall without ``vector``.

    Refusing covers a hybrid text+vector recall as well, because this door already refuses one
    whose vector names a foreign space. What is NOT refused is a write: ``POST /artifacts``
    still accepts a writer's vector on an unseeded node, where it is provenance for data at
    rest. See README.md's "Semantic recall is inert until you seed an AnchorSet" for the
    operator step, and ``search/types.py`` on ``ordering``.

    Set ``candidates: true`` for the raw retrieval primitive — the SAME narrowed candidate set
    this mode returns, unordered and unhydrated, carrying ``artifact_id`` / ``collection_id`` /
    ``principal_id`` and no score of any kind — which is what an external recall flavor ranks
    within. Both modes resolve authorization and narrowing identically because they run the
    same handler up to the final call; that is the point of them sharing it. What the candidate
    mode declines to state is the ORDER, which is the flavor's to decide.
    """
    user_id = auth.user_id
    bearer_grant = auth.bearer_grant
    key_grants = auth.grants if auth.principal_type == "grant_key" else []

    if not user_id and not bearer_grant:
        raise HTTPException(status_code=401, detail="Missing authorization")

    # A query vector is a query. Text and vector are the two arms' inputs, so either
    # one alone is a complete request and both together is hybrid recall; what is
    # refused is neither, which asks for a ranking with nothing to rank on.
    query_vector = _parse_supplied_vector(body.vector, body.space_id)
    if not (body.query_text and body.query_text.strip()) and query_vector is None:
        raise HTTPException(
            status_code=400,
            detail="query_text or vector is required",
        )
    query_embedding = None
    if query_vector is not None:
        from mantle.api.vectors import VectorIngressError, project_to_anchor_space
        try:
            query_embedding = project_to_anchor_space(query_vector)
        except VectorIngressError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # Resolve explicit container scope when body.scope is provided.
    # A workspace IS a collection — no distinction needed.
    #
    # Scope precedence:
    # 1. Explicit body.scope — user chose specific containers to search.
    # 2. Grant-key principal — restrict to the resources the key actually carries.
    #    For a bundle that is every readable member, already narrowed by the bundle's
    #    ceiling at authentication, so this needs no bundle-awareness of its own.
    # 3. Bearer grant naming a single resource — restrict to it.
    # 4. None — accessor runs the full light-cone for the authenticated user.
    scope: Optional[List[str]] = None

    if body.scope:
        # No existence probe here, and no empty-to-None collapse. Filtering the caller's scope
        # through `_artifact_exists` and falling back to an unscoped search when that filter empties
        # the list carries two separate defects.
        #
        # The oracle. `_artifact_exists` is a raw store read with no authorization, and the
        # `or None` collapse made its answer observable: probe a real id and the contexts filter
        # to empty so recall returns 0 hits; probe an id that does not exist and the scope falls
        # away to None, so the SAME query runs unscoped over the caller's whole light cone and
        # returns its usual hits. Binary, deterministic, timing-free, over the entire id space —
        # against a system whose stated invariant is that denial and nonexistence are
        # indistinguishable.
        #
        # And it widens the request. Naming only containers you cannot read is a request to search
        # nothing, which `or None` turns into a request to search everything you hold.
        #
        # The probe buys no correctness either. `router_accessor` applies scope as
        # an intersection over the authorized contexts (`col in allowed`), so an id that does not
        # exist and an id you may not read both contribute nothing on their own — which is the
        # behaviour the probe was hand-computing, less safely, one layer up.
        scope = list(body.scope)
    elif key_grants:
        readable = [
            g.resource_id for g in key_grants
            if getattr(g, "can_read", False) and g.resource_id
        ]
        # A key that carries nothing readable must search nothing. Leaving scope None
        # would fall through to the unscoped light cone.
        if not readable:
            raise HTTPException(status_code=403, detail="Grant key cannot read any resource")
        scope = readable
    elif not user_id and bearer_grant and getattr(bearer_grant, "can_read", False):
        scope = [bearer_grant.resource_id] if bearer_grant.resource_id else None

    # Build and execute search query. Imported here, not at module scope, for the same reason
    # `SearchQuery` is: the router must not drag the search package in at import time.
    from mantle.search.field_filters import QueryFilterError
    from mantle.search.mantle.sse.router_accessor import FusedNeedsBoth
    from mantle.search.types import SearchQuery

    query = SearchQuery(
        query_text=body.query_text or "",
        query_embedding=query_embedding,
        query_space_id=query_vector.space_id if query_vector is not None else None,
        user_id=user_id or "",
        scope=scope,
        from_=body.from_,
        # Candidate retrieval is budget-bounded, not paginated — the caller ranks the
        # whole set, so a page-sized cap would silently truncate what it ranks within.
        size=body.candidate_budget if body.candidates else body.size,
        # A caller that names its size or page gets the top of the cosine order, that many; the
        # beacon cut decides the count only when the caller left it to the recall (B-9035).
        cut=_cut_of(body),
        sort=body.sort or "relevance",
        highlight=False if body.candidates else body.highlight,
    )

    # MANTLE-SSE is the canonical search backend. If SSE prerequisites (Oracle, S3,
    # the lattice) aren't satisfied, search returns 503 — there's no plaintext
    # fallback by design.
    from mantle.search.mantle.wiring import VALID_SEGMENTS, build_sse_search_accessor
    # `committed` and `draft` are deprecated aliases of `live`: both read the live segment, which
    # is the one every write indexes into. The light cone narrows a recall exactly as it narrows
    # the default, so an alias reaches nothing the default does not.
    segment = (body.state or "live").lower()
    if segment in ("committed", "draft"):
        segment = "live"
    if segment not in VALID_SEGMENTS:
        raise HTTPException(
            status_code=400,
            detail=f"state must be one of {', '.join(VALID_SEGMENTS)}",
        )
    # Wiring the accessor opens the lattice segment and the key oracle — synchronous, and on
    # the first request of a process it is the whole cost of the call.
    try:
        accessor = await offload_search(build_sse_search_accessor, store_db, segment=segment)
    except SearchTimedOut:
        raise _search_timed_out()
    if accessor is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Encrypted search is not available — Oracle, S3, or the lattice "
                "prerequisite missing. Check platform/key_manager + "
                "content_service initialization."
            ),
        )

    # Raw candidate set: the retrieval primitive, returned unranked and unhydrated for
    # a flavor to rank within. Everything above this line — authorization included —
    # has already run, which is the reason it shares this handler.
    if body.candidates:
        try:
            # THE blocking call of this handler: lattice reads, key derivation and decryption,
            # none of it awaitable. Offloaded whole — the accessor owns its own transactions.
            return await offload_search(
                accessor.candidates,
                query, candidate_budget=body.candidate_budget, include_vectors=False,
            )
        except SearchTimedOut:
            raise _search_timed_out()
        except ValueError as e:
            # `candidates` rejects an empty parse as malformed rather than as a search
            # that matched nothing. That is a 400, not a 500. `QueryFilterError` is a
            # `ValueError` and lands here for the same reason: an unusable filter is a
            # request the caller can fix.
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            logger.error("Artifact candidate retrieval error: %s", e, exc_info=True)
            raise HTTPException(status_code=500, detail="Recall failed")

    try:
        result = await offload_search(accessor.search, query)
    except SearchTimedOut:
        raise _search_timed_out()
    except FusedNeedsBoth as e:
        raise HTTPException(status_code=400, detail=str(e))
    except QueryFilterError as e:
        # A filter naming a field this node refuses, or an operator it does not support. Caught BEFORE the blanket 500 below and ahead of
        # it in the except chain: a caller who wrote `state:archived` needs to be told to send the
        # `state` request field, and a 500 would read as "the server broke" for a fixable
        # request. A MISTYPED field (`typ:pdf`) does not arrive here at all — it is not a field,
        # so it is a search term, which is the trade that keeps `https://…` searchable. It is also
        # what stops the old bug — a filter that could not be honoured is now impossible to
        # ignore, on this path as on the candidates one.
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error("Artifact recall error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Recall failed")

    artifacts = None
    if body.artifacts:
        #: One version per root, at the first hit that names the root. The documents are the
        #: ones the recall already read and opened for its hits; nothing reads them again.
        picked: dict = {}
        for hit in result.hits:
            picked.setdefault(hit.root_id or hit.doc_id, hit)
        artifacts = await offload_sync(_authorized_hit_docs, store_db, auth,
                                       list(picked.values()))
        await offload_sync(_attach_memberships, store_db, auth, artifacts)

    links = None
    if body.with_links:
        held = [{"id": hit.doc_id, "root_id": hit.root_id} for hit in result.hits]
        await offload_sync(_attach_out_links, store_db, auth, held + list(artifacts or []))
        links = [h["links"] for h in held]

    return ArtifactRecallResponse(
        hits=[
            RecallHitResponse(
                id=hit.doc_id,
                score=hit.score,
                root_id=hit.root_id,
                version_id=hit.version_id,
                collection_id=hit.collection_id,
                title=hit.title or UNTITLED,
                description=hit.description or None,
                # Where this hit matched, not a blind prefix and not the document's
                # densest spans regardless of the question — see `beacon.density`.
                # Length is never capped: it is exactly as long as
                # `entroptics_context.lock.top_break` found signal for. Passing the query's stems is
                # what makes two different questions about one artifact return two
                # different excerpts; without them every question got the same bytes.
                content=dense_excerpt(hit.content or "") or None,
                tags=hit.tags or None,
                # The same spans that built `content` above, individually, so a client
                # that wants to render them separately (rather than as one reassembled
                # string) can. `hit.highlights` from the backend stays None — the arms
                # report WHICH artifacts carry the terms, not where; this is the answer
                # to "where", computed once here from the text already hydrated.
                highlights=(
                    {"content": dense_windows(hit.content or "")} if hit.content else None
                ),
                created_by=getattr(hit, "created_by", None),
                modified_time=getattr(hit, "modified_time", None),
                **(getattr(hit, "reference", None) or {}),
                rank_lexical=getattr(hit, "rank_lexical", None),
                rank_vector=getattr(hit, "rank_vector", None),
                matched=(getattr(hit, "metadata", None) or {}).get("matched"),
                passage=(getattr(hit, "metadata", None) or {}).get("passage"),
                links=links[i] if links is not None else None,
            )
            for i, hit in enumerate(result.hits)
        ],
        total=result.total,
        query_text=query.query_text,
        parsed_query=str(result.parsed_query),
        applied_filters=list(result.applied_filters),
        corrections=result.corrections,
        ordering=result.ordering,
        **{"from": body.from_},
        size=body.size,
        artifacts=artifacts,
    )


# ── No /activate ───────────────────────────────────────────────────────────────
# Accepting a caller-supplied `embedding` + `model_id` and echoing the raw carrier
# vector back would be an embed/score service. Absent entirely rather than answering
# 501/503, the same standing ruling as `/coherence` and `/embed`: the no-models rule.
#
# What that rule refuses is producing vectors, not receiving them. A vector a caller
# already holds reaches the semantic arm through the two ingress points that exist —
# `vector` + `space_id` on the write, and the same pair on `/recall` — and Mantle
# stores, compares and ranks it without ever having a model. See `api/vectors.py`.




# =============================================================================
# Specialized Request Models (defined early so static-path endpoints can use them)
# =============================================================================

class UploadInitiateRequest(CountsUnknownFields):
    """Initiate an S3 upload for an artifact."""
    filename: str
    content_type: str
    size: int = Field(
        ...,
        ge=0,
        le=_MAX_CONTENT_BYTES,
        description="Size of the content to be uploaded, in bytes. The ceiling is the "
                    "cipher's: this node encrypts a body whole and AES-GCM accepts at "
                    "most 2**31 - 1 bytes per message.",
    )
    before_id: Optional[str] = Field(
        None,
        description=(
            "Place the artifact just before this member of the container. Omitted, or not a "
            "member, places it at the end. Mantle computes the order key."
        ),
    )
    #: Object only, which is the canonical form. `create` and `update` also accept a deprecated
    #: JSON string; this route does not. The string survives on those two routes because 39 call
    #: sites across 31 files in 7 repos still send `json.dumps(...)`, and it retires when they
    #: move.
    context: Optional[Dict[str, Any]] = Field(
        None,
        description=(
            "Caller metadata about this artifact, as an object. Unlike `POST /artifacts` and "
            "`PATCH /artifacts/{artifact_id}`, this route does not accept a JSON string: the "
            "string form is deprecated, so sending one here is a 422 rather than a quietly "
            "accepted legacy shape."
        ),
    )


class UploadPart(BaseModel):
    """One completed part of a multipart upload.

    The shape is the object store's: the `{PartNumber, ETag}` pair it hands back per part, and
    completion fails without both.

    Extra keys are allowed. Providers return more than these two, and refusing the rest would
    make a caller strip fields it was handed — a validation that creates work rather than
    preventing a mistake."""

    model_config = ConfigDict(extra="allow")

    PartNumber: int = Field(ge=1, description="1-based index of this part.")
    ETag: str = Field(description="The entity tag the store returned for this part.")


class UploadStatusRequest(CountsUnknownFields):
    """Update upload progress/completion."""
    status: Optional[str] = Field(
        None,
        description="`uploading` and `failed` record state only; `complete` finalises the "
                    "write, reads the object's true size and content type back from "
                    "storage, and mirrors it to durable storage. Defaults to `uploading`. "
                    "Any other value is refused with 400.",
    )
    progress: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description=(
            "How far the upload has got, as a fraction between 0 and 1 — `0.5` is half."
            " Bounded at the route. The service clamps with `max(0.0, min(1.0, progress))`, so"
            " a caller working in percent would send `50` and record `1.0`: a"
            " completed-looking upload on its first progress report, with no error. A `422`"
            " naming the range is the answer a clamp cannot give."
        ),
    )
    parts: Optional[List[UploadPart]] = Field(
        None,
        description=(
            "Completed multipart parts, required to finalise a multipart upload. Each part is"
            " the `{PartNumber, ETag}` pair the object store returned when that part was"
            " written. Completing a multipart upload needs the full part list."
        ),
    )
    context_patch: Optional[Dict[str, Any]] = Field(
        None,
        description=(
            "Top-level keys to merge into the artifact's context. A shallow merge: each key"
            " replaces its whole value, so a nested object is overwritten rather than merged"
            " into. Not part of the upload's own state, which is `status`, `progress` and"
            " `parts`. A key the store owns — the mint's record, the rung, the content address,"
            " the upload bookkeeping — is refused with `422` naming it, rather than dropped: a"
            " patch names its keys one by one, so one naming a store-owned key is a mistake the"
            " caller can fix. The refusal is the ordinary request-validation `422`, located at"
            " `body.context_patch`. The keys you set are written both at the top level and as"
            " `caller`, like every write of your keys."
        ),
    )

    @field_validator("context_patch")
    @classmethod
    def _no_store_owned_keys(cls, v):
        # Refused in the model, so the answer is FastAPI's declared validation-error shape.
        if v:
            from mantle.services.mint_context import SERVER_OWNED_KEYS
            owned = sorted(k for k in v if k in SERVER_OWNED_KEYS)
            if owned:
                raise ValueError("context_patch cannot set keys the store owns: %s"
                                 % ", ".join(owned))
        return v


class ReorderRequest(CountsUnknownFields):
    """Reorder a container's children: send `ordered_ids` (the whole sequence), or `move_ids`
    with `before_id` (move those members, in that order, just before `before_id`, or last when it
    is omitted). Exactly one of `ordered_ids` and `move_ids`."""
    ordered_ids: Optional[List[str]] = None
    move_ids: Optional[List[str]] = Field(default=None, min_length=1, max_length=_MAX_PAGE)
    before_id: Optional[str] = None
    order_version: Optional[int] = None

    @model_validator(mode="after")
    def _one_shape(self):
        if (self.ordered_ids is None) == (self.move_ids is None):
            raise ValueError("send either ordered_ids or move_ids")
        if self.ordered_ids is not None and self.before_id is not None:
            raise ValueError("before_id goes with move_ids")
        return self


class BatchFetchRequest(CountsUnknownFields):
    """Batch fetch artifacts by IDs."""
    artifact_ids: List[str] = Field(
        ...,
        min_length=1,
        max_length=_MAX_PAGE,
        description="The artifacts to fetch. Each id costs two store operations, so the list is "
                    "bounded. Ids you cannot read, and ids that do not exist, are both skipped: "
                    "the response carries only what was returnable, so asking for 50 may yield 48 "
                    "with no indication of which two. The two cases are indistinguishable because "
                    "reporting them separately would make this endpoint an existence oracle for "
                    "artifacts you cannot see. Match the response back by `id`.",
    )
    include_archived: bool = Field(
        False,
        description="Also return archived artifacts, for a caller showing them on purpose (an "
                    "archived view, or a recall of the `archived` segment). Off, an archived id is "
                    "skipped like any other the caller cannot get.",
    )


# =============================================================================
# Batch Operations (static path — registered before /{id} sub-paths)
# =============================================================================

# ---------- POST /artifacts/batch ----------

async def _fill_readable_page(rows: Iterable, offset: int, limit: int, auth: AuthContext,
                              store_db: Database) -> Tuple[list, bool]:
    """The page of `rows` the reader may read, from `offset`, and whether another readable row
    exists. One copy, for `children` and `/links`.

    `rows` may be a lazy walk (`store.iter_collection_artifacts`): it is advanced off the event
    loop, a page at a time, and no further than the page needs.

    Hidden rows are neither shown nor counted, so the route answers `total: null`."""
    # Every member is authorized separately: reading a container is not reading its members.
    #
    # `check_access` above answers for `artifact_id` — the container — and nothing else. But the
    # member walk returns each member's WHOLE document, and the decrypt the route runs on the page
    # (`store.decrypt_listed`) succeeds for anyone
    # holding the collection, because `content_key_scope` keys a member by its COLLECTION
    # (`doc_boundary.py:111-113`) while the read gate is per artifact. Without this filter the
    # route hands back plaintext for members whose own gate refuses the same caller one call later:
    #
    #   * a member carrying an explicit `deny{read}` naming the caller — never consulted here;
    #   * a member linked in by `_link_source_artifact` with `origin=False, propagate=[]`, so no
    #     grant reaches it at all, which is exactly what that edge shape is FOR.
    #
    # So this is the same per-id authorization `_fetch_authorized_docs` performs for the batch
    # route, and for the same stated reason: silent skip, never a 403, so the endpoint reports
    # "not in this container, for you" rather than becoming an existence oracle over the members.
    #
    # The authorization runs on the page rather than on the whole container. `check_access` is
    # several queries per decision, so authorizing every member first costs a 10,000-child
    # container 10,000 of them to return 100 rows. Here the cost is
    # proportional to how densely readable the container is for this caller. The worst case is a
    # caller who may read almost nothing: that walks the members and returns empty.
    #
    # The page is filled, not sliced, and the loop is the security property rather than an
    # optimisation. Authorizing a single slice returns a short page whose shortfall counts the
    # members the caller may not read, and a caller can sum that page by page into an existence
    # oracle over the members. Filling means a short page only ever means a genuinely last one.
    # `tests/test_children_authorize_every_member.py` pins this against the sliced version.
    #
    # Filled to `limit + 1` readable rows rather than `limit`, so `has_more` means "another
    # member you may read exists" rather than "more members exist". Stopping at `limit` leaks the
    # same way: with two members, one readable, and `limit=1` it answers `has_more: true` and then
    # serves an empty page, the shortfall counting the member the caller may not see.
    #
    # What keeps the remaining disclosure bounded is `total: null`. Page length is the only signal
    # and it is bounded by `limit` rather than by the container, so a caller learns at most "some
    # of these 100 were not yours", never "you cannot see 9,900 things".
    #
    # Each chunk is only as long as the page still needs. A full first chunk leaves one row to
    # find, and authorizing another `limit` rows to find it costs, under threshold custody, an
    # Origin round trip for each.
    rows = iter(rows)
    await offload_sync(_take, rows, offset)
    page: list = []
    while len(page) <= limit:
        chunk = await offload_sync(_take, rows, limit + 1 - len(page))
        if not chunk:
            break
        page.extend(await offload_sync(_readable_members, chunk, auth, store_db))
    return page[:limit], len(page) > limit


def _take(rows: Iterator, n: int) -> list:
    """The next `n` rows off `rows`. Sync, so a lazy walk's store reads run off the loop. A member
    walk (`store.MemberWalk`) is asked for exactly `n`, so it reads no lineage past them."""
    take = getattr(rows, "take", None)
    return take(n) if callable(take) else list(itertools.islice(rows, n))


def _decrypt_page(rows: list) -> None:
    """Open the bodies of the members on the page, and only those (`store.decrypt_listed`).

    Inside one ``oracle.one_read()`` scope, as `_hydrate_batch` opens its bodies: each body asks
    the oracle for its collection key, and each ask authorizes the caller against their grants.
    Without the scope every row re-read every grant the caller holds, so one page by an account
    with many grants held the interactive lane for minutes and every list queued behind it."""
    from mantle.search.mantle.oracle import one_read

    with one_read():
        for row in rows:
            store.decrypt_listed(row)


def _readable_members(children: list, auth: AuthContext, store_db: Database) -> list:
    """Keep only the members *auth* may read. One sync pass, handed across whole.

    Module level rather than nested inside the handler on purpose: `check_access` is several
    queries plus an audit write, so it must never run on the event loop, and
    `tests/test_auth_dependencies.py` walks the routers' ASTs to enforce that. A helper defined
    inside the `async def` reads as a call on the loop whether or not it is offloaded — this is
    the plain `def` that guard describes as the correct shape.

    Silent skip, never a 403 — same contract as `_fetch_authorized_docs`: "not in this container,
    for you" and "not in this container" are one answer, so the route cannot be used to test
    whether a member id exists.

    One read per node rather than per member. Every member's origin chain passes through the
    same container and the same ancestors, so `read_memo` holds each node's document and inbound
    edges for the length of this call; the caller's grants are the resolver's, read once.

    The memo holds rows and never the verdict: deny-first, the flag test and the walk order still
    run per artifact, so a member carrying its own deny is refused under a container the caller
    may read.
    """
    from mantle.services.authority_ledger import prefetch_allows

    # Under threshold custody each member's read asks Origin; one batch question first answers
    # the whole chunk, and `check_access` below still decides each member.
    prefetch_allows([c.get("root_id") or c.get("id") for c in children], "read")
    keep = []
    read_memo: dict = {}
    # The page's documents and first edges in a few batched reads, not two per member.
    prefetch_access(auth, [c.get("id") for c in children], store_db, read_memo=read_memo)
    for child in children:
        child_id = child.get("id")
        if not child_id:
            continue
        try:
            check_access(auth, child_id, "read", store_db, read_memo=read_memo)
        except HTTPException:
            continue
        keep.append(child)
    return keep


def _attach_memberships(store_db: Database, auth: AuthContext, docs: list) -> None:
    """Give each document its memberships (`attach_memberships`) and `containers`: the id and name
    of every container holding it that *auth* may read, so a client shows where an artifact is
    without naming containers itself.

    A container the reader may not read is left out of `containers`, so its name never leaves
    Mantle; its id stays in `container_ids`, which a membership change writes against. One grant
    memo for the call, as in :func:`_readable_members`.
    """
    from mantle.services.collection_service import attach_memberships
    attach_memberships(store_db, docs)
    ids = list(dict.fromkeys(str(c) for d in docs for c in d.get("container_ids") or []))
    memo: dict = {}
    readable = [i for i in ids if _visible(auth, i, store_db, memo)]
    held = _hydrate_batch(store_db, readable) if readable else {}
    names = {str(i): _title_of(d) or d.get("name") or "" for i, d in held.items() if d}
    for doc in docs:
        doc["containers"] = [{"id": str(c), "name": names[str(c)]}
                             for c in doc.get("container_ids") or [] if str(c) in names]


def _attach_out_links(store_db: Database, auth: AuthContext, docs: list) -> None:
    """Give each document `links`: the typed links it holds (`out_links_many`), each
    `{relationship, id}`. An other end on the page is already read; any other is checked for read,
    one grant memo for the call, and left out when refused, so a link never names what its reader
    may not read."""
    key = {id(d): str(d.get("root_id") or d.get("id")) for d in docs}
    held = store.out_links_many(store_db, key.values())
    shown = set(key.values())
    memo: dict = {}
    seen: dict = {}
    for doc in docs:
        items = []
        for name, dst in held.get(key[id(doc)]) or []:
            if dst not in shown and dst not in seen:
                seen[dst] = _visible(auth, dst, store_db, memo)
            if dst in shown or seen[dst]:
                items.append({"relationship": name, "id": dst})
        doc["links"] = items


def _fetch_authorized_docs(store_db: Database, auth: AuthContext, artifact_ids: List[str],
                           include_archived: bool = False) -> list:
    """Keep the ids the caller may read, then load them, in the caller's order.

    Access is decided first, through the check a page of members uses (:func:`_readable_members`),
    so an id the caller may not read is never opened. The readable ids are then loaded together
    (:func:`_hydrate_batch`), so the store reads stay flat as the list grows. Each id is still
    authorized on its own: the route takes caller-supplied ids and is not an existence oracle,
    and a refused id and a missing one are both skipped, silently.

    Ids are deduplicated with first-seen order kept: the response is a page whose `total` counts
    artifacts, not mentions. With `include_archived`, a readable id that resolves to no live
    version is looked up among the archived ones.
    """
    ids = list(dict.fromkeys(artifact_ids))
    readable = [c["id"] for c in _readable_members([{"id": a} for a in ids], auth, store_db)]
    docs = _hydrate_batch(store_db, readable) if readable else {}
    results: list = []
    for aid in readable:
        doc = docs.get(aid)
        if doc is None and include_archived:
            raw = _find_archived_artifact(store_db, aid)
            doc = _normalize_artifact_doc(raw) if raw else None
        if doc:
            results.append(doc)
    return results


def _authorized_hit_docs(store_db: Database, auth: AuthContext, hits: list) -> list:
    """The documents recall hydration already read for *hits*, kept only where *auth* may read.

    Each hit carries the document the recall read and opened for it (`SearchHit.document`), so this
    reads no artifact and decrypts nothing. A hit with no document is left out. Authorization is
    the same per-id `check_access` that `_fetch_authorized_docs` runs, with the same silent skip:
    the hit's document seeds the request's ``read_memo`` under its version id, which is the row
    `check_access` reads for that id, and `prefetch_access` reads the edges each walk starts from
    in one batch.
    """
    docs: Dict[str, dict] = {}
    for hit in hits:
        doc = getattr(hit, "document", None)
        if doc:
            docs.setdefault(str(hit.version_id or hit.doc_id), doc)
    if not docs:
        return []
    read_memo: dict = {"doc": dict(docs)}         # one request: the caller's grants and cone once
    prefetch_access(auth, list(docs), store_db, read_memo=read_memo)
    results: list = []
    for vid, doc in docs.items():
        try:
            check_access(auth, vid, "read", store_db, read_memo=read_memo)
        except HTTPException:
            continue
        results.append(_normalize_artifact_doc(doc, strict=False, decrypt=False))
    return results


class MembershipRequest(BaseModel):
    """Which artifacts, and the containers to put them in or take them out of."""
    model_config = ConfigDict(extra="forbid")
    artifact_ids: List[str] = Field(..., min_length=1, description="The artifacts (version or root ids).")
    add: List[str] = Field(default_factory=list, description="Containers each artifact joins; one it is already in is left as it is.")
    remove: List[str] = Field(default_factory=list, description="Containers each artifact leaves; one it is not in is left as it is.")
    held: Optional[List[str]] = Field(None, description=(
        "The containers the artifacts end in, as a picker shows them: each joins every one listed "
        "and leaves every container holding all of them that is not listed. A container holding "
        "only some of them stays as it is unless it is listed or in `cleared`."))
    cleared: List[str] = Field(default_factory=list, description=(
        "With `held`: containers holding some of the artifacts that every one of them leaves."))


class MembershipItem(BaseModel):
    id: str
    root_id: str
    container_ids: List[str] = Field(default_factory=list)
    containers: List[Dict[str, Any]] = Field(default_factory=list)
    committed_collection_ids: List[str] = Field(default_factory=list)


class MembershipFailure(BaseModel):
    artifact_id: str
    container_id: str
    detail: str


class MembershipResponse(BaseModel):
    """Where the artifacts are after the change: `all` holds every one of them, `some` holds at
    least one and not all. `archived` lists the artifacts a removal archived (nothing else held
    them); `failed` lists each change refused, and every other change was made."""
    items: List[MembershipItem]
    all: List[str]
    some: List[str]
    archived: List[str] = Field(default_factory=list)
    failed: List[MembershipFailure] = Field(default_factory=list)


def _held_by(docs: list) -> Tuple[List[str], List[str]]:
    """The containers holding every document, and those holding some but not all."""
    sets = [set(map(str, d.get("container_ids") or [])) for d in docs]
    every = set.intersection(*sets) if sets else set()
    anyone = set().union(*sets) if sets else set()
    return sorted(every), sorted(anyone - every)


@router.post("/memberships",
    summary="Read or change where artifacts are held",
    responses=_errors(401, 500, ok=MembershipResponse),
)
async def change_memberships(
    body: MembershipRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Put the artifacts in each `add` container and take them out of each `remove` container,
    then answer where they are held. `held` (with `cleared`) states the end result instead, as a
    picker does. With none of these, it only answers.

    Each change is checked as its own call would be: adding links the artifact as
    `POST /artifacts` with `source_artifact_id` does, removing detaches it as
    `DELETE /artifacts/{container}/children/{member}` does. A refused change is listed in
    `failed` and the rest go ahead. An artifact the caller may not read is left out."""
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    from mantle.services import workspace_service

    async def read() -> list:
        docs = await offload_sync(_fetch_authorized_docs, store_db, auth, body.artifact_ids)
        await offload_sync(_attach_memberships, store_db, auth, docs)
        return docs

    docs = await read()
    add, remove = list(map(str, body.add)), list(map(str, body.remove))
    if body.held is not None:
        held = list(map(str, body.held))
        every, some = _held_by(docs)
        stay = set(held) | (set(some) - set(map(str, body.cleared)))
        add += held
        remove += [c for c in every + some if c not in stay]
    failed: List[Dict[str, str]] = []
    archived: List[str] = []
    for container_id in dict.fromkeys(add):
        for doc in docs:
            if container_id in map(str, doc.get("container_ids") or []):
                continue
            try:
                await _default_create_artifact(
                    CreateArtifactRequest(container_id=container_id, source_artifact_id=str(doc["id"])),
                    auth, store_db)
            except HTTPException as exc:
                failed.append({"artifact_id": str(doc["id"]), "container_id": container_id,
                               "detail": str(exc.detail)})
    for container_id in dict.fromkeys(remove):
        for doc in docs:
            if container_id not in map(str, doc.get("container_ids") or []):
                continue
            root_id = str(doc.get("root_id") or doc["id"])
            try:
                left = await offload_sync(workspace_service.remove_artifact_from_container,
                                          store_db, auth.user_id, container_id, root_id, auth)
            except HTTPException as exc:
                failed.append({"artifact_id": str(doc["id"]), "container_id": container_id,
                               "detail": str(exc.detail)})
                continue
            if getattr(left, "state", None) == _ArtifactStates.STATE_ARCHIVED:
                archived.append(str(doc["id"]))
    if add or remove:
        docs = await read()
    every, some = _held_by(docs)
    return {
        "items": [{"id": str(d["id"]), "root_id": str(d.get("root_id") or d["id"]), "container_ids": [str(c) for c in d.get("container_ids") or []],
                   "containers": d.get("containers") or [],
                   "committed_collection_ids": [str(c) for c in d.get("committed_collection_ids") or []]}
                  for d in docs],
        "all": every, "some": some, "archived": archived, "failed": failed,
    }


@router.post("/batch",
    responses=_errors(401, 404, 500, ok=PageResponse),
)
async def batch_fetch_artifacts(
    body: BatchFetchRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Batch fetch artifacts by IDs across all containers."""
    if not auth.user_id and not auth.bearer_grant:
        raise HTTPException(status_code=401, detail="Missing authorization")

    results = await offload_sync(_fetch_authorized_docs, store_db, auth, body.artifact_ids,
                                 body.include_archived)
    # The same memberships the children listing carries. Search results are hydrated here, and
    # without them a card opened from search said it was in no collection (2026-10-17, staging).
    await offload_sync(_attach_memberships, store_db, auth, results)
    #: `artifacts` retired for the one shape. A batch fetch is not paged — it answers exactly
    #: the ids asked for — so `has_more` is False by construction rather than by measurement.
    return _page(await offload_sync(_named, results), total=len(results), has_more=False)


# =============================================================================
# Upload Endpoints
# =============================================================================

# ---------- POST /artifacts/{artifact_id}/upload-initiate ----------

@router.post("/{artifact_id}/upload-initiate",
    responses=_errors(401, 404, 500, ok=UploadInitiateResponse),
)
async def upload_initiate(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    body: UploadInitiateRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Initiate an S3 upload for an artifact.

    The artifact_id here is the *container* (workspace) the upload belongs to.
    Delegates to workspace_service.initiate_upload_and_create_artifact.
    """
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")

    await offload_sync(check_access, auth, artifact_id, "create", store_db)

    from mantle.services.workspace_service import initiate_upload_and_create_artifact

    try:
        # Artifact create plus an object-store handshake, in one transaction each.
        out, artifact = await offload_sync(
            initiate_upload_and_create_artifact,
            db=store_db,
            user_id=auth.user_id,
            workspace_id=artifact_id,
            filename=body.filename,
            content_type=body.content_type,
            size=body.size,
            before_id=body.before_id,
            # A dict, as the service merges it into the upload's own context, with the
            # server-owned keys removed: this is a client's context like any other door's.
            context=_mc_client_part(body.context) or None,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Upload initiate failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Upload initiation failed")

    #: Named keys rather than `{**out}`, so the shape is declared here rather than being whatever
    #: the service returned. The literal is also what lets
    #: `test_response_envelopes_match_the_handlers` check the declared model: it reads
    #: `return {...}` literals and refuses an envelope it cannot see.
    return {
        "upload_id": out.get("upload_id"),
        "mode": out.get("mode"),
        "url": out.get("url"),
        "method": out.get("method"),
        "key": out.get("key"),
        "artifact": artifact.to_dict() if artifact is not None else None,
    }


# ---------- PATCH /artifacts/{artifact_id}/upload-status ----------

@router.patch("/{artifact_id}/upload-status",
    responses=_errors(400, 401, 404, 500,
        ok=ArtifactResponse,
    ),
)
async def upload_status(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    body: UploadStatusRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Update upload progress or mark complete/failed."""
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")

    await offload_sync(check_access, auth, artifact_id, "update", store_db)

    doc = await offload_sync(_find_artifact, store_db, artifact_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Not found")

    workspace_id = doc.get("collection_id")
    if not workspace_id:
        # A top-level container artifact has no parent collection, and an upload is always
        # created INSIDE one (`POST /artifacts/{container_id}/upload`), so this artifact is
        # not an upload and there is no progress to advance. The caller named the wrong
        # artifact — a 400, not a server fault.
        raise HTTPException(
            status_code=400,
            detail="Not an upload artifact — a top-level artifact has no upload in progress",
        )

    from mantle.services.workspace_service import update_upload_status as svc_update_upload

    try:
        result = await offload_sync(
            svc_update_upload,
            db=store_db,
            user_id=auth.user_id,
            workspace_id=workspace_id,
            upload_id=artifact_id,
            # Not `or "uploading"`: an omitted status leaves the status alone.
            status_value=body.status,
            progress=body.progress,
            parts=body.parts,
            # Store-owned keys are refused by the request model
            # (`UploadStatusRequest._no_store_owned_keys`).
            context_patch=body.context_patch,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Upload status update failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Upload status update failed")

    #: Through `_artifact_body`, because a raw `to_dict` omits unset fields and this route
    #: declares `ok=`: without it the response shape would vary with the data while the spec
    #: promises the declared keys are always present.
    return _artifact_body(result.to_dict() if hasattr(result, "to_dict") else result)
# There is no presigned multipart-part route on this surface. Presigned parts upload straight to
# the object store, bypassing Mantle, which cannot envelope-encrypt them on that path.
#
# Chunked upload that Mantle can encrypt is the proxied `PUT /artifacts/{id}/content`, reached
# through `upload-initiate`, which returns that URL.

# ---------- GET /artifacts/{artifact_id}/content-url ----------

@router.get("/{artifact_id}/content-url",
    #: An explicit summary, because FastAPI's auto-generated one is the route name and tells a
    #: caller nothing. It leads with the only fact this endpoint carries that a caller could not
    #: construct for itself: whether there are bytes at all.
    summary="Whether this artifact has content, and the path that serves it",
    responses=_errors(401, 404, 500, ok=ContentUrlResponse),
)
async def content_url(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Where this artifact's bytes can be fetched from — a path on THIS node, not a signed URL.

    Nothing here is signed and nothing here is an absolute URL: the value returned is the
    caller's own `GET /artifacts/{id}/content` path.

    Signing is not possible on this design. Object storage holds ciphertext only, so a presigned
    link would hand out bytes no client can read — the decrypt happens on the byte path inside
    this node, which is why the download is proxied rather than redirected.

    The one fact this endpoint carries that a caller could not construct for itself is whether
    content exists at all, reported as `200` versus `404`."""
    await offload_sync(check_access, auth, artifact_id, "read", store_db)

    doc = await offload_sync(_find_artifact, store_db, artifact_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Not found")

    context_raw = doc.get("context")
    ctx: Dict[str, Any] = {}
    if context_raw:
        try:
            ctx = json.loads(context_raw) if isinstance(context_raw, str) else context_raw
        except (json.JSONDecodeError, TypeError):
            # A malformed context is a defect in the data rather than an absence of content, so
            # it is logged. Treating it as silently empty makes this route answer as though the
            # artifact has no content, which is a plausible wrong answer.
            #
            # Non-fatal: refusing would take a working route down over a field it does not need.
            logger.warning("artifact %s has a context that is not JSON; treating it as empty",
                           artifact_id, exc_info=True)

    # The same existence test `GET /content` uses: `content_key` or `content_cas_ref`. The value
    # this route returns is the path to that route, so a pointer that refused on a condition its
    # target does not use would be a broken pointer rather than a stricter one — it would answer
    # "no content" for every artifact whose bytes are in the local CAS without a `content_key`.
    # A `source_uri` passes too: `GET /content` answers it with the reference.
    content_key, cas_ref = content_address(doc, ctx)
    if not content_key and not cas_ref and not ctx.get("source_uri"):
        raise HTTPException(status_code=404, detail="No downloadable content for this artifact")

    # S3 is invisible to callers and holds only ciphertext, so no presigned S3 URL
    # is handed out (a direct S3 fetch would return undecryptable ciphertext).
    # Point callers at Mantle's proxied content endpoint, which decrypts on its byte path.
    return {"url": f"/artifacts/{artifact_id}/content"}


@router.get("/{artifact_id}/content",
    response_class=Response,
    responses=_errors(
        401, 404, 500,
        binary="The artifact's stored bytes, decrypted. The `Content-Type` header carries the "
               "artifact's own media type; `application/octet-stream` is the published floor, "
               "not what every response will say. An artifact that holds its content by reference "
               "(no stored bytes, a `source_uri` in its context) answers with the reference instead: "
               "an `application/vnd.agience.content-reference+json` document naming `source_uri`, "
               "and `source_sha256` and `content_locator` when it has them. It is never a redirect. "
               "With `check_source=true` this node fetches the source once and adds "
               "`reference_state`: `ok` (its bytes hash to `source_sha256`), `changed`, "
               "`unreachable` (with `reference_detail`), or `unverified` (no `source_sha256`).",
    ) | {
        304: {"description": "Your `If-None-Match` matches the stored `content_sha256`, so the "
                             "bytes are unchanged and none are sent. The `ETag` header is "
                             "returned again."},
        #: This route raises three semantically different 404s, so it overrides the generic
        #: description to name all three. The third is a statement about this node rather than
        #: about the artifact, which is why it is named rather than collapsed into the others.
        #:
        #: The third is a 404 and not a 503: `ContentStoreUnavailable` here means no object store
        #: is configured to look in, which is a standing property of the node rather than a
        #: transient outage, and `503` would invite a retry that cannot succeed.
        #:
        #: Case (1) must keep the words "not permitted" and "indistinguishable".
        #: `test_the_404_description_states_that_denial_and_absence_are_the_same` requires both in
        #: every 404 description on this surface, because a client that reads 404 as "gone" will
        #: delete its local copy of something it merely lost access to.
        404: {"description":
              "One of three, told apart by `detail`. "
              "(1) The artifact does not exist — or exists and you are not permitted to read it. "
              "Those two are "
              "deliberately indistinguishable, so a stranger cannot enumerate ids. "
              "(2) The artifact exists and has no downloadable body; an artifact whose body was "
              "sent as the inline `content` field carries it on `GET /artifacts/{id}` instead. "
              "(3) The artifact has a body but THIS NODE holds no copy and has no object store "
              "configured to look in. That is a topology answer rather than a not-found: the "
              "bytes may exist elsewhere, and `detail` says where to look. Retrying here will "
              "not help."},
    },
)
async def get_artifact_content(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    request: Request,
    disposition: Literal["attachment", "inline"] = Query(
        "attachment",
        description=(
            "How a browser should treat the body when the artifact carries a filename."
            " `attachment` downloads it; `inline` renders it in place. Ignored when there"
            " is no filename, because `Content-Disposition` is only sent with one."
        ),
    ),
    check_source: Annotated[bool, Query(
        description=(
            "For an artifact held by reference: fetch the source once and report whether its"
            " bytes still hash to `source_sha256`, as `reference_state`. The check changes"
            " nothing the artifact holds. Ignored for an artifact with stored bytes."
        ),
    )] = False,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Proxied content download — Mantle streams the artifact's stored bytes,
    **decrypting on the byte path**. The object store never yields plaintext and is
    invisible to callers (no presigned S3 URL). Requires read access.

    Local CAS first, object store behind it — the one tiered path, so this finds what a write on
    a node with no object store stored, and still pulls through and sha256-verifies against the
    mirror on a node that has one."""
    await offload_sync(check_access, auth, artifact_id, "read", store_db)
    doc = await offload_sync(_find_artifact, store_db, artifact_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Not found")

    ctx: Dict[str, Any] = {}
    craw = doc.get("context")
    if craw:
        try:
            ctx = json.loads(craw) if isinstance(craw, str) else craw
        except (json.JSONDecodeError, TypeError):
            # A malformed context is a defect in the data rather than an absence of content, so
            # it is logged. Treating it as silently empty makes this route answer as though the
            # artifact has no content, which is a plausible wrong answer.
            #
            # Non-fatal: refusing would take a working route down over a field it does not need.
            logger.warning("artifact %s has a context that is not JSON; treating it as empty",
                           artifact_id, exc_info=True)
            ctx = {}
    # The object-store key, and the local address of the same bytes, recorded by the PUT below; a
    # credential has neither (`content_address`). Validated, never trusted: `is_cas_ref` is the
    # shape gate and `get_bytes_decrypted` demands an envelope this route's own writes carry, so a
    # context edited to name another object yields an error, not bytes.
    content_key, cas_ref = content_address(doc, ctx)
    if not content_key and not cas_ref:
        if ctx.get("source_uri"):
            # Content held by reference: this node stores no bytes, so the answer is the
            # reference, as a document of its own type. Never a redirect: the address is the
            # writer's, and a 303 from here would send each reader to it as though it were this
            # artifact's own download. The reader decides whether to follow it, with its own
            # access at the source, and checks what it fetches against `source_sha256`; or asks
            # this node to check with `check_source`, which only reads (`content_reference`).
            from fastapi.responses import JSONResponse
            if check_source:
                from mantle.services import content_reference
                reference = await offload_sync(content_reference.check, ctx)
            else:
                reference = {k: ctx[k] for k in ("source_uri", "source_sha256", "content_locator")
                             if ctx.get(k)}
            return JSONResponse(reference, media_type=CONTENT_REFERENCE_TYPE)
        raise HTTPException(status_code=404, detail="No downloadable content for this artifact")

    # Conditional GET, keyed on the `content_sha256` the PUT side already stores to make an
    # identical re-upload a no-op.
    #
    # Checked before the tier read, so a matching ETag skips the decrypt entirely — the most
    # obviously blocking call in this router. Answering 304 after paying for it would save only
    # the transfer.
    #
    # Checked after authorization, never before: a 304 is an answer about the bytes, so handing
    # one to a caller who may not read them would make `If-None-Match` a content oracle.
    etag = None
    sha = ctx.get("content_sha256")
    if sha:
        etag = '"%s"' % sha
        inm = request.headers.get("if-none-match") or ""
        # A list is legal, and `*` means "any current representation".
        seen = [t.strip() for t in inm.split(",") if t.strip()]
        if "*" in seen or etag in seen or sha in [t.strip('"') for t in seen]:
            from fastapi import Response as _Resp
            return _Resp(status_code=304, headers={"ETag": etag})

    owner_id = doc.get("created_by")
    from mantle.db.doc_boundary import content_key_scope as _content_key_scope
    from mantle.services.content_service import ContentStoreUnavailable, get_bytes_decrypted
    from fastapi import Response
    try:
        # Tier read plus decryption of the whole blob: the most obviously blocking
        # call in the router, and the one whose duration scales with the artifact's size.
        data = await offload_sync(
            get_bytes_decrypted, content_key, owner_id,
            cas_ref=cas_ref, collection_id=_content_key_scope(doc),
        )
    except ContentStoreUnavailable as exc:
        # Not a server fault and not a lost object: this node holds no copy and has no object
        # store to look in. 404 is the accurate answer, and it names where the bytes may still be.
        logger.info("content download unavailable for %s: %s", artifact_id, exc)
        raise HTTPException(
            status_code=404,
            detail="No downloadable content on this node for this artifact. Its bytes are not in "
                   "the local content tier and no object store is configured to look in; an "
                   "artifact whose body was sent as the inline `content` field carries it on "
                   "GET /artifacts/{id} instead.")
    except Exception as exc:
        logger.error("content download failed for %s: %s", artifact_id, exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to read content")

    # The stored `Content-Type` is the caller's own string, trusted verbatim on upload and echoed
    # back as this response's media type. This is a general artifact store, so an allowlist would
    # refuse legitimate uploads to guard against a rendering decision that is the server's to
    # make. The type is neutralised at serve time instead.
    #
    # `nosniff`, set globally in `main.py`, does not cover this: it stops a browser guessing a
    # type, and the exposure here is a type openly declared `text/html`. `sandbox` gives the
    # response a unique origin with scripting off, so stored markup cannot run against a viewer's
    # session on this node, while images and PDFs still render. It applies to every response,
    # because an artifact with no filename is sent with no `Content-Disposition` and a browser
    # renders it inline regardless of the `disposition` parameter.
    headers = {"Content-Security-Policy": "sandbox"}
    if etag:
        headers["ETag"] = etag
    fn = ctx.get("filename")
    if fn:
        # `attachment` is the default, because a download is the safe assumption for a store
        # holding arbitrary uploaded bytes. `inline` lets a viewer render an image or a PDF in
        # place without re-hosting the bytes.
        headers["Content-Disposition"] = _content_disposition(disposition, str(fn))
    return Response(content=data, media_type=ctx.get("content_type") or "application/octet-stream", headers=headers)


def _refuse_oversize(declared, artifact_id: str) -> None:
    """Refuse a body already known to exceed the ceiling, before reading it.

    Reads `Content-Length`, so the verdict costs nothing: without this the refusal arrives as an
    `OverflowError` inside the encrypt, after a declared 4 GB upload has been accepted, buffered
    whole and hashed.

    It catches a declared size only. A chunked upload sends no `Content-Length`, and its body is
    still buffered whole before the second check can look at it; avoiding that needs a streaming
    byte path. What this removes is the encrypt, and the wait, when the caller says up front.
    """
    try:
        n = int(declared)
    except (TypeError, ValueError):
        return
    limit = max_content_bytes()
    if n > limit:
        logger.info("refusing declared %s-byte upload for %s before reading it (limit %s)",
                    n, artifact_id, limit)
        #: The message names which ceiling was hit. An operator ceiling and the cipher bound are
        #: different facts and a caller acts on them differently: the first means "ask this
        #: node's operator", the second means "split the upload".
        raise HTTPException(
            status_code=413,
            detail=("Declared body of %d bytes exceeds this node's configured limit of %d "
                    "(MANTLE_MAX_CONTENT_BYTES). Refused before reading it." % (n, limit))
            if limit < _MAX_CONTENT_BYTES else
            ("Declared body of %d bytes exceeds what this node can encrypt in one envelope "
             "(AES-GCM accepts at most 2**31 - 1). Refused before reading it; split the upload "
             "across artifacts." % n))


@router.put("/{artifact_id}/content",
    # The body is declared here rather than inferred. The handler reads `await request.body`,
    # which FastAPI cannot see, so without this the operation publishes no requestBody and a
    # generated client has no method to upload with. Spelled through `openapi_extra` because
    # there is no model to hang it on: the body is raw bytes, and inventing one would put a
    # parse in front of a byte path that must not have one.
    openapi_extra={
        "requestBody": {
            "required": True,
            "description": (
                "The raw bytes to store — sent as the body, not as a form field or a"
                " JSON string. Mantle encrypts them on the byte path before storing,"
                " and records the request's `Content-Type` as the artifact's content type."
            ),
            "content": {"application/octet-stream":
                        {"schema": {"type": "string", "format": "binary"}}},
        }
    },
    responses=_errors(400, 401, 404, 413, 500, ok=PutContentResponse),
)
async def put_artifact_content(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    request: Request,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Proxied content upload — Mantle receives the bytes and **encrypts them on the
    byte path** before storing them (no presigned S3 PUT; storage never receives plaintext).
    Requires update access. This is the target of `upload-initiate`. A credential takes no bytes:
    its secret is sent as its `content` on PATCH, which seals it to its personas.

    **Local first, mirror second.** The bytes land in this node's own encrypted CAS — the same
    `TieredContentStore` the ingest path writes and `shard/content_tier.py` drains — and then, on a
    node that has one, in the object store as well. A node with no object store is a complete
    configuration: the write succeeds, nothing warns, and nothing queues waiting for a mirror that
    does not exist.

    **A mirror this node has and cannot reach is the middle case, and it is recorded.** The
    response is unchanged — the bytes are local, verified and readable, and the request has
    genuinely succeeded — but the mirror leg is still owed, and without a durable note of that the
    content stays reachable here and nowhere else, forever. `_record_mirror_pending` puts that note
    on the store's own work pool. A permanent refusal (the store answered, and said no) is logged
    rather than queued: a retry of a byte-identical request gets a byte-identical answer.

    **Idempotent by content address.** A re-upload of identical bytes is decided against
    `sha256(body)`, so it re-encrypts nothing, writes nothing and creates no duplicate.
    """
    await offload_sync(check_access, auth, artifact_id, "update", store_db)
    doc = await offload_sync(_find_artifact, store_db, artifact_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Not found")
    if is_credential(doc):
        raise HTTPException(status_code=400, detail="A credential takes no bytes: send its secret "
                                                    "as its content on PATCH /artifacts/{id}.")

    ctx: Dict[str, Any] = {}
    craw = doc.get("context")
    if craw:
        try:
            ctx = json.loads(craw) if isinstance(craw, str) else craw
        except (json.JSONDecodeError, TypeError):
            # A malformed context is a defect in the data rather than an absence of content, so
            # it is logged. Treating it as silently empty makes this route answer as though the
            # artifact has no content, which is a plausible wrong answer.
            #
            # Non-fatal: refusing would take a working route down over a field it does not need.
            logger.warning("artifact %s has a context that is not JSON; treating it as empty",
                           artifact_id, exc_info=True)
            ctx = {}
    content_key = ctx.get("content_key") or f"artifacts/{artifact_id}.content"
    owner_id = doc.get("created_by")
    collection_id = doc.get("collection_id")
    ctype = request.headers.get("content-type") or ctx.get("content_type") or "application/octet-stream"

    # The cheap refusal first: if the caller declared a length this node cannot encrypt, say so
    # before buffering it.
    _refuse_oversize(request.headers.get("content-length"), artifact_id)
    body = await request.body()
    # And again on what actually arrived — a chunked upload declares nothing, so this is the
    # only check it gets. Still before the hash and the encrypt, both proportional to size.
    if len(body) > max_content_bytes():
        _refuse_oversize(len(body), artifact_id)
    from mantle.services import content_service
    from mantle.services.content_service import ContentStoreUnavailable, put_bytes_encrypted

    # Content-addressed no-op. The decision is over the CONTENT, not a timestamp or an etag, so
    # re-uploading the same bytes cannot produce a second object — and it is made before the
    # envelope, because a fresh nonce would make identical plaintext look like new content.
    digest = hashlib.sha256(body).hexdigest()
    prior_ref = ctx.get("content_cas_ref")
    if (ctx.get("content_sha256") == digest
            and content_service.is_cas_ref(prior_ref)
            and await offload_sync(content_service.local_content_has, prior_ref)):
        # A dedup wrote nothing, so no mirror leg was created and none can be owed. An upload
        # its earlier copy left open is finished now.
        await _finish_upload(store_db, auth, artifact_id, doc, ctx)
        return {"stored": True, "size": len(body), "content_key": content_key,
                "content_ref": prior_ref, "deduplicated": True,
                "mirror_pending": False}

    try:
        # Encrypt-then-store, both proportional to the upload's size.
        #
        # `on_mirror_deferred` fires only in the middle case — a mirror this node HAS and could
        # not reach — and records the work still owed. It runs inside the same worker thread as
        # the write, so the store call it makes is a whole synchronous operation on one thread,
        # which is the rule `offload_sync` exists to keep.
        # The deferred-mirror case reaches the caller as `mirror_pending`, not just the server
        # log. The write does not fail, because the bytes are durable on this node, but
        # "durable on one node" and "replicated" are different answers and a caller that cares
        # about off-node durability needs to be told which one it got.
        deferred = {"pending": False}

        def _on_mirror_deferred(cas_ref, exc):
            deferred["pending"] = True
            _record_mirror_pending(store_db, artifact_id, content_key, cas_ref, exc,
                                   owner_id=owner_id)

        ref = await offload_sync(put_bytes_encrypted, content_key, body, ctype, owner_id,
                                 collection_id=collection_id,
                                 on_mirror_deferred=_on_mirror_deferred)
    except OverflowError as exc:
        # The cipher's own bound, surfaced rather than replaced by a tuned one: AES-GCM refuses a
        # plaintext of 2**31 bytes or more, and every tier here takes the whole body in memory, so
        # this is the size at which the write stops being possible rather than merely large.
        logger.info("content upload for %s exceeds the cipher's size bound: %s", artifact_id, exc)
        raise HTTPException(
            status_code=413,
            detail=f"Content too large to encrypt in one envelope ({len(body)} bytes). AES-GCM "
                   f"accepts at most 2**31 - 1 bytes per message and this route encrypts the "
                   f"body whole; split the upload across artifacts.")
    except ContentStoreUnavailable as exc:
        # Both tiers absent. Naming the remedy: a node reaches this only when it has neither a keys
        # directory (so no content key and no local CAS) nor object-store credentials, which is a
        # provisioning fault and not a transient one.
        logger.error("content upload for %s has nowhere to land: %s", artifact_id, exc)
        raise HTTPException(
            status_code=500,
            detail="Failed to store content: this node has neither a local content tier nor an "
                   "object store. Provision the keys directory (KEYS_DIR — `mantle-init-keys`) so "
                   "the local encrypted CAS can open, or configure the object store. The body can "
                   "also be sent as the `content` field on POST or PATCH /artifacts, which stores "
                   "it encrypted inside the artifact itself.")
    except Exception as exc:
        logger.error("content upload failed for %s: %s", artifact_id, exc, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Failed to store content. The server log carries the underlying error.")

    # Record where the bytes went. Without this the write is unfindable: the object store is
    # addressed by `content_key`, the local CAS by the content's own address, and only the
    # artifact knows both. `content_sha256` is what makes the next identical upload a no-op.
    #
    # `content_key` is recorded even when it is derived here rather than read from the context.
    # It is the object store's whole address, so an upload that did not write it back left the
    # download route reading `ctx["content_key"] is None` — a 404 on content that was stored.
    await offload_sync(_record_content_ref, store_db, doc, content_key, ref, digest, ctype,
                       len(body))
    # The bytes of an upload in progress finish it here: the upload no longer waits on a second
    # call the client may never make (a reload, a closed tab, a lost answer).
    await _finish_upload(store_db, auth, artifact_id, doc, ctx)

    return {"stored": True, "size": len(body), "content_key": content_key,
            "content_ref": ref, "deduplicated": False,
            "mirror_pending": deferred["pending"]}


async def _finish_upload(store_db: Database, auth: AuthContext, artifact_id: str, doc: dict,
                         ctx: dict) -> None:
    """Complete the upload `doc` holds open, as `PATCH /upload-status {complete}` does. An
    artifact with no open upload, or none in a collection, is left as it is."""
    if not isinstance(ctx.get("upload"), dict) or not doc.get("collection_id") or not auth.user_id:
        return
    from mantle.services.workspace_service import update_upload_status as svc_update_upload

    await offload_sync(svc_update_upload, db=store_db, user_id=auth.user_id,
                       workspace_id=doc["collection_id"], upload_id=artifact_id,
                       status_value="complete")


# ── the mirror leg this node still owes ──────────────────────────────────────────────────────
#
# Written to the store's own work pool (`db/schema.py`'s `task` sidecar), in the row shape
# `ember/runtime/pool.py::enqueue` already uses — `operator` + `arguments` + `status` + `task_key`,
# whose `_sync_task` mirror in the `task` table is what makes `status` an indexed, selective
# predicate. One row shape, one set of typed accessors (`pending_window` / `try_claim` / `release`
# / `count_by_status`) — not a second convention that a drain would have to learn separately.
#
# Under its own content type, though, and that distinction is the load-bearing one: the shape is
# what a drain reads, the content type is what a worker selects on. `ember`'s claim predicate is
# `(ct, status)` with no operator, so sharing its type is what made these rows claimable — and
# dead-letterable — by a worker that implements no mirror. `mirror_drain.MIRROR_TASK_CT` is
# mantle's alone.
#
# The drain for this operator is `services/mirror_drain.py`, which claims these rows, redoes the
# mirror leg through the same `put_bytes_encrypted` path that failed, and settles them. The two
# halves share ONE definition of what the work is called and how it is addressed — imported below
# rather than restated here, because a task written under one spelling and claimed under another
# is a queue that accumulates forever while reporting itself drained.
from mantle.services import mirror_drain                                               # noqa: E402
from mantle.services.mirror_drain import (                                             # noqa: E402
    MIRROR_OPERATOR as _MIRROR_OPERATOR,
    MIRROR_TASK_CT as _MIRROR_TASK_CT,
    mirror_task_id as _mirror_task_id,
    mirror_task_key as _mirror_task_key,
)


def _record_mirror_pending(store_db: Database, artifact_id: str, content_key: str,
                           ref: str, exc: BaseException, *,
                           owner_id: Optional[str] = None) -> None:
    """Record that this node owes the object store a copy of `ref`, at `content_key`.

    The payload is everything the mirror leg needs to be redone and nothing that outlives it:
    which artifact, which object-store key, which local CAS ref. No presigned URL, no bucket name,
    no endpoint, no size — all of those are read from configuration at the time the retry runs, and
    a copy of them frozen here would be the stale half of a disagreement.

    `next_retry_at` is left NULL, which `pending_window` reads as "eligible now". Any other value
    would be a backoff interval invented here, with nothing to derive it from: backoff is a
    property of attempts, so it belongs to the code that makes them — `mirror_drain` computes it
    from the attempt it just watched fail and writes it through `tasks.settle(...)`. Writing a
    guess now would only mean the drain's first act is to overwrite it.

    No `attempts` is written either, and that is load-bearing rather than an omission: this row is
    being refreshed because the artifact's content CHANGED, so the failures the previous ref
    accumulated say nothing about the new one. Clearing the count is what makes new bytes start
    at one round of backoff instead of inheriting the old outage's.

    Never versioned and never replicated: `_put_op` pins the row outside every observer's proper
    time, so this per-box operational fact costs no `_seq` and cannot enter the publish feed — the
    same rule every cursor in `mesh/sync.py` is written under, and `MIRROR_TASK_CT` is registered
    in that module's `_OP_EXCLUDE` (`_put_op` REFUSES a replicated type outright, so the two
    cannot drift apart silently).

    Raises freely. `put_bytes_encrypted` holds the guard, because the rule being kept is its rule:
    a completed, durable, verified write is never turned into a failure by bookkeeping behind it.
    """
    from prism import grounding as genesis     # contract, not the runner: the provenance rung only
    from mantle.mesh.sync import _put_op

    tid = _mirror_task_id(content_key)
    key = _mirror_task_key(content_key)
    # Written unconditionally, because the natural key is what enforces "one row" and the LATEST
    # failure is the one that is true: it names the ref the artifact's context now points at. A
    # read-then-skip on top of that would only ever preserve a superseded ref.
    #
    # `content_ref` stays INSIDE `arguments`. At the top level it is a projected vertex column and
    # `shard/content_tier.promote_local_content` walks exactly that column — a task row would then
    # be picked up as content to promote to a different mirror entirely.
    #
    # `created_by` is the CONTENT'S owner — authorship, recorded because the row is about that
    # person's content and an unauthored row attributes it to nobody.
    #
    # It is NOT an access grant and does not make the row readable through `GET /artifacts/{id}`:
    # `check_access` decides on GRANTS, and `_put_op` writes a vertex without minting one, so a
    # read of this id answers 404 for every principal on the node. That is a property of how
    # operational rows are written here (every `_put_op` cursor and watermark has it), not of this
    # task, and closing it means deciding whether an operational row belongs in the grants
    # collection at all — a separate decision from retrying a mirror. Until it is made, this row
    # is reached through `/status`'s work-pool counts and through the `task` sidecar it projects
    # into, both of which name it, its operator, its error and its state.
    _put_op(store_db, {
        "id": tid, "content_type": _MIRROR_TASK_CT,
        "created_by": owner_id,
        "operator": _MIRROR_OPERATOR,
        "arguments": {"artifact_id": artifact_id, "content_key": content_key,
                      "content_ref": ref},
        "status": "pending", "priority": 0, "task_key": key,
        # Same construction as `shard/content_tier.py::_one` uses for its failed refs: the type and
        # a bounded prefix of the message, so "why is this still pending" is answerable from the
        # row instead of from a log someone has to still have.
        "last_error": "%s: %s" % (type(exc).__name__, str(exc)[:160]),
        "content": "task %s [%s]" % (_MIRROR_OPERATOR, key),
        "provenance": genesis.P_HUMAN, "cited_from": genesis.CITE_GENESIS})
    logger.warning("content for %s is pending mirror to %s; enqueued %s", artifact_id,
                   content_key, tid)
    # Wake this process's drain if it has one. The row is already durable, so this is latency and
    # never correctness — and it is what lets the drain have no poll interval at all: it sleeps on
    # the queue's own schedule and is woken by the only thing that can add to the queue.
    mirror_drain.notify_pending()


def _record_content_ref(store_db: Database, doc: Dict[str, Any], content_key: str,
                        ref: Optional[str], digest: str, content_type: str,
                        nbytes: Optional[int] = None) -> None:
    """Write both of the content's addresses onto the artifact's context, through the entity
    boundary.

    Through `store.get_artifact` / `store.update_artifact` rather than a raw doc write, so the
    inline-content envelope and the change announcement both stay on their one chokepoint
    (`db/lattice_api.py`). It patches only the content fields and leaves the rest of the context
    as the caller wrote it.

    Never raises into the request: the bytes are already stored and verified. A failure here costs
    the artifact its pointer, which the next upload rewrites — losing the write to report it would
    be strictly worse.
    """
    try:
        version_id = doc.get("_key") or doc.get("id")
        entity = store.get_artifact(store_db, version_id)
        if entity is None:
            return
        ctx = {}
        if entity.context:
            try:
                parsed = json.loads(entity.context)
                ctx = parsed if isinstance(parsed, dict) else {}
            except (json.JSONDecodeError, TypeError):
                ctx = {}
        ctx["content_key"] = content_key
        ctx["content_sha256"] = digest
        if nbytes is not None:
            ctx["content_bytes"] = nbytes
        else:
            ctx.pop("content_bytes", None)
        if ref:
            ctx["content_cas_ref"] = ref
        else:
            # No local copy this time (no keys dir, so no local CAS). A stale ref left behind
            # would point the next read at bytes that are not this artifact's content.
            ctx.pop("content_cas_ref", None)
        ctx.setdefault("content_type", content_type)
        # The mint's `addressing` names these bytes too (`mint_context.readdressed`: ``digest`` is
        # the plaintext SHA-256, as the mint's is), and the client keys are stored at the top
        # level (`mint_context.normalised`).
        from mantle.services import mint_context as _mc
        entity.context = _mc.normalised(_mc.readdressed(ctx, sha256=digest, nbytes=nbytes))
        store.update_artifact(store_db, entity)
    except Exception:
        logger.warning("could not record the content address on artifact %s — the bytes are "
                       "stored at %s and the next upload rewrites the pointer",
                       doc.get("_key") or doc.get("id"), ref, exc_info=True)


# =============================================================================
# Ordering / Move Endpoints
# =============================================================================

# ---------- PATCH /artifacts/{artifact_id}/children/order ----------

def _reorder_children(store_db: Database, artifact_id: str, ordered_ids: List[str]) -> int:
    """Resolve version-ids or root-ids → root-ids, rewrite the edge order, return edges updated.

    One unit because it is one operation: the resolution loop only exists to feed the reorder,
    and the reorder is a transaction the resolution must not be spliced into.

    Returns the number of edges actually updated, which is what lets the route refuse a reorder
    it could not apply whole. Two kinds of id apply to nothing and would otherwise be dropped
    silently under a 200:

      * an id resolving to no artifact — the `if a:` below;
      * an id resolving to an artifact that is not a member of this container —
        `set_edge_order_key` returns False when there is no membership edge.
    """
    ordered_roots: List[str] = []
    for aid in ordered_ids:
        a = store.get_artifact(store_db, aid)
        if a:
            ordered_roots.append(a.root_id)
    return store.reorder_collection_artifacts(store_db, artifact_id, ordered_roots)


def _move_children(store_db: Database, artifact_id: str, move_ids: List[str],
                   before_id: Optional[str]) -> int:
    """Resolve the ids to roots and move them just before `before_id`; return edges updated.

    A `before_id` that is one of the moved members has no place to go and applies to nothing,
    so the route's all-or-nothing check refuses it."""
    before = store.get_artifact(store_db, before_id) if before_id else None
    if before_id and before is None:
        return 0
    before_root = before.root_id if before else None
    roots: List[str] = []
    for aid in move_ids:
        a = store.get_artifact(store_db, aid)
        if a:
            roots.append(a.root_id)
    if before_root is not None and before_root in roots:
        return 0
    return store.move_members_before(store_db, artifact_id, roots, before_root)


@router.patch("/{artifact_id}/children/order",
    responses=_errors(401, 404, 409, 500, ok=ReorderResponse),
)
async def reorder_children(
    artifact_id: Annotated[str, Path(description=_CONTAINER_PARAM)],
    body: ReorderRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Reorder children of any artifact (any container).

    To move members, send `move_ids` and `before_id`: the named members move, in the order
    given, to sit just before `before_id` (last when it is omitted), and no other member's key
    changes. To restate the order, send the complete membership as `ordered_ids`, which is applied as a sequence rather than as a
    specification of the whole order: `reorder_collection_artifacts` assigns monotonically
    increasing `order_key`s along the ids you send, starting at `after_key(None)` (`"U"`), and a
    member you do not name keeps the key it already has. The listing sorts by `order_key`, so a
    partial list gives the named ids a fresh ascending run and lets the result interleave with
    the rest. That is deterministic, and it is not predictable without reading the key
    arithmetic — a partial list means neither "move these and leave the rest alone" nor "these
    first, the rest after".

    Authorization is container-level: `update` on the container, with no per-child check,
    because reordering touches only the membership edges' sort keys and reads no member content.
    A cascade delete asks the stronger question, because the same grant would destroy members.

    The route does not become an existence oracle: its refusal says ids "do not exist or are not
    members of this container" without saying which."""
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")

    await offload_sync(check_access, auth, artifact_id, "update", store_db)

    #: Offloaded: `_artifact_exists` is a synchronous read, and calling it directly from an
    #: `async def` handler would hold the event loop for its duration.
    if not await offload_sync(_artifact_exists, store_db, artifact_id):
        raise HTTPException(status_code=404, detail="Artifact not found")

    # Optimistic concurrency over the child order. `store.order_fingerprint` derives the version
    # from the membership edges, which are already authoritative for ordering — see its docstring
    # for why nothing is stored.
    #
    # Sending `order_version` is optional and omitting it is unconditional. Only a caller that
    # supplies one can be refused, and only when the order it was holding has moved.
    if body.order_version is not None:
        current = await offload_sync(store.order_fingerprint, store_db, artifact_id)
        if body.order_version != current:
            raise HTTPException(
                status_code=409,
                detail="The child order has changed since %s was issued (it is now %s). Re-read "
                       "the order and reapply." % (body.order_version, current))

    if body.move_ids is not None:
        applied = await offload_sync(_move_children, store_db, artifact_id, body.move_ids,
                                     body.before_id)
        asked = len(body.move_ids)
    else:
        applied = await offload_sync(_reorder_children, store_db, artifact_id, body.ordered_ids)
        asked = len(body.ordered_ids)
    if applied != asked:
        # All or nothing. A reorder is one intent, so applying 7 of 10 produces an arrangement
        # nobody asked for — and the response would hand back an `order_version` certifying it.
        #
        # The write has already happened for the ids that did resolve, so this refusal reports
        # the mismatch rather than undoing it: undoing needs the reorder to be transactional,
        # which it is not. A 400 here does not mean nothing changed.
        raise HTTPException(
            status_code=400,
            detail="Reorder applied to %d of %d ids. The rest name artifacts that do not exist or "
                   "are not members of this container; re-read the children and send ids from that "
                   "list." % (applied, asked))


    # The version AFTER the write, so a client chaining reorders can pass it straight back.
    return {"order_version": await offload_sync(store.order_fingerprint, store_db, artifact_id)}


# =============================================================================
# Versions
# =============================================================================
#
# A content edit keeps the version it replaces as an archived snapshot `id@hash`, and the live
# version names it as its `parent_id` (Pharos: information-model §5.3). A version is an artifact,
# so whether a principal sees it is the light cone's answer for that version's own id
# (`check_access`): a grant on the artifact reaches every version through its root, and a grant or
# deny on one version's id reaches that version alone. Nothing here is a second access rule.

#: The most versions one listing walks back through. A longer line answers `has_more`.
_VERSION_WALK_LIMIT = 500


class VersionSummary(BaseModel):
    """One version on an artifact's line: enough to choose it, not its content."""
    id: str = Field(..., description="This version's id: the artifact's own id for the current "
                                     "version, `id@hash` for an earlier one.")
    parent_id: Optional[str] = Field(None, description="The version this one was made from.")
    current: bool = Field(..., description="Whether this is the version reads return now.")
    title: Optional[str] = None
    modified_time: Optional[str] = None
    modified_by: Optional[str] = None


class VersionsResponse(PageResponse):
    """The versions this principal can see on the artifact's line, newest first."""
    artifact_id: str


def _lineage_by_id(db: Database, head: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """`{id: doc as stored}` for every version under `head`'s root, in one lineage read. Every
    version an edit keeps shares its artifact's root, so this holds the whole line. A failed read
    gives `{}`, and the walk then reads each parent by id."""
    root = str(head.get("root_id") or head.get("id") or "")
    if not root:
        return {}
    try:
        rows = (db.artifacts.versions_of_many([root]) or {}).get(root) or []
    except Exception:  # noqa: BLE001 — store reads raise broadly
        logger.warning("versions: lineage read failed for %r; reading parents by id", root,
                       exc_info=True)
        return {}
    return {str(d.get("id")): d for d in rows if d.get("id")}


def _version_line(db: Database, head: Dict[str, Any]):
    """The line back from `head` through `parent_id`, newest first, each doc as stored. The
    parents come from one lineage read (`_lineage_by_id`); a parent outside it is read by id
    (`get_raw_artifacts`). Stops at a version with no parent, one this store does not hold, a
    cycle, or the walk limit; the second value says whether the limit cut it short."""
    from mantle.db.backend import get_raw_artifacts
    by_id = _lineage_by_id(db, head)
    line, seen, doc = [], set(), head
    while doc and len(line) < _VERSION_WALK_LIMIT:
        vid = str(doc.get("id") or "")
        if not vid or vid in seen:
            break
        seen.add(vid)
        line.append(doc)
        parent = str(doc.get("parent_id") or "")
        doc = None
        if parent:
            doc = by_id.get(parent)
            if doc is None:
                doc = (get_raw_artifacts(db, [parent]) or {}).get(parent)
    return line, bool(doc) and len(line) >= _VERSION_WALK_LIMIT


def _visible(auth: AuthContext, version_id: str, db: Database, memo: dict) -> bool:
    try:
        check_access(auth, version_id, "read", db, read_memo=memo)
        return True
    except HTTPException:
        return False


def _opened(doc: Dict[str, Any]) -> Dict[str, Any]:
    """A stored version read for its reader: title unsealed, body decrypted."""
    from mantle.db.backend import _decrypt_artifact_content as _decrypt_doc
    out = dict(doc)
    _decrypt_doc(out)
    return out


def _title_of(doc: Dict[str, Any]) -> Optional[str]:
    from mantle.services.mint_context import parse_context
    title = parse_context(doc.get("context")).get("title")
    return str(title) if title is not None else None


def _summary_title(doc: Dict[str, Any]) -> Optional[str]:
    """A version's title for a list: its sealed fields opened on a copy, its body not read. A
    title this reader cannot open is `None`, as in other lists, and the version is still listed."""
    from mantle.db.doc_boundary import unseal_content_fields
    out = dict(doc)
    try:
        unseal_content_fields(out)
        return _title_of(out)
    except Exception:  # noqa: BLE001 — one unreadable version must not fail the listing
        logger.debug("versions: title of %s not opened", doc.get("id"), exc_info=True)
        return None


def _visible_versions(db: Database, auth: AuthContext, head: Dict[str, Any]):
    """The line back from `head` as the versions `auth` can read, each summarised, and whether the
    walk limit cut it short. The head is listed unchecked: the caller has already read it. The
    older versions' access checks share one read memo, seeded with the rows the walk read and
    filled by `prefetch_access`, as other list pages do."""
    line, cut = _version_line(db, head)
    older = {str(d.get("id")): d for d in line[1:]}
    memo: dict = {"doc": dict(older)}
    prefetch_access(auth, list(older), db, read_memo=memo)
    items = []
    for i, doc in enumerate(line):
        vid = str(doc.get("id"))
        if i and not _visible(auth, vid, db, memo):
            continue
        items.append(VersionSummary(
            id=vid, parent_id=doc.get("parent_id"), current=(i == 0),
            title=_summary_title(doc), modified_time=doc.get("modified_time"),
            modified_by=doc.get("modified_by")).model_dump())
    return items, cut


def _version_of(db: Database, artifact_id: str, version_id: str):
    """`(head, version)` when `version_id` is a version of `artifact_id` (the head itself, or a row
    under the head's root), else 404. The version is read by its id, not found by walking the
    line."""
    from mantle.db.backend import get_raw_artifact
    head = _find_artifact(db, artifact_id)
    if not head:
        raise HTTPException(status_code=404, detail="Not found")
    if str(head.get("id")) == version_id:
        return head, head
    version = get_raw_artifact(db, version_id)
    root = str(head.get("root_id") or head.get("id"))
    if not version or str(version.get("root_id") or version.get("id")) != root:
        raise HTTPException(status_code=404, detail="Not found")
    return head, version


@router.put("/{artifact_id}/retention",
    summary="Set when an artifact expires",
    description=(
        "Sets the time the expiry run erases the artifact, as a delete erases it: every version, "
        "its content blobs, embeddings, edges and index entries. The run goes hourly, so an "
        "expired artifact is erased within the hour. `expires_at: null` clears it. Needs `delete` "
        "on the artifact, since an expiry is a delete set for later."
    ),
    responses=_errors(401, 403, 404, 500, ok=RetentionResponse),
)
async def set_retention(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    body: RetentionRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    await offload_sync(check_access, auth, artifact_id, "delete", store_db)
    from mantle.services import retention
    doc = await offload_sync(retention.set_expiry, store_db, auth.user_id, artifact_id, body.expires_at)
    if doc is None:
        raise HTTPException(status_code=404, detail="Not found")
    return {"id": artifact_id, "expires_at": doc.get("expires_at")}


@router.post("/{artifact_id}/versions/prune",
    summary="Erase earlier versions beyond a count",
    description=(
        "Keeps the newest `keep` earlier versions and erases the rest, as a delete erases: the "
        "row, its edges and each content blob no version still references. The artifact and its "
        "current version stay. Needs `delete` on the artifact."
    ),
    responses=_errors(401, 403, 404, 500, ok=PruneVersionsResponse),
)
async def prune_versions(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    body: PruneVersionsRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    await offload_sync(check_access, auth, artifact_id, "delete", store_db)
    if not await offload_sync(_find_artifact, store_db, artifact_id):
        raise HTTPException(status_code=404, detail="Not found")
    from mantle.services import artifact_erasure
    counts = await offload_sync(artifact_erasure.prune_versions, store_db, artifact_id, body.keep)
    _, destroyed, _, kept = _delete_counts({"erased": counts})
    return {"id": artifact_id, "kept_versions": int(counts.get("kept_versions") or 0),
            "destroyed": destroyed, "kept": kept}


@router.get("/{artifact_id}/versions",
    summary="List an artifact's versions",
    description=(
        "The versions on this artifact's line, newest first: the current one, then each version "
        "it was made from, by `parent_id`. Only the versions the caller can read are listed (a "
        "version is an artifact, and the access check answers for its own id), and the walk "
        "continues past one it leaves out."
    ),
    responses=_errors(401, 404, 500, ok=VersionsResponse),
)
async def list_versions(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    await offload_sync(check_access, auth, artifact_id, "read", store_db)
    head = await offload_sync(_find_artifact, store_db, artifact_id)
    if not head:
        raise HTTPException(status_code=404, detail="Not found")

    items, cut = await offload_sync(_visible_versions, store_db, auth, head)
    return {"artifact_id": artifact_id,
            **_page(await offload_sync(_named, items), total=None if cut else len(items), has_more=cut)}


@router.get("/{artifact_id}/versions/{version_id}",
    summary="Read one version of an artifact",
    description="An earlier version as it was: its content and title. It must be on this "
                "artifact's line, and the caller must be able to read that version; a grant on "
                "that one version is enough.",
    responses=_errors(401, 404, 500, ok=ArtifactResponse),
)
async def read_version(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    version_id: Annotated[str, Path(description="The version's id, from the versions list.")],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    await offload_sync(check_access, auth, version_id, "read", store_db)
    _, version = await offload_sync(_version_of, store_db, artifact_id, version_id)
    return _artifact_body(_normalize_artifact_doc(await offload_sync(_opened, version)))


class SettleForkRequest(BaseModel):
    origin: str = Field(..., description="The fork's origin, from the forks list.")
    seq: int = Field(..., description="The fork's seq, from the forks list.")
    content: Optional[str] = Field(None, description="The settled body; the current one when absent.")
    context: Optional[Dict[str, Any]] = Field(
        None, description="The settled context; the current one when absent.")


class ForkItem(BaseModel):
    """One version of an artifact written apart from this shard's and not yet settled."""
    origin: str
    seq: int
    parent: Optional[List[Any]] = Field(None, description="`[origin, seq]` it was written over.")
    by: Optional[str] = Field(None, description="Who wrote it.")
    at: Optional[str] = Field(None, description="When it was written.")
    context: Optional[Dict[str, Any]] = None
    content: Optional[str] = None


class ForksResponse(BaseModel):
    """An artifact's forks, as `GET /artifacts/{id}/forks` lists them."""
    artifact_id: str
    forks: List[ForkItem]


def _fork_view(fork: Dict[str, Any]) -> Dict[str, Any]:
    from mantle.services.mint_context import client_view
    opened = _opened(fork)
    return {"origin": fork.get("_origin"), "seq": fork.get("_seq"), "parent": fork.get("_parent"),
            "by": fork.get("modified_by") or fork.get("created_by"),
            "at": fork.get("modified_time"), "context": client_view(opened.get("context")),
            "content": opened.get("content")}


@router.get("/{artifact_id}/forks",
    summary="List an artifact's forks",
    description=(
        "The versions of this artifact another shard wrote apart from this one, not yet settled: "
        "each with its origin and seq, who wrote it and when, the version it was written over "
        "(`parent`), and its context and content. Needs `read` on the artifact."
    ),
    responses=_errors(401, 404, 500, ok=ForksResponse),
)
async def list_forks(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    got = await fork_list(store_db, auth, artifact_id)
    return {"artifact_id": got["artifact_id"], "forks": got["forks"]}


async def fork_list(store_db: Database, auth: AuthContext, artifact_id: str) -> Dict[str, Any]:
    """The artifact's forks not yet settled: the op `GET /{id}/forks` and the `list_forks` tool
    both call."""
    await offload_sync(check_access, auth, artifact_id, "read", store_db)
    from mantle.mesh import sync
    forks = await offload_sync(sync.forks_of, store_db, artifact_id)
    return {"artifact_id": artifact_id,
            "forks": [await offload_sync(_fork_view, f) for f in forks]}


@router.post("/{artifact_id}/forks/settle",
    summary="Settle a fork",
    description=(
        "Writes the version that settles the fork `origin`/`seq`: the current version with "
        "`content` and `context` as given, naming both versions as its parents, so every shard "
        "applies it over either. Its content is sealed as any edit is. Needs `update`; 404 when "
        "the artifact has no such fork."
    ),
    responses=_errors(401, 404, 500, ok=ArtifactResponse),
)
async def settle_fork_endpoint(
    body: SettleForkRequest,
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    return _artifact_body(await fork_settle(store_db, auth, artifact_id, body))


async def fork_settle(store_db: Database, auth: AuthContext, artifact_id: str,
                      body: SettleForkRequest) -> Dict[str, Any]:
    """The version that settles one of the artifact's forks: the op `POST /{id}/forks/settle` and
    the `settle_fork` tool both call."""
    await offload_sync(check_access, auth, artifact_id, "update", store_db)
    from mantle.mesh import sync
    changes = {k: v for k, v in (("content", body.content), ("context", body.context))
               if v is not None}
    try:
        settled = await offload_sync(sync.settle_fork, store_db, artifact_id, body.origin,
                                     body.seq, changes)
    except KeyError:
        raise HTTPException(status_code=404, detail="This artifact has no such fork")
    return _artifact_body(_normalize_artifact_doc(await offload_sync(_opened, settled)))


def _restore_would_widen(db: Database, version_id: str, artifact_id: str) -> bool:
    """Whether restoring would show the version's content to someone it is denied to: a deny on
    the version's own id, held by a principal who can read the artifact now."""
    from mantle.search.mantle.lightcone import LightConeResolver
    for holder, kind in LightConeResolver(db).holders(version_id, "read", "deny"):
        if kind != "user":
            continue
        reader = AuthContext(principal_id=holder, principal_type="user", user_id=holder)
        if _visible(reader, artifact_id, db, {}):
            return True
    return False


@router.post("/{artifact_id}/versions/{version_id}/restore",
    summary="Restore an earlier version",
    description=(
        "Writes the version's content and title as the artifact's current content. It is an "
        "ordinary edit, so the version it replaces is kept and the restored one names it as its "
        "parent: nothing is lost. Needs `update` on the artifact and `read` on the version, and is "
        "refused (409) when it would show the version to someone that version is denied to."
    ),
    responses=_errors(401, 404, 409, 500, ok=ArtifactResponse),
)
async def restore_version(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    version_id: Annotated[str, Path(description="The version's id, from the versions list.")],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    await offload_sync(check_access, auth, artifact_id, "update", store_db)
    head, version = await offload_sync(_version_of, store_db, artifact_id, version_id)
    await offload_sync(check_access, auth, version_id, "read", store_db)
    if str(version.get("id")) == str(head.get("id")):
        return _artifact_body(_normalize_artifact_doc(head))
    if await offload_sync(_restore_would_widen, store_db, version_id, artifact_id):
        raise HTTPException(status_code=409, detail=(
            "Restoring this version would show it to someone it is not shared with. "
            "Change who can see the artifact first."))

    from mantle.services.mint_context import client_view
    old = await offload_sync(_opened, version)
    now = await offload_sync(_opened, head)
    context = client_view(now.get("context"))
    title = _title_of(old)
    if title is None:
        context.pop("title", None)
    else:
        context["title"] = title
    return await update_artifact(
        artifact_id=artifact_id, auth=auth, store_db=store_db,
        body=UpdateArtifactRequest(content=old.get("content") or "", context=context))


# ---------- Streams: segments appended to an artifact, then finalised ----------
#
# A live transcript grows for an hour or more, an append every few seconds. Each append is a
# SEGMENT: a member of the stream artifact with its own text, its own times and its own vector,
# written like any member, so it is indexed and found on its own and the stream is never
# rewritten, re-hashed or re-embedded by an append. The stream is the unit a reader sees: every
# segment's recall hit names it as `collection_id`. The first append marks the stream
# `context.stream.state: "open"`, so a client that crashes mid-stream leaves a readable artifact
# marked open, its segments in order. Finalise joins the segments in order into the stream's
# content once, and fixes its hash.

#: The content type of a segment: its text, as plain text.
SEGMENT_CONTENT_TYPE = "text/plain"


class AppendSegmentRequest(BaseModel):
    text: Optional[str] = Field(None, min_length=1, max_length=1_000_000,
                                description="The segment's text, stored as the segment's content.")
    chunks: Optional[List[str]] = Field(
        None, max_length=1000,
        description="Several segments' texts, added in order in one request: a stream sends what "
                    "it buffered in about a second as one append. Times and a vector go with "
                    "one `text` only.")
    start: Optional[float] = Field(None, ge=0, description="Seconds from the stream's start.")
    end: Optional[float] = Field(None, ge=0, description="Seconds from the stream's start.")
    vector: Optional[List[float]] = Field(
        None, description="The segment's own embedding. Requires `space_id`.")
    space_id: Optional[str] = Field(None, description="The space `vector` is in.")


class StreamFinalised(BaseModel):
    id: str = Field(..., description="The stream artifact.")
    stream: Dict[str, Any] = Field(
        ..., description="`{state: \"final\", segments, sha256}`: the stream's record, as its "
                         "context now holds it.")


class FinaliseStreamRequest(BaseModel):
    vector: Optional[List[float]] = Field(
        None, description="An embedding of the whole stream, for the stream artifact itself.")
    space_id: Optional[str] = Field(None, description="The space `vector` is in.")


def _context_of(doc: dict) -> dict:
    """A document's context as a dict of its own: a change to it leaves the document as it was."""
    ctx = (doc or {}).get("context")
    if isinstance(ctx, str):
        try:
            ctx = json.loads(ctx or "{}")
        except ValueError:
            ctx = {}
    return dict(ctx) if isinstance(ctx, dict) else {}


async def _stream_doc(artifact_id: str, auth, store_db) -> dict:
    doc = await read_artifact(artifact_id=artifact_id, response=None, auth=auth, store_db=store_db)
    return doc if isinstance(doc, dict) else doc.model_dump()


async def _stream_head(artifact_id: str, auth, store_db) -> dict:
    """The stream as an append needs it: its id, root and context, under the same read check as
    `read_artifact`. Not the full read: that counts the stream's members and works out the
    caller's actions on it, a cost that grows with every segment and that an append, made every
    few seconds for an hour, does not use."""
    await offload_sync(check_access, auth, artifact_id, "read", store_db)
    doc = await offload_sync(_find_artifact, store_db, artifact_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Not found")
    return _normalize_artifact_doc(doc)


@router.post(
    "/{artifact_id}/segments",
    status_code=status.HTTP_201_CREATED,
    summary="Append a segment to a stream",
    responses=_errors(400, 401, 403, 404, 409, 500, created=ArtifactResponse),
)
async def append_segment(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    request: Request,
    response: Response,
    body: AppendSegmentRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Append to the stream `artifact_id`: a segment holding `text`, its times and its own vector,
    or the `chunks`, each a segment, in order. The stream itself is not rewritten; the first append
    marks it `context.stream.state: "open"`. A finalised stream refuses appends (409). A node only
    the core holds keeps its segments on itself (`core.service.Session.append_many`)."""
    from mantle.core import bridge
    texts = ([body.text] if body.text is not None else []) + list(body.chunks or [])
    if not texts:
        raise HTTPException(status_code=422, detail="an append carries `text` or `chunks`")
    if body.chunks and (body.start is not None or body.end is not None or body.vector):
        raise HTTPException(status_code=400, detail="times and a vector go with one `text` only")
    core = await offload_sync(bridge.core_session, auth, store_db, artifact_id)
    if core is not None:
        return await offload_sync(bridge.append, core, artifact_id, texts)
    stream = await _stream_head(artifact_id, auth, store_db)
    ctx = _context_of(stream)
    state = (ctx.get("stream") or {}).get("state") if isinstance(ctx.get("stream"), dict) else None
    if state == "final":
        raise HTTPException(status_code=409, detail="the stream is finalised; it takes no appends")
    if body.start is not None and body.end is not None and body.end < body.start:
        raise HTTPException(status_code=400, detail="a segment's end is before its start")
    segment = {k: v for k, v in (("start", body.start), ("end", body.end)) if v is not None}
    for text in texts:
        made = await create_artifact(
            request=request, response=response, auth=auth, store_db=store_db,
            body=CreateArtifactRequest(
                container_id=stream.get("root_id") or stream.get("id") or artifact_id,
                content=text, content_type=SEGMENT_CONTENT_TYPE,
                context=json.dumps({"segment": segment}),
                vector=body.vector, space_id=body.space_id))
    if state != "open":
        ctx["stream"] = {"state": "open"}
        await update_artifact(artifact_id=artifact_id, auth=auth, store_db=store_db,
                              body=UpdateArtifactRequest(context=json.dumps(ctx)))
    return made


def _segment_texts(store_db, stream_id: str) -> tuple:
    """The stream's segments' texts, in append order."""
    rows = [r for r in store.iter_collection_artifacts(store_db, stream_id,
                                                       relationship=lambda r: not r, decrypt=True)
            if "segment" in _context_of(r)]
    return [str(r.get("id") or "") for r in rows], [r.get("content") for r in rows]


@router.post(
    "/{artifact_id}/finalise",
    summary="Finalise a stream",
    responses=_errors(401, 403, 404, 500, ok=StreamFinalised),
)
async def finalise_stream(
    artifact_id: Annotated[str, Path(description=_ARTIFACT_PARAM)],
    request: Request,
    body: FinaliseStreamRequest = FinaliseStreamRequest(),
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Join the stream's segments, in append order, into its content, and fix its hash:
    `context.stream` becomes `{state: "final", segments: N, sha256}`, the SHA-256 of that
    content, and is returned with the stream's id. Finalising a finalised stream changes
    nothing and returns the same."""
    import hashlib

    from mantle.core import bridge
    core = await offload_sync(bridge.core_session, auth, store_db, artifact_id)
    if core is not None:
        return await offload_sync(bridge.finalise, core, artifact_id)
    stream = await _stream_doc(artifact_id, auth, store_db)
    ctx = _context_of(stream)
    if isinstance(ctx.get("stream"), dict) and ctx["stream"].get("state") == "final":
        return {"id": str(stream.get("id") or artifact_id), "stream": ctx["stream"]}
    stream_id = stream.get("root_id") or stream.get("id") or artifact_id
    ids, texts = await offload_sync(_segment_texts, store_db, stream_id)
    parts = []
    for seg_id, text in zip(ids, texts):
        if text is None:
            text = (await _stream_doc(seg_id, auth, store_db)).get("content") or ""
        parts.append(text)
    content = "\n".join(parts)
    ctx["stream"] = {"state": "final", "segments": len(parts),
                     "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()}
    await update_artifact(
        artifact_id=artifact_id, auth=auth, store_db=store_db,
        body=UpdateArtifactRequest(content=content, context=json.dumps(ctx),
                                   vector=body.vector, space_id=body.space_id))
    return {"id": str(stream.get("id") or artifact_id), "stream": ctx["stream"]}
