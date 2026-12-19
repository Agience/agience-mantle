"""The core in `/artifacts`' shapes: what the MCP tools a client pages, reads and writes with
answer.

A node is answered as an artifact (`ArtifactResponse`'s keys): its id is its root id, its context
a JSON string, its title its name, its times ISO, and its version a quoted entity tag, which an
update names back as ``if_match``. A page is ``{items, total, has_more, next_cursor}``, read by
cursor, with ``offset`` rows skipped first; the total is not counted (``None``). Archiving is an
update to ``state: archived``, as on `/artifacts`, and is its person's: a credential held to a
reach is refused it, as there. Delete erases. A stale ``if_match`` is 412
carrying the current version and, as ``detail.current``, the artifact at it.
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Literal, Optional, Type

from fastapi import HTTPException
from pydantic import BaseModel, Field

from mantle.api.tool_args import ToolArgs as _Args
from mantle.core.generation import DESCRIPTION as GENERATION
from mantle.core.service import NoStream, NotFound, Session, Stale, StreamFinal
from mantle.search.field_filters import QueryFilterError
from mantle.services.artifact_identity import derive_artifact_id
from mantle.db.constants import STATE_ARCHIVED, STATE_LIVE

# ── each tool's parameters: its `inputSchema` is derived from these (`mantle.api.tool_args`)
class ListArtifactsArgs(_Args):
    """`list_artifacts`'s arguments."""
    content_type: Optional[str] = Field(None, description='Exact MIME content_type filter. Omit for all.')
    action: str = Field('read', description='CRUDEASIO action to filter by (read, create, update, …).')
    limit: int = Field(100, ge=1, le=1000, description='Page size.')
    offset: int = Field(0, ge=0, description='How many authorized artifacts to skip.')


class GetArtifactArgs(_Args):
    """`get_artifact`'s arguments."""
    artifact_id: str = Field(...)


class GetChildrenArgs(_Args):
    """`get_children`'s arguments."""
    artifact_id: str = Field(...)
    content_type: Optional[str] = Field(None, description='Exact MIME filter.')
    limit: int = Field(100, ge=1, le=1000, description='Page size.')
    offset: int = Field(0, ge=0, description='How many children to skip.')
    cursor: Optional[str] = Field(None, description=(
        'The `next_cursor` of the page before: the next page starts right after the '
        'last member it showed, and costs what the first page does however deep it '
        'is. Not with `offset`.'))
    state: Literal['live', 'archived'] = Field('live', description=(
        '`live` lists the members a reader works with; `archived` lists only the '
        'archived ones. A live listing skips archived members before any per-member '
        'work, so archiving finished members keeps it fast.'))
    with_links: bool = Field(False, description=(
        'Give each item `links`: the typed links it holds, each `{relationship, id}`,'
        ' leaving out any whose other end you may not read.'))


class CreateArtifactArgs(_Args):
    """`create_artifact`'s arguments."""
    content: Optional[str] = Field(None, description=(
        'The body to store. A whole conversation transcript is an ordinary value '
        'here, encrypted at rest. `search` matches every word of a `text/*` body.'))
    name: Optional[str] = Field(None, description='Short human-readable label.')
    description: Optional[str] = Field(None, description=(
        "One-line summary, kept as the context's `description`. `search` matches its "
        'words.'))
    content_type: Optional[str] = Field(None, description=(
        'MIME label for the content, e.g. `text/markdown`, the default. An opaque '
        'label — Mantle resolves it to no schema, and each `search` result carries '
        'it. A collection, a thing other artifacts are filed inside, is '
        '`application/vnd.agience.collection+json`.'))
    context: Optional[str] = Field(None, description=(
        'Metadata beside the content, as a JSON OBJECT ENCODED IN A STRING — a '
        'string, not an object. Its `title`, `description` and `tags` entries are '
        'what `search` matches, with a text body.'))
    identity: Optional[str] = Field(None, description=(
        'A stable name for the THING this artifact is of — `file:/repo/README.md`, '
        '`session:7c7bcb7b`, `decision:retry-policy`. Supplying it makes this call '
        'IDEMPOTENT: the id is derived from the name, so storing the same thing again'
        ' updates that one artifact instead of creating a second copy, and you never '
        'have to remember an id to update it later.\nSUPPLY IT WHENEVER THE SAME THING'
        ' WILL BE STORED MORE THAN ONCE. Without it every write mints a new artifact,'
        ' and a store holding several copies of one document answers `search` with '
        'whichever copy scored best — which may be any of them, including a stale '
        'one.\nScoped to you: the same name from a different principal is a different '
        'artifact.\nVALID WITH `container_id`, AND WORTH COMBINING. Filing your '
        'artifacts in one collection makes them share an origin root, which is the '
        'unit the encrypted index is keyed on, so a search reads one owner instead of'
        ' one per artifact. Top-level artifacts are each their own root, which is '
        'correct for a collection itself and expensive for a hundred notes.'))
    container_id: Optional[str] = Field(None, description=(
        'Artifact id of a collection to file this inside. Omit for a top-level '
        'artifact.'))
    source_artifact_id: Optional[str] = Field(None, description=(
        'Link this existing artifact into `container_id` instead of writing a new '
        'one. The result is the linked artifact; nothing is created.'))
    relationship: Optional[str] = Field(None, pattern='^[A-Za-z0-9_.:-]{1,64}$', description=(
        "With `source_artifact_id`: the typed link's name, what the linked artifact "
        'is to `container_id`. A typed link is not a member and grants nothing.'))
    vector: Optional[List[float]] = Field(None, description=(
        "The semantic arm's ingress. Mantle NEVER EMBEDS, so the only way a vector "
        'reaches the vector arm is a writer handing one over on the write that '
        'produced the content it describes. Shape is validated (finite, bounded '
        'dimension, non-zero norm); quality never is — that would be a claim about '
        "someone else's model.\nRequires `space_id`. Omit both and the artifact is "
        'lexical-only, which is what every write did before.'))
    space_id: Optional[str] = Field(None, description=(
        'Names the embedding space `vector` lives in — required whenever it is '
        "present, and it must equal the seeded AnchorSet's `model_id`. One node "
        'serves exactly one space; a vector in any other is refused with a 400 naming'
        ' both.'))
    generation: Optional[Dict[str, Any]] = Field(None, description=(
        GENERATION + " Fields: model, tokens_in, tokens_out, tokens_cache_read, "
        "tokens_cache_write, wall_ms (whole numbers, 0 or more), effort, agent; no other."))
    model_id: Optional[str] = Field(None, description=(
        'The model that made `vector`, kept with it and named on each `search` result'
        ' it ranks. Omitted, the space names it.'))


class UpdateArtifactArgs(_Args):
    """`update_artifact`'s arguments."""
    artifact_id: str = Field(...)
    content: Optional[str] = Field(None, description='Replacement body. Re-indexed the same way a create is.')
    state: Optional[Literal['live', 'archived', 'committed']] = Field(None, description=(
        'New lifecycle state: `"archived"` to retire an artifact, `"live"` to restore'
        ' one. `"committed"` is a deprecated alias of `"live"`. '))
    context: Optional[str] = Field(None, description=(
        'Metadata beside the content, as a JSON OBJECT ENCODED IN A STRING — same '
        "shape as `create_artifact`'s `context`. Immutable fields the schema protects"
        ' are silently dropped from this update rather than refused.'))
    vector: Optional[List[float]] = Field(None, description='Replacement embedding. Requires `space_id` alongside it.')
    space_id: Optional[str] = None
    model_id: Optional[str] = Field(None, description='The model that made `vector`.')
    generation: Optional[Dict[str, Any]] = Field(None, description=(
        GENERATION + " Fields: model, tokens_in, tokens_out, tokens_cache_read, "
        "tokens_cache_write, wall_ms (whole numbers, 0 or more), effort, agent; no other."))
    if_match: Optional[str] = Field(None, description=(
        'Write only if the artifact is still at this `version` (from `get_artifact` '
        'or an earlier update), else the call fails 412 naming the current version '
        'and nothing is written. Of two writers holding one version, exactly one '
        'wins. `*` matches any stored artifact.'))


class AppendToArtifactArgs(_Args):
    """`append_to_artifact`'s arguments."""
    artifact_id: str = Field(...)
    text: Optional[str] = Field(None, description='The text to add after the last append.')
    chunks: Optional[List[str]] = Field(None, max_length=1000, description=(
        'Several texts to add in order, in one call. A stream sends what it buffered '
        'in about a second as one append, so a fast transcript stays well inside the '
        'request limit.'))
    finalise: Optional[bool] = Field(None, description='Join the appends into the content and stop further appends.')


class DeleteArtifactArgs(_Args):
    """`delete_artifact`'s arguments."""
    artifact_id: str = Field(...)


class ListLinksArgs(_Args):
    """`list_links`'s arguments."""
    artifact_id: str = Field(...)
    direction: Literal['in', 'out', 'both'] = Field('both')
    relationship: Optional[str] = Field(None, pattern='^(\\*|[A-Za-z0-9_.:-]{1,64})$', description=(
        'Only links with this name (and its `name.` sub-names), or `*` for every '
        'link.'))
    limit: int = Field(100, ge=1, le=1000)
    offset: int = Field(0, ge=0)


class RemoveLinksArgs(_Args):
    """`remove_links`'s arguments."""
    artifact_id: str = Field(...)
    relationship: str = Field(..., pattern='^[A-Za-z0-9_.:-]{1,64}$')


class SearchArgs(_Args):
    """`search`'s arguments."""
    query: str = Field(..., min_length=1, description='What to look for, in plain words.')
    size: int = Field(10, ge=1, le=50, description='The most results to answer.')
    vector: Optional[List[float]] = Field(None, description=(
        'The query embedded by your own model, in `space_id` (Mantle never embeds). '
        'The artifacts nearest it join those the words find, and it orders every one '
        'with an embedding in that space; the rest follow.'))
    space_id: Optional[str] = Field(None, description='The space `vector` is in: only embeddings of the same space are compared.')



#: The MCP tools the core answers, each with its parameters.
ARGS: Dict[str, Type[BaseModel]] = {
    "list_artifacts": ListArtifactsArgs, "get_artifact": GetArtifactArgs,
    "get_children": GetChildrenArgs, "create_artifact": CreateArtifactArgs,
    "update_artifact": UpdateArtifactArgs, "append_to_artifact": AppendToArtifactArgs,
    "delete_artifact": DeleteArtifactArgs, "list_links": ListLinksArgs,
    "remove_links": RemoveLinksArgs, "search": SearchArgs,
}
TOOLS = frozenset(ARGS)



def _iso(seconds: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


def _context(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str) and value.strip():
        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            raise HTTPException(422, "context is a JSON object")
        return parsed
    return {}


def as_artifact(node: Dict[str, Any], container_id: Optional[str] = None) -> Dict[str, Any]:
    """A core node in `ArtifactResponse`'s keys, with its version."""
    ctx = node.get("context") or {}
    content = node.get("content")
    return {
        "id": node["id"], "root_id": node["id"], "collection_id": container_id,
        "state": node.get("state") or STATE_LIVE,
        "content": "" if content is None else content if isinstance(content, str)
        else json.dumps(content),
        "context": json.dumps(ctx),
        "created_time": _iso(node["created_at"]), "modified_time": _iso(node["updated_at"]),
        "name": ctx.get("title") if isinstance(ctx.get("title"), str) else None,
        "description": ctx.get("description") if isinstance(ctx.get("description"), str) else None,
        "content_type": node.get("content_type"), "allowed_actions": node.get("allowed_actions"),
        "created_by": node.get("created_by") or None, "origin_root": None, "reads": {}, "version": f'"{node["version"]}"',
        **({"generation": node["generation"]} if node.get("generation") else {}),
    }


def _result(s: Session, node: Dict[str, Any]) -> Dict[str, Any]:
    """One search result, ready for an agent's context: the artifact's text, type, the collection
    it was made in when the reader may read that collection, who made it and when it last changed."""
    ctx = node.get("context") or {}
    content = node.get("content")
    made_in = next((e.src for e in s.core.store.parents(node["id"]) if e.origin), None)
    return {
        "id": node["id"],
        "title": ctx.get("title") if isinstance(ctx.get("title"), str) else None,
        "content_type": node.get("content_type"),
        "text": "" if content is None else content if isinstance(content, str) else json.dumps(content),
        "collection_id": made_in if made_in and s.reach.can(made_in, "read") else None,
        "created_by": node.get("created_by") or None,
        "modified_time": _iso(node["updated_at"]),
        "score": node.get("covers") or 0,
        **({"distance": node["distance"], "embedding": node["embedding"]}
           if "embedding" in node else {}),
    }


def refusal(exc: BaseException) -> Optional[HTTPException]:
    """The one map from an op's error to the refusal its caller gets, for every tool: the HTTP
    status and message a route answers the same error with. None for an error that is not a
    refusal (a fault), which the caller reports as such."""
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, NotFound):
        return HTTPException(404, "not found")
    if isinstance(exc, Stale):
        return HTTPException(412, "The artifact changed since that version.",
                             headers={"ETag": f'"{exc.current}"'})
    if isinstance(exc, StreamFinal):
        return HTTPException(409, "the artifact is finalised; it takes no appends")
    if isinstance(exc, NoStream):
        return HTTPException(409, "the artifact was never appended to; it has no stream to "
                                  "finalise")
    if isinstance(exc, QueryFilterError):
        return HTTPException(400, str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(422, str(exc))
    return None


def _page(items: List[Dict[str, Any]], args: Dict[str, Any]) -> Dict[str, Any]:
    """``items`` as one offset page of ``args``' ``limit``."""
    skip = max(0, int(args.get("offset", 0) or 0))
    limit = max(1, min(int(args.get("limit", 100)), 1000))
    return {"items": items[skip:skip + limit], "total": len(items),
            "has_more": skip + limit < len(items), "next_cursor": None}


def _vectors(args: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """The call's supplied vector, in the shape `Session.create`, `update` and `search` take."""
    if args.get("vector") is None:
        return None
    from mantle.core.vectors import checked
    given = [{"values": args["vector"], "space_id": args.get("space_id"),
              "model_id": args.get("model_id")}]
    checked(given)                          # a vector refused is a ValueError: 422
    return given


def call(s: Session, name: str, args: Dict[str, Any], writer: Optional[Dict[str, Any]] = None) -> Any:
    """Answer the MCP tool ``name`` with ``args`` from the core, as `/artifacts` would; an error
    the op raises is refused as `refusal` maps it. ``writer`` (the MCP session and client) is
    kept as the server-owned ``writer`` of each artifact a create or update writes."""
    try:
        return _call(s, name, args, {"writer": writer} if writer else None)
    except Exception as exc:                # noqa: BLE001 - a fault is raised as it was
        refused = refusal(exc)
        if refused is None or refused is exc:
            raise
        raise refused from None


def _call(s: Session, name: str, args: Dict[str, Any], kept: Optional[Dict[str, Any]] = None) -> Any:
    if name == "list_artifacts":
        kinds = args.get("content_type")
        kinds = [kinds] if isinstance(kinds, str) else list(kinds or [])
        nodes = (s.visible(kinds, action=args.get("action") or "read") if kinds else s.roots())
        return _page([as_artifact(n) for n in nodes], args)
    if name == "search":
        size = max(1, min(int(args.get("size", 10) or 10), 50))
        given = _vectors(args)
        found = s.search(str(args["query"]), limit=size,
                         vector=given[0]["values"] if given else None,
                         space_id=given[0]["space_id"] if given else None)
        return {"results": [_result(s, n) for n in found], "total": len(found)}
    if name == "list_links":
        rel = args.get("relationship")
        links = [dict(as_artifact(k), relationship=k["relationship"], direction=k["direction"])
                 for k in s.links(args["artifact_id"], args.get("direction") or "both")
                 if not rel or k["relationship"] == rel]
        return _page(links, args)
    if name == "remove_links":
        return s.unlink(args["artifact_id"], args["relationship"])
    if name == "get_artifact":
        return as_artifact(s.read(args["artifact_id"]))
    if name == "get_children":
        container = args["artifact_id"]
        limit = max(1, min(int(args.get("limit", 100)), 1000))
        after = args.get("cursor") if isinstance(args.get("cursor"), str) else ""
        skip = max(0, int(args.get("offset", 0) or 0))
        kw = {"content_type": args.get("content_type"),
              "archived": args.get("state") == STATE_ARCHIVED}
        page = s.list(container, after=after, limit=limit, skip=skip, **kw)
        items = [as_artifact(n, container) for n in page["items"]]
        if args.get("with_links") is True:
            for item in items:
                item["links"] = {k["relationship"]: k["id"] for k in s.links(item["id"], "out")}
        return {"items": items, "total": None, "has_more": page["next"] is not None,
                "next_cursor": page["next"]}
    if name == "create_artifact" and args.get("source_artifact_id"):
        # An existing artifact into a container: linked under its name when one is given, else held.
        container, source = args.get("container_id"), args["source_artifact_id"]
        if args.get("relationship"):
            return as_artifact(s.link(container, args["relationship"], source), container)
        return as_artifact(s.place(container, source), container)
    if name == "create_artifact":
        ctx = _context(args.get("context"))
        if args.get("name") and not ctx.get("title"):
            ctx["title"] = args["name"]
        if args.get("description") and not ctx.get("description"):
            ctx["description"] = args["description"]
        # An identity names the person's own artifact for a thing (`artifact_identity`): the same
        # identity again writes that artifact, and makes no second one.
        nid = (derive_artifact_id(s.principal, str(args["identity"]))
               if args.get("identity") else None)
        if nid and s.core.store.node(nid) is not None:
            named = "context" in args or args.get("name") or args.get("description")
            made = s.update(nid, content=args.get("content"), vectors=_vectors(args),
                            context=ctx if named else None, generation=args.get("generation"), bookkept=kept)
        else:
            made = s.create(
                content_type=args.get("content_type") or "text/markdown", context=ctx,
                content=args.get("content"), parent=args.get("container_id") or None,
                node_id=nid, vectors=_vectors(args), generation=args.get("generation"), bookkept=kept)
        return as_artifact(made, args.get("container_id"))
    if name == "update_artifact":
        aid = args["artifact_id"]
        state = args.get("state")
        tag = args.get("if_match")
        changes = ("context" in args or "content" in args or args.get("vector") is not None
                   or args.get("generation") is not None)
        try:
            node = (s.update(aid, context=_context(args["context"]) if "context" in args else None,
                             content=args.get("content"), vectors=_vectors(args),
                             if_match=tag.strip('"') if isinstance(tag, str) else None,
                             generation=args.get("generation"), bookkept=kept)
                    if changes else None)
        except Stale as exc:
            current = as_artifact(s.read(aid))
            raise HTTPException(412, {"message": "The artifact changed since that version.",
                                      "current": current},
                                headers={"ETag": f'"{exc.current}"'}) from None
        if state == STATE_ARCHIVED:
            node = s.archive(aid)          # kept for good; only delete goes to Trash
        elif state == STATE_LIVE and s.read(aid).get("state") == STATE_ARCHIVED:
            kept = s.core.store.kept_among([aid])
            node = (s.unarchive if kept else s.untrash)(aid)
        return as_artifact(node or s.read(aid))
    if name == "append_to_artifact":
        aid = args["artifact_id"]
        out: Dict[str, Any] = {"id": aid}
        texts = ([str(args["text"])] if args.get("text") is not None else []) \
            + [str(c) for c in (args.get("chunks") or [])]
        if texts:
            out = s.append_many(aid, texts)
        if args.get("finalise") is True:
            out = {**out, **s.finalise(aid)}
        return out
    if name == "delete_artifact":
        s.delete(args["artifact_id"])
        return {"id": args["artifact_id"], "deleted": True}
    raise KeyError(name)
