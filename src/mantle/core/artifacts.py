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
from typing import Any, Dict, List, Optional

from fastapi import HTTPException

from mantle.core.service import NotFound, Session, Stale
from mantle.search.field_filters import QueryFilterError
from mantle.services.artifact_identity import derive_artifact_id
from mantle.db.constants import STATE_ARCHIVED, STATE_LIVE

#: The MCP tools the core answers; every other tool stays on the current store.
TOOLS = frozenset({"get_artifact", "get_children", "create_artifact", "update_artifact",
                   "delete_artifact", "list_artifacts", "search", "list_links", "remove_links",
                   "append_to_artifact"})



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


def _found(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except NotFound:
        raise HTTPException(404, "not found") from None


def _page(items: List[Dict[str, Any]], args: Dict[str, Any]) -> Dict[str, Any]:
    """``items`` as one offset page of ``args``' ``limit``."""
    skip = max(0, int(args.get("offset", 0) or 0))
    limit = max(1, min(int(args.get("limit", 100)), 1000))
    return {"items": items[skip:skip + limit], "total": len(items),
            "has_more": skip + limit < len(items), "next_cursor": None}


def _made(fn, *args):
    try:
        return _found(fn, *args)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


def _vectors(args: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """The call's supplied vector, in the shape `Session.create`, `update` and `search` take."""
    if args.get("vector") is None:
        return None
    from mantle.api.vectors import VectorIngressError
    from mantle.core.vectors import checked
    given = [{"values": args["vector"], "space_id": args.get("space_id"),
              "model_id": args.get("model_id")}]
    try:
        checked(given)
    except VectorIngressError as exc:
        raise HTTPException(422, str(exc)) from None
    return given


def call(s: Session, name: str, args: Dict[str, Any]) -> Any:
    """Answer the MCP tool ``name`` with ``args`` from the core, as `/artifacts` would."""
    if name == "list_artifacts":
        kinds = args.get("content_type")
        kinds = [kinds] if isinstance(kinds, str) else list(kinds or [])
        nodes = (s.visible(kinds, action=args.get("action") or "read") if kinds else s.roots())
        return _page([as_artifact(n) for n in nodes], args)
    if name == "search":
        size = max(1, min(int(args.get("size", 10) or 10), 50))
        given = _vectors(args)
        try:
            found = s.search(str(args["query"]), limit=size,
                             vector=given[0]["values"] if given else None,
                             space_id=given[0]["space_id"] if given else None)
        except QueryFilterError as exc:
            raise HTTPException(400, str(exc)) from None
        return {"results": [_result(s, n) for n in found], "total": len(found)}
    if name == "list_links":
        rel = args.get("relationship")
        links = [dict(as_artifact(k), relationship=k["relationship"], direction=k["direction"])
                 for k in _found(s.links, args["artifact_id"], args.get("direction") or "both")
                 if not rel or k["relationship"] == rel]
        return _page(links, args)
    if name == "remove_links":
        return _found(s.unlink, args["artifact_id"], args["relationship"])
    if name == "get_artifact":
        return as_artifact(_found(s.read, args["artifact_id"]))
    if name == "get_children":
        container = args["artifact_id"]
        limit = max(1, min(int(args.get("limit", 100)), 1000))
        after = args.get("cursor") if isinstance(args.get("cursor"), str) else ""
        skip = max(0, int(args.get("offset", 0) or 0))
        kw = {"content_type": args.get("content_type"),
              "archived": args.get("state") == STATE_ARCHIVED}
        while skip:
            page = _found(s.list, container, after=after, limit=min(skip, 1000), **kw)
            skip = 0 if page["next"] is None else skip - len(page["items"])
            after = page["next"] or ""
            if page["next"] is None:
                return {"items": [], "total": None, "has_more": False, "next_cursor": None}
        page = _found(s.list, container, after=after, limit=limit, **kw)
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
            return as_artifact(_made(s.link, container, args["relationship"], source), container)
        return as_artifact(_made(s.place, container, source), container)
    if name == "create_artifact":
        ctx = _context(args.get("context"))
        if args.get("name") and not ctx.get("title"):
            ctx["title"] = args["name"]
        # An identity names the person's own artifact for a thing (`artifact_identity`): the same
        # identity again writes that artifact, and makes no second one.
        nid = (derive_artifact_id(s.principal, str(args["identity"]))
               if args.get("identity") else None)
        if nid and s.core.store.node(nid) is not None:
            made = _found(lambda: s.update(nid, content=args.get("content"), vectors=_vectors(args),
                         context=ctx if "context" in args or args.get("name") else None))
        else:
            made = _found(lambda: s.create(
                content_type=args.get("content_type") or "text/markdown", context=ctx,
                content=args.get("content"), parent=args.get("container_id") or None,
                node_id=nid, vectors=_vectors(args)))
        return as_artifact(made, args.get("container_id"))
    if name == "update_artifact":
        aid = args["artifact_id"]
        state = args.get("state")
        tag = args.get("if_match")
        changes = "context" in args or "content" in args or args.get("vector") is not None
        try:
            node = (_found(lambda: s.update(
                aid, context=_context(args["context"]) if "context" in args else None,
                content=args.get("content"), vectors=_vectors(args),
                if_match=tag.strip('"') if isinstance(tag, str) else None))
                    if changes else None)
        except Stale as exc:
            current = as_artifact(_found(s.read, aid))
            raise HTTPException(412, {"message": "The artifact changed since that version.",
                                      "current": current},
                                headers={"ETag": f'"{exc.current}"'}) from None
        if state == STATE_ARCHIVED:
            node = _found(s.archive, aid)          # kept for good; only delete goes to Trash
        elif state == STATE_LIVE and _found(s.read, aid).get("state") == STATE_ARCHIVED:
            kept = s.core.store.kept_among([aid])
            node = _found(s.unarchive if kept else s.untrash, aid)
        return as_artifact(node or _found(s.read, aid))
    if name == "append_to_artifact":
        aid = args["artifact_id"]
        out: Dict[str, Any] = {"id": aid}
        if args.get("text") is not None:
            from mantle.core.service import StreamFinal
            try:
                out = _found(s.append, aid, str(args["text"]))
            except StreamFinal:
                raise HTTPException(409, "the artifact is finalised; it takes no appends") from None
        if args.get("finalise") is True:
            out = {**out, **_found(s.finalise, aid)}
        return out
    if name == "delete_artifact":
        _found(s.delete, args["artifact_id"])
        return {"id": args["artifact_id"], "deleted": True}
    raise KeyError(name)
