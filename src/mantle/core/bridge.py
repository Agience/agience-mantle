"""The `/artifacts` routes, answered by the core for a node only the core holds.

The web reads and writes the core (`core/router.py`), but the persona servers still call Mantle
through `/artifacts`: an id the web made exists only on the core, so those routes found nothing
and answered 404 (an MCP server "not found", a workflow whose run had nowhere to go). Each route
below answers from the core, as the caller, in `/artifacts`' own shapes (`core/artifacts.py`),
when the current store has no such artifact and the core holds it.
An id the current store holds is the current store's, unchanged. Each route asks `core_session`
first: the caller's core session when the id is a node only the core holds, else None.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from fastapi import HTTPException

from mantle.core.artifacts import as_artifact
from mantle.core.service import NotFound, Session


def _session(auth) -> Optional[Session]:
    from mantle.core.router import open_core, session_of
    core = open_core()
    return session_of(auth, core) if core is not None else None


def _core_holds(node_id: str) -> bool:
    from mantle.core.router import open_core
    core = open_core()
    return bool(node_id) and core is not None and core.store.node(str(node_id)) is not None


def core_only(store_db, node_id: Optional[str]) -> bool:
    """Is `node_id` a node only the core holds: the core has it and the current store has no
    such artifact? Asked of the raw rows (`_store_holds`), so a body the caller cannot open is
    still an artifact the store holds."""
    if not node_id or not _core_holds(node_id):
        return False
    return not _store_holds(store_db, [str(node_id)])


def core_only_among(store_db, ids) -> set:
    """Of `ids`, the nodes only the core holds, as `core_only` decides each, in a few chunked reads:
    the core's nodes among them, less those the current store holds (`_store_holds`)."""
    from mantle.core.router import open_core
    core = open_core()
    ids = list(dict.fromkeys(str(i) for i in ids if i))
    if core is None or not ids:
        return set()
    held = {n.id for n in core.store.nodes(ids)}
    return held - _store_holds(store_db, held) if held else set()


def _store_holds(store_db, ids) -> set:
    """Of `ids`, those the current store has an artifact for as `_find_artifact` finds one: a
    version that is not archived by its id, else the newest live version of a root by that id.
    Raw rows in chunked reads; nothing is opened."""
    from mantle.db.backend import find_newest_by_roots, get_raw_artifacts
    ids = list(ids)
    found = {str(i) for i, doc in get_raw_artifacts(store_db, ids).items()
             if doc and doc.get("state") != "archived"}
    rest = [i for i in ids if i not in found]
    if rest:
        found |= {str(i) for i in find_newest_by_roots(store_db, rest)}
    return found


def core_session(auth, store_db, artifact_id: Optional[str]) -> Optional[Session]:
    """The caller's core session when `artifact_id` is a node only the core holds (the current
    store has no such artifact), else None."""
    return _session(auth) if core_only(store_db, artifact_id) else None


def _found(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except NotFound:
        raise HTTPException(404, "Not found") from None
    except ValueError as bad:
        raise HTTPException(422, str(bad)) from None


def _context(raw: Any) -> Dict[str, Any]:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    try:
        got = json.loads(raw)
    except (TypeError, ValueError):
        raise HTTPException(422, "context is a JSON object") from None
    if not isinstance(got, dict):
        raise HTTPException(422, "context is a JSON object")
    return got


def read(s: Session, artifact_id: str) -> Dict[str, Any]:
    """`GET /artifacts/{id}`, its `collection_id` the container it was made in when the caller
    reads that too, so a persona makes what belongs beside it there (a workflow's Runs)."""
    node = _found(s.read, artifact_id)
    home = s.core.store.made_by(artifact_id)
    doc = as_artifact(node, home if home and s.reach.can(home, "read") else None)
    count = len(_found(s.list, artifact_id, limit=200)["items"])
    return {**doc, "child_count": count, "has_children": count > 0}


def append(s: Session, artifact_id: str, texts: List[str]) -> Dict[str, Any]:
    """`POST /artifacts/{id}/segments`: the segments go onto the node itself, in order, in one
    write (`Session.append_many`). The answer is the last segment's number, how many were added
    and the stream's count, never the stream read back, so an append costs the same however long
    the stream is."""
    from mantle.core.service import StreamFinal
    try:
        added = _found(s.append_many, artifact_id, list(texts))
    except StreamFinal:
        raise HTTPException(409, "the stream is finalised; it takes no appends") from None
    return {"id": artifact_id, "segment": added["segment"], "added": added["added"],
            "stream": added["stream"]}


def finalise(s: Session, artifact_id: str) -> Dict[str, Any]:
    """`POST /artifacts/{id}/finalise`, in its own shape: the id and `{state, segments, sha256}`.
    A node never appended to has no stream: 409."""
    from mantle.core.service import NoStream
    try:
        return _found(s.finalise, artifact_id)
    except NoStream:
        raise HTTPException(409, "the artifact was never appended to; it has no stream to finalise") from None


def children(s: Session, artifact_id: str, *, content_type: Optional[str], limit: int,
             cursor: Optional[str], archived: bool, links: Optional[str]) -> Dict[str, Any]:
    """`GET /artifacts/{id}/children`: its members, or with `links` its typed links out."""
    if links:
        got = _found(s.links, artifact_id, "out")
        items = [dict(as_artifact(n), relationship=n["relationship"]) for n in got
                 if links == "*" or n["relationship"] == links
                 or n["relationship"].startswith(links + ".")]
        return {"items": items, "total": None, "has_more": False, "next_cursor": None}
    page = _found(s.list, artifact_id, after=cursor or "", limit=min(limit, 200),
                  content_type=content_type, archived=archived)
    items = [as_artifact(n, artifact_id) for n in page["items"]]
    return {"items": items, "total": None, "has_more": bool(page.get("next")),
            "next_cursor": page.get("next")}


def create(s: Session, body: Dict[str, Any]) -> Dict[str, Any]:
    """`POST /artifacts` into a container only the core holds: a new member, or with
    `source_artifact_id` an existing artifact held there too (or linked as `relationship`)."""
    container = body["container_id"]
    source = body.get("source_artifact_id")
    if source:
        if body.get("relationship"):
            _found(s.link, container, body["relationship"], source)
        else:
            _found(s.place, container, source, body.get("before_id"))
        return as_artifact(_found(s.read, source), container)
    ctx = _context(body.get("context"))
    if body.get("name") and "title" not in ctx:
        ctx["title"] = body["name"]
    if body.get("description") and "description" not in ctx:
        ctx["description"] = body["description"]
    if body.get("tags") and "tags" not in ctx:
        ctx["tags"] = list(body["tags"])
    node = _found(s.create, content_type=body.get("content_type") or "text/markdown",
                  context=ctx, content=body.get("content"), parent=container,
                  before=body.get("before_id"), generation=body.get("generation"))
    return as_artifact(node, container)


def update(s: Session, artifact_id: str, body: Dict[str, Any],
           if_match: Optional[str]) -> Dict[str, Any]:
    """`PATCH /artifacts/{id}`: its context and content (a context sent replaces the caller's
    keys, as `/artifacts` does); a `name` or `description` alone is written into the context."""
    from mantle.core.service import Stale
    ctx = None
    if body.get("context") is not None:
        ctx = _context(body["context"])
    named = {k2: body[k] for k, k2 in (("name", "title"), ("description", "description"))
             if body.get(k) is not None}
    if named:
        ctx = {**(ctx if ctx is not None else _found(s.read, artifact_id).get("context") or {}),
               **named}
    try:
        node = _found(s.update, artifact_id, context=ctx, content=body.get("content"),
                      if_match=if_match.strip('"') if if_match else None,
                      generation=body.get("generation"))
    except Stale as exc:
        raise HTTPException(412, {"current": exc.current}) from None
    return as_artifact(node)


def allows(s: Session, artifact_id: str, action: str) -> bool:
    """`GET /grants/my-access`: whether the caller may do `action` to the node."""
    try:
        return action in (s.read(artifact_id).get("allowed_actions") or ())
    except NotFound:
        return False
