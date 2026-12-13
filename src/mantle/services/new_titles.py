"""The title an artifact is shown by when its writer gives none.

A new empty artifact with no title is named after its type and numbered against the titles beside
it ("Untitled Markdown", "Untitled Markdown 2", ...), and a new workspace against the person's
other workspaces, so a list of new ones can be told apart. A save that blanks the title keeps a
name: the first line of the content, else the title it had, marked to take the first line the
content brings later. A title named after the type is marked `titled_by: "type"`: it is a
placeholder, and the first save that brings a content line and leaves that title as it is takes the
line (`settle`, on every core save). A client shows the title it reads.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, Optional

from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE

#: The name a workspace gets when it is created without one.
DEFAULT_WORKSPACE_NAME = "New workspace"
#: What a title derived from content is cut to.
TITLE_FROM_CONTENT_MAX = 80


def context_dict(context: Any) -> Optional[Dict[str, Any]]:
    """A context as a dict, or None when it is not a JSON object."""
    if isinstance(context, dict):
        return context
    if not context:
        return {}
    try:
        parsed = json.loads(context)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def shown_title(doc: Dict[str, Any]) -> str:
    """The title a document is shown by: its context's title, else its filename, else `name`."""
    ctx = context_dict(doc.get("context")) or {}
    return str(ctx.get("title") or ctx.get("filename") or doc.get("name") or "").strip()


def base_title(content_type: Optional[str]) -> str:
    """The unnumbered title of a new artifact of this type."""
    if content_type == WORKSPACE_CONTENT_TYPE:
        return DEFAULT_WORKSPACE_NAME
    label = ""
    if content_type:
        try:
            from mantle.services.types_service import resolve_type_definition
            resolved = resolve_type_definition(content_type)
            ui = (resolved.definition.get("ui") if resolved else None) or {}
            label = str(ui.get("label") or "").strip()
        except Exception:  # noqa: BLE001 - a missing type is named generically
            label = ""
    return f"Untitled {label or 'Artifact'}"


def next_free(base: str, existing: Iterable[str]) -> str:
    """`base` if no title in `existing` takes it, else `base 2`, `base 3`, ...: the first free one."""
    pattern = re.compile(rf"^{re.escape(base)}(?: (\d+))?$", re.IGNORECASE)
    taken = set()
    for title in existing:
        m = pattern.match(str(title or "").strip())
        if m:
            taken.add(int(m.group(1)) if m.group(1) else 1)
    n = 1
    while n in taken:
        n += 1
    return base if n == 1 else f"{base} {n}"


def needs_title(context_str: Optional[str], name: Optional[str], content: Optional[str]) -> bool:
    """A create is titled here when it is empty and its writer named it nowhere."""
    if (name or "").strip() or (content or "").strip():
        return False
    ctx = context_dict(context_str)
    if ctx is None:
        return False
    return not str(ctx.get("title") or ctx.get("filename") or "").strip()


#: The context key a title named after its type carries, valued TITLED_BY_TYPE: the title is a
#: placeholder, not one the writer gave.
TITLED_BY = "titled_by"
TITLED_BY_TYPE = "type"


def with_title(context_str: Optional[str], title: str) -> str:
    """The context with `title`, named after the type, so marked as a placeholder."""
    ctx = dict(context_dict(context_str) or {})
    ctx["title"] = title
    ctx[TITLED_BY] = TITLED_BY_TYPE
    return json.dumps(ctx)


#: Marks a title kept only because the save that blanked it had no content line: the next save
#: that brings a line and leaves that title as it is takes the line.
TITLE_FOLLOWS_CONTENT = "title_follows_content"


def first_line(content: Any) -> str:
    """The first non-blank line of the content, headings unmarked and cut, else ""."""
    text = content if isinstance(content, str) else ""
    for line in text.splitlines():
        line = re.sub(r"^#+\s*", "", line).strip()
        if line:
            return line[:TITLE_FROM_CONTENT_MAX]
    return ""


def title_from_content(content: Any, previous: str) -> str:
    """The first line of the content, headings unmarked, else `previous`, else "Untitled"."""
    return first_line(content) or previous.strip() or "Untitled"


def title_on_save(context_str: Optional[str], content: Optional[str], stored: Dict[str, Any]) -> Optional[str]:
    """The context a save stores, its title settled.

    A blank title takes the content's first line (the content sent, else the stored one). With no
    line to take, it keeps the title it had and is marked to follow the content: a later save that
    brings a line and leaves that title as it is takes the line, so the order the title and the
    content land in does not matter. A save that names another title clears the mark. A title named
    after the type is settled by `settle`. Any other context is returned as it came.
    """
    stored_ctx = context_dict(stored.get("context")) or {}
    if stored_ctx.get(TITLED_BY) == TITLED_BY_TYPE:
        sent = stored_ctx if context_str is None else context_dict(context_str)
        if sent is not None and str(sent.get("title") or "").strip():
            out = settle(stored_ctx, sent,
                         content if content is not None else stored.get("content"),
                         stored.get("content_type"))
            return json.dumps(out) if context_str is not None or out != sent else context_str
    waiting = bool(stored_ctx.get(TITLE_FOLLOWS_CONTENT))
    ctx = context_dict(context_str)
    if context_str is None:
        if not (waiting and first_line(content)):
            return context_str
        ctx = stored_ctx
    if not ctx or "title" not in ctx:
        return context_str
    title = str(ctx.get("title") or "").strip()
    previous = shown_title(stored)
    marked = waiting or bool(ctx.get(TITLE_FOLLOWS_CONTENT))
    if title and not marked:
        return context_str
    ctx = {k: v for k, v in ctx.items() if k != TITLE_FOLLOWS_CONTENT}
    if title and title != previous:
        return json.dumps(ctx)
    line = first_line(content if content is not None else stored.get("content"))
    if line:
        ctx["title"] = line
    else:
        ctx["title"] = title or previous or "Untitled"
        ctx[TITLE_FOLLOWS_CONTENT] = True
    return json.dumps(ctx)


_MARKS = (TITLED_BY, TITLE_FOLLOWS_CONTENT)


def placeholder(ctx: Dict[str, Any]) -> bool:
    """Is this context's title a placeholder: named after its type, or kept only until the content
    brings a line?"""
    return ctx.get(TITLED_BY) == TITLED_BY_TYPE or bool(ctx.get(TITLE_FOLLOWS_CONTENT))


def settle(stored: Dict[str, Any], ctx: Dict[str, Any], content: Any,
           content_type: Optional[str] = None) -> Dict[str, Any]:
    """The context a save writes, its title settled, for a node whose stored title is a
    placeholder (`placeholder`). A save that names another title keeps it and drops the mark; a
    save that leaves the title and brings a content line takes the line as the title and drops the
    mark; else the title stays a placeholder. Only text content names a title: a type whose content
    is data (JSON, a file) keeps its placeholder until its writer names it. Any other node's
    context is returned as it came."""
    if not placeholder(stored) or (content_type and not content_type.startswith("text/")):
        return ctx
    plain = {k: v for k, v in ctx.items() if k not in _MARKS}
    title = str(ctx.get("title") or "").strip()
    if title and title != str(stored.get("title") or "").strip():
        return plain
    line = first_line(content)
    if not line:
        return {**ctx, **{k: stored[k] for k in _MARKS if k in stored}}
    return {**plain, "title": line}


def name_as_shown(doc: Any) -> Any:
    """Set an outgoing document's `name` to the title it is shown by, in place, so a client that
    lists by `name` (a workspace or collection picker) shows the same title as one that reads the
    context. A document with no title keeps the `name` it has."""
    if isinstance(doc, dict):
        title = shown_title(doc)
        if title:
            doc["name"] = title
    return doc
