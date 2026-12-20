"""Needs you (Pharos design/feed.md, "Two bands"): whether a feed row names the person in an action
it is waiting for, and the reason the feed gives.

One rule over the row's own fields, for every type: a row is waiting while its type's workflow
state does not close it and it carries no signature, and it waits on the person when a field that
names whom it waits on names them, or it is in their Inbox and its type has a workflow (a notice
put there for them, open until done). What the person keeps in their Inbox, of a type with no
workflow, waits on no one.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Iterable, Optional

#: The fields that name whom a row waits on, each with the reason the feed gives, first match wins.
NAMING = (
    ("grantor", "asks your approval"),
    ("assignee", "assigned to you"),
    ("for", "for you"),
    ("mentions", "you are mentioned"),
)
#: The reason for a row in the person's Inbox.
IN_INBOX = "in your Inbox"


def _object(value: Any) -> Dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def fields_of(row: Dict[str, Any]) -> Dict[str, Any]:
    """The row's own fields: its content when that is a JSON object, under its context."""
    return {**_object(row.get("content")), **_object(row.get("context"))}


def _closed(content_type: str, fields: Dict[str, Any]) -> bool:
    if fields.get("sig"):
        return True                      # a signed request is answered
    flow = _flow(content_type) or {}
    state = fields.get(flow.get("field") or "")
    return bool((flow.get("states") or {}).get(state, {}).get("closes")) if state else False


def _flow(content_type: str) -> Optional[Dict[str, Any]]:
    from mantle.services.workflow import workflow_of
    return workflow_of(content_type)


def why(row: Dict[str, Any], me: Iterable[str], inbox: Optional[str] = None) -> Optional[str]:
    """The reason `row` needs the person whose principal (and roles) `me` holds, or None. `inbox` is
    their Inbox collection."""
    fields = fields_of(row)
    if _closed(str(row.get("content_type") or ""), fields):
        return None
    names = {str(m) for m in me if m}
    for field, reason in NAMING:
        value = fields.get(field)
        if any(str(v) in names for v in (value if isinstance(value, list) else [value]) if v):
            return reason
    in_inbox = inbox and row.get("collection_id") == inbox
    return IN_INBOX if in_inbox and _flow(str(row.get("content_type") or "")) else None
