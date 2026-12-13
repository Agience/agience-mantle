"""A type's merge rule: how a fork of one of its artifacts settles with no person.

A type may declare under ``merge`` how each field of two versions written apart combines:

    "merge": {"tags": "union", "content": "latest"}

A key names a context field, or ``content`` for the body. ``union`` keeps every item of both lists,
the local version's first; ``latest`` takes the value of the version written later. A field the rule
does not name takes the later version's value too. The nearest type in the content type's lineage
that declares a well-formed rule gives it; a type with none leaves its forks for a person to settle.
"""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, List, Optional

HOWS = ("union", "latest")


def rule_of(content_type: Any) -> Optional[Dict[str, str]]:
    """The ``merge`` rule the platform's types give ``content_type``, or None."""
    from mantle.services import type_offers as T
    ct = T._normalize(content_type)
    if not ct:
        return None
    with T._lock:
        if not T._definitions:
            return None
        for link in T._lineage(ct):
            declared = (T._definitions.get(link) or {}).get("merge")
            if declared is not None and not problems(declared):
                return copy.deepcopy(declared)
    return None


def problems(rule: Any) -> List[str]:
    """What is wrong with a ``merge`` block; empty when it is well formed."""
    if not isinstance(rule, dict) or not rule:
        return ["merge is a map of field to how it combines"]
    return [f"merge.{k} is one of {', '.join(HOWS)}" for k, v in rule.items()
            if not isinstance(k, str) or v not in HOWS]


def _opened(doc: Dict[str, Any]) -> Dict[str, Any]:
    from mantle.db import doc_boundary
    out = dict(doc)
    doc_boundary.decrypt_artifact_content(out, strict=True)
    return out


def _ctx(doc: Dict[str, Any]) -> Dict[str, Any]:
    ctx = doc.get("context")
    if isinstance(ctx, str):
        try:
            ctx = json.loads(ctx)
        except ValueError:
            return {}
    return dict(ctx) if isinstance(ctx, dict) else {}


def _union(mine: Any, theirs: Any) -> Any:
    if not isinstance(mine, list) or not isinstance(theirs, list):
        return mine if theirs is None else theirs
    out = list(mine)
    for item in theirs:
        if item not in out:
            out.append(item)
    return out


def merged(local: Dict[str, Any], fork: Dict[str, Any], rule: Dict[str, str]) -> Dict[str, Any]:
    """The ``context`` and ``content`` that settle ``fork`` against ``local`` (both stored docs,
    opened here) under ``rule``, as ``settle_fork`` takes them."""
    mine, theirs = _opened(local), _opened(fork)
    later_is_theirs = str(theirs.get("modified_time") or "") > str(mine.get("modified_time") or "")
    base = theirs if later_is_theirs else mine
    ctx, content = _ctx(base), base.get("content")
    for field, how in rule.items():
        if how != "union":
            continue
        if field == "content":
            content = _union(mine.get("content"), theirs.get("content"))
        else:
            value = _union(_ctx(mine).get(field), _ctx(theirs).get(field))
            if value is not None:
                ctx[field] = value
    as_string = isinstance(local.get("context"), str)
    return {"context": json.dumps(ctx) if as_string else ctx, "content": content}
