"""What the owner of a node only the core holds is shown before sharing it.

Origin shows the owner of an item its parent chain and the grants on it and on those parents before
an invite or a grant is made, and the make names the digest of what was shown, so a share is never
made on a picture that changed underneath it (review 15). Origin's replica never sees a node only
the core holds, so for one of those the core answers instead, in the same shape: its parents, as
the core's containment holds them; the active grants on it and on them, as this store holds them;
and the digest, which `POST /grants` checks again for a core-only item.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from mantle.core import shard

#: How far up the containment the preview walks.
MAX_DEPTH = 16


def _iso(ts: Optional[float]) -> Optional[str]:
    if not ts:
        return None
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat(timespec="seconds")


def _parents(store, node_id: str) -> List[str]:
    """The node's containers, nearest first: the origin edge's container at each step, else the
    first container."""
    out: List[str] = []
    at, top = node_id, shard.root_of(store)
    for _ in range(MAX_DEPTH):
        edges = [e for e in store.parents(at) if e.src != top]
        if not edges:
            break
        edge = next((e for e in edges if e.origin), edges[0])
        if edge.src in out or edge.src == node_id:
            break
        out.append(edge.src)
        at = edge.src
    return out


def _grantees(db, ids: List[str]) -> List[Dict[str, Any]]:
    from mantle.db.backend import get_grants_for_collection
    from mantle.db import reach_journal

    rows = []
    for rid in ids:
        for g in get_grants_for_collection(db, rid):
            entry = reach_journal.grant_entry(g)
            if entry["state"] != "active":
                continue
            rows.append({"resource_id": rid, "grantee_id": entry["grantee_id"],
                         "grantee_type": entry["grantee_type"], "effect": entry["effect"],
                         "actions": entry["actions"],
                         "target_kind": (entry.get("target") or {}).get("kind")})
    return sorted(rows, key=lambda r: (r["resource_id"], r["grantee_type"], r["grantee_id"]))


def _detail(store, node_id: str, grantees: int = 0) -> Dict[str, Any]:
    node = store.node(node_id)
    return {"id": node_id, "creator": store.made_by(node_id) or "",
            "created_at": _iso(getattr(node, "created_at", None)),
            "members": len(store.children(node_id, limit=1000)), "grantees": grantees}


def digest(resource_id: str, parents: List[str], grantees: List[Dict[str, Any]]) -> str:
    text = json.dumps({"resource_id": resource_id, "parents": parents, "grantees": grantees},
                      sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def preview(db, core, resource_id: str) -> Dict[str, Any]:
    """The preview of `resource_id`, a node only the core holds, in Origin's preview shape."""
    store = core.store
    parents = _parents(store, resource_id)
    grantees = _grantees(db, [resource_id, *parents])
    own = sum(1 for g in grantees if g["resource_id"] == resource_id)
    return {"resource_id": resource_id, "parents": parents,
            "parent_details": [_detail(store, p) for p in parents],
            "resource_detail": _detail(store, resource_id, own),
            "grantees": grantees, "preview": digest(resource_id, parents, grantees)}
