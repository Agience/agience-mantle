"""The home lane: an owner's private collections reach their own home node, sealed to it.

The Merkle leaves carry the public set only (`sync._private_set` withholds every grant-gated
collection). An owner's enrolled home node still needs that owner's private rows, so the origin
publishes one more object per enrolled home node, `mesh/lane/<node>.age`: the owner's private
rows, sealed with age to the recipient the home node gave at enrolment. Only the holder of that
identity opens it; every other peer sees ciphertext.

What a lane carries, for the owner who enrolled the node:

- every grant on a collection the owner reaches, and every grant the owner holds, in any state,
  so a revoke travels the same way as the grant it ends;
- each collection the owner reaches, with its members;
- every edge between two of those rows, so membership and order arrive with them.

A home node is scoped to its owner: with a lane identity configured it pulls no peer leaves, only
its lane. Other content reaches it on demand (`sync.resolve`) inside the demand envelope.

Grants are signed as on the leaves (`sync._published`), and the home node applies the lane through
`sync._apply_artifacts`, so an unsigned or altered grant is refused there as on any other path.

Registration is a per-box row (`HOME_NODE_CT`, in `sync._OP_EXCLUDE`) written at enrolment
(`services.home_enrol.export_bundle` with a node id). A home node pulls its lane when
`MANTLE_HOME_LANE_IDENTITY` names its identity file, which must be private to its owner.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import stat
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

#: The per-box registration row of an enrolled home node. Never replicated.
HOME_NODE_CT = "application/vnd.agience.home-node+json"

#: The env var naming this node's lane identity file (an age `AGE-SECRET-KEY-1…` line).
IDENTITY_ENV = "MANTLE_HOME_LANE_IDENTITY"

_LANE_PREFIX = "mesh/lane/"
_PAGE = 5000


class LaneRefused(RuntimeError):
    """A lane cannot be published or opened; the message says why."""


def lane_key(node: str) -> str:
    """The plane key of `node`'s lane."""
    node = str(node or "").strip()
    if not node or "/" in node or node.startswith("."):
        raise LaneRefused("a home node id is a plain name")
    return _LANE_PREFIX + node + ".age"


def _reg_id(node: str) -> str:
    return "home-node:" + str(node)


def is_home_node() -> bool:
    """True when this node pulls a lane (`MANTLE_HOME_LANE_IDENTITY` is set): it is an owner's home
    node, scoped to that owner's lane rather than to the peers' leaves."""
    return bool((os.getenv(IDENTITY_ENV) or "").strip())


def register(store, owner: str, node: str, recipient: str) -> Dict[str, Any]:
    """Record `node` as `owner`'s home node, sealed to `recipient`. Idempotent per node."""
    from mantle.mesh import sync
    from mantle.search.mantle.threshold_custody import check_recipient

    lane_key(node)
    if not owner:
        raise LaneRefused("a home node is registered to an owner")
    doc = {"id": _reg_id(node), "content_type": HOME_NODE_CT, "owner": str(owner),
           "node": str(node), "recipient": check_recipient(recipient)}
    sync._put_op(store, doc)
    return doc


def registrations(store) -> List[Dict[str, Any]]:
    """Every home node registered on this box."""
    rows = store.artifacts.list_artifacts(content_type=HOME_NODE_CT) or []
    return [r for r in rows if r.get("owner") and r.get("node") and r.get("recipient")]


def lane_rows(store, owner: str) -> List[Dict[str, Any]]:
    """The rows `owner`'s home node receives: grants (any state) and reached collections."""
    from mantle.db import access
    from mantle.mesh import sync

    la, db = access._api(), access._DB(store)
    grants: Dict[str, Dict[str, Any]] = {}
    for g in la._grant_docs_by(db, "grantee_id", str(owner)):
        grants[str(g["id"])] = g
    reached = sorted(access.reachable_collections(store, owner))
    for rid in reached:
        for g in la._grant_docs_by(db, "resource_id", rid):
            grants[str(g["id"])] = g
    ids: List[str] = []
    v = sync._vertices(store)
    for root in reached:
        ids.append(root)
        if v is None:
            continue
        after = ""
        while True:
            page = v.page_by_origin_root(root, after=after, limit=_PAGE)
            if not page:
                break
            ids.extend(str(m) for m in page)
            after = page[-1]
            if len(page) < _PAGE:
                break
    docs = store.artifacts.get_many(dict.fromkeys(ids)) if ids else {}
    rows = list(grants.values()) + [docs[i] for i in dict.fromkeys(ids) if i in docs]
    rows = [d for d in rows if sync._is_replicated(d.get("content_type"))
            and not str(d.get("id")).startswith(sync._KEY_ROW_PREFIX)]
    return rows + _edges_among(store, [str(d["id"]) for d in rows])


def _edges_among(store, ids: List[str]) -> List[Dict[str, Any]]:
    """The edges whose two ends are both in `ids`, as wire records (`{"f","t","label","props"}`,
    the shape `sync._apply_edges` takes). An edge to a row the lane does not carry stays out."""
    from mantle.mesh import sync

    g = sync._edges(store)
    if g is None or not ids:
        return []
    inside, out = set(ids), []
    for src, edges in g.edges_of_many(ids, direction="out").items():
        for e in edges:
            if e["dst"] not in inside:
                continue
            props = dict(e.get("props") or {})
            for k in ("force", "propagate", "is_origin", "order_key"):
                if e.get(k) is not None:
                    props[k] = e[k]
            out.append({"f": src, "t": e["dst"], "label": e["label"], "props": props})
    return out


def _sort_key(d: Dict[str, Any]) -> tuple:
    return (str(d.get("id") or ""), str(d.get("f") or ""), str(d.get("t") or ""),
            str(d.get("label") or ""))


def publish_lanes(store, plane=None) -> Dict[str, Any]:
    """Seal and put each registered home node's lane. Unchanged lanes are not put again."""
    from mantle.mesh import sync
    from mantle.mesh.authority import signing_key
    from mantle.search.mantle.threshold_custody import seal

    regs = registrations(store)
    if not regs:
        return {"lanes": 0, "put": 0}
    plane = plane if plane is not None else sync._mesh_s3(store)
    if plane is None:
        return {"lanes": len(regs), "put": 0, "reason": "no plane"}
    akey = signing_key()
    put = 0
    for reg in regs:
        rows = sorted(lane_rows(store, reg["owner"]), key=_sort_key)
        body = "\n".join(json.dumps(sync._published(d, akey), separators=(",", ":"),
                                    sort_keys=True, ensure_ascii=False) for d in rows).encode("utf-8")
        digest = hashlib.sha256(body + reg["recipient"].encode("ascii")).hexdigest()
        if reg.get("lane_digest") == digest and plane.exists(lane_key(reg["node"])):
            continue
        plane.put(lane_key(reg["node"]), seal(body, reg["recipient"]))
        sync._put_op(store, {**reg, "lane_digest": digest})
        put += 1
    return {"lanes": len(regs), "put": put}


def read_identity(path: str) -> str:
    """This node's lane identity from `path`, which must be private to its owner on POSIX."""
    from mantle.search.mantle.threshold_custody import identity_from_file

    if os.name == "posix":
        mode = stat.S_IMODE(os.stat(path).st_mode)
        if mode & 0o077:
            raise LaneRefused("the lane identity file is readable by others; chmod 600 it")
    return identity_from_file(path)


def write_identity(path: str, identity: str) -> None:
    """Write a lane identity to `path`, created private to its owner."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(identity.strip() + "\n")
    if os.name == "posix":
        os.chmod(path, 0o600)


def pull_lane(store, identity: Optional[str] = None, plane=None, *,
              node: Optional[str] = None) -> Dict[str, Any]:
    """Open this node's lane and apply it. No identity configured is no lane, not an error."""
    from mantle.mesh import sync
    from mantle.search.mantle.threshold_custody import open_sealed

    if identity is None:
        path = (os.getenv(IDENTITY_ENV) or "").strip()
        if not path:
            return {"lane": "none"}
        identity = read_identity(path)
    plane = plane if plane is not None else sync._mesh_s3(store)
    if plane is None:
        return {"lane": "no plane"}
    raw = plane.get(lane_key(node or sync._node_id()))
    if raw is None:
        return {"lane": "absent"}
    try:
        body = open_sealed(raw, identity)
    except Exception:
        raise LaneRefused("this node's identity does not open its lane") from None
    rows = [json.loads(line) for line in body.decode("utf-8").splitlines() if line.strip()]
    stats: Dict[str, int] = {}
    applied = sync._apply_artifacts(store, rows, stats=stats) if rows else 0
    edges = sync._apply_edges(store, rows) if rows else 0
    return {"lane": "applied", "rows": len(rows), "applied": applied, "edges": edges, **stats}


def round_(store) -> Dict[str, Any]:
    """Publish this box's registered lanes, then pull its own. A fault is logged, never raised:
    the lane must not stop the round it rides on."""
    out: Dict[str, Any] = {}
    for name, fn in (("publish", publish_lanes), ("pull", pull_lane)):
        try:
            out[name] = fn(store)
        except Exception as exc:                      # noqa: BLE001
            log.error("home lane %s failed: %s", name, type(exc).__name__)
            out[name] = {"error": type(exc).__name__}
    return out
