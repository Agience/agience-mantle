"""The home lane: an owner's private collections travel between the origin and the owner's home
node, sealed to the node that receives them.

The Merkle leaves carry the public set only (`sync._private_set` withholds every grant-gated
collection). An owner's home node still needs that owner's private rows, and the origin needs the
rows the owner writes on the home node, so each end publishes one more object per lane,
`mesh/lane/<sender>/<receiver>.age`, sealed with age to the receiver's recipient. Only the holder
of that identity opens it; every other peer sees ciphertext.

A lane is described on each end by a per-box registration row (`HOME_NODE_CT`, in
`sync._OP_EXCLUDE`) naming the owner, the node at the other end and that node's recipient. The
origin's row for a home node is written at enrolment (`services.home_enrol.export_bundle` with a
node id); the home node's row for its origin carries `upstream` and is written when it enrols
(`system.enrol_home`). A node with an upstream row is that owner's home node: it pulls no peer
leaves, only its lane, and other content reaches it on demand (`sync.resolve`) inside the demand
envelope. Each node opens the lanes sealed to it with its lane identity, the file
`MANTLE_HOME_LANE_IDENTITY` names, which must be private to its owner.

What the origin's lane carries, for the owner who enrolled the node:

- every grant on a collection the owner reaches, and every grant the owner holds, in any state,
  so a revoke travels the same way as the grant it ends;
- each collection the owner reaches, with its members;
- every edge between two of those rows, so membership and order arrive with them.

The home node's lane carries the rows of that lane it wrote itself, and the edges among them. The
origin applies them as the owner's writes (`owners_writes`): a row the owner may update there, or a
new row its owner created in a container where the owner may create. Anything else is refused and
counted, and so is every grant the home node wrote: a grant takes effect only signed by the origin's
authority key, which a home node does not hold. A share or an invite the owner made on the home
node is written there `pending` (`authority.signs_elsewhere`), and reaches the origin as a request
(`signed_requests`): where the owner may administer its resource, the origin writes its own grant,
active, narrowed to what the owner holds and naming the request it answers. A row has one writer, so
the origin's grant is a row of its own; when it reaches the home node by the origin's lane, the home
node marks its pending row `applied` (`settle_requests`). An invite crosses as its token hash and
its target's digest, its address sealed under the home node's key, so the origin's answer is
claimed there with the token the inviter was given, by the person the digest names.

Grants on the origin's lane are signed as on the leaves (`sync._published`), and every lane is
applied through `sync._apply_artifacts`, so an unsigned or altered grant is refused there as on any
other path.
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
#: Where an origin serves its plane to the home nodes its owners enrolled (`HttpPlane`).
PLANE_PATH = "/mesh/plane/"


class LaneRefused(RuntimeError):
    """A lane cannot be published or opened; the message says why."""


class HttpPlane:
    """An origin's plane over HTTPS, for a home node on a person's own machine, which holds no
    credential for the bucket: the same `get`, `exists` and `put` on the same lane keys, on the
    owner's own sign-in. The origin serves only the two lanes of a node its caller registered
    (`plane_call`), and each lane is sealed to its receiver, so the transport adds no trust. Pharos,
    peering a local shard with a hosted shard: Trust."""

    def __init__(self, url: str, token, client=None) -> None:
        import httpx

        self.url = str(url).rstrip("/")
        self.token = token if callable(token) else (lambda: token)
        self.client = client if client is not None else httpx.Client(timeout=120.0)

    def _call(self, method: str, key: str, content: Optional[bytes] = None):
        token = self.token()
        if not token:
            raise LaneRefused("no sign-in for %s: mantle-login --url %s" % (self.url, self.url))
        resp = self.client.request(method, self.url + PLANE_PATH + key, content=content,
                                   headers={"Authorization": "Bearer " + token})
        if resp.status_code not in (200, 204, 404):
            raise LaneRefused("%s refused the lane %s (%s)" % (self.url, key, resp.status_code))
        return resp

    def get(self, key: str) -> Optional[bytes]:
        resp = self._call("GET", key)
        return None if resp.status_code == 404 else resp.content

    def exists(self, key: str) -> bool:
        return self._call("HEAD", key).status_code != 404

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        self._call("PUT", key, content=bytes(data))


def _planes(store, plane=None):
    """Which plane each registered lane goes through: `plane` when given; for an upstream that
    names its URL, that origin over HTTPS (`HttpPlane`) on the sign-in `mantle-login` keeps; else
    this node's own plane, opened once."""
    from mantle.mesh import sync

    own: Dict[str, Any] = {}

    def of(reg: Dict[str, Any]):
        if plane is not None:
            return plane
        if reg.get("upstream") and reg.get("url"):
            from mantle.scripts import login

            url = str(reg["url"])
            return HttpPlane(url, lambda: login.current_token(url))
        if "plane" not in own:
            own["plane"] = sync._mesh_s3(store)
        return own["plane"]
    return of


def plane_call(store, owner: str, key: str, data: Optional[bytes] = None, *, plane=None):
    """The origin's side of `HttpPlane`, for `owner` on their own sign-in. With no `data`, the
    object at `key`, or None; with `data`, it is put there. Only the two lanes of a home node
    registered for `owner` are reached: the one this node seals to it, read only, and its lane up
    to this node, read (whether it is there, before a put) and put. Any other key is refused."""
    from mantle.mesh import sync

    me, write = sync._node_id(), data is not None
    ok = False
    for reg in registrations(store):
        if reg.get("upstream") or str(reg.get("owner")) != str(owner):
            continue
        try:
            up = lane_key(reg["node"], me)
            ok = key == up or (not write and key == lane_key(me, reg["node"]))
        except LaneRefused:
            continue
        if ok:
            break
    if not ok:
        raise LaneRefused("not a lane of a home node you enrolled here")
    plane = plane if plane is not None else sync._mesh_s3(store)
    if not write:
        return plane.get(key)
    plane.put(key, data)
    return None


def _plain(node: str) -> str:
    node = str(node or "").strip()
    if not node or "/" in node or node.startswith("."):
        raise LaneRefused("a home node id is a plain name")
    return node


def lane_key(sender: str, receiver: str) -> str:
    """The plane key of the lane `sender` seals to `receiver`."""
    return "%s%s/%s.age" % (_LANE_PREFIX, _plain(sender), _plain(receiver))


def _reg_id(node: str) -> str:
    return "home-node:" + str(node)


def is_home_node(store) -> bool:
    """True when this box has an upstream lane: it is an owner's home node, scoped to that owner's
    lane rather than to the peers' leaves."""
    return any(r.get("upstream") for r in registrations(store))


def register(store, owner: str, node: str, recipient: str = "", *,
             upstream: bool = False, url: str = "") -> Dict[str, Any]:
    """Record a lane for `owner` with `node`, sealed to `recipient`. `upstream` marks `node` as this
    box's origin, which makes this box the owner's home node; an upstream row may name no recipient
    yet (an origin with no lane identity), and then nothing is published to it. `url` is that
    origin's address: its lanes then go over HTTPS (`HttpPlane`), not this box's own plane.
    Idempotent per node."""
    from mantle.mesh import sync
    from mantle.search.mantle.threshold_custody import check_recipient

    _plain(node)
    if not owner:
        raise LaneRefused("a home node is registered to an owner")
    doc = {"id": _reg_id(node), "content_type": HOME_NODE_CT, "owner": str(owner),
           "node": str(node), "recipient": check_recipient(recipient) if recipient or not upstream
           else ""}
    if upstream:
        doc["upstream"] = True
        if url:
            doc["url"] = str(url).rstrip("/")
    sync._put_op(store, doc)
    return doc


def registrations(store) -> List[Dict[str, Any]]:
    """Every lane registered on this box."""
    rows = store.artifacts.list_artifacts(content_type=HOME_NODE_CT) or []
    return [r for r in rows if r.get("owner") and r.get("node")
            and (r.get("recipient") or r.get("upstream"))]


def lane_rows(store, owner: str, *, written_by: Optional[str] = None) -> List[Dict[str, Any]]:
    """The rows of `owner`'s lane: grants (any state) and reached collections, with the edges among
    them. With `written_by`, only the rows whose `_origin` it is."""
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
    from mantle.db import seq as _seq
    local = _seq.local_collections(v.db.read()) if v is not None else frozenset()
    # A collection this node keeps local stays here on the lane too (B-9120).
    rows = [d for d in rows if sync._is_replicated(d.get("content_type"))
            and not str(d.get("id")).startswith(sync._KEY_ROW_PREFIX)
            and not (local and (str(d.get("id")) in local or _seq.is_local_in(local, d)))
            and (written_by is None or d.get("_origin") == written_by)]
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
    """Seal and put each registered lane. The origin's lane carries the owner's lane rows; a home
    node's carries the rows of that lane it wrote itself. Unchanged lanes are not put again."""
    from mantle.mesh import sync
    from mantle.mesh.authority import signing_key
    from mantle.search.mantle.threshold_custody import seal

    regs = [r for r in registrations(store) if r.get("recipient")]
    if not regs:
        return {"lanes": 0, "put": 0}
    plane_of, out = _planes(store, plane), {"lanes": len(regs), "put": 0}
    akey, me = signing_key(), sync._node_id()
    for reg in regs:
        plane = plane_of(reg)
        own = sync._origin_of(store) if reg.get("upstream") else None
        rows = sorted(lane_rows(store, reg["owner"], written_by=own), key=_sort_key)
        body = "\n".join(json.dumps(sync._published(d, akey), separators=(",", ":"),
                                    sort_keys=True, ensure_ascii=False) for d in rows).encode("utf-8")
        digest = hashlib.sha256(body + reg["recipient"].encode("ascii")).hexdigest()
        key = lane_key(me, reg["node"])
        if reg.get("lane_digest") == digest and plane.exists(key):
            continue
        plane.put(key, seal(body, reg["recipient"]))
        sync._put_op(store, {**reg, "lane_digest": digest})
        out["put"] += 1
    return out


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


def owners_writes(store, rows: List[Dict[str, Any]], owner: str) -> tuple:
    """The rows of a home node's lane that `owner` may write on this box, and the count refused.

    A row already here is applied when the owner may update it (and create in its container, if
    it moves); a new row when its creator is the owner and the owner may create in its container.
    A grant is refused (only the origin signs one), and so is a row this box wrote itself, which
    the lane only echoes. An edge is applied when both its ends are rows applied here."""
    from mantle.db import access
    from mantle.mesh import sync
    from mantle.mesh.authority import confers_authority

    me = sync._origin_of(store)
    arts = [d for d in rows if d.get("id")]
    have = store.artifacts.get_many([str(d["id"]) for d in arts]) if arts else {}
    kept, refused = [], 0
    for d in arts:
        if d.get("_origin") == me:
            continue
        rid, container = str(d["id"]), d.get("collection_id")
        here = have.get(rid)
        if confers_authority(d.get("content_type")):
            ok = False
        elif here is not None:
            ok = access.may(store, rid, owner, "update") and (
                container == here.get("collection_id") or
                access.may(store, container, owner, "create"))
        else:
            ok = (str(d.get("created_by") or "") == owner and bool(container)
                  and access.may(store, container, owner, "create"))
        if ok:
            kept.append(d)
        else:
            refused += 1
    ids = {str(d["id"]) for d in kept}
    edges = [e for e in rows if e.get("f") in ids and e.get("t") in ids]
    return kept + edges, refused


def _answer_id(request_id: str) -> str:
    """The id of the grant that answers pending grant `request_id`: the same on every round."""
    import uuid
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "agience:pending-grant:" + request_id))


def signed_requests(store, rows: List[Dict[str, Any]], owner: str) -> tuple:
    """On the node that signs grants: each pending grant `owner` made on a home node, answered here
    by a grant of this node's own when `owner` may administer its resource. `(rest, granted)`: the
    rows left for `owners_writes`, and how many requests were granted this round.

    The answer is active, narrowed to what `owner` holds here (`grant_service.clamp_grant_to_issuer`),
    and names its request (`answers`). A request already answered, and one the home node has marked
    applied, are settled and leave the lane quietly; one `owner` may not grant is left for
    `owners_writes` to refuse."""
    from mantle.db import access
    from mantle.db import lattice_api as la
    from mantle.entities.grant import Grant
    from mantle.mesh.authority import confers_authority, signing_key
    from mantle.services.grant_service import clamp_grant_to_issuer

    if signing_key() is None:
        return rows, 0
    rest, granted = [], 0
    for d in rows:
        mine = (d.get("id") and confers_authority(d.get("content_type"))
                and str(d.get("granted_by") or "") == owner)
        if not mine or d.get("state") not in (Grant.STATE_PENDING, Grant.STATE_APPLIED):
            rest.append(d)
            continue
        answer = _answer_id(str(d["id"]))
        if d.get("state") == Grant.STATE_APPLIED or store.artifacts.get_artifact(answer) is not None:
            continue
        if not access.may(store, d.get("resource_id"), owner, "admin"):
            rest.append(d)
            continue
        g = clamp_grant_to_issuer(access._DB(store), Grant.from_dict(d), owner)
        g.id, g.state, g.answers = answer, Grant.STATE_ACTIVE, str(d["id"])
        la.create_grant(store, g)
        granted += 1
    return rest, granted


def settle_requests(store, rows: List[Dict[str, Any]]) -> int:
    """On a home node: each pending grant it wrote that a grant in `rows` answers, marked
    `applied` once that grant holds here (its signature verified on apply), in whatever state it
    has reached: an answered invite claimed to its limit arrives revoked. Returns how many."""
    from mantle.db import lattice_api as la
    from mantle.entities.grant import Grant
    from mantle.mesh import sync

    me, settled = sync._origin_of(store), 0
    for d in rows:
        if not d.get("answers"):
            continue
        if store.artifacts.get_artifact(str(d.get("id") or "")) is None:
            continue
        mine = la.get_grant_by_id(store, str(d["answers"]))
        if mine is None or mine.state != Grant.STATE_PENDING:
            continue
        if (store.artifacts.get_artifact(mine.id) or {}).get("_origin") != me:
            continue
        mine.state = Grant.STATE_APPLIED
        la.update_grant(store, mine)
        settled += 1
    return settled


def pull_lanes(store, identity: Optional[str] = None, plane=None) -> Dict[str, Any]:
    """Open each lane sealed to this node and apply it: the origin's as it is, a home node's as its
    owner's writes (`owners_writes`). No identity configured is no lane, not an error."""
    from mantle.mesh import sync
    from mantle.search.mantle.threshold_custody import open_sealed

    regs = registrations(store)
    if identity is None:
        path = (os.getenv(IDENTITY_ENV) or "").strip()
        if not path:
            return {"lanes": "none"}
        identity = read_identity(path)
    plane_of, me, out = _planes(store, plane), sync._node_id(), {}
    for reg in regs:
        plane = plane_of(reg)
        raw = plane.get(lane_key(reg["node"], me))
        if raw is None:
            out[reg["node"]] = {"lane": "absent"}
            continue
        try:
            body = open_sealed(raw, identity)
        except Exception:
            raise LaneRefused("this node's identity does not open its lane from %s"
                              % reg["node"]) from None
        rows = [json.loads(line) for line in body.decode("utf-8").splitlines() if line.strip()]
        refused, granted = 0, 0
        if not reg.get("upstream"):
            rows, granted = signed_requests(store, rows, reg["owner"])
            rows, refused = owners_writes(store, rows, reg["owner"])
        stats: Dict[str, int] = {}
        applied = sync._apply_artifacts(store, rows, stats=stats) if rows else 0
        edges = sync._apply_edges(store, rows) if rows else 0
        settled = settle_requests(store, rows) if reg.get("upstream") and rows else 0
        dropped = {}
        if reg.get("upstream"):
            # The origins this lane has carried, kept on its registration: a shard enrolled with
            # several origins drops, on each lane, only what that lane brought (B-9153).
            origins = sorted(set(reg.get("origins") or ()) | {str(d["_origin"]) for d in rows if d.get("_origin")})
            if origins != list(reg.get("origins") or ()):
                sync._put_op(store, {**reg, "origins": origins})
            dropped = drop_unreached(store, reg["owner"], origins)
        out[reg["node"]] = {"lane": "applied", "rows": len(rows), "applied": applied,
                            "edges": edges, "refused": refused, "granted": granted,
                            "settled": settled, **stats, **dropped}
    return out


def drop_unreached(store, owner: str, origins=None) -> Dict[str, int]:
    """On a home node, once its origin's lane is applied: each collection that lane brought (its row
    from one of `origins`, when given), whose key this node holds and that the owner no longer
    reaches (a share revoked), loses that key and its rows here, the collection and its members
    alike. A collection another origin's lane brought is that lane's to drop. Each goes by `evict_artifact`, a removal this node keeps to
    itself: the lane carries up only rows this node wrote, so nothing of the sharer's is touched at
    the origin. A collection the owner created or still reaches keeps both. Pharos, peering: a
    revoke ends the lane, not what was already held, and the home node drops what it no longer
    reaches when it applies the revoke."""
    from mantle.db import access
    from mantle.db.constants import COLLECTION_CONTENT_TYPE
    from mantle.db.typed_fetch import list_by_content_type
    from mantle.mesh import sync
    from mantle.search.mantle.oracle import collection_key_id

    arts = store.artifacts
    reached = {str(c) for c in access.reachable_collections(store, owner) or ()}
    out = {"dropped_collections": 0, "dropped_rows": 0}
    v = sync._vertices(store)
    for col in list_by_content_type(arts, COLLECTION_CONTENT_TYPE):
        cid = str(col.get("id") or "")
        key_row = "master-key:" + collection_key_id(cid)
        if (not cid or cid in reached or str(col.get("created_by") or "") == str(owner)
                or (origins is not None and str(col.get("_origin") or "") not in origins)
                or arts.get_artifact(key_row) is None):
            continue
        members, after = [], ""
        while v is not None:
            page = v.page_by_origin_root(cid, after=after, limit=_PAGE)
            members.extend(str(m) for m in page)
            if len(page) < _PAGE:
                break
            after = page[-1]
        for aid in members + [cid, key_row]:
            arts.evict_artifact(aid)
        out["dropped_collections"] += 1
        out["dropped_rows"] += len(members) + 1
    return out


def round_(store) -> Dict[str, Any]:
    """Publish this box's registered lanes, then pull its own. A fault is logged, never raised:
    the lane must not stop the round it rides on."""
    out: Dict[str, Any] = {}
    for name, fn in (("publish", publish_lanes), ("pull", pull_lanes)):
        try:
            out[name] = fn(store)
        except Exception as exc:                      # noqa: BLE001
            log.error("home lane %s failed: %s", name, type(exc).__name__)
            out[name] = {"error": type(exc).__name__}
    return out
