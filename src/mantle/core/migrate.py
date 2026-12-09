"""One-way copy of what a person reaches in the current store into the core, checked by counts.

It runs as that person (their acting principal set, as a signed-in request sets it), so the current
store opens each artifact's content through its own key path, once. From the roots the person's
active grants name, it walks every container's members (`lattice_api.iter_collection_artifacts`)
and writes each artifact's newest live version as one core node, keyed by its lineage root id, its
context and content resealed under its core origin root (`mantle.core.seal`). Each membership
becomes an edge with its own propagate mask; the creation edge stays the origin edge. The walk
follows containment only. Each named link from one walked artifact to another becomes the core's
named link (`lattice_api.out_links_many`); a link to an artifact the walk did not
reach, or one whose name this node cannot open, is left out.

Grants collapse to what reach needs: every deny is kept, and an allow is kept only where the
person does not already hold its actions through the grants and edges above it. Grants are
visited parents first, so an allow inside a granted container is dropped.

It is resumable: nodes are written in batches, each committed, and a run skips (without opening
them) the nodes the core already holds, so a run stopped part way goes on where it stopped. A
copied node keeps the current store's modified time as its own, so a run also copies again a node
the current store changed after the core's copy of it, and keeps one the core changed since: the
newer write wins. Edges,
links and grants are written again on every run, and a link already held is kept. `dry_run` walks and counts and writes nothing.

The report's counts are the check: every node walked is in the core, every edge and named link
is in the core, and nothing walked failed to open.

    python -m mantle.core.migrate --as PERSON [--dry-run]

runs it on this node's store (`MANTLE_LATTICE_PATH`) into its core (`MANTLE_CORE_PATH`) as PERSON.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Set, Tuple

from mantle.attenuation import ACTIONS, Mask
from mantle.core.reach import Reach
from mantle.core.service import Core
from mantle.core.store import GrantRow, Node, now

_ALLOW = Mask.of(()).code       # the allow bit alone


@dataclass
class Report:
    nodes: int = 0
    edges: int = 0
    grants_read: int = 0
    grants_kept: int = 0
    unopened: List[str] = field(default_factory=list)
    core_nodes: int = 0
    core_edges: int = 0
    links: int = 0
    core_links: int = 0
    skipped: int = 0
    refreshed: int = 0
    dry_run: bool = False
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return (not self.dry_run and not self.unopened and self.core_nodes == self.nodes
                and self.core_edges == self.edges and self.core_links == self.links)

    def as_dict(self) -> Dict[str, Any]:
        return {"nodes": self.nodes, "edges": self.edges, "grants_read": self.grants_read,
                "grants_kept": self.grants_kept, "unopened": len(self.unopened),
                "core_nodes": self.core_nodes, "core_edges": self.core_edges,
                "links": self.links, "core_links": self.core_links,
                "skipped": self.skipped, "refreshed": self.refreshed, "dry_run": self.dry_run,
                "seconds": round(self.seconds, 1), "ok": self.ok}


def _context(doc: Dict[str, Any]) -> Dict[str, Any]:
    ctx = doc.get("context")
    if isinstance(ctx, str):
        try:
            ctx = json.loads(ctx) if ctx else {}
        except ValueError:
            ctx = {}
    return ctx if isinstance(ctx, dict) else {}


def _code(mask: Any) -> int:
    return int(getattr(mask, "code", mask) or 0)


def _walk(db, roots: List[str]) -> Tuple[Dict[str, Dict], List[Tuple[str, str, bool, int]]]:
    """Every artifact reachable down containment from `roots`, still sealed: `(docs by root id,
    edges)`. A named link is not membership (`_links`). Nothing is opened."""
    from mantle.db import lattice_api as la
    from mantle.db.constants import state_of
    docs: Dict[str, Dict] = {}
    edges: List[Tuple[str, str, bool, int]] = []
    for r in roots:
        for raw in db.artifacts.lineage_newest_first(r):
            if state_of(raw) != "archived":
                docs[r] = dict(raw)
                break
    queue = list(docs)
    seen: Set[str] = set(queue)
    while queue:
        container = queue.pop()
        for m in la.iter_collection_artifacts(db, container, decrypt=False,
                                              relationship=lambda name: name is None):
            rid = m.get("root_id") or m.get("id")
            prop = Mask.from_propagate(m.get("propagate")).code     # none stored: every action
            edges.append((container, rid, bool(m.get("origin")), prop))
            if rid in seen:
                continue
            seen.add(rid)
            docs[rid] = m
            queue.append(rid)
    return docs, edges


def _links(db, ids: Set[str]) -> List[Tuple[str, str, str]]:
    """Every named link from one of `ids` to another: `(src, name, dst)`."""
    from mantle.core.service import LABEL
    from mantle.db import lattice_api as la
    from mantle.db import node_seal
    out = set()
    for src, held in la.out_links_many(db, sorted(ids)).items():
        for name, dst in held:
            if (dst in ids and name and not node_seal.is_token(name)
                    and LABEL.match(name)):
                out.add((src, name, dst))
    return sorted(out)


def _origin_roots(edges, ids) -> Dict[str, str]:
    parent = {dst: src for src, dst, origin, _ in edges if origin and src in ids}
    out: Dict[str, str] = {}
    for n in ids:
        cur, path = n, {n}
        while cur in parent and parent[cur] not in path:
            cur = parent[cur]
            path.add(cur)
        out[n] = cur
    return out


#: Nodes written per committed transaction.
BATCH = 500


def migrate(db, core: Core, principal: str, *, dry_run: bool = False) -> Report:
    """Copy what `principal` reaches in `db` into `core`. The caller has set the acting principal
    to `principal`."""
    from mantle.db import lattice_api as la
    t0 = time.perf_counter()
    rep = Report(dry_run=dry_run)
    held = la.active_reach_grants(db, principal, "user")
    rep.grants_read = len(held)
    roots = sorted({g.resource_id for g in held if g.resource_id and _code(g.mask) >= _ALLOW})
    docs, edges = _walk(db, roots)
    edges = sorted(set(edges))
    links = _links(db, set(docs))
    rep.nodes, rep.edges, rep.links = len(docs), len(edges), len(links)
    store = core.store
    held_at = {n.id: n.updated_at for n in store.nodes(list(docs))}
    stale = {rid for rid, at in held_at.items()
             if _ts(docs[rid].get("modified_time") or docs[rid].get("modified_at"), 0.0) > at}
    have = set(held_at) - stale
    rep.skipped, rep.refreshed = len(have), len(stale)
    if dry_run:
        rep.core_nodes = len(held_at)
        rep.seconds = time.perf_counter() - t0
        return rep

    origin = _origin_roots(edges, set(docs))
    s = core.session(principal)
    skey = s._skey()
    todo = [rid for rid in docs if rid not in have]
    for at in range(0, len(todo), BATCH):
        part = todo[at:at + BATCH]
        sealed = []
        for rid in part:
            d = docs[rid]
            la.decrypt_listed(d)
            if d.get("content_encrypted"):
                rep.unopened.append(rid)
                continue
            ctx = _context(d)
            ctype = d.get("content_type") or ctx.get("content_type") or "application/octet-stream"
            t = now()
            blob = s.seal.seal(origin[rid], rid, {"context": ctx, "content": d.get("content"),
                                                   "created_by": d.get("created_by") or ""})
            created = d.get("created_time") or d.get("created_at") or t
            modified = _ts(d.get("modified_time") or d.get("modified_at"), t)
            sealed.append((Node(rid, origin[rid], str(ctype), _ts(created, t), modified, blob,
                                None), ctx))
        _in_one(store, lambda: [(store.put_node(n), core.index.put(skey, n.id, ctx))
                                for n, ctx in sealed])
    _in_one(store, lambda: [store.put_edge(a, b, origin=o, propagate=p) for a, b, o, p in edges])
    _in_one(store, lambda: [store.put_link(a, name, b) for a, name, b in links])
    rep.grants_kept = _in_one(store, lambda: _collapse(core, principal, held))
    rep.core_nodes = len(store.nodes(list(docs)))
    present = {(e.src, e.dst) for dst in {d for _, d, _, _ in edges} for e in store.parents(dst)}
    rep.core_edges = sum(1 for src, dst, _, _ in edges if (src, dst) in present)
    held = {(a, name, b) for a in {a for a, _, _ in links}
            for name, b in store.links_out(a)}
    rep.core_links = sum(1 for link in links if link in held)
    rep.seconds = time.perf_counter() - t0
    return rep


def _in_one(store, fn):
    cx = store.connect()
    cx.execute("BEGIN IMMEDIATE")
    try:
        out = fn()
        cx.execute("COMMIT")
        return out
    except BaseException:
        cx.execute("ROLLBACK")
        raise


def _ts(value: Any, default: float) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    try:
        from datetime import datetime
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return default


def _collapse(core: Core, principal: str, held) -> int:
    """Write the grants reach needs: every deny, and each allow not already held from above."""
    store = core.store
    store.drop_grants(g.id for g in held)     # a run decides each grant again
    kept = 0
    for g in held:
        if _code(g.mask) < _ALLOW:
            store.put_grant(GrantRow(g.id, principal, g.resource_id, _code(g.mask), "active"))
            kept += 1
    allows = [g for g in held if _code(g.mask) >= _ALLOW and g.resource_id]

    def depth(g) -> int:
        n, cur = 0, g.resource_id
        while n <= 10_000:
            ps = [e.src for e in store.parents(cur) if e.origin]
            if not ps:
                break
            cur, n = ps[0], n + 1
        return n
    reach = Reach(store, principal)
    for g in sorted(allows, key=depth):
        acts = [a for a in ACTIONS if Mask(_code(g.mask)).carries(a)]
        if acts and all(reach.can(g.resource_id, a) for a in acts):
            continue
        store.put_grant(GrantRow(g.id, principal, g.resource_id, _code(g.mask), "active"))
        kept += 1
        reach = Reach(store, principal)       # what is held has grown
    return kept


def _start():
    """The node's keys, settings and store, set up as the server's startup sets them, so the
    current store opens content here as it does for a request."""
    from mantle import config, key_provider
    from prism.trust.key_manager import init_encryption_key, init_nonce_secret
    if key_provider.check_usable():
        kd = config.keys_dir()
        init_encryption_key(key_provider.key_ref(kd, "encryption.key"))
        init_nonce_secret(key_provider.key_ref(kd, "inbound_nonce.secret"))
    else:
        init_encryption_key()
        init_nonce_secret()
    from mantle.services import peer_signing
    peer_signing.init()
    from mantle.services.dependencies import get_store_db
    from mantle.services.platform_settings_service import settings
    db = next(get_store_db())
    settings.load_all(db)
    return db


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mantle.core.migrate",
                                 description="Copy what a person reaches into the core.")
    ap.add_argument("--as", dest="person", required=True, help="the person's user id")
    ap.add_argument("--dry-run", action="store_true", help="walk and count; write nothing")
    args = ap.parse_args(argv)
    from mantle.core.router import get_core
    from mantle.services.acting_principal import acting_as
    db = _start()
    with acting_as(args.person, principal_type="user"):
        rep = migrate(db, get_core(), args.person, dry_run=args.dry_run)
    print(json.dumps(rep.as_dict()))
    return 0 if (rep.ok or rep.dry_run) else 1


__all__ = ["BATCH", "Report", "main", "migrate"]


if __name__ == "__main__":
    sys.exit(main())
