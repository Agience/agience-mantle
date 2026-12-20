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

A file moves too. A node whose bytes the current store holds under its own envelope
(`content_key`, `content_cas_ref`) is read once through the current store's byte path, as the
person, and held by the core (`Session.put_bytes`): sealed under the node's root and named by its
`content_ref`, so it opens with no current-store grant. A file the core already holds is not read
again. A node whose body is sealed under a key this node does not hold is listed under
`nodes_left` and left where it is. A file that does not open is left where it is, listed under
`unopened_files`, and recorded once on the core with why (`Store.note_unopened_file`); every run
tries it again, and one that opens moves and its record is cleared. One the person
may not update is its owner's to move, on the owner's run, and one whose bytes this node holds
neither in its content tier nor at an object-store address is not here to move: both are left
where they are and counted under `files_left`.

The report's counts are the check: every node walked is in the core, every edge and named link
is in the core, and nothing walked failed to open. A file that does not open is the store's to
answer for (its record says which and why), so it does not fail the check: a run reads the same
whichever time it runs over the same data.

    python -m mantle.core.migrate --as PERSON [--dry-run]
    python -m mantle.core.migrate --all [--dry-run]

runs it on this node's store (`MANTLE_LATTICE_PATH`) into its core (`MANTLE_CORE_PATH`) as PERSON,
or as each person who holds a grant of their own (`migrate_all`), one after another. It prints one
JSON report per person, then one line totalling them, and exits 1 when any person's run is not ok.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from mantle.attenuation import ACTIONS, Mask
from mantle.core import shard
from mantle.core.reach import Reach
from mantle.core.search import body_text
from mantle.core.service import Core
from mantle.core.store import GrantRow, Node, now

logger = logging.getLogger(__name__)

_ALLOW = Mask.of(()).code       # the allow bit alone


@dataclass
class Report:
    nodes: int = 0
    edges: int = 0
    grants_read: int = 0
    grants_kept: int = 0
    unopened: List[str] = field(default_factory=list)
    #: Why each unopened node did not open: its read's cause chain, outermost first.
    unopened_why: Dict[str, str] = field(default_factory=dict)
    #: Nodes sealed under a key this node does not hold: not here to move, so left where they are.
    nodes_left: List[str] = field(default_factory=list)
    core_nodes: int = 0
    core_edges: int = 0
    links: int = 0
    core_links: int = 0
    skipped: int = 0
    refreshed: int = 0
    files: int = 0
    files_moved: int = 0
    files_left: int = 0
    #: Files that did not open (module docstring), by node id, with why.
    unopened_files: List[str] = field(default_factory=list)
    unopened_files_why: Dict[str, str] = field(default_factory=dict)
    dry_run: bool = False
    seconds: float = 0.0
    #: Why this person's run stopped, when it did; the run goes on to the next person.
    error: str = ""

    @property
    def ok(self) -> bool:
        return (not self.dry_run and not self.error and not self.unopened
                and self.core_nodes + len(self.nodes_left) == self.nodes
                and self.core_edges == self.edges and self.core_links == self.links)

    def as_dict(self) -> Dict[str, Any]:
        return {"nodes": self.nodes, "edges": self.edges, "grants_read": self.grants_read,
                "grants_kept": self.grants_kept, "unopened": len(self.unopened),
                "nodes_left": len(self.nodes_left),
                "core_nodes": self.core_nodes, "core_edges": self.core_edges,
                "links": self.links, "core_links": self.core_links,
                "skipped": self.skipped, "refreshed": self.refreshed,
                "files": self.files, "files_moved": self.files_moved,
                "files_left": self.files_left, "unopened_files": len(self.unopened_files),
                "unopened_files_why": dict(list(self.unopened_files_why.items())[:20]),
                "dry_run": self.dry_run, "error": self.error,
                "unopened_why": dict(list(self.unopened_why.items())[:20]),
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
    rep.files = sum(1 for d in docs.values() if _file_of(d))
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
            sealed_doc = dict(d)
            la.decrypt_listed(d)
            if d.get("content_encrypted"):
                why = _opened(sealed_doc)
                if why is not None and _key_not_here(why):
                    rep.nodes_left.append(rid)
                    continue
                if why is not None:
                    rep.unopened.append(rid)
                    rep.unopened_why[rid] = _chain(why)
                    continue
                d = sealed_doc
            ctx = _context(d)
            ctype = d.get("content_type") or ctx.get("content_type") or "application/octet-stream"
            t = now()
            record = {"context": ctx, "content": d.get("content"),
                      "created_by": d.get("created_by") or ""}
            blob = s.seal.seal(origin[rid], rid, s.seal.sign(rid, record, by=principal, parent=None))
            created = d.get("created_time") or d.get("created_at") or t
            modified = _ts(d.get("modified_time") or d.get("modified_at"), t)
            sealed.append((Node(rid, origin[rid], str(ctype), _ts(created, t), modified, blob,
                                None), ctx, body_text(str(ctype), d.get("content"))))
        _in_one(store, lambda: [(store.put_node(n), core.index.put(skey, n.id, ctx, body))
                                for n, ctx, body in sealed])
        # One line per committed batch, so a run stopped at a time limit shows how far it got.
        print(json.dumps({"person": principal, "nodes_done": rep.skipped + at + len(part), "nodes": rep.nodes}),
              flush=True)
    _in_one(store, lambda: [store.put_edge(a, b, origin=o, propagate=p) for a, b, o, p in edges])
    _in_one(store, lambda: [store.put_link(a, name, b) for a, name, b in links])
    rep.grants_kept = _in_one(store, lambda: _collapse(core, principal, held))
    _move_files(core.session(principal), docs, rep)
    shard.ensure(core)
    rep.core_nodes = len(store.nodes(list(docs)))
    present = {(e.src, e.dst) for dst in {d for _, d, _, _ in edges} for e in store.parents(dst)}
    rep.core_edges = sum(1 for src, dst, _, _ in edges if (src, dst) in present)
    held = {(a, name, b) for a in {a for a, _, _ in links}
            for name, b in store.links_out(a)}
    rep.core_links = sum(1 for link in links if link in held)
    rep.seconds = time.perf_counter() - t0
    return rep


def _opened(doc: Dict[str, Any]) -> Optional[BaseException]:
    """Open ``doc``'s body in place with a single-artifact read, which tries what a list read does
    not; None when it opened, else what stopped it. A body the list read left sealed but this read
    opens is opened, and its node moves like any other."""
    from mantle.db import doc_boundary
    try:
        doc_boundary.decrypt_artifact_content(doc, strict=True)
    except Exception as exc:  # noqa: BLE001 - the caller sorts what stopped it
        return exc
    return None


def _chain(exc: Optional[BaseException]) -> str:
    """A read's failure as one line: each exception in its cause chain, outermost first."""
    seen, parts = set(), []
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        parts.append("%s: %s" % (type(exc).__name__, str(exc)[:200]))
        exc = exc.__cause__ or exc.__context__
    return " <- ".join(parts)


def _key_not_here(exc: BaseException) -> bool:
    """Whether a body failed to open because it is not this run's to open: this node does not hold
    the master key it is sealed under or the bytes it is kept in (a copy of a store restored
    without its keys or its object store), or the person holds no grant that opens it (a node
    reached by a link, which its own holder's run moves), rather than for any other reason. The
    read wraps what it met (ContentDecryptionError from it), so the whole cause chain is read."""
    from mantle.search.mantle.custody import MasterKeyUnavailable
    from mantle.services.acting_principal import KeyCustodyDenied
    from mantle.services.content_service import ContentStoreUnavailable
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, (MasterKeyUnavailable, ContentStoreUnavailable, KeyCustodyDenied)):
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


def _file_of(doc: Dict[str, Any]) -> Dict[str, Any]:
    """The current store's address of `doc`'s file: its `content_key` and `content_cas_ref`, or
    nothing for a doc that holds no file there. A file is one the byte path recorded, by its local
    address or its hash; a `content_key` alone names where a file would go, and a doc whose body
    is held inline carries one with nothing there."""
    ctx = _context(doc)
    if not (ctx.get("content_cas_ref") or ctx.get("content_sha256")):
        return {}
    return {k: ctx[k] for k in ("content_key", "content_cas_ref") if ctx.get(k)}


def _move_files(s, docs: Dict[str, Dict[str, Any]], rep: Report) -> None:
    """Read each walked file the core does not yet hold through the current store's byte path and
    hold it on the core, as `s`'s person (module docstring)."""
    import logging
    from mantle.core.service import NotFound
    from mantle.db.doc_boundary import content_key_scope
    from mantle.services.content_service import ContentStoreUnavailable, get_bytes_decrypted
    log = logging.getLogger(__name__)
    store = s.core.store
    for rid, doc in docs.items():
        where = _file_of(doc)
        node = store.node(rid) if where else None
        if node is None or node.content_ref:
            continue
        if not s.reach.can(rid, "update"):
            rep.files_left += 1
            continue
        try:
            data = get_bytes_decrypted(where.get("content_key"), doc.get("created_by"),
                                       cas_ref=where.get("content_cas_ref"),
                                       collection_id=content_key_scope(doc))
            s.put_bytes(rid, data)
            rep.files_moved += 1
            store.clear_unopened_file(rid)
        except (NotFound, ContentStoreUnavailable):  # its bytes are not on this node to move
            rep.files_left += 1
        except Exception as exc:
            why = _chain(exc)
            if store.note_unopened_file(rid, why):
                log.warning("migrate: the file of %s did not open; it is left where it is and "
                            "recorded", rid, exc_info=True)
            rep.unopened_files.append(rid)
            rep.unopened_files_why[rid] = why


def migrate_all(db, core: Core, *, dry_run: bool = False) -> Dict[str, Report]:
    """`migrate` for each person who holds an active grant of their own, each as that person. A
    person whose run stops is reported not ok with why, and the run goes on to the next."""
    from mantle.services.acting_principal import acting_as
    from mantle.system.collapse_grants import people
    out: Dict[str, Report] = {}
    for person in people(db):
        try:
            with acting_as(person, principal_type="user"):
                out[person] = migrate(db, core, person, dry_run=dry_run)
        except Exception as exc:  # noqa: BLE001 — one person's stop is their report, not everyone's
            logger.warning("core migrate: %s stopped", person, exc_info=True)
            out[person] = Report(dry_run=dry_run, error=f"{type(exc).__name__}: {exc}")
    return out


def summary(reports: Dict[str, Report]) -> Dict[str, Any]:
    """One line for a run over many people: how many, the files moved and left unopened, and
    whether every person's run is ok."""
    reps = list(reports.values())
    return {"people": len(reps), "files": sum(r.files for r in reps),
            "files_moved": sum(r.files_moved for r in reps),
            "unopened": sum(len(r.unopened) for r in reps),
            "nodes_left": sum(len(r.nodes_left) for r in reps),
            "unopened_files": sum(len(r.unopened_files) for r in reps),
            "not_ok": sorted(p for p, r in reports.items() if not _fine(r)),
            "ok": all(_fine(r) for r in reps)}


def _fine(r: Report) -> bool:
    """A person's run that is ok, or a dry run that did not stop."""
    return r.ok or (r.dry_run and not r.error)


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
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--as", dest="person", help="the person's user id")
    who.add_argument("--all", action="store_true", help="every person holding a grant")
    ap.add_argument("--dry-run", action="store_true", help="walk and count; write nothing")
    args = ap.parse_args(argv)
    from mantle.core.router import get_core
    from mantle.services.acting_principal import acting_as
    db = _start()
    if args.all:
        reports = migrate_all(db, get_core(), dry_run=args.dry_run)
    else:
        with acting_as(args.person, principal_type="user"):
            reports = {args.person: migrate(db, get_core(), args.person, dry_run=args.dry_run)}
    for person, rep in reports.items():
        print(json.dumps({"person": person, **rep.as_dict()}))
    total = summary(reports)
    print(json.dumps({"total": total}))
    return 0 if total["ok"] else 1


__all__ = ["BATCH", "Report", "main", "migrate", "migrate_all", "summary"]


if __name__ == "__main__":
    sys.exit(main())
