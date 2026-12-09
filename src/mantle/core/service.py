"""The core's four operations: read, list, search and write, for one principal per request.

Each call builds the request's `Reach` and `Seal` and asks nothing twice. A node the principal
does not reach, and a node that does not exist, answer alike (`NotFound`, Pharos §51: the same
404 for absent, denied and unknown). A walk that does not terminate is not hidden as a 404
(`reach.Unterminated`).

All access is by explicit grant, minted at creation for a new root only (§51, "grants on nodes
propagate"): a node made inside a container is reached through the container's edge, and gets no
grant of its own.

A write runs its type's field rules (`services.on_create`): the ``token`` and ``level`` stamps
on create, and on update the ``on_update`` stamps and the guard that keeps each set value, an
issued token's hash included. A rule that takes its value over a named link (``from_edge``) finds
the link on the container the node is made in, else on the containers above it, nearest first,
and does there what the linked node's type declares (`on_create.verb_of`): ``number``, ``add`` or
``create``, inside the create's transaction, so a refusal writes nothing. Each node's sealed blob
records who created it, the person an issued token speaks as (`services.artifact_tokens`).

A named link names a node and conducts nothing: reach still runs on containment edges alone.
Linking needs Update on the node linked from and Read on the node linked to.

A node may sit in more than one container. Placing it in another needs Create there and Read on
it, and never makes a container hold one of its own containers. Taking it out of a container it
was placed in needs Evict there. Taking it out of the one it was made in needs Delete on it: when
another container holds it, that one becomes where it was made (its content resealed under that
root when the root changes), else it goes to Trash where it is.

Removing needs Delete. Trash archives a node: it leaves every list, search and the person's roots,
it reads as `archived`, and it stays in the Trash of the person who put it there until they take
it back out or delete it. Delete erases a node and every member reached only through it, with
their edges and grants. A token held by a node in Trash, or made inside one, does not resolve.
"""
from __future__ import annotations

import re
import hashlib
import time
import uuid
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

from mantle.attenuation import ACTIONS, Mask
from mantle.db.constants import STATE_ARCHIVED, STATE_LIVE
from mantle.core.reach import Bound, Reach
from mantle.core.seal import Seal
from mantle.core.search import Index, search_key
from mantle.core.store import GrantRow, Node, Store, now
from mantle.services.mint_context import SERVER_OWNED_KEYS

#: Days a node stays in Trash before it is deleted for good (the current store's `trash.RETENTION_DAYS`).
TRASH_DAYS = 30

#: Every CRUDEASIO action with the allow bit: what a new root's creator holds, and what a
#: containment edge conducts by default.
FULL = Mask.of(ACTIONS).code


def _client_part(context: Dict[str, Any]) -> Dict[str, Any]:
    """What a client's context may set: every key but those the store owns
    (`services.mint_context.SERVER_OWNED_KEYS`), which only the store's own writers record."""
    return {k: v for k, v in context.items() if k not in SERVER_OWNED_KEYS}


class Stale(Exception):
    """An update named a version the node no longer holds; ``current`` is its version now."""

    def __init__(self, current: str) -> None:
        super().__init__(f"the node is at version {current}")
        self.current = current


def version_of(node: Node) -> str:
    """The node's version: a digest of its sealed record, which every write seals anew."""
    return hashlib.sha256(node.sealed or b"").hexdigest()[:16]


class NotFound(Exception):
    """Absent, or not reached: the same answer for both."""


@dataclass
class Core:
    store: Store
    secret: Callable[[], bytes]

    def __post_init__(self) -> None:
        self.index = Index(self.store)

    def session(self, principal: str, bound: Optional[Bound] = None) -> "Session":
        return Session(self, principal, bound)

    def purge_expired(self, at: Optional[float] = None) -> Dict[str, int]:
        """Delete each node in Trash longer than `TRASH_DAYS`, as the person who put it there, so
        the purge can do nothing they could not. One they may no longer delete is kept."""
        counts = {"deleted": 0, "refused": 0}
        cutoff = (now() if at is None else at) - TRASH_DAYS * 86400
        for node_id, by in self.store.archived_before(cutoff):
            if self.store.node(node_id) is None:
                continue                           # erased with a container purged before it
            try:
                self.session(by).delete(node_id)
                counts["deleted"] += 1
            except NotFound:
                counts["refused"] += 1
        return counts

    def document(self, node_id: str) -> Optional[Dict[str, Any]]:
        """``node_id`` as the document token resolution reads, opened with no principal's
        reach: its id (its own root id), type, creator and context. None when it does not
        exist."""
        node = self.store.node(node_id)
        if node is None or self.store.archived_among(self._origin_chain(node_id)):
            return None
        opened = Seal(self.secret).open(node.root_id, node.id, node.sealed) if node.sealed else {}
        return {"id": node.id, "root_id": node.id, "content_type": node.content_type,
                "created_by": opened.get("created_by") or "",
                "context": opened.get("context") or {}}


    def _origin_chain(self, node_id: str) -> List[str]:
        """``node_id`` and each container it was made in, nearest first."""
        chain, at = [node_id], node_id
        while True:
            up = [e.src for e in self.store.parents(at) if e.origin and e.src not in chain]
            if not up:
                return chain
            at = up[0]
            chain.append(at)


#: A link's name: letters, digits and ``_ . : -``, up to 64 characters.
LABEL = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def _ruled(entity: Any, stored: Optional[Dict[str, Any]], *, create: bool) -> Dict[str, dict]:
    """Run ``entity``'s stamps and guards against ``stored`` (its stored context; None on
    create). On create, answers the rules that take a value over a named link."""
    from mantle.services import on_create
    with on_create.reading_prior():
        on_create.known_prior(entity.id, stored)
        if not create:
            on_create.guard_update(None, entity)
            return {}
        rules = on_create.rules_for(entity)
        on_create.strip_stamps(None, entity)
        on_create.apply_on_create(None, entity, {f: r for f, r in rules.items() if "stamp" in r})
        return {f: r for f, r in rules.items() if "stamp" not in r}


class Session:
    """One request's view: its principal, reach and seal."""

    def __init__(self, core: Core, principal: str, bound: Optional[Bound] = None) -> None:
        if not principal:
            raise NotFound("no principal")
        self.core = core
        self.principal = principal
        self.bound = bound
        self.reach = Reach(core.store, principal, bound)
        self.seal = Seal(core.secret)
        self._search_key: Optional[bytes] = None

    def _skey(self) -> bytes:
        if self._search_key is None:
            self._search_key = search_key(self.seal._secret_fn())
        return self._search_key

    def _view(self, node: Node, state: str = STATE_LIVE) -> Dict[str, Any]:
        content = self.seal.open(node.root_id, node.id, node.sealed) if node.sealed else {}
        return {"id": node.id, "content_type": node.content_type, "created_at": node.created_at,
                "updated_at": node.updated_at, "context": content.get("context", {}),
                "content": content.get("content"), "created_by": content.get("created_by") or "",
                "state": state, "version": version_of(node),
                "allowed_actions": sorted(self.reach.held_on(node.id))}

    def _live(self, ids: List[str]) -> List[str]:
        gone = self.core.store.archived_among(ids)
        return [i for i in ids if i not in gone]

    # -- read -----------------------------------------------------------------------------------

    def read(self, node_id: str) -> Dict[str, Any]:
        if not self.reach.can(node_id, "read"):
            raise NotFound(node_id)
        node = self.core.store.node(node_id)
        if node is None:
            raise NotFound(node_id)
        trashed = self.core.store.archived_among([node_id])
        return self._view(node, STATE_ARCHIVED if trashed else STATE_LIVE)

    def roots(self, *, content_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """The nodes the principal holds a grant on and reads, oldest first: its workspaces and
        whatever else was given to it whole. `content_type` keeps one type."""
        ids = self._live(self.reach.visible(self.core.store.held_by(self.principal)))
        nodes = [n for n in self.core.store.nodes(ids)
                 if content_type is None or n.content_type == content_type]
        return [self._view(n) for n in sorted(nodes, key=lambda n: (n.created_at, n.id))]

    def visible(self, content_types: List[str], *, action: str = "read") -> List[Dict[str, Any]]:
        """Every live node of any of ``content_types`` the principal reaches for ``action``, each
        once and in id order: what a picker offers."""
        store = self.core.store
        ids = store.under(store.held_by(self.principal), content_types)
        return [self._view(n) for n in store.nodes(self._live(self.reach.visible(ids, action)))]

    def batch(self, ids: List[str]) -> List[Dict[str, Any]]:
        """The nodes of ``ids`` the principal reads, in that order, each once; one in Trash reads
        as archived."""
        ids = self.reach.visible(list(dict.fromkeys(ids)))
        trashed = self.core.store.archived_among(ids)
        return [self._view(n, STATE_ARCHIVED if n.id in trashed else STATE_LIVE)
                for n in self.core.store.nodes(ids)]

    def list(self, container_id: str, *, after: str = "", limit: int = 50,
             content_type: Optional[str] = None, archived: bool = False) -> Dict[str, Any]:
        """A keyset page of the container's members the principal reaches, in member order, live
        ones or, with ``archived``, those in Trash, of ``content_type`` when given. `next` is the
        cursor for the page after, or None at the end; `order_version` is what `move` checks."""
        if not self.reach.can(container_id, "read"):
            raise NotFound(container_id)
        store, limit = self.core.store, max(1, min(int(limit), 1000))
        state = STATE_ARCHIVED if archived else STATE_LIVE
        items: List[Dict[str, Any]] = []
        page = {"order_version": store.order_version(container_id)}
        while len(items) < limit:
            edges = store.children(container_id, after=after, limit=limit)
            by = {e.dst: e for e in edges}
            ids = self.reach.visible([e.dst for e in edges])
            trashed = store.archived_among(ids)
            for n in store.nodes([i for i in ids if (i in trashed) == archived]):
                if content_type is None or n.content_type == content_type:
                    items.append(self._view(n, state))
                    if len(items) == limit:
                        after = by[n.id].cursor
                        break
            else:
                if len(edges) < limit:
                    return {"items": items, "next": None, **page}
                after = edges[-1].cursor
                continue
            break
        more = bool(store.children(container_id, after=after, limit=1))
        return {"items": items, "next": after if more else None, **page}

    def search(self, text: str, *, limit: int = 20) -> List[Dict[str, Any]]:
        hits = self.core.index.query(self._skey(), text,
                                     lambda ids: self._live(self.reach.visible(ids)), limit=limit)
        nodes = {n.id: n for n in self.core.store.nodes([h for h, _ in hits])}
        return [dict(self._view(nodes[h]), covers=c) for h, c in hits if h in nodes]

    # -- write ----------------------------------------------------------------------------------

    def create(self, *, content_type: str, context: Dict[str, Any], content: Any = None,
               parent: Optional[str] = None, node_id: Optional[str] = None,
               before: Optional[str] = None) -> Dict[str, Any]:
        """Make a node: inside `parent` (which the principal reaches for create), last or just
        before its member `before`, or as a new root, whose one grant is the creator's."""
        nid = node_id or str(uuid.uuid4())
        store = self.core.store
        if parent:
            if not self.reach.can(parent, "create"):
                raise NotFound(parent)
            parent_node = store.node(parent)
            if parent_node is None:
                raise NotFound(parent)
            root = parent_node.root_id
        elif self.bound is not None:
            raise NotFound("a credential held to a reach makes nodes inside it only")
        else:
            root = nid
        entity = SimpleNamespace(id=nid, root_id=nid, content_type=content_type,
                                 context=_client_part(context or {}), created_by=self.principal,
                                 collection_id=parent)
        edged = _ruled(entity, None, create=True)
        cx = store.connect()
        cx.execute("BEGIN IMMEDIATE")
        try:
            after = self._edged(entity, edged)
            t = now()
            blob = self.seal.seal(root, nid, {"context": entity.context, "content": content,
                                              "created_by": self.principal})
            store.put_node(Node(nid, root, content_type, t, t, blob, None))
            if parent:
                store.put_edge(parent, nid, origin=True, propagate=FULL)
                if before:
                    self._order(parent, [nid], before)
            else:
                store.put_grant(GrantRow(f"own:{nid}", self.principal, nid, FULL, "active"))
            self.core.index.put(self._skey(), nid, entity.context)
            for step in after:
                step()
            cx.execute("COMMIT")
        except BaseException:
            cx.execute("ROLLBACK")
            raise
        self.reach = Reach(store, self.principal, self.bound)      # the request's reach has moved
        return self.read(nid)

    def update(self, node_id: str, *, context: Optional[Dict[str, Any]] = None,
               content: Any = None, if_match: Optional[str] = None) -> Dict[str, Any]:
        """Change the node's context or content. With ``if_match``, only while the node is at that
        version; otherwise `Stale`, and nothing is written."""
        if not self.reach.can(node_id, "update"):
            raise NotFound(node_id)
        store = self.core.store
        node = store.node(node_id)
        if node is None:
            raise NotFound(node_id)
        current = self.seal.open(node.root_id, node.id, node.sealed) if node.sealed else {}
        stored = current.get("context", {})
        creator = current.get("created_by") or ""
        if not creator:
            from mantle.services import on_create, type_offers
            if type_offers.token_rule(node.content_type):
                raise on_create.CreateRefused(
                    409, "this credential was made before the core recorded who made it, so it "
                         "cannot be issued; make a new one")
        entity = SimpleNamespace(
            id=node.id, root_id=node.id, content_type=node.content_type, created_by=creator,
            context=dict(stored) if context is None else {
                **_client_part(context), **{k: v for k, v in stored.items() if k in SERVER_OWNED_KEYS}},
            modified_by=self.principal,
            modified_time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        _ruled(entity, stored, create=False)
        ctx = entity.context
        body = current.get("content") if content is None else content
        blob = self.seal.seal(node.root_id, node.id, {"context": ctx, "content": body,
                                                      "created_by": creator})
        cx = store.connect()
        cx.execute("BEGIN IMMEDIATE")
        try:
            if if_match is not None:
                held = store.node(node_id)
                if held is None or version_of(held) != if_match:
                    raise Stale(version_of(held) if held else "")
            store.put_node(Node(node.id, node.root_id, node.content_type, node.created_at, now(),
                                blob, node.content_ref))
            self.core.index.put(self._skey(), node.id, ctx)
            cx.execute("COMMIT")
        except BaseException:
            cx.execute("ROLLBACK")
            raise
        return self._view(store.node(node_id))

    # -- values over a named link ----------------------------------------------------------------

    def _provider(self, collection_id: Optional[str], label: str) -> str:
        """The node a ``label`` link names from ``collection_id``, else from the containers it was
        made in, nearest first."""
        from mantle.services.on_create import CreateRefused
        store, current, seen = self.core.store, collection_id, set()
        while current and current not in seen:
            seen.add(current)
            targets = [dst for _, dst in store.links_out(current, label)]
            if len(targets) > 1:
                raise CreateRefused(409, f"{current} has {len(targets)} {label} links; "
                                         "a collection names one")
            if targets:
                return targets[0]
            up = [e.src for e in store.parents(current) if e.origin]
            current = up[0] if up else None
        raise CreateRefused(409, f"no {label} artifact for this collection; nothing was created")

    def _rewrite(self, node: Node, opened: Dict[str, Any], context: Dict[str, Any]) -> None:
        """Write ``node``'s new context in the caller's transaction."""
        store = self.core.store
        blob = self.seal.seal(node.root_id, node.id, {**opened, "context": context})
        store.put_node(Node(node.id, node.root_id, node.content_type, node.created_at, now(),
                            blob, node.content_ref))
        self.core.index.put(self._skey(), node.id, context)

    def _edged(self, entity: Any, rules: Dict[str, dict]) -> List[Callable[[], None]]:
        """Set each ruled field from the node its ``from_edge`` link names, inside the create's
        transaction. Answers the steps to run once the node is written."""
        from mantle.services import on_create
        store, after = self.core.store, []
        for field, rule in rules.items():
            pid = self._provider(entity.collection_id, rule["from_edge"])
            if not self.reach.can(pid, "invoke"):
                raise on_create.CreateRefused(403, f"setting {field} needs Invoke on {pid}")
            pnode = store.node(pid)
            if pnode is None or store.archived_among([pid]):
                raise on_create.CreateRefused(409, f"{pid} is not live; nothing was created")
            opened = self.seal.open(pnode.root_id, pnode.id, pnode.sealed) if pnode.sealed else {}
            pctx = dict(opened.get("context") or {})
            does = on_create.verb_of(pid, pnode.content_type)
            if does == "create":
                part_id, step = self._part(entity, pid, opened, pctx)
                values = {field: part_id}
                after.append(step)
            else:
                values = (on_create.number_values(pctx, field, rule) if does == "number" else
                          on_create.add_values(entity.context, pctx, field, rule, pid))
                self._rewrite(pnode, opened, pctx)
            entity.context.update(values)
        return after

    def _part(self, entity: Any, pid: str, opened: Dict[str, Any],
              spec_ctx: Dict[str, Any]) -> Tuple[str, Callable[[], None]]:
        """Make the part ``pid``'s spec names, in its ``in``, and the step that links it from the
        node being made (`on_create`'s ``create`` verb)."""
        from mantle.services import on_create, type_offers
        spec = on_create._spec_of(pid, {"context": spec_ctx})
        store, home = self.core.store, spec["in"]
        owner = str(opened.get("created_by") or "")
        home_node = store.node(home)
        if home_node is None or not owner or not Reach(store, owner).can(home, "create"):
            raise on_create.CreateRefused(409, f"the owner of {pid} cannot create in {home}; "
                                               "nothing was created")
        part_id, t = str(uuid.uuid4()), now()
        ctx = {**type_offers.defaults(spec["creates"]), **(spec.get("fields") or {}),
               "content_type": spec["creates"]}
        blob = self.seal.seal(home_node.root_id, part_id,
                              {"context": ctx, "content": None, "created_by": pid})
        store.put_node(Node(part_id, home_node.root_id, spec["creates"], t, t, blob, None))
        store.put_edge(home, part_id, origin=True, propagate=FULL)
        self.core.index.put(self._skey(), part_id, ctx)
        conducts = list(spec.get("conducts") or [])

        def link_from_item() -> None:
            store.put_link(entity.id, spec["link"], part_id)
            if conducts:
                store.put_edge(entity.id, part_id, origin=False,
                               propagate=Mask.of(conducts).code)
        return part_id, link_from_item

    # -- named links ----------------------------------------------------------------------------

    def link(self, src: str, label: str, dst: str) -> Dict[str, Any]:
        """Link ``dst`` from ``src`` under ``label``."""
        if not LABEL.match(label or ""):
            raise ValueError("a link's name is letters, digits and _ . : -, up to 64 characters")
        if not self.reach.can(src, "update") or self.core.store.node(src) is None:
            raise NotFound(src)
        if not self.reach.can(dst, "read") or self.core.store.node(dst) is None:
            raise NotFound(dst)
        self._in_one(lambda: self.core.store.put_link(src, label, dst))
        return dict(self.read(dst), relationship=label, direction="out")

    def unlink(self, src: str, label: str) -> Dict[str, Any]:
        """Remove ``src``'s links named ``label``."""
        if not self.reach.can(src, "update"):
            raise NotFound(src)
        removed: List[int] = []
        self._in_one(lambda: removed.append(self.core.store.drop_links(src, label)))
        return {"id": src, "relationship": label, "removed": removed[0]}

    def links(self, node_id: str, direction: str = "both") -> List[Dict[str, Any]]:
        """The named links at ``node_id`` whose other end the principal reads: ``out`` those it
        holds, ``in`` those that name it."""
        if not self.reach.can(node_id, "read"):
            raise NotFound(node_id)
        store = self.core.store
        ends = ([(label, dst, "out") for label, dst in store.links_out(node_id)]
                if direction in ("out", "both") else [])
        ends += ([(label, src, "in") for label, src in store.links_in(node_id)]
                 if direction in ("in", "both") else [])
        seen = set(self._live(self.reach.visible([other for _, other, _ in ends])))
        nodes = {n.id: n for n in store.nodes(sorted(seen))}
        return [dict(self._view(nodes[o]), relationship=label, direction=d)
                for label, o, d in ends if o in nodes]

    # -- placement ------------------------------------------------------------------------------

    def _above(self, node_id: str) -> set:
        """Every container above ``node_id``."""
        store, seen, front = self.core.store, set(), [node_id]
        while front:
            nxt = [e.src for n in front for e in store.parents(n) if e.src not in seen]
            seen.update(nxt)
            front = nxt
        return seen

    def place(self, container_id: str, node_id: str,
              before: Optional[str] = None) -> Dict[str, Any]:
        """Hold ``node_id`` in ``container_id`` as well: last, or just before its member
        ``before``."""
        store = self.core.store
        if not self.reach.can(container_id, "create") or store.node(container_id) is None:
            raise NotFound(container_id)
        if not self.reach.can(node_id, "read") or store.node(node_id) is None:
            raise NotFound(node_id)
        if node_id == container_id or node_id in self._above(container_id):
            raise ValueError("a container cannot hold one of its own containers")

        def hold() -> None:
            if not any(e.src == container_id for e in store.parents(node_id)):
                store.put_edge(container_id, node_id, origin=False, propagate=FULL)
            if before:
                self._order(container_id, [node_id], before)
        self._in_one(hold)
        self.reach = Reach(store, self.principal, self.bound)
        return self.read(node_id)

    def move(self, container_id: str, ids: List[str], *, before: Optional[str] = None,
             version: Optional[int] = None) -> Dict[str, Any]:
        """Move the members ``ids``, in that order, to sit just before the member ``before`` (last
        when None), and answer the container's new order version. With ``version``, only while
        the order is at it; otherwise `Stale`, and nothing moves."""
        store = self.core.store
        if not self.reach.can(container_id, "update") or store.node(container_id) is None:
            raise NotFound(container_id)
        moved: List[int] = []

        def go() -> None:
            current = store.order_version(container_id)
            if version is not None and int(version) != current:
                raise Stale(str(current))
            self._order(container_id, ids, before)
            moved.append(store.bump_order(container_id))
        self._in_one(go)
        return {"id": container_id, "order_version": moved[0]}

    def _order(self, container_id: str, ids: List[str], before: Optional[str]) -> None:
        """Give the members ``ids`` keys between the member left before ``before`` and
        ``before`` itself, in the caller's transaction; where no such keys fit, number every
        member anew in the new order."""
        store = self.core.store
        edges = store.children(container_id, limit=1 << 30)
        pos = {e.dst: e.pos for e in edges}
        moving = list(dict.fromkeys(ids))
        named = moving + ([before] if before else [])
        unseen = [i for i in named if i not in pos or i not in self.reach.visible([i])]
        if unseen:
            raise NotFound(f"{unseen[0]} is not a member of {container_id}")
        if before in moving:
            raise ValueError("a member cannot move to sit before itself")
        going = set(moving)
        stay = [e.dst for e in edges if e.dst not in going]
        at = stay.index(before) if before else len(stay)
        lo = pos[stay[at - 1]] if at else None
        hi = pos[stay[at]] if at < len(stay) else None
        k = len(moving)
        if hi is None:
            keys = [(lo or 0.0) + i + 1 for i in range(k)]
        elif lo is None:
            keys = [hi - k + i for i in range(k)]
        else:
            keys = [lo + (hi - lo) * (i + 1) / (k + 1) for i in range(k)]
        bounds = [float("-inf") if lo is None else lo, *keys,
                  float("inf") if hi is None else hi]
        if all(a < b for a, b in zip(bounds, bounds[1:])):
            store.set_positions(container_id, list(zip(moving, keys)))
        else:
            order = stay[:at] + moving + stay[at:]
            store.set_positions(container_id, [(d, i + 1.0) for i, d in enumerate(order)])

    def _reroot(self, node_id: str, root: str) -> None:
        """Reseal ``node_id`` and what was made inside it under ``root``, in the caller's
        transaction."""
        store, front = self.core.store, [node_id]
        while front:
            nxt = []
            for n in store.nodes(front):
                if n.root_id != root:
                    opened = self.seal.open(n.root_id, n.id, n.sealed) if n.sealed else {}
                    blob = self.seal.seal(root, n.id, opened) if n.sealed else None
                    store.put_node(Node(n.id, root, n.content_type, n.created_at, n.updated_at,
                                        blob, n.content_ref))
                nxt += [e.dst for e in store.children(n.id, limit=1 << 30) if e.origin]
            front = nxt

    def unplace(self, container_id: str, node_id: str) -> Dict[str, Any]:
        """Take ``node_id`` out of ``container_id``."""
        store = self.core.store
        if not self.reach.can(container_id, "read"):
            raise NotFound(container_id)
        into = store.parents(node_id)
        edge = next((e for e in into if e.src == container_id), None)
        if edge is None:
            raise NotFound(f"{node_id} is not a member of {container_id}")
        others = [e for e in into if e.src != container_id]
        archived = False
        if not edge.origin:
            if not self.reach.can(container_id, "evict"):
                raise NotFound(container_id)
            self._in_one(lambda: store.drop_edge(container_id, node_id))
        elif others:
            self._deletable(node_id)
            home = others[0]
            new_root = store.node(home.src).root_id

            def move_home() -> None:
                store.drop_edge(container_id, node_id)
                store.put_edge(home.src, node_id, origin=True, propagate=home.propagate)
                self._reroot(node_id, new_root)
            self._in_one(move_home)
        else:
            self._deletable(node_id)
            self._in_one(lambda: store.archive(node_id, self.principal))
            archived = True
        self.reach = Reach(store, self.principal, self.bound)
        return {"id": node_id, "removed": True, "container_id": container_id,
                "archived": archived}

    def memberships(self, ids: List[str], *, add: List[str] = (), remove: List[str] = (),
                    held: Optional[List[str]] = None,
                    cleared: List[str] = ()) -> Dict[str, Any]:
        """Where ``ids`` are held, after putting them in each ``add`` container and taking them
        out of each ``remove`` one; ``held`` (with ``cleared``) states the end result instead,
        as a picker does. A refused change is listed in ``failed`` and the rest go ahead. A node
        the principal does not read is left out."""
        ids = [i for i in dict.fromkeys(ids) if self.reach.can(i, "read")]
        add, remove = list(add), list(remove)
        if held is not None:
            every, some = self._held_by(ids)
            stay = set(held) | (set(some) - set(cleared))
            add += list(held)
            remove += [c for c in every + some if c not in stay]
        failed, archived = [], []
        for c in dict.fromkeys(add):
            for i in ids:
                if c not in self._holders(i):
                    try:
                        self.place(c, i)
                    except (NotFound, ValueError) as refused:
                        failed.append({"artifact_id": i, "container_id": c,
                                       "detail": str(refused) or "not found"})
        for c in dict.fromkeys(remove):
            for i in ids:
                if c in self._holders(i):
                    try:
                        if self.unplace(c, i)["archived"]:
                            archived.append(i)
                    except NotFound as refused:
                        failed.append({"artifact_id": i, "container_id": c,
                                       "detail": str(refused) or "not found"})
        every, some = self._held_by(ids)
        items = []
        for i in ids:
            holders = self._holders(i)
            titles = {v["id"]: v["context"].get("title") or "" for v in
                      (self._view(n) for n in self.core.store.nodes(holders))}
            items.append({"id": i, "root_id": i, "container_ids": holders,
                          "containers": [{"id": h, "name": titles.get(h, "")} for h in holders],
                          "committed_collection_ids": []})
        return {"items": items, "all": every, "some": some, "archived": archived,
                "failed": failed}

    def _holders(self, node_id: str) -> List[str]:
        """The live containers holding ``node_id`` that the principal reads."""
        return self._live(self.reach.visible([e.src for e in self.core.store.parents(node_id)]))

    def _held_by(self, ids: List[str]) -> tuple:
        """(containers holding every one of ``ids``, those holding some but not all)."""
        sets = [set(self._holders(i)) for i in ids]
        if not sets:
            return [], []
        every = set.intersection(*sets)
        return sorted(every), sorted(set.union(*sets) - every)

    # -- remove ---------------------------------------------------------------------------------

    def _deletable(self, node_id: str) -> Node:
        if not self.reach.can(node_id, "delete"):
            raise NotFound(node_id)
        node = self.core.store.node(node_id)
        if node is None:
            raise NotFound(node_id)
        return node

    def _in_one(self, fn: Callable[[], None]) -> None:
        cx = self.core.store.connect()
        cx.execute("BEGIN IMMEDIATE")
        try:
            fn()
            cx.execute("COMMIT")
        except BaseException:
            cx.execute("ROLLBACK")
            raise

    def trash(self, node_id: str) -> Dict[str, Any]:
        node = self._deletable(node_id)
        self._in_one(lambda: self.core.store.archive(node_id, self.principal))
        return self._view(node, STATE_ARCHIVED)

    def untrash(self, node_id: str) -> Dict[str, Any]:
        node = self._deletable(node_id)
        self._in_one(lambda: self.core.store.unarchive(node_id))
        return self._view(node)

    def trashed(self) -> List[Dict[str, Any]]:
        """What the principal put in Trash and may still delete, most recent first, each with
        when it is deleted for good (`purge_after`, ISO)."""
        store = self.core.store
        at = store.archived_at(self.principal)
        ids = self.reach.visible(store.archived_by(self.principal), "delete")
        return [dict(self._view(n, STATE_ARCHIVED), purge_after=time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime(at[n.id] + TRASH_DAYS * 86400)))
                for n in store.nodes(ids)]

    def delete(self, node_id: str) -> Dict[str, List[str]]:
        """Erase ``node_id`` and every member reached only through what is erased."""
        self._deletable(node_id)
        store = self.core.store
        doomed = {node_id}
        while True:
            kids = {e.dst for n in doomed for e in store.children(n, limit=1 << 30)} - doomed
            more = {k for k in kids if all(e.src in doomed for e in store.parents(k))}
            if not more:
                break
            doomed |= more

        def erase() -> None:
            for n in doomed:
                store.drop_node(n)
                self.core.index.drop(n)
        self._in_one(erase)
        self.reach = Reach(store, self.principal, self.bound)
        return {"deleted": sorted(doomed)}


__all__ = ["Core", "FULL", "NotFound", "Session"]
