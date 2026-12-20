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

Every write of a node's record is a version (`Session._put`): signed by the writer and naming the
digest of the version it replaces, which History keeps, so `Session.chain` verifies a node's
versions back to its first (`mantle.core.seal`).

A named link names a node and conducts nothing: reach still runs on containment edges alone.
Linking needs Update on the node linked from and Read on the node linked to.

A node may sit in more than one container. Placing it in another needs Create there and Read on
it, and never makes a container hold one of its own containers. Taking it out of a container it
was placed in needs Evict there. Taking it out of the one it was made in needs Delete on it: when
another container holds it, that one becomes where it was made (its content resealed under that
root when the root changes), else it goes to Trash where it is.

Archive keeps a node archived for good: it needs Update, it leaves every live list, search and
the person's roots, it reads as `archived`, its container lists it under `archived`, and it is
never purged; unarchive (Update) makes it live again. Removing needs Delete. Trash archives a node
the same way, except that it is listed only in the Trash of the person who put it there, never
under its container's `archived`, and is deleted for good after `TRASH_DAYS` unless they take it
back out first. A node moves between the two: one deleted from the archive goes to Trash, its
clock starting then, and one archived from Trash needs Delete, as taking it out of Trash does. Delete erases a node and every member reached only through it, with
their edges and grants. A token held by a node in Trash, or made inside one, does not resolve.
"""
from __future__ import annotations

import logging
import re
import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from mantle.attenuation import ACTIONS, Mask
from mantle.db.constants import STATE_ARCHIVED, STATE_LIVE
from mantle.core.reach import Bound, Reach
from mantle.core.seal import Seal, Tampered, digest
from mantle.core.search import Index, body_text, search_key
from mantle.core.store import GrantRow, Node, Store, now
from mantle.search.field_filters import compile_filters
from mantle.search.query_parser import TermModifier, parse_query
from mantle.core import history, shard
from mantle.core.vectors import Vectors, by_space, checked
from mantle.core.generation import checked as generation_of
from mantle.services import collection_instructions
from mantle.services.mint_context import SERVER_OWNED_KEYS

#: Days a node stays in Trash before it is deleted for good (the current store's `trash.RETENTION_DAYS`).
#: A kept archive (`Session.archive`) is never deleted by time.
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


class StreamFinal(Exception):
    """An append to a stream that was finalised."""


class NoStream(Exception):
    """A finalise of a node never appended to: it has no stream to join."""


def _text(content: Any) -> str:
    """A body as text: itself when it is a string, else its JSON; empty for none."""
    if content is None or content == "":
        return ""
    return content if isinstance(content, str) else json.dumps(content, sort_keys=True)


def _streamed(content: Any, texts: List[str]) -> str:
    """A stream's content: what the node held before its first append, then each segment, one
    per line."""
    head = _text(content)
    return "\n".join(([head] if head else []) + texts)


class NotFound(Exception):
    """Absent, or not reached: the same answer for both."""


class NoBytes(Exception):
    """A node the principal reads that holds no file."""


def _local_tier() -> Any:
    from mantle.services.content_service import local_content_tier
    return local_content_tier(bootstrap=True)


@dataclass
class Core:
    store: Store
    secret: Callable[[], bytes]
    #: Where a node's sealed file is held by content address (Pharos §24's encrypted
    #: content-addressed store): ``put(ref, blob, collection=)`` and ``get(ref, collection=)``.
    blobs: Callable[[], Any] = _local_tier
    #: The node's custody of people's master keys (`oracle.MasterKeyStore`: ``get`` and ``put``),
    #: or None. With it, a root is sealed under its owner's own key and a writer signs with their
    #: own, so another node holding a custody of the same person opens and verifies it
    #: (`mantle.core.seal`).
    keyring: Any = None
    #: Told of each write once it is made, ``(event, node, container, actor)``, as
    #: `announce` gives it; None tells no one. The node's router hands it to the event bus.
    on_change: Optional[Callable[[str, Dict[str, Any], str, str], None]] = None
    #: Told of each delete before it erases anything, ``(session, [(node, content type), ...])``
    #: for every node the delete would erase; whatever it raises refuses the delete, so what the
    #: node owes on a node's removal is settled before the node is gone. None tells no one.
    before_erase: Optional[Callable[[Any, List[Tuple[str, Optional[str]]]], None]] = None

    def __post_init__(self) -> None:
        self.index = Index(self.store)
        self.vectors = Vectors(self.store)
        #: The people whose Inbox this core has seen made (`router.with_inbox`).
        self.inboxed: set = set()

    def seal(self) -> Seal:
        """A seal for one request: under people's own keys where the node holds them."""
        return Seal(self.secret, self.keyring, self.store.owner_of)

    def own_key(self, principal: str) -> None:
        """Make ``principal``'s master key in the node's custody when it holds none, so what they
        write from here is sealed and signed under it. Only for the principal who is writing: a
        key is never made ahead for someone else."""
        if self.keyring is None or principal == "core":
            return
        try:
            held = self.keyring.get(principal)
        except Exception as exc:  # unreadable is not absent: never make a key over one
            logging.getLogger(__name__).warning("core: %s's key is unavailable: %s", principal, exc)
            return
        if held is None:
            self.keyring.put(principal, os.urandom(32))

    def session(self, principal: str, bound: Optional[Bound] = None,
                made_root: Optional[Callable[[str], None]] = None) -> "Session":
        return Session(self, principal, bound, made_root)

    def home_of(self, node_id: str) -> str:
        """The container ``node_id`` was made in, else its root, else itself."""
        for e in self.store.parents(node_id):
            if e.origin:
                return e.src
        node = self.store.node(node_id)
        return node.root_id if node is not None else node_id

    def announce(self, event: str, node_id: str, container: str, actor: str,
                 content_type: Optional[str] = None) -> None:
        """Tell `on_change` of a write: its event, the node (its id, root and type, never its
        record) and the container it is addressed to. A failed announcement never undoes the
        write it announces."""
        if self.on_change is None:
            return
        node = self.store.node(node_id)
        desc = {"id": node_id, "root_id": node.root_id if node else None,
                "content_type": node.content_type if node else content_type,
                "collection_id": container}
        try:
            self.on_change(event, desc, container, actor)
        except Exception:
            logging.getLogger(__name__).debug("core: announcing %s on %s failed", event, node_id,
                                              exc_info=True)

    def sweep_blobs(self) -> Dict[str, set]:
        """Remove each blob a delete recorded (`Store.blob_drops`) that no node or kept version
        names any more, from every content tier, and forget its record; a blob named again is kept
        and its record forgotten too. A delete records its blobs in the write that drops their
        rows, so one stopped between that write and the removal leaves a record, not an unnamed
        blob, and the next sweep removes it. Answers the refs ``removed`` and ``shared``."""
        from mantle.services.artifact_erasure import _drop_blob
        store = self.store
        refs = store.blob_drops()
        out: Dict[str, set] = {"removed": set(), "shared": set()}
        tier = self.blobs() if refs else None
        for ref in refs:
            if store.names_ref(ref):
                out["shared"].add(ref)
            elif _drop_blob(ref, tier):
                out["removed"].add(ref)
            store.clear_blob_drop(ref)
        return out

    def purge_expired(self, at: Optional[float] = None) -> Dict[str, int]:
        """Delete each node in Trash longer than `TRASH_DAYS`, as the person who put it there, so
        the purge can do nothing they could not. One they may no longer delete is kept. Blobs a
        stopped delete left recorded are swept first (`sweep_blobs`)."""
        self.sweep_blobs()
        counts = {"deleted": 0, "refused": 0, "observations": 0}
        counts["observations"] = self._purge_observations(now() if at is None else at)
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

    def _purge_observations(self, at: float) -> int:
        """Erase each observation older than its Observations root keeps them
        (`retention_days`, else `observation.RETENTION_DAYS`), as the root's owner. An
        observation is not synced, so its erasure leaves nothing behind for a peer."""
        from mantle.events import observation as obs
        roots = [r[0] for r in self.store.connect().execute(
            "SELECT id FROM nodes WHERE content_type = ?", (obs.OBSERVATIONS_CONTENT_TYPE,))]
        gone = 0
        for root in roots:
            owner = self.store.owner_of(root)
            if not owner:
                continue
            s = self.session(owner)
            try:
                days = float(s.read(root).get("context", {}).get("retention_days")
                             or obs.RETENTION_DAYS)
            except (NotFound, TypeError, ValueError):
                days = obs.RETENTION_DAYS
            cutoff = at - days * 86400
            for n in self.store.made_in(root, obs.OBSERVATION_CONTENT_TYPE):
                if n.created_at < cutoff:
                    try:
                        s.delete(n.id)
                        gone += 1
                    except NotFound:
                        pass
        return gone

    def fire_rules(self) -> Dict[str, int]:
        """Run the workflow ``stays`` and ``due`` rules on the core's nodes that have fallen due
        (`services.workflow.sweep_stays`, `sweep_due`), as the store path runs its own. A node
        written by a rule is written as its creator, as the purge deletes as the person who put
        a node in Trash, and held to the rule's transition only (``workflow.by_rule``). Answers
        how many each wrote."""
        from mantle.services import workflow
        items = _RuleItems(self)
        return {"stays": workflow.sweep_stays(None, rows=self.store, items=items),
                "due": workflow.sweep_due(None, rows=self.store, items=items)}

    def fire_schedules(self, now: Any = None) -> int:
        """Fire each schedule on the core that has fallen due (`services.schedules.fire_in`), as the
        lattice store's pass fires its own: the work item is made in the schedule's container and
        the schedule's firing written as its creator, and a reminder tells its principal through
        their Inbox (`_RuleItems.notify`). Answers how many fired."""
        from mantle.services import schedules
        return len(schedules.fire_in(_CoreSchedules(self), now))

    def document(self, node_id: str) -> Optional[Dict[str, Any]]:
        """``node_id`` as the document token resolution reads, opened with no principal's
        reach: its id (its own root id), type, creator and context. None when it does not
        exist."""
        node = self.store.node(node_id)
        if node is None or self.store.archived_among(self._origin_chain(node_id)):
            return None
        opened = self.seal().open(node.root_id, node.id, node.sealed) if node.sealed else {}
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


def _scope(store: Store, seal: Seal) -> Any:
    """Where a write's workflow finds a workspace type on the core (`workflow.Scope`): the
    container a node was made in, the type nodes made in a container, and the container that
    one was made in."""
    from mantle.services import workflow
    from mantle.services.bootstrap_types import TYPE_DEFINITION_CONTENT_TYPE

    class CoreScope(workflow.Scope):
        def home(self, entity: Any) -> Optional[str]:
            return getattr(entity, "collection_id", None) or store.made_by(entity.id)

        def types_in(self, collection_id: str):
            for n in store.made_in(collection_id, TYPE_DEFINITION_CONTENT_TYPE):
                opened = seal.open(n.root_id, n.id, n.sealed) if n.sealed else {}
                yield opened.get("context") or {}

        def parent(self, collection_id: str) -> Optional[str]:
            return store.made_by(collection_id)

        def context_of(self, artifact_id: str):
            n = store.node(artifact_id)
            return ((seal.open(n.root_id, n.id, n.sealed) if n.sealed else {}).get("context") or {}) if n else None

    return CoreScope()


def _ruled(entity: Any, stored: Optional[Dict[str, Any]], *, create: bool,
           scope: Any = None) -> Any:
    """Run ``entity``'s stamps and guards against ``stored`` (its stored context; None on
    create), and its type's workflow (`services.workflow`), the nearest workspace type's found
    through ``scope``: a create starts in the initial state and passes the create guard, and an
    update moves the state only by a transition whose guard holds, as on /artifacts.
    Answers the workflow (None for a type with none) and, on create, the rules that take a value
    over a named link; on update, the move (``(workflow, from, to)``), or None for a write that
    keeps the state."""
    from mantle.services import on_create, workflow
    with on_create.reading_prior():
        on_create.known_prior(entity.id, stored)
        if not create:
            on_create.guard_update(None, entity)
            return workflow.check_write(None, entity, scope)
        flow = workflow.check_create(entity, None, scope)
        rules = on_create.rules_for(entity)
        on_create.strip_stamps(None, entity)
        on_create.apply_on_create(None, entity, {f: r for f, r in rules.items() if "stamp" in r})
        return flow, {f: r for f, r in rules.items() if "stamp" not in r}


class _RuleItems:
    """How a workflow rule sweep reads and writes one of the core's nodes (`workflow.Items`):
    opened with the core's seal, and written as its creator."""

    def __init__(self, core: "Core") -> None:
        self.core = core

    def get(self, root: str) -> Tuple[Any, Optional[dict]]:
        from mantle.services import workflow
        store, seal = self.core.store, self.core.seal()
        node = store.node(root)
        if node is None:
            return None, None
        opened = seal.open(node.root_id, node.id, node.sealed) if node.sealed else {}
        entity = SimpleNamespace(id=node.id, root_id=node.id, content_type=node.content_type,
                                 context=dict(opened.get("context") or {}),
                                 created_by=opened.get("created_by") or "",
                                 collection_id=store.made_by(node.id))
        return entity, workflow._flow_for(None, entity, node.content_type, _scope(store, seal))

    def put(self, entity: Any) -> None:
        from mantle.services.workflow import TransitionRefused
        try:
            self.core.session(entity.created_by).update(entity.id, context=entity.context)
        except NotFound:
            raise TransitionRefused("its creator no longer reaches it to write the rule") from None

    def waiters(self, target: str, edge: str) -> List[str]:
        """The nodes that link to ``target`` under ``edge``, each once."""
        return list(dict.fromkeys(src for label, src in self.core.store.links_in(target)
                                  if label == edge))

    def acting(self) -> Any:
        from contextlib import nullcontext
        return nullcontext()

    def notify(self, principal: str, about: str, title: str, state: str) -> bool:
        """A notice for ``principal`` in their Inbox that ``about`` entered ``state``, when they read
        it: made in their own session, so it is theirs alone. Whether it was put."""
        from mantle.core.router import with_inbox
        from mantle.services.seed_provisioning.user_provisioning import INBOX_NAME, inbox_workspace_id
        from mantle.services.workflow import NOTICE_CT
        from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
        session = self.core.session(principal)
        try:
            session.read(about)
        except NotFound:
            return False
        with_inbox(self.core, principal)
        inbox = inbox_workspace_id(principal)
        if self.core.store.node(inbox) is None:
            own = [r for r in session.roots(content_type=WORKSPACE_CONTENT_TYPE)
                   if r.get("created_by") == principal
                   and str((r.get("context") or {}).get("title") or "").casefold() == INBOX_NAME.casefold()]
            if not own:
                return False
            inbox = own[0]["id"]
        session.create(content_type=NOTICE_CT, parent=inbox,
                       context={"title": title or "Untitled", "about": about, "state": state})
        from mantle.services import webpush
        webpush.tell(session.list(inbox).get("items") or [], title, about)
        return True


class _CoreSchedules:
    """Where `services.schedules.fire_in` finds and writes the core's schedules. A schedule's last
    firing and its count are kept in its own context (`last_fired_at`, `fired`): the core has no
    columns for them."""

    def __init__(self, core: "Core") -> None:
        self.core = core

    def schedules(self):
        from datetime import datetime, timezone
        from mantle.services.schedules import SCHEDULE_CT
        store, seal, after = self.core.store, self.core.seal(), ""
        while True:
            page = store.of_type(SCHEDULE_CT, after=after)
            for n in page:
                opened = seal.open(n.root_id, n.id, n.sealed) if n.sealed else {}
                ctx = opened.get("context") or {}
                yield {"id": n.id, "content_type": SCHEDULE_CT, "collection_id": store.made_by(n.id),
                       "created_by": opened.get("created_by") or "", "context": ctx,
                       "created_time": datetime.fromtimestamp(n.created_at, timezone.utc).isoformat(),
                       "last_fired_at": ctx.get("last_fired_at"), "fired": ctx.get("fired")}
            if len(page) < 200:
                return
            after = page[-1].id

    def notify(self, principal: str, target: str, title: str) -> bool:
        return _RuleItems(self.core).notify(principal, target, title, "due")

    def record(self, doc, run, role, now, context) -> Dict[str, Any]:
        from mantle.services.schedules import RUN_CT, _iso
        session = self.core.session(doc["created_by"])
        item = session.create(content_type=RUN_CT, parent=doc["collection_id"],
                              context={**run, "status": "pending", **({"operator": role} if role else {})})
        session.update(doc["id"], context={**context, "last_fired_at": _iso(now),
                                           "fired": int(doc.get("fired") or 0) + 1})
        return item


#: The events a core write raises, as the current store's boundary names them
#: (`db.doc_boundary`).
CREATED, UPDATED, DELETED = "artifact.created", "artifact.updated", "artifact.deleted"


def _announces(event: str, *, node: str = "node_id", container: Optional[str] = None):
    """A write method that announces what it wrote once it returns: one ``event`` on the node
    its ``node`` argument names (or, for a create, the id it answers), addressed to its
    ``container`` argument, else to the container the node was made in. A delete announces each
    node it erased, to the container the first was in before the write."""
    def wrap(fn):
        import functools
        import inspect
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def run(self, *args, **kwargs):
            bound = sig.bind(self, *args, **kwargs)
            nid = bound.arguments.get(node)
            core = self.core
            before = None
            if event == DELETED and nid and core.on_change is not None:
                before = (core.home_of(nid), getattr(core.store.node(nid), "content_type", None))
            out = fn(self, *args, **kwargs)
            if core.on_change is None:
                return out
            if event == DELETED:
                home, ct = before or (nid, None)
                for gone in (out or {}).get("deleted") or [nid]:
                    core.announce(DELETED, gone, home, self.principal, ct)
                return out
            nid = nid or (out or {}).get("id")
            if nid:
                where = bound.arguments.get(container) if container else None
                core.announce(event, nid, where or core.home_of(nid), self.principal)
            return out
        return run
    return wrap


class Session:
    """One request's view: its principal, reach and seal."""

    def __init__(self, core: Core, principal: str, bound: Optional[Bound] = None,
                 made_root: Optional[Callable[[str], None]] = None) -> None:
        """``made_root``: for a credential held to a reach (``bound``), how a new root it makes
        joins that reach; a held credential with none makes nodes inside its reach only."""
        if not principal:
            raise NotFound("no principal")
        self.core = core
        self.principal = principal
        self.bound = bound
        self.made_root = made_root
        self.reach = Reach(core.store, principal, bound)
        self._owned = False
        self.seal = core.seal()
        self._search_key: Optional[bytes] = None
        #: Files the versions this request's writes pruned named, erased once it commits.
        self._unnamed: Set[str] = set()

    def _skey(self) -> bytes:
        """The search key: derived from `core.key`, or under principal custody from this
        principal's own open key, so the node makes no token of a person's words."""
        if self._search_key is None:
            if self.seal.strict:
                master = self.seal.master(self.principal)
                if master is None:
                    from mantle.search.mantle.principal_custody import KeyClosed
                    raise KeyClosed("%r searches and is indexed only while their key is open"
                                    % self.principal)
                self._search_key = search_key(master)
            else:
                self._search_key = search_key(self.seal._secret_fn())
        return self._search_key

    def _view(self, node: Node, state: str = STATE_LIVE,
              opened: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        content = (opened if opened is not None
                   else self.seal.open(node.root_id, node.id, node.sealed) if node.sealed else {})
        return {"id": node.id, "content_type": node.content_type, "created_at": node.created_at,
                "updated_at": node.updated_at, "context": content.get("context", {}),
                "content": content.get("content"), "created_by": content.get("created_by") or "",
                "state": state, "version": version_of(node),
                "allowed_actions": sorted(self.reach.held_on(node.id)),
                **({"generation": content["generation"]} if content.get("generation") else {})}

    def _own(self) -> None:
        """Make sure the writer's own key is in the node's custody before they write, once a
        request (`Core.own_key`)."""
        if not self._owned:
            self._owned = True
            if self.core.keyring is not None:
                self.core.own_key(self.principal)
                self.seal.forget(self.principal)

    def _put(self, node: Node, record: Dict[str, Any], *, was: Optional[Node] = None,
             opened: Optional[Dict[str, Any]] = None) -> None:
        """Write ``record`` as ``node``'s newest version, in the caller's transaction: signed by
        this principal and naming the version it replaces, ``was`` (opened as ``opened`` when the
        caller has it), which the chain keeps (`mantle.core.history`), then prune the node's
        versions to the number the new record's context keeps (`history.kept`), so every writer
        prunes. A replaced record that was never signed is not a version, so the record written
        over it is the node's first. The files the pruned versions named are erased by `_settle`
        once the caller's transaction commits.

        The record's ``archived`` (``{"by", "at", "kept"}``, or None for live) is the node's
        archive state, which the store indexes; a record that does not set it keeps the node's."""
        self._own()
        store = self.core.store
        parent = None
        if was is not None and was.sealed:
            if opened is None:
                opened = self.seal.open(was.root_id, was.id, was.sealed)
            parent = digest(opened) if opened.get("sig") else None
            history.keep(store, self.seal, was, version_of(was), parent)
        archived = record["archived"] if "archived" in record else store.archived_state(node.id)
        record = {k: v for k, v in record.items() if k != "archived"}
        if archived:
            record["archived"] = archived
        signed = self.seal.sign(node.id, record, by=self.principal, parent=parent)
        store.put_node(Node(node.id, node.root_id, node.content_type, node.created_at,
                            node.updated_at, self.seal.seal(node.root_id, node.id, signed),
                            node.content_ref))
        store.set_archived(node.id, archived)
        if was is not None:
            self._unnamed |= history.prune(store, self.seal, node,
                                           history.kept(record.get("context")))

    def _set_archived(self, node_id: str, kept: Optional[bool], *,
                      only: Optional[bool] = None) -> None:
        """Write the node's next version archived by this principal now: into Trash, or with
        ``kept`` archived for good; with ``kept`` None, live again, from either state or with
        ``only`` from that one. A node already where it is asked to go is not written, so it keeps
        who archived it and when."""
        store = self.core.store
        node = store.node(node_id)
        if node is None or not node.sealed:
            raise NotFound(node_id)
        now_state = store.archived_state(node_id)
        if kept is None:
            if not now_state or (only is not None and now_state["kept"] != only):
                return
            new = None
        else:
            if now_state and now_state["kept"] == kept:
                return
            new = {"by": self.principal, "at": now(), "kept": kept}
        opened = self.seal.open(node.root_id, node.id, node.sealed)
        self._put(node, {**opened, "archived": new}, was=node, opened=opened)

    def chain(self, node_id: str) -> List[str]:
        """``node_id``'s versions as their digests, newest first back to its first, each one's
        signature verified and each naming the one before it; held to reading the node. A version
        that does not verify, or names a parent the node does not keep, is `Tampered`."""
        store = self.core.store
        node = store.node(node_id) if self.reach.can(node_id, "read") else None
        if node is None or not node.sealed:
            raise NotFound(node_id)
        return [d for d, _, _ in self._walk(node)]

    def _walk(self, node: Node) -> List[Tuple[str, Optional[str], Dict[str, Any]]]:
        """The node's versions, newest first back to its first or to where retention ended its
        History (`Store.history_floor`), as (digest, version, record); the head's version is None.
        Each is verified as its writer's and as the parent the one after it names; one that is
        not is `Tampered`, as is a parent the chain does not hold above the floor."""
        store = self.core.store
        floor = store.history_floor(node.id)
        record = self.seal.open(node.root_id, node.id, node.sealed)
        out: List[Tuple[str, Optional[str], Dict[str, Any]]] = []
        version: Optional[str] = None
        while True:
            self.seal.verify(node.id, record)
            d = digest(record)
            if out and d != out[-1][2].get("parent"):
                raise Tampered(f"a version of {node.id!r} is not the parent the next one names")
            out.append((d, version, record))
            parent = record.get("parent")
            if parent is None:
                return out
            version = store.version_of_digest(node.id, parent)
            got = history.record(store, self.seal, node, version) if version else None
            if got is None and parent == floor:
                return out                         # older versions were dropped by retention
            if got is None or not got[1]:
                raise Tampered(f"a version of {node.id!r} names a parent it does not keep: {parent}")
            record = got[1]

    def _live(self, ids: List[str]) -> List[str]:
        gone = self.core.store.archived_among(ids)
        return [i for i in ids if i not in gone]

    # -- read -----------------------------------------------------------------------------------

    def read(self, node_id: str) -> Dict[str, Any]:
        """The node; a stream still open reads as its content before the first append, then its
        segments, one per line, with its state and count under ``stream``."""
        if not self.reach.can(node_id, "read"):
            raise NotFound(node_id)
        node = self.core.store.node(node_id)
        if node is None:
            raise NotFound(node_id)
        trashed = self.core.store.archived_among([node_id])
        view = self._view(node, STATE_ARCHIVED if trashed else STATE_LIVE)
        state = self.core.store.stream_state(node_id)
        if state == "open":
            texts = self._segment_texts(node)
            view.update(content=_streamed(view.get("content"), texts),
                        stream={"state": state, "segments": len(texts)})
        elif state == "final":
            view["stream"] = view["context"].get("stream") or {"state": state}
        return view

    def _segment_texts(self, node: Node) -> List[str]:
        return [self.seal.open_segment(node.root_id, node.id, seq, blob)
                for seq, _, blob in self.core.store.segments(node.id)]

    # -- streams: a node that grows by appends --------------------------------------------------

    def append(self, node_id: str, text: str) -> Dict[str, Any]:
        """Add one segment to the end of ``node_id``: `append_many` with one text."""
        return self.append_many(node_id, [text])

    @_announces(UPDATED)
    def append_many(self, node_id: str, texts: List[str]) -> Dict[str, Any]:
        """Add ``texts`` to the end of ``node_id`` as segments, in order, in one write (Update).
        Each segment is sealed and its words searchable once this returns; the node itself is not
        rewritten, so an append keeps no version. A finalised stream refuses it (`StreamFinal`).
        ``segment`` answers the last segment's number."""
        node = self._updatable(node_id)
        store = self.core.store
        key = self._skey()
        cx = store.connect()
        cx.execute("BEGIN IMMEDIATE")
        try:
            if store.stream_state(node_id) == "final":
                raise StreamFinal(node_id)
            seq = store.next_segment(node_id) - 1
            for text in texts:
                seq += 1
                store.put_segment(node_id, seq, now(),
                                  self.seal.seal_segment(node.root_id, node_id, seq, text))
                self.core.index.put_segment(key, node_id, text)
            cx.execute("COMMIT")
        except BaseException:
            cx.execute("ROLLBACK")
            raise
        return {"id": node_id, "segment": seq, "added": len(texts),
                "stream": {"state": "open", "segments": seq + 1}}

    def finalise(self, node_id: str) -> Dict[str, Any]:
        """Join the stream into its content, once: what the node held before its first append,
        then the segments in append order, as one update, so History keeps one version for the
        whole stream. ``context.stream`` becomes ``{state: "final", segments, sha256}``, the
        SHA-256 of that content. A finalised stream answers as it is; a node never appended to
        has no stream (`NoStream`). The update names the version it read once appends stopped, so
        a context edit in between is joined, never overwritten. Its segments are dropped then, and
        its content is searched in their place, as each later update leaves it."""
        self._updatable(node_id)
        store = self.core.store
        state = store.stream_state(node_id)
        if state == "final":
            return {"id": node_id, "stream": self.read(node_id).get("stream")}
        if state is None:
            raise NoStream(node_id)
        self._in_one(lambda: store.finalise_stream(node_id))   # appends stop here
        try:
            for attempt in range(3):
                node = store.node(node_id)
                if node is None:
                    raise NotFound(node_id)
                current = self.seal.open(node.root_id, node.id, node.sealed) if node.sealed else {}
                texts = self._segment_texts(node)
                content = _streamed(current.get("content"), texts)
                stream = {"state": "final", "segments": len(texts),
                          "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()}
                try:
                    self.update(node_id, context={**current.get("context", {}), "stream": stream},
                                content=content, if_match=version_of(node))
                    break
                except Stale:
                    if attempt == 2:
                        raise
        except BaseException:
            self._in_one(lambda: store.reopen_stream(node_id))
            raise
        return {"id": node_id, "stream": stream}

    def roots(self, *, content_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """The nodes the principal holds a grant on and reads, oldest first: its workspaces and
        whatever else was given to it whole. `content_type` keeps one type."""
        ids = self._live(self.reach.visible(self.core.store.held_by(self.principal)))
        nodes = [n for n in self.core.store.nodes(ids)
                 if content_type is None or n.content_type == content_type]
        return [self._view(n) for n in sorted(nodes, key=lambda n: (n.created_at, n.id))]

    def changed(self, *, after: Optional[Tuple[float, str]] = None, limit: int = 50,
                scan: int = 2000) -> Dict[str, Any]:
        """A page of what changed under what the principal holds, newest first: the live nodes it
        reads, each with `why`, the container it sits in (or itself, for a root it holds). Reads
        at most `scan` nodes; `next` is the `(updated_at, id)` to read on from, or None at the end."""
        store, roots = self.core.store, self.core.store.held_by(self.principal)
        items: List[Dict[str, Any]] = []
        read = 0
        while len(items) < limit and read < scan:
            got = store.changed_under(roots, after=after, limit=min(200, scan - read))
            if not got:
                return {"items": items, "next": None}
            read += len(got)
            seen = set(self._live(self.reach.visible([n.id for n, _ in got])))
            for node, via in got:
                after = (node.updated_at, node.id)
                if node.id in seen:
                    items.append(dict(self._view(node), why=via))
                    if len(items) == limit:
                        break
        return {"items": items, "next": after}

    def visible(self, content_types: List[str], *, action: str = "read",
                named: Optional[str] = None) -> List[Dict[str, Any]]:
        """Every live node of any of ``content_types`` the principal reaches for ``action``, each
        once and in id order: what a picker offers. With ``named``, only those whose title holds
        that text, case aside: what a picker's search box finds from part of a word, which the
        search's whole-word tokens cannot."""
        store = self.core.store
        ids = store.under(store.held_by(self.principal), content_types)
        views = [self._view(n) for n in store.nodes(self._live(self.reach.visible(ids, action)))]
        text = (named or "").strip().casefold()
        if not text:
            return views
        return [v for v in views
                if text in str(v["context"].get("title") or v["context"].get("name") or "").casefold()]

    def batch(self, ids: List[str]) -> List[Dict[str, Any]]:
        """The nodes of ``ids`` the principal reads, in that order, each once; one in Trash reads
        as archived."""
        ids = self.reach.visible(list(dict.fromkeys(ids)))
        trashed = self.core.store.archived_among(ids)
        return [self._view(n, STATE_ARCHIVED if n.id in trashed else STATE_LIVE)
                for n in self.core.store.nodes(ids)]

    def list(self, container_id: str, *, after: str = "", limit: int = 50, skip: int = 0,
             content_type: Optional[str] = None, archived: bool = False) -> Dict[str, Any]:
        """A keyset page of the container's members the principal reaches, in member order, live
        ones or, with ``archived``, those kept archived (never those in Trash), of
        ``content_type`` when given. The store selects the members by state and type, so a page
        costs the same however many other members the container holds; ``skip`` members are
        passed over on the edges alone, reading none of them. `next` is the cursor for the page
        after, or None at the end; `order_version` is what `move` checks."""
        if not self.reach.can(container_id, "read"):
            raise NotFound(container_id)
        store, limit = self.core.store, max(1, min(int(limit), 1000))
        state = STATE_ARCHIVED if archived else STATE_LIVE
        pick = {"content_type": content_type, "archived": bool(archived)}
        items: List[Dict[str, Any]] = []
        page = {"order_version": store.order_version(container_id)}
        while skip > 0:
            edges = store.children(container_id, after=after, limit=1000, **pick)
            seen = set(self.reach.visible([e.dst for e in edges]))
            for e in edges:
                after = e.cursor
                skip -= e.dst in seen
                if not skip:
                    break
            if skip and len(edges) < 1000:
                return {"items": [], "next": None, **page}
        while len(items) < limit:
            edges = store.children(container_id, after=after, limit=limit, **pick)
            by = {e.dst: e for e in edges}
            for n in store.nodes(self.reach.visible([e.dst for e in edges])):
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
        more = bool(store.children(container_id, after=after, limit=1, **pick))
        return {"items": items, "next": after if more else None, **page}

    def search(self, text: str = "", *, limit: int = 20, vector: Optional[List[float]] = None,
               space_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Up to ``limit`` live nodes the principal reads that match ``text``, read in the search
        language (`search.query_parser`): its words and phrases are asked of the index, and its
        field filters (``type:``, ``tag:``, ``title:`` ...) keep the nodes that meet every one
        (`search.field_filters`), so a filter is never searched as words. A filter the language
        cannot resolve raises `QueryFilterError`.

        Given ``vector``, the search is the union of two arms (Pharos retrieval.md §8): the nodes
        nearest it in ``space_id`` (`mantle.core.vectors`) and the nodes the words find, both under
        the same filters and reach. The vector orders every candidate that has a vector in that
        space, each with its distance and the embedding it was ranked by; the words' hits with none
        follow in their own order. No weight blends the two arms, no score is compared across
        them and no candidate is dropped: each arm gives up to ``limit``, and the union is
        answered whole.

        A hit that is a stream reads as `read` gives it (its segments joined), so the words that
        found it are in its text."""
        parsed = parse_query(text)
        words = " ".join(t.text for t in parsed.terms if t.modifier is not TermModifier.EXCLUDED)
        meets = compile_filters(parsed.filters)
        store = self.core.store

        def visible(ids: List[str]) -> List[str]:
            ids = self._live(self.reach.visible(ids))
            if meets is None:
                return ids
            kept = {n.id for n in store.nodes(ids) if meets(self._doc(n))}
            return [i for i in ids if i in kept]

        if vector is not None:
            ((space, _, values),) = checked([{"values": vector, "space_id": space_id}])
            near = self.core.vectors.query(self.seal, space, values, visible, limit=limit)
            lexical = self.core.index.query(self._skey(), words, visible, limit=limit,
                                            grantee=self.principal)
            placed = {h: (d, e) for h, d, e in near}
            placed.update(self.core.vectors.distances(
                self.seal, space, values, [h for h, _ in lexical if h not in placed]))
            covers = dict(lexical)
            order = ([(h, {"distance": d, "embedding": e})
                      for h, (d, e) in sorted(placed.items(), key=lambda kv: (kv[1][0], kv[0]))]
                     + [(h, {}) for h, _ in lexical if h not in placed])
            found = {n.id: n for n in store.nodes([h for h, _ in order])}
            seen = self._hits(found)
            return [dict(seen[h], **extra, **({"covers": covers[h]} if h in covers else {}))
                    for h, extra in order if h in found]
        hits = self.core.index.query(self._skey(), words, visible, limit=limit,
                                     grantee=self.principal)
        nodes = {n.id: n for n in store.nodes([h for h, _ in hits])}
        seen = self._hits(nodes)
        return [dict(seen[h], covers=c) for h, c in hits if h in nodes]

    def _hits(self, nodes: Dict[str, Node]) -> Dict[str, Dict[str, Any]]:
        """Each found node as a search answers it: as `read` gives it when it is a stream, so an
        open stream's text holds its segments, the words that found it among them; else its view."""
        streamed = self.core.store.streamed(list(nodes))
        return {i: self.read(i) if i in streamed else self._view(n) for i, n in nodes.items()}

    def _doc(self, node: Node) -> Dict[str, Any]:
        """``node`` opened, in the shape a field filter reads (`field_filters.FILTERABLE_FIELDS`)."""
        content = self.seal.open(node.root_id, node.id, node.sealed) if node.sealed else {}
        return {"id": node.id, "root_id": node.root_id, "content_type": node.content_type,
                "context": content.get("context", {}), "created_by": content.get("created_by"),
                "created_time": node.created_at, "modified_time": node.updated_at}

    # -- write ----------------------------------------------------------------------------------

    @_announces(CREATED, node="", container="parent")
    def create(self, *, content_type: str, context: Dict[str, Any], content: Any = None,
               parent: Optional[str] = None, node_id: Optional[str] = None,
               before: Optional[str] = None,
               bookkept: Optional[Dict[str, Any]] = None,
               vectors: Optional[List[Dict[str, Any]]] = None,
               generation: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Make a node: inside `parent` (which the principal reaches for create), last or just
        before its member `before`, or as a new root, whose one grant is the creator's.
        ``bookkept`` is the server's own part of its context (an upload's state), which a client
        never writes. ``vectors`` are the node's supplied embeddings, one or more per space. ``generation``
        says how the version was made (`mantle.core.generation`), kept in its signed record."""
        cells = by_space(vectors)
        made = generation_of(generation)
        nid = node_id or str(uuid.uuid4())
        store = self.core.store
        if parent:
            if not self.reach.can(parent, "create"):
                raise NotFound(parent)
            parent_node = store.node(parent)
            if parent_node is None:
                raise NotFound(parent)
            root = parent_node.root_id
        elif self.bound is not None and self.made_root is None:
            raise NotFound("a credential held to a reach makes nodes inside it only")
        else:
            root = nid
        entity = SimpleNamespace(id=nid, root_id=nid, content_type=content_type,
                                 context={**_client_part(context or {}), **(bookkept or {})},
                                 created_by=self.principal, collection_id=parent)
        from mantle.services import workflow
        collection_instructions.check_names_a_member(store, nid, entity.context)
        flow, edged = _ruled(entity, None, create=True, scope=_scope(store, self.seal))
        cx = store.connect()
        cx.execute("BEGIN IMMEDIATE")
        try:
            after = self._edged(entity, edged)
            t = now()
            if not parent:
                store.set_owner(nid, self.principal)
                self._own()
            self._put(Node(nid, root, content_type, t, t, None, None),
                      {"context": entity.context, "content": content, "created_by": self.principal,
                       **({"generation": made} if made else {})})
            if parent:
                store.put_edge(parent, nid, origin=True, propagate=FULL)
                if before:
                    self._order(parent, [nid], before)
            else:
                store.put_grant(GrantRow(f"own:{nid}", self.principal, nid, FULL, "active"))
                shard.hold(store, nid)
            self.core.index.put(self._skey(), nid, entity.context, body_text(content_type, content))
            for space, model, parts in cells:
                self.core.vectors.put(self.seal, root, nid, space, model, parts)
            for step in after:
                step()
            workflow.after_create(None, entity, flow, rows=store)
            cx.execute("COMMIT")
        except BaseException:
            cx.execute("ROLLBACK")
            self._unnamed.clear()
            raise
        self._settle()
        if not parent and self.bound is not None and self.made_root is not None:
            self.made_root(nid)
        self.reach = Reach(store, self.principal, self.bound)      # the request's reach has moved
        return self.read(nid)

    @_announces(UPDATED)
    def update(self, node_id: str, *, context: Optional[Dict[str, Any]] = None,
               content: Any = None, if_match: Optional[str] = None,
               bookkept: Optional[Dict[str, Any]] = None,
               content_ref: Optional[str] = None,
               vectors: Optional[List[Dict[str, Any]]] = None,
               generation: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Change the node's context, content or vectors (each replacing the node's one in its space). With ``if_match``, only while the node is at that
        version; otherwise `Stale`, and nothing is written. ``bookkept`` sets the server's own
        context keys and ``content_ref`` the node's file: the byte path's writes, never a
        client's. ``generation`` says how this version was made; a version keeps only its own
        write's."""
        if not self.reach.can(node_id, "update"):
            raise NotFound(node_id)
        cells = by_space(vectors)
        made = generation_of(generation)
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
        from mantle.services import new_titles, workflow
        entity.context = new_titles.settle(
            stored, entity.context, current.get("content") if content is None else content,
            node.content_type)
        if entity.context.get(collection_instructions.FIELD) != stored.get(collection_instructions.FIELD):
            collection_instructions.check_names_a_member(store, node_id, entity.context)
        flow, move = _ruled(entity, stored, create=False, scope=_scope(store, self.seal))
        read = version_of(node)
        ctx = {**entity.context, **(bookkept or {})}
        body = current.get("content") if content is None else content
        record = {"context": ctx, "content": body, "created_by": creator,
                  **({"generation": made} if made else {})}
        cx = store.connect()
        cx.execute("BEGIN IMMEDIATE")
        try:
            held = store.node(node_id)
            if move and (held is None or version_of(held) != (if_match or read)):
                raise self._moved_first(held, move)
            if if_match is not None:
                if held is None or version_of(held) != if_match:
                    raise Stale(version_of(held) if held else "")
            self._put(Node(node.id, node.root_id, node.content_type, node.created_at, now(), None,
                           node.content_ref if content_ref is None else content_ref), record,
                      was=held, opened=current if held and version_of(held) == read else None)
            self.core.index.put(self._skey(), node.id, ctx, body_text(node.content_type, body))
            if store.stream_state(node_id) == "final":
                # A finalised stream's content holds its segments, and search reads that content
                # as it is after each update (`Index.put_body`).
                store.drop_segments(node_id)
                self.core.index.put_body(self._skey(), node.id, _text(body))
            for space, model, parts in cells:
                self.core.vectors.put(self.seal, node.root_id, node.id, space, model, parts)
            workflow.after_write(None, entity, flow, move, rows=store)
            cx.execute("COMMIT")
        except BaseException:
            cx.execute("ROLLBACK")
            self._unnamed.clear()
            raise
        self._settle()
        # The move is written; a rule that cannot run is logged and never undoes it.
        workflow.after_committed(entity, move, _RuleItems(self.core))
        return self._view(store.node(node_id))

    def _moved_first(self, held: Optional[Node], move: Any) -> Exception:
        """The refusal of a state move whose guards ran on a version another write has since
        replaced: the state it holds now, and who its caller stamps name (the holder of a claim)."""
        from mantle.services import on_create
        from mantle.services.workflow import TransitionRefused
        flow, before, after = move
        field = flow["field"]
        ctx = (self.seal.open(held.root_id, held.id, held.sealed).get("context", {})
               if held is not None and held.sealed else {})
        names = [f"{f} is {ctx[f]}" for f, rule in on_create.stamps_for(
                     SimpleNamespace(content_type=held.content_type if held else "", context=ctx)).items()
                 if rule.get("stamp") == "caller" and not on_create._blank(ctx.get(f))]
        return TransitionRefused(
            f"{field} does not move from {before!r} to {after!r}: another write moved it to "
            f"{ctx.get(field)!r} first" + (" (" + ", ".join(names) + ")" if names else ""))

    # -- History: a node's earlier versions ---------------------------------------------

    def versions(self, node_id: str) -> List[Dict[str, Any]]:
        """``node_id``'s earlier versions, read from its chain: newest first back to its first or
        to where retention ended it, each its version, when it was written, who wrote it and its
        title then; held to reading the node. A node written before the core signed its versions
        lists none until they are signed (`mantle.system.sign_core_versions`)."""
        store = self.core.store
        node = store.node(node_id) if self.reach.can(node_id, "read") else None
        if node is None:
            raise NotFound(node_id)
        if not node.sealed or not self.seal.open(node.root_id, node.id, node.sealed).get("sig"):
            return []
        out = []
        for _, v, record in self._walk(node)[1:]:
            title = (record.get("context") or {}).get("title")
            out.append({"version": v, "updated_at": store.version_row(node_id, v)[0],
                        "signed_by": record.get("signed_by"),
                        "title": title if isinstance(title, str) else None})
        return out

    def version(self, node_id: str, version: str) -> Dict[str, Any]:
        """``node_id`` as it was at ``version``, read as the node is; held to reading the node."""
        if not self.reach.can(node_id, "read"):
            raise NotFound(node_id)
        node = self.core.store.node(node_id)
        kept = history.record(self.core.store, self.seal, node, version) if node else None
        if kept is None:
            raise NotFound(f"{node_id}@{version}")
        return {**self._view(kept[0], opened=kept[1]), "version": version}

    def restore(self, node_id: str, version: str) -> Dict[str, Any]:
        """Write ``version``'s context and content back as the node's newest version: an update,
        so it needs Update and runs the type's rules and workflow, and the record it replaces is
        kept in turn."""
        was = self.version(node_id, version)
        from mantle.services.mint_context import BOOKKEEPING_KEYS
        return self.update(node_id, context=was["context"], content=was["content"],
                           bookkept={k: v for k, v in was["context"].items() if k in BOOKKEEPING_KEYS},
                           content_ref=self.core.store.version_row(node_id, version)[2])

    # -- a node's file: sealed under its root, held by content address (Pharos §24, §54) ---------

    def upload(self, parent: str, *, filename: str, content_type: Optional[str] = None,
               size: Optional[int] = None, context: Optional[Dict[str, Any]] = None,
               before: Optional[str] = None) -> Dict[str, Any]:
        """Make a file's node inside ``parent``, its upload pending until its bytes arrive
        (`put_bytes`): the byte path's first step, a create like any other (§23: an upload is
        stored live)."""
        upload: Dict[str, Any] = {"status": "pending"}
        if size is not None:
            upload["size"] = int(size)
        return self.create(content_type=content_type or "application/octet-stream",
                           context={"title": filename, **(context or {}), "filename": filename},
                           parent=parent, before=before, bookkept={"upload": upload})

    def put_bytes(self, node_id: str, data: bytes) -> Dict[str, Any]:
        """Hold ``data`` as the node's file: sealed under its root, put in the content store by
        the address of the sealed blob, and named by the node's ``content_ref`` in a new version,
        which completes an open upload. Needs Update. The same bytes again write nothing."""
        if not self.reach.can(node_id, "update"):
            raise NotFound(node_id)
        node = self.core.store.node(node_id)
        if node is None:
            raise NotFound(node_id)
        ctx = (self.seal.open(node.root_id, node.id, node.sealed) if node.sealed else {}).get("context") or {}
        digest = hashlib.sha256(data).hexdigest()
        upload = ctx.get("upload") if isinstance(ctx.get("upload"), dict) else None
        done = {"upload": {**upload, "status": "complete"}} if upload else {}
        if ctx.get("content_sha256") == digest and node.content_ref:
            return self.update(node_id, bookkept=done) if upload and upload.get("status") != "complete" \
                else self._view(node)
        from mantle.services.content_service import cas_ref_for
        blob = self.seal.seal_bytes(node.root_id, node.id, data)
        ref = cas_ref_for(blob)
        tier = self.core.blobs()
        if tier is None:
            raise NoBytes("this node has no content store to hold a file in")
        tier.put(ref, blob, collection=node.root_id)
        return self.update(node_id, bookkept={"content_sha256": digest, "content_bytes": len(data),
                                              **done}, content_ref=ref)

    def bytes_of(self, node_id: str) -> Tuple[bytes, Dict[str, Any], str]:
        """The node's file, its context and its content type. Needs Read; a node read that holds
        no file is `NoBytes`."""
        if not self.reach.can(node_id, "read"):
            raise NotFound(node_id)
        node = self.core.store.node(node_id)
        if node is None:
            raise NotFound(node_id)
        ctx = (self.seal.open(node.root_id, node.id, node.sealed) if node.sealed else {}).get("context") or {}
        tier = self.core.blobs() if node.content_ref else None
        if tier is None:
            raise NoBytes(node_id)
        blob = tier.get(node.content_ref, collection=node.root_id)
        return self.seal.open_bytes(node.root_id, node.id, blob), ctx, node.content_type

    def has_bytes(self, node_id: str) -> bool:
        """Whether the node, which the principal reads, holds a file."""
        if not self.reach.can(node_id, "read"):
            raise NotFound(node_id)
        node = self.core.store.node(node_id)
        if node is None:
            raise NotFound(node_id)
        return bool(node.content_ref)

    def upload_status(self, node_id: str, *, status: Optional[str] = None,
                      progress: Optional[float] = None) -> Dict[str, Any]:
        """Record an upload's state (``uploading``, ``complete`` or ``failed``), with its progress.
        Needs Update. Progress alone writes nothing: each write is a version, and a client reports
        progress many times a second."""
        if not self.reach.can(node_id, "update"):
            raise NotFound(node_id)
        node = self.core.store.node(node_id)
        if node is None:
            raise NotFound(node_id)
        ctx = (self.seal.open(node.root_id, node.id, node.sealed) if node.sealed else {}).get("context") or {}
        upload = dict(ctx.get("upload") or {}) if isinstance(ctx.get("upload"), dict) else {}
        if status is None or status == upload.get("status"):
            return self._view(node)
        if status is not None:
            upload["status"] = status
        if progress is not None:
            upload["progress"] = progress
        return self.update(node_id, bookkept={"upload": upload})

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
        self._put(Node(node.id, node.root_id, node.content_type, node.created_at, now(), None,
                       node.content_ref), {**opened, "context": context}, was=node, opened=opened)
        self.core.index.put(self._skey(), node.id, context,
                            body_text(node.content_type, opened.get("content")))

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
        self._put(Node(part_id, home_node.root_id, spec["creates"], t, t, None, None),
                  {"context": ctx, "content": None, "created_by": pid})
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

    @_announces(UPDATED, container="container_id")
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
        transaction: each one's record, its kept versions (whole or delta), its stream's segments
        and the files it and its kept versions name, so all of it opens under the new root as it
        did under the old. Each file is put in the content store at its new address; the old
        addresses are left to `_settle`, which erases them once the caller's write commits."""
        store, seal, front = self.core.store, self.seal, [node_id]
        while front:
            nxt = []
            for n in store.nodes(front):
                if n.root_id != root:
                    old = n.root_id
                    opened = seal.open(old, n.id, n.sealed) if n.sealed else {}
                    blob = seal.seal(root, n.id, opened) if n.sealed else None
                    store.put_node(Node(n.id, root, n.content_type, n.created_at, n.updated_at,
                                        blob, n.content_ref))
                    for v, kept, base in store.kept_versions(n.id):
                        store.reseal_version(n.id, v, seal.seal_raw(
                            root, n.id, seal.open_raw(old, n.id, kept)) if base is None
                            else seal.seal_version(root, n.id, v,
                                                   seal.open_version(old, n.id, v, kept)))
                    for seq, _, part in store.segments(n.id):
                        store.reseal_segment(n.id, seq, seal.seal_segment(
                            root, n.id, seq, seal.open_segment(old, n.id, seq, part)))
                    for ref in sorted(store.content_refs([n.id])):
                        self._reseal_file(n.id, ref, old, root)
                nxt += [e.dst for e in store.children(n.id, limit=1 << 30) if e.origin]
            front = nxt

    def _reseal_file(self, node_id: str, ref: str, old: str, root: str) -> None:
        """Hold the file at ``ref``, sealed under ``old``, sealed under ``root`` instead: put at
        its new address, named there by the node and its kept versions, ``ref`` left unnamed."""
        from mantle.services.content_service import cas_ref_for
        tier = self.core.blobs()
        if tier is None:
            raise NoBytes("this node has no content store to hold a file in")
        data = self.seal.open_bytes(old, node_id, tier.get(ref, collection=old))
        blob = self.seal.seal_bytes(root, node_id, data)
        new = cas_ref_for(blob)
        tier.put(new, blob, collection=root)
        self.core.store.move_ref(node_id, ref, new)
        self._unnamed.add(ref)

    @_announces(UPDATED, container="container_id")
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
            try:
                self._in_one(move_home)
            except BaseException:
                self._unnamed.clear()
                raise
            self._settle()
        else:
            self._deletable(node_id)
            self._in_one(lambda: self._set_archived(node_id, False))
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

    def _settle(self) -> None:
        """Erase the files the committed write's pruned versions named that nothing names now."""
        refs, self._unnamed = self._unnamed, set()
        self._drop_unnamed(refs)

    def _drop_unnamed(self, refs: Set[str]) -> None:
        """Erase each file of ``refs`` that no node or kept version names any more."""
        gone = sorted(r for r in refs if not self.core.store.names_ref(r))
        if gone:
            from mantle.services.artifact_erasure import _drop_blob
            tier = self.core.blobs()
            for r in gone:
                _drop_blob(r, tier)
            self.core.store.settle()

    def _in_one(self, fn: Callable[[], None]) -> None:
        cx = self.core.store.connect()
        cx.execute("BEGIN IMMEDIATE")
        try:
            fn()
            cx.execute("COMMIT")
        except BaseException:
            cx.execute("ROLLBACK")
            raise

    @_announces(UPDATED)
    def trash(self, node_id: str) -> Dict[str, Any]:
        node = self._deletable(node_id)
        self._in_one(lambda: self._set_archived(node_id, False))
        return self._view(node, STATE_ARCHIVED)

    @_announces(UPDATED)
    def untrash(self, node_id: str) -> Dict[str, Any]:
        node = self._deletable(node_id)
        self._in_one(lambda: self._set_archived(node_id, None))
        return self._view(node)

    def _updatable(self, node_id: str) -> Node:
        if not self.reach.can(node_id, "update"):
            raise NotFound(node_id)
        node = self.core.store.node(node_id)
        if node is None:
            raise NotFound(node_id)
        return node

    @_announces(UPDATED)
    def archive(self, node_id: str) -> Dict[str, Any]:
        """Keep the node archived for good (Update); one in Trash also needs Delete to leave it."""
        node = self._updatable(node_id)
        if self.core.store.trashed_among([node_id]):
            self._deletable(node_id)
        self._in_one(lambda: self._set_archived(node_id, True))
        return self._view(node, STATE_ARCHIVED)

    @_announces(UPDATED)
    def unarchive(self, node_id: str) -> Dict[str, Any]:
        """Make a kept-archived node live again (Update). One in Trash stays there: untrash it."""
        node = self._updatable(node_id)
        self._in_one(lambda: self._set_archived(node_id, None, only=True))
        trashed = self.core.store.trashed_among([node_id])
        return self._view(node, STATE_ARCHIVED if trashed else STATE_LIVE)

    def trashed(self) -> List[Dict[str, Any]]:
        """What the principal put in Trash and may still delete, most recent first, each with
        when it is deleted for good (`purge_after`, ISO)."""
        store = self.core.store
        at = store.archived_at(self.principal)
        ids = self.reach.visible(store.archived_by(self.principal), "delete")
        return [dict(self._view(n, STATE_ARCHIVED), purge_after=time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime(at[n.id] + TRASH_DAYS * 86400)))
                for n in store.nodes(ids)]

    @_announces(DELETED)
    def delete(self, node_id: str) -> Dict[str, Any]:
        """Erase ``node_id`` and every member reached only through what is erased: their rows,
        every kept version, their edges, grants and search postings, and each file blob no row
        left names, from every content tier (`artifact_erasure._drop_blob`). A blob another node
        still names is kept and listed under ``shared_blobs``. The store's freed pages are zeroed
        and checkpointed out of the WAL, so nothing erased stays in its files. Answers the ids
        ``deleted``, the ``blobs`` removed and the ``shared_blobs`` kept."""
        self._deletable(node_id)
        store = self.core.store
        doomed = {node_id}
        while True:
            kids = {e.dst for n in doomed for e in store.children(n, limit=1 << 30)} - doomed
            more = {k for k in kids if all(e.src in doomed for e in store.parents(k))}
            if not more:
                break
            doomed |= more

        if self.core.before_erase is not None:
            self.core.before_erase(self, [(n, getattr(store.node(n), "content_type", None))
                                          for n in sorted(doomed)])
        refs: set = set()

        def erase() -> None:
            # Read under the write lock, so a version written since the walk is counted too.
            refs.update(store.content_refs(sorted(doomed)))
            for n in doomed:
                store.drop_node(n)
                self.core.index.drop(n)
                self.core.vectors.drop(n)
            store.mark_blob_drops(sorted(refs))
        self._in_one(erase)
        self.reach = Reach(store, self.principal, self.bound)
        swept = self.core.sweep_blobs()
        store.settle()
        return {"deleted": sorted(doomed), "blobs": sum(1 for r in refs if r in swept["removed"]),
                "shared_blobs": sorted(r for r in refs if r in swept["shared"])}


__all__ = ["Core", "FULL", "NotFound", "Session", "StreamFinal"]
