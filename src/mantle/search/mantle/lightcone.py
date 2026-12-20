"""The light cone — what a principal's grants reach down the containment lattice, and the
translation of what it reaches into the two granularities key custody and recall each need.

:class:`LightConeResolver` answers "which artifact ids may this principal reach", and
:func:`resolve_authorized_scope` turns that answer into the shapes its consumers can act on:
the ``(cell_principal, collection_id)`` pairs a key can be derived for, and the artifact ids
themselves. Both consumers live outside this module — `oracle.LightConeGrantVerifier` gates
master-key issuance on the pairs, and the search accessors meet the ids against retrieval —
so the translation belongs with the resolver rather than with either caller. There is one
implementation of "what may this principal reach, and under which key", and a second opinion
about it is the S1 class of defect this module's sections below keep closing.

The resolver
------------
The cone is the set of artifact ids a principal's grants reach: down ``contains`` edges from each
allow seed, creation edges and links alike, where the edge's ``propagate`` mask carries the action,
less what the principal's deny grants reach down those and every creation edge.
:mod:`mantle.search.mantle.diamond` is the one walk of it: `diamond.cone` walks it whole for the
cone this module holds, and `diamond.Visible` answers it at chosen artifacts. This module reads
the seeds from the grant ledger, holds the walked cone per store at the reach generation, and
carries it over the reach writes logged since.

It never exceeds `check_access`
-------------------------------
`services.dependencies.check_access` is the gate in front of every artifact read and is the
authority; this resolver must not exceed it. They read the same grant ledger and the same
`attenuation.propagates` prune on each ``propagate`` column, and they compute the same closure from
opposite ends: `check_access` walks ``contains`` edges up from one artifact looking for a grant,
the cone walks them down from every grant. Neither crosses a context edge: a context edge shapes
authority a grant already conferred and confers none. This set feeds
`oracle.LightConeGrantVerifier` (content-key issuance) and `sse/router_accessor` (result
decryption), so reaching more than the read gate allows would hand out a key for an artifact the
gate would 404.

The authority a grant carries is one value, a :class:`~mantle.attenuation.Mask`, composed with the
single attenuation meet. That is what keeps a ``deny``-effect grant from seeding a cone: deny is
the absorbing element of that operator. The per-edge prune is `db.lattice_api.cone_neighbours`.

Grants are read from the store's grant reach index (`db_store.active_reach_grants`), with no Origin
call, so the resolver reads the ledger `check_access` reads. Both MANTLE-SSE lexical and MANTLE
vector search take their authorized set from here.
"""

from __future__ import annotations

import logging
import threading
import time
import weakref
from collections import OrderedDict
from types import MappingProxyType
from typing import (
    AbstractSet,
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from mantle.attenuation import ACTIONS, propagates
from mantle.db import group_claims
from mantle.db import reach_journal as _journal
from mantle.db import seq as _seq
from mantle.db import backend as db_store
from mantle.db import schema as _schema
from mantle.db.edge import EdgesTruncated
from mantle.db.seq import LatticeConn
from mantle.entities.grant import mask_of
from mantle.search.mantle.diamond import Reach, cone
from mantle.services import thread_lanes as _lanes

logger = logging.getLogger(__name__)


#: The ledger's ``grantee_type`` and the acting context's ``principal_type`` are
#: different axes, and this is the one place that says so.
#:
#: ``grantee_type`` is a credential kind — a grant is held either by a principal id
#: (``"user"``) or by a hashed bearer token (``"grant_key"``). That is the
#: whole vocabulary; see ``lattice_api.upsert_user_collection_grant``, which hard-codes
#: ``grantee_type="user"`` for every principal-held grant it mints.
#:
#: ``ActingPrincipal.principal_type`` is a wider entity vocabulary —
#: ``user | server | mcp_client | grant_key | service | delegation``.
#:
PRINCIPAL_GRANT_TYPE = "user"
_LEDGER_KEY_TYPES = frozenset({"grant_key"})


def ledger_grantee_type(principal_type: Optional[str]) -> str:
    """Map an acting-context ``principal_type`` to the ledger's ``grantee_type``.

    Key-shaped principals keep their own kind (they hold grants as a hashed
    credential); every other entity kind acts as a principal id and therefore holds
    :data:`PRINCIPAL_GRANT_TYPE` grants. See the comment above for why this is not
    the identity function.

    NOTE for ``grant_key``: this returns the right *grantee_type*, but a grant key's
    grants are NOT found by looking its principal id up under it. The acting principal
    for a key is the ROOT GRANT's id, while the stored ``grantee_id`` on that root is
    the token hash — so the lookup would come back empty. Resolution for a key goes
    through :meth:`LightConeResolver._grants_for` instead, which walks the bundle.
    """
    return principal_type if principal_type in _LEDGER_KEY_TYPES else PRINCIPAL_GRANT_TYPE


#: Cones held per store, least recently used first out. A cone is a principal's whole reach, so
#: the bound is on how many are held; each one is as large as what that principal can see.
CONE_CACHE_SIZE = 256

_cones: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_cones_lock = threading.Lock()

#: The grants each principal holds, per store, least recently used first out: `(gen, until,
#: grants, grants by resource)` under `(principal, kind, groups)`. Held while no grant step names
#: the principal or one of its groups and none of them expires, so an access check reads none.
GRANTS_CACHE_SIZE = 64

_grants_held: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
#: Per store, `held_by_id`'s answers: `(generation, {id: value or None})` under
#: `(principal, kind, name)`, at most GRANTS_CACHE_SIZE of them.
_by_id_held: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


class ByResource(dict):
    """A principal's grants by the resource each sits on, with the resources its denies carrying
    each action sit on (`denies`) and its allows (`allows`), found once for as long as these
    grants are held.

    The deny grants are picked out in one pass over every grant, on the first action asked; each
    action's set is then read from that short list. A page asks for every action, and a scan of
    all the grants per action costs a prod-sized account seconds."""

    __slots__ = ("_denies", "_deny_masks", "_allows", "_allow_masks")

    def __init__(self) -> None:
        super().__init__()
        self._denies: Dict[str, frozenset] = {}
        self._deny_masks: Optional[List[Any]] = None
        self._allows: Dict[str, frozenset] = {}
        self._allow_masks: Optional[List[Any]] = None

    def allows(self, action: str) -> frozenset:
        """The resources an allow grant carrying *action* sits on: the allow seeds of the cone."""
        got = self._allows.get(action)
        if got is None:
            if self._allow_masks is None:
                from mantle.entities.grant import grant_is_deny, mask_of
                self._allow_masks = [(r, mask_of(g)) for r, gs in self.items()
                                     for g in gs if not grant_is_deny(g)]
            got = frozenset(r for r, m in self._allow_masks if m.allows(action))
            self._allows[action] = got
        return got

    def folded(self, gone: Set[str], added: Sequence[Any]) -> "ByResource":
        """These grants without the grants whose ids are in *gone*, with *added*: a new index that
        keeps what this one found for every resource no grant of either sits on, so a few grants
        written cost a few, not a pass over every grant."""
        out = ByResource()
        touched = set()
        for r, gs in self.items():
            if any(str(g.id) in gone for g in gs):
                touched.add(r)
                gs = [g for g in gs if str(g.id) not in gone]
                if not gs:
                    continue
            out[r] = gs
        for g in added:
            if g.resource_id:
                r = str(g.resource_id)
                if r not in touched:
                    out[r] = list(out.get(r, ()))
                    touched.add(r)
                out.setdefault(r, []).append(g)
        if not touched:
            out._denies, out._deny_masks = self._denies, self._deny_masks
            out._allows, out._allow_masks = self._allows, self._allow_masks
            return out
        from mantle.entities.grant import grant_is_deny, mask_of
        fresh = [(r, g) for r in touched for g in out.get(r, ())]
        if self._allow_masks is not None:
            new = [(r, mask_of(g)) for r, g in fresh if not grant_is_deny(g)]
            out._allow_masks = [(r, m) for r, m in self._allow_masks if r not in touched] + new
            out._allows = {a: frozenset((got - touched) | {r for r, m in new if m.allows(a)})
                           for a, got in self._allows.items()}
        if self._deny_masks is not None:
            new = [(r, mask_of(g)) for r, g in fresh if grant_is_deny(g)]
            out._deny_masks = [(r, m) for r, m in self._deny_masks if r not in touched] + new
            out._denies = {a: frozenset((got - touched) | {r for r, m in new if m.carries(a)})
                           for a, got in self._denies.items()}
        return out

    def denies(self, action: str) -> frozenset:
        got = self._denies.get(action)
        if got is None:
            if self._deny_masks is None:
                from mantle.entities.grant import grant_is_deny, mask_of
                self._deny_masks = [(r, mask_of(g)) for r, gs in self.items()
                                    for g in gs if grant_is_deny(g)]
            got = frozenset(r for r, m in self._deny_masks if m.carries(action))
            self._denies[action] = got
        return got


def _by_resource(grants: Sequence[Any]) -> Dict[str, list]:
    out: Dict[str, list] = ByResource()
    for g in grants:
        if g.resource_id:
            out.setdefault(str(g.resource_id), []).append(g)
    return out

#: One walk of a cone at a time: requests that find the same cone stale wait for the walk under
#: way and read what it held, rather than each walking it again on its own core. Striped by key.
_walks = tuple(threading.RLock() for _ in range(64))


class _Cone:
    """One resolved cone: the id set, its sorted list (made on first ask), the reach generation
    it was read at, the earliest expiry among the grants it was read from, what its deny grants
    took out, and the grant seeds it was walked from (allow, deny). `ids` is None for a cone too
    large to materialise, so the next ask raises at once instead of walking again."""

    __slots__ = ("gen", "until", "ids", "ordered", "denied", "seeds")

    def __init__(self, gen: int, until: float, ids: Optional[FrozenSet[str]],
                 denied: FrozenSet[str] = frozenset(),
                 seeds: Optional[Tuple[FrozenSet[str], FrozenSet[str]]] = None) -> None:
        self.gen, self.until, self.ids, self.ordered = gen, until, ids, None
        self.denied, self.seeds = denied, seeds


def _seed_sets(grants: Sequence[Any], action: str) -> Tuple[FrozenSet[str], FrozenSet[str]]:
    """The resources *grants* seed the cone from for *action*, and those they deny it: the bit
    and the effect read as one mask (`allows`) for the first, `carries` on a deny for the second,
    since a deny grant's bits name the actions it denies."""
    masked = [(g.resource_id, mask_of(g)) for g in grants if g.resource_id]
    return (frozenset(rid for rid, m in masked if m.allows(action)),
            frozenset(rid for rid, m in masked if m.is_deny and m.carries(action)))


def reach_generation(db: Any) -> Optional[int]:
    """The store's reach generation (`schema.c_reach_gen`), or None when *db* is not a lattice
    store, in which case nothing is cached. Every grant write and every containment or context
    edge written moves it, in the writing transaction, so a cone read at one generation is the
    cone until the counter moves, in this process or any other on the same file."""
    conn = getattr(db, "conn", None)
    if not isinstance(conn, LatticeConn):
        return None
    r = conn.read().execute("SELECT n FROM counter WHERE name = ?",
                            (_schema.c_reach_gen(),)).fetchone()
    return int(r[0]) if r else 0


def _earliest_expiry(grants: Sequence[Any]) -> float:
    """The first moment one of *grants* expires, as epoch seconds; infinity when none expires.
    Read the way `lattice_api._unexpired` reads it, and an expiry that does not parse is now."""
    from datetime import datetime, timezone
    until = float("inf")
    for g in grants:
        exp = getattr(g, "expires_at", None)
        if not exp:
            continue
        try:
            e = datetime.fromisoformat(str(exp).strip().replace("Z", "+00:00"))
        except (ValueError, AttributeError, TypeError):
            return 0.0
        if e.tzinfo is None:
            e = e.replace(tzinfo=timezone.utc)
        until = min(until, e.timestamp())
    return until


#: The most nodes `LightConeResolver._seeds_near` reads above a question's targets before it reads
#: every seed instead.
NEAR_SEEDS_CAP = 5000


class LightConeResolver:
    """BFS over containment (creation edges and links) and context edges, with `propagate`
    masks.

    A resolved cone is held per store, keyed on the principal, its kind and the action. When the
    reach generation moves, the held cone reads the logged steps since its own generation
    (`schema.reach_change`) and is carried over them: a step outside the cone keeps it, a context
    edge keeps it (the cone is what containment reaches), a contains edge added or opened under it
    extends it from the new child, and a grant to this principal or a relabel rereads the
    principal's grants and extends it from any new seed. A cone loses members only by a walk:
    an edge removed or narrowed above a member, a seed gone, or a deny that changed. One of its
    grants expiring walks it again too. A grant-key principal is resolved each time: its bundle
    is read through the root grant."""

    def __init__(self, db) -> None:
        self._db = db
        self._last: Dict[tuple, _Cone] = {}
        #: How each cone was last read: ("held", "carried" or "rebuilt", the reach generation),
        #: per principal.
        self._how: Dict[tuple, Tuple[str, Optional[int]]] = {}
        self._until = float("inf")
        self._denied: FrozenSet[str] = frozenset()
        self._seeds: Optional[Tuple[FrozenSet[str], FrozenSet[str]]] = None
        #: Why the last cone could not be carried, for the walk's log line.
        self._why = ""

    def resolve(
        self,
        principal_id: str,
        action: str = "read",
        *,
        principal_type: str = "user",
    ) -> Set[str]:
        """Return artifact IDs the principal can reach for ``action``: the held cone when its
        generation is current, else :meth:`walk`. The set is the caller's own."""
        return set(self._cone(principal_id, action, principal_type).ids)

    def sorted_cone(
        self,
        principal_id: str,
        action: str = "read",
        *,
        principal_type: str = "user",
    ) -> Tuple[str, ...]:
        """The cone :meth:`resolve` returns, in id order, sorted once per generation."""
        return self._ordered(self._cone(principal_id, action, principal_type))

    def sorted_last(self, principal_id: str, action: str = "read", *,
                    principal_type: str = "user") -> Optional[Tuple[str, ...]]:
        """The cone this resolver last returned for the principal and action, in id order, with
        no read of the store; None when it has returned none. A page over the set :meth:`resolve`
        handed back sorts it once per generation rather than once per request."""
        c = self._last.get((principal_id, principal_type, action))
        return None if c is None else self._ordered(c)

    def read_of(self, principal_id: str, action: str = "read", *,
                principal_type: str = "user") -> Optional[Tuple[str, Optional[int]]]:
        """How this resolver last read the cone of the principal and action: "held" when it was
        the cone held at the current reach generation, "carried" when the held cone was carried
        over the reach writes since it was read, "rebuilt" when it was resolved from the store, with the generation it was read at (None for a grant-key principal, which is never
        held). None when it has read none."""
        return self._how.get((principal_id, principal_type, action))

    def visible_of(self, principal_id: str, targets: Iterable[str], action: str = "read", *,
                   principal_type: str = "user") -> Set[str]:
        """The members of *targets* in the principal's cone for *action*: the same answer as
        `resolve(...) & targets`, read from the held cone when one is current or can be carried to
        the store's generation (a collection just made carries it over its creation grant, read
        alone), else walked from both ends (`diamond.Visible`), so the cost follows the targets
        rather than the cone."""
        wanted = {t for t in targets if t}
        if action not in ACTIONS or not wanted:
            return set()
        gen = None if principal_type == "grant_key" else reach_generation(self._db)
        if gen is not None:
            key = (principal_id, principal_type, action, group_claims.of(principal_id))
            try:
                c = self._from_held(self._db.conn, key, gen, principal_id, action,
                                    principal_type)
            except EdgesTruncated:
                c = None
            if c is not None:
                return wanted & c.ids
        # Inside one request (`one_read`) each target's answer is kept, so the checks of a request
        # that ask about the same targets walk the cone once between them.
        from .request_scope import _ONE_READ
        scope = _ONE_READ.get()
        known = None if scope is None else scope.setdefault(
            (id(_store_of(self._db)), "\x00visible_of", principal_id, principal_type, action,
             group_claims.of(principal_id)), {})
        todo = wanted if known is None else {t for t in wanted if t not in known}
        got: Set[str] = set()
        if todo:
            from mantle.search.mantle.diamond import Visible
            allow, deny = self._seeds_near(principal_id, principal_type, todo, action)
            if allow:
                got = Visible(self._db, allow, deny, action).of(todo)
        if known is None:
            return got
        for t in todo:
            known[t] = t in got
        return {t for t in wanted if known.get(t)}

    def _seeds_near(self, principal_id: str, principal_type: str, targets: Set[str],
                    action: str) -> Tuple[FrozenSet[str], FrozenSet[str]]:
        """The principal's seeds that could reach *targets*: its grants on the targets and the nodes
        above them by any `contains` edge (`lattice_api.contains_ancestors`), the only places an
        allow or a deny that reaches them can sit, read by the reach index. So a question about a
        few nodes costs what sits above them, not every grant the principal holds. Every seed
        (`seeds`) when the request already read them, for a grant key, or when the nodes above are
        more than `NEAR_SEEDS_CAP`."""
        from mantle.db.lattice_api import (LatticeDatabase, active_reach_grants_on,
                                           contains_ancestors)

        from .request_scope import _ONE_READ
        scope = _ONE_READ.get()
        store = _store_of(self._db)
        whole = (id(store), "\x00seed_sets", principal_id, principal_type, action)
        if (principal_type == "grant_key" or not isinstance(store, LatticeDatabase)
                or (scope is not None and whole in scope)):
            return self.seeds(principal_id, principal_type, action)
        key = (id(store), "\x00near", principal_id, principal_type, frozenset(targets))
        grants = scope.get(key) if scope is not None else None
        if grants is None:
            above = contains_ancestors(store, targets, NEAR_SEEDS_CAP)
            grants = (None if above is None else active_reach_grants_on(
                store, principal_id, above, ledger_grantee_type(principal_type)))
            if grants is None:
                return self.seeds(principal_id, principal_type, action)
            if scope is not None:
                scope[key] = grants
        return _seed_sets(grants, action)

    @staticmethod
    def _ordered(c: _Cone) -> Tuple[str, ...]:
        if c.ordered is None:
            c.ordered = tuple(sorted(c.ids))
        return c.ordered

    def _cone(self, principal_id: str, action: str, principal_type: str) -> _Cone:
        gen = None if principal_type == "grant_key" else reach_generation(self._db)
        key = (principal_id, principal_type, action, group_claims.of(principal_id))
        conn = self._db.conn if gen is not None else None
        if conn is None:
            return self._walk(None, key, gen, principal_id, action, principal_type)
        # Outside the stripe a reader only takes a held cone. Carrying and walking run under it, so
        # readers of one cone that arrive together after a write do that work once: the first
        # holds the cone at the new generation and the rest find it held.
        c = self._from_held(conn, key, gen, principal_id, action, principal_type, carry=False)
        if c is None:
            with _walks[hash(key) % len(_walks)]:
                gen = reach_generation(self._db)
                c = self._from_held(conn, key, gen, principal_id, action, principal_type)
                if c is None:
                    return self._walk(conn, key, gen, principal_id, action, principal_type)
        return c

    def _from_held(self, conn: Any, key: tuple, gen: int, principal_id: str, action: str,
                   principal_type: str, carry: bool = True) -> Optional[_Cone]:
        """The held cone at *gen* or later, or carried to *gen* when *carry*, or None when it has
        to be walked. A cone held at a later generation than the reader's answers that reader:
        it is the store as it stood after every step the reader could have seen."""
        self._why = "no cone held"
        with _cones_lock:
            held = _cones.get(conn)
            c = held.get(key) if held is not None else None
            if c is not None and c.gen >= gen and time.time() < c.until:
                held.move_to_end(key)
                self._how[(principal_id, principal_type, action)] = ("held", c.gen)
                if c.ids is None:
                    raise EdgesTruncated("the light cone of %s is too large to materialise"
                                         % principal_id)
                self._last[(principal_id, principal_type, action)] = c
                return c
        if c is None or c.ids is None or not carry:
            return None
        if time.time() >= c.until:
            self._why = "a grant expired"
            return None
        carried = self._carry(c, gen, principal_id, action, principal_type)
        if carried is None:
            return None
        self._how[(principal_id, principal_type, action)] = ("carried", gen)
        self._hold(conn, key, carried)
        self._last[(principal_id, principal_type, action)] = carried
        return carried

    def _walk(self, conn: Any, key: tuple, gen: Optional[int], principal_id: str, action: str,
              principal_type: str) -> _Cone:
        """The cone walked from the store at *gen*, held when the store keeps a generation."""
        if conn is not None:
            logger.info("light cone %s walked at gen %s: %s", action, gen, self._why)
        self._until = float("inf")
        self._denied = frozenset()
        self._seeds = None
        self._how[(principal_id, principal_type, action)] = ("rebuilt", gen)
        try:
            c = _Cone(gen, 0.0, frozenset(self.walk(
                principal_id, action, principal_type=principal_type)))
            c.until, c.denied, c.seeds = self._until, self._denied, self._seeds
        except EdgesTruncated:
            if conn is not None:
                self._hold(conn, key, _Cone(gen, self._until, None))
            raise
        if conn is not None:
            self._hold(conn, key, c)
        self._last[(principal_id, principal_type, action)] = c
        return c

    def _carry(self, c: _Cone, gen: int, principal_id: str, action: str,
               principal_type: str = "user") -> Optional[_Cone]:
        """*c* carried from its generation to *gen* over the logged steps between them, or None
        when the cone has to be walked again (`_why` says which step).

        The cone is `granted - denied`. The granted side is its seeds plus their descendants
        through contains edges that propagate *action*; the denied side is its seeds plus their
        descendants through those and through every creation edge, whatever it conducts; context
        edges take no part in either. A step whose source is in neither side changes neither walk.
        A contains edge added or changed so that it propagates *action* under the cone adds its child and the
        child's descendants, less what deny already took out; deny itself is unchanged, since the
        source is not in it. An edge under the cone that no longer propagates (removed, or changed
        to stop) takes nothing out unless its child is in the cone. A grant newly made this
        principal's (its step names the principal as the new grantee and not the prior one, and
        carries the grant's id) is read alone: an active, unexpired allow of the principal's kind
        adds its resource as a seed, and the cone is extended from it. Any other grant naming this
        principal or one of its groups (`group_claims`), or a relabel, rereads the principal's grants: the same deny seeds and every
        allow seed still there carry the cone, extended from each new seed. Anything else that
        touches either side, or a gap in the log, is a walk again."""
        if gen < c.gen or gen - c.gen > _seq.REACH_LOG_KEEP:
            self._why = "the reach log does not reach back %s steps" % (gen - c.gen)
            return None
        rows = self._db.conn.read().execute(
            "SELECT kind, src, dst, mask, origin FROM reach_change WHERE gen > ? AND gen <= ? "
            "ORDER BY gen", (c.gen, gen)).fetchall()
        if len(rows) != gen - c.gen:
            self._why = "a gap in the reach log"
            return None
        ids, grown, regrant, minted = c.ids, set(), False, []
        groups = set(group_claims.of(principal_id))
        try:
            for kind, src, dst, mask, _origin in rows:
                if kind == "relabel":
                    regrant = True
                    continue
                if kind == "grant":
                    if principal_id not in (src, dst) and not groups & {src, dst}:
                        continue
                    if (src == principal_id and dst != principal_id and mask
                            and principal_type != "grant_key"):
                        minted.append(mask)
                    else:
                        regrant = True
                    continue
                if kind == "context":
                    continue
                if kind == "remove_all":
                    # Many members of `src` unlinked at once: a cone that holds or denies `src`
                    # may have lost members under it, so it walks again; any other keeps.
                    if src in ids or src in grown or src in c.denied:
                        self._why = "members removed under %s" % src
                        return None
                    continue
                if kind not in ("add", "change", "remove"):
                    self._why = "a %s step" % kind
                    return None
                if src in c.denied:
                    self._why = "an edge %s under a deny" % kind
                    return None
                if src not in ids and src not in grown:
                    continue
                if kind == "remove" or not (dst and propagates(_journal.propagate_of(mask), action)):
                    if kind != "add" and dst and (dst in ids or dst in grown):
                        self._why = "an edge %s above a member" % (
                            "removed" if kind == "remove" else "narrowed")
                        return None
                    continue
                if dst in ids or dst in grown:
                    continue
                grown.update(Reach(self._db, [dst], action).closure())
            until, seeds = c.until, c.seeds
            if minted and not regrant:
                if seeds is None:
                    self._why = "a grant step on a cone without its seeds"
                    return None
                held = self._minted(minted, principal_id, principal_type, action)
                if held is None:
                    regrant = True
                else:
                    allow = frozenset().union(*(_seed_sets([g], action)[0] for g in held))
                    new = allow - seeds[0]
                    if new:
                        grown.update(Reach(self._db, sorted(new), action).closure())
                    until, seeds = min(until, _earliest_expiry(held)), (seeds[0] | allow, seeds[1])
            if regrant:
                if seeds is None:
                    self._why = "a grant step on a cone without its seeds"
                    return None
                grants = self._grants_for(principal_id, principal_type)
                allow, deny = _seed_sets(grants, action)
                if deny != seeds[1] or not allow >= seeds[0]:
                    self._why = "a grant to this principal ended or a deny changed"
                    return None
                new = allow - seeds[0]
                if new:
                    grown.update(Reach(self._db, sorted(new), action).closure())
                until, seeds = _earliest_expiry(grants), (allow, deny)
        except EdgesTruncated:
            self._why = "a carried child too large to read"
            return None
        grown -= c.denied
        out = _Cone(gen, until, ids | frozenset(grown) if grown else ids, c.denied, seeds)
        if not grown:
            out.ordered = c.ordered
        return out

    def _minted(self, grant_ids: Sequence[str], principal_id: str, principal_type: str,
                action: str) -> Optional[list]:
        """The grants named by *grant_ids*, each newly made this principal's, that seed its cone:
        active, unexpired and of the principal's kind. None when one is gone, has another grantee
        now, or denies *action*, so the caller rereads every grant instead."""
        gtype, now, held = ledger_grantee_type(principal_type), time.time(), []
        for gid in dict.fromkeys(grant_ids):
            g = db_store.get_grant_by_id(self._db, gid)
            if g is None or str(g.grantee_id or "") != principal_id:
                return None
            if not g.is_active() or g.grantee_type != gtype or _earliest_expiry([g]) <= now:
                continue
            if _seed_sets([g], action)[1]:
                return None
            held.append(g)
        return held

    @staticmethod
    def _hold(conn: Any, key: tuple, c: _Cone) -> None:
        with _cones_lock:
            held = _cones.get(conn)
            if held is None:
                held = _cones[conn] = OrderedDict()
            was = held.get(key)
            if was is not None and was.gen is not None and c.gen is not None and was.gen > c.gen:
                return                   # a later cone is already held; an earlier one never replaces it
            held[key] = c
            held.move_to_end(key)
            while len(held) > CONE_CACHE_SIZE:
                held.popitem(last=False)

    def walk(
        self,
        principal_id: str,
        action: str = "read",
        *,
        principal_type: str = "user",
    ) -> Set[str]:
        """The artifact ids the principal reaches for ``action``, walked from the store now and
        held nowhere: :func:`diamond.cone` from the principal's grants.

        The seeds are the grants whose authority (the CRUDEASIO bit and the allow effect, read as
        one :class:`~mantle.attenuation.Mask`) permits ``action`` and that name a resource, so a
        deny grant never seeds the cone. The deny seeds are the deny grants that carry
        ``action``: a deny's bits name the actions it denies. What a deny reaches is taken out of
        what the allows reach, which is what `check_access` decides at each node (deny first, then
        404), and what keeps a key from being issued for a denied artifact
        (`oracle.LightConeGrantVerifier`).

        Context edges take no part: a context edge shapes authority a grant already conferred and
        never makes any, and `check_access` does not walk them.

        ``principal_type`` is the caller's acting-context entity kind, not a ledger
        ``grantee_type``; :func:`ledger_grantee_type` maps between the two.

        Empty when the principal has no grant for ``action`` or the action name is unknown.
        """
        if action not in ACTIONS:
            return set()
        grants = self._grants_for(principal_id, principal_type)
        self._until = _earliest_expiry(grants)
        allow, deny = _seed_sets(grants, action)
        self._seeds = (allow, deny)
        ids, denied = cone(self._db, allow, deny, action)
        self._denied = denied
        return set(ids)

    def held_until(self, principal_id: str, principal_type: str) -> float:
        """The first moment one of the principal's held grants expires, as epoch seconds
        (infinity when none does): until then, at an unchanged reach generation, what `seeds`
        answers for the principal stands."""
        return self._held_entry(principal_id, principal_type)[1]

    def held_up_chain(self, principal_id: str, target: str, action: str, *,
                      principal_type: str = "user") -> bool:
        """Does the principal hold *action* on *target* by an allow on it or above it on its
        creation chain, met before any deny of it (`held_up_chain`, from the principal's seeds)?
        The walk share and admin take (architecture §51, `attenuation.CREATION_ONLY`)."""
        allow, deny = self.seeds(principal_id, principal_type, action)
        return held_up_chain(_store_of(self._db), target, action, allow, deny)

    def seeds(self, principal_id: str, principal_type: str,
              action: str) -> Tuple[FrozenSet[str], FrozenSet[str]]:
        """`_seed_sets` of the principal's grants for *action*, worked out once per request
        (`oracle.one_read`), whichever of custody, the candidates' checks and the key checks asks
        first. Held grants (`_held`) keep their seed sets beside them, so a search reads them once
        per grant set rather than once per request."""
        from .request_scope import _ONE_READ
        scope = _ONE_READ.get()
        sk = (id(_store_of(self._db)), "\x00seed_sets", principal_id, principal_type, action)
        if scope is not None and sk in scope:
            return scope[sk]
        if self._holds_grants(principal_type):
            h = self._held_entry(principal_id, principal_type)
            got = h[4].get(action)
            if got is None:
                got = h[4][action] = _seed_sets(h[2], action)
        else:
            got = _seed_sets(self._grants_for(principal_id, principal_type) or [], action)
        if scope is not None:
            scope[sk] = got
        return got

    def held_at_generation(self, principal_id: str, principal_type: str, name: tuple,
                           make: Callable[[], Any]) -> Any:
        """`make()`, held beside the principal's grants (`_held_entry`) while the reach generation
        stays where it was when it was made: for an answer worked out from the grants and the
        store's edges, which every grant and edge write moves past. Made afresh for a principal
        whose grants are not held."""
        if not self._holds_grants(principal_type):
            return make()
        h = self._held_entry(principal_id, principal_type)
        was = h[4].get(name)
        if was is not None and was[0] == h[0]:
            return was[1]
        got = make()
        h[4][name] = (h[0], got)
        return got

    def held_by_id(self, principal_id: str, principal_type: str, name: tuple, ids: Any,
                   read: Callable[[list], Dict[str, Any]]) -> Dict[str, Any]:
        """`read(ids)` ({id: value}, an id the store does not hold left out), held per id for the
        principal: a later read reads only the ids it holds no answer for (a grant added since, as
        each artifact the person makes adds one) and the ids a reach step since names (an edge or a
        grant on one); a relabel, a removal of many edges at once or a gap in the log reads them
        all. On a node where one person writes nearly everything, remaking the whole answer each
        time their grants changed held a search for seconds. Read afresh for a principal
        whose grants are not held."""
        wanted = frozenset(str(i) for i in ids)
        if not self._holds_grants(principal_type):
            return read(sorted(wanted))
        # The generation before the read, so a write between the two names its id next time.
        gen = reach_generation(self._db)
        conn, key = self._db.conn, (principal_id, principal_type, name)
        with _cones_lock:
            held = _by_id_held.get(conn)
            was = held.get(key) if held is not None else None
        have: Dict[str, Any] = {}
        if was is not None:
            named = self._named_since(was[0], gen)
            if named is not None:
                have = {k: v for k, v in was[1].items() if k in wanted and k not in named}
        missing = sorted(wanted - have.keys())
        if missing:
            got = read(missing)
            for i in missing:
                have[i] = got.get(i)
        with _cones_lock:
            held = _by_id_held.get(conn)
            if held is None:
                held = _by_id_held[conn] = OrderedDict()
            if key not in held or held[key][0] <= gen:
                held[key] = (gen, have)
            held.move_to_end(key)
            while len(held) > GRANTS_CACHE_SIZE:
                held.popitem(last=False)
        return {k: v for k, v in have.items() if v is not None}

    def _named_since(self, since: int, gen: int) -> Optional[Set[str]]:
        """The ids the reach steps after generation *since*, up to *gen*, name (an edge's ends, a
        grant's holder and resource); None when every answer must be read again: a relabel, a
        removal of many edges at once, or the log not holding every step."""
        if gen == since:
            return set()
        if gen < since or gen - since > _seq.REACH_LOG_KEEP:
            return None
        rows = self._db.conn.read().execute(
            "SELECT kind, src, dst FROM reach_change WHERE gen > ? AND gen <= ?",
            (since, gen)).fetchall()
        if len(rows) != gen - since:
            return None
        named: Set[str] = set()
        for kind, src, dst in rows:
            if kind in ("relabel", "remove_all"):
                return None
            named.update(str(x) for x in (src, dst) if x)
        return named

    def grants_by_resource(self, principal_id: str, principal_type: str) -> Dict[str, list]:
        """The grants this principal holds (`_grants_for`), by the resource each sits on: what
        `services.dependencies.check_access` asks at each node of its walk, with no store read
        while they are held."""
        if self._holds_grants(principal_type):
            return self._held(principal_id, principal_type)[1]
        return _by_resource(self._grants_for(principal_id, principal_type))

    def holders(self, resource_id: str, action: str, effect: str = "allow") -> List[Tuple[str, str]]:
        """`[(grantee_id, grantee_type)]` of every active, unexpired grant held on `resource_id`
        itself whose effect is `effect` ("allow" or "deny") and that carries `action`: who holds
        that grant on the one resource, any grantee, read by the reach index. A question about one
        resource's holders, not about what any of them reaches."""
        want = str(effect).strip().lower()
        return [(grantee_id, g.grantee_type) for grantee_id, g in
                db_store.active_holders_on(_store_of(self._db), resource_id)
                if g.effect == want and g.mask.carries(action)]

    def readers(self, resource_id: str, action: str) -> List[str]:
        """Every person a grant could admit to `action` on `resource_id`: the user grantees of the
        allow grants on it and on each node above it by a `contains` edge
        (`lattice_api.contains_ancestors`), and the members of a group grantee as their tokens
        stated them (`group_claims.members`). Candidates: whether each is admitted is still the
        grant check's. Only the resource's own grantees when the nodes above are more than
        `NEAR_SEEDS_CAP` or cannot be read."""
        from mantle.db.lattice_api import contains_ancestors
        try:
            above = contains_ancestors(_store_of(self._db), [resource_id], NEAR_SEEDS_CAP)
        except Exception:  # noqa: BLE001 — no edge read here: the resource's own grantees
            above = None
        out: Dict[str, None] = {}
        for node in sorted(above or {resource_id}):
            for who, kind in self.holders(node, action):
                out.update(dict.fromkeys((who,) if kind == "user" else
                                         group_claims.members(who) if kind == "group" else ()))
        return [p for p in out if p]

    def _holds_grants(self, principal_type: str) -> bool:
        from mantle.db.lattice_api import LatticeDatabase
        return (principal_type != "grant_key" and isinstance(_store_of(self._db), LatticeDatabase)
                and reach_generation(self._db) is not None)

    def _held(self, principal_id: str, principal_type: str) -> Tuple[list, Dict[str, list]]:
        """The principal's grants and their index by resource, held per store at the reach
        generation. A later generation keeps them when no step since names the principal or one
        of its groups and none is a relabel: an edge moves a cone, never the grants. A grant
        written for it since is read alone and folded in (`_fold`). A grant deleted, a relabel, a
        gap in the log, or one of the grants expiring reads them again."""
        h = self._held_entry(principal_id, principal_type)
        return h[2], h[3]

    def _held_entry(self, principal_id: str, principal_type: str) -> tuple:
        """`_held`'s entry: `(generation, earliest expiry, grants, by resource, seed sets by
        action)`. The seed sets are filled as `seeds` asks and go with the grants they came from."""
        conn = self._db.conn
        groups = tuple(group_claims.of(principal_id))
        key = (principal_id, principal_type, groups)
        gen = reach_generation(self._db)
        with _cones_lock:
            held = _grants_held.get(conn)
            h = held.get(key) if held is not None else None
        if h is not None and time.time() < h[1]:
            if h[0] >= gen:
                return h
            moved = self._grants_moved(h[0], gen, principal_id, groups)
            if moved is not None:
                h = self._fold(h, gen, moved, principal_id, principal_type)
                if h is not None:
                    self._hold_grants(conn, key, h)
                    return h
        # The generation is read before the grants, so a grant written between the two is held at
        # the earlier generation, and the next reader finds its step and reads them again.
        grants = db_store.active_reach_grants(self._db, principal_id,
                                              ledger_grantee_type(principal_type))
        h = (gen, _earliest_expiry(grants), grants, _by_resource(grants), {})
        self._hold_grants(conn, key, h)
        return h

    def _grants_unmoved(self, since: int, gen: int, principal_id: str, groups: tuple) -> bool:
        return self._grants_moved(since, gen, principal_id, groups) == set()

    def _grants_moved(self, since: int, gen: int, principal_id: str,
                      groups: tuple) -> Optional[Set[str]]:
        """The ids of the grants written since generation *since* that name the principal or one
        of its groups as grantee, now or before: an empty set when none did. None when the held
        grants must be read again: a gap in the log, a relabel, or a grant deleted (its step
        names no grant)."""
        if gen < since or gen - since > _seq.REACH_LOG_KEEP:
            return None
        rows = self._db.conn.read().execute(
            "SELECT kind, src, dst, mask FROM reach_change WHERE gen > ? AND gen <= ?",
            (since, gen)).fetchall()
        if len(rows) != gen - since:
            return None
        names, ids = {principal_id, *groups}, set()
        for kind, src, dst, mask in rows:
            if kind == "relabel":
                return None
            if kind == "grant" and names & {src, dst}:
                if not mask:
                    return None
                ids.add(str(mask))
        return ids

    def _fold(self, h: tuple, gen: int, moved: Set[str], principal_id: str,
              principal_type: str) -> Optional[tuple]:
        """The held grants *h* at generation *gen*, the grants *moved* read again by id and put in
        place of what was held of them; None when they cannot be read that way."""
        if not moved:
            return (gen,) + h[1:]          # the same grants: their seed sets still hold
        added = db_store.reach_grants_by_id(self._db, moved, principal_id,
                                            ledger_grantee_type(principal_type))
        if added is None:
            return None
        grants = [g for g in h[2] if str(g.id) not in moved] + added
        by = h[3].folded(moved, added) if isinstance(h[3], ByResource) else _by_resource(grants)
        return (gen, min(h[1], _earliest_expiry(added)), grants, by, {})

    @staticmethod
    def _hold_grants(conn: Any, key: tuple, h: tuple) -> None:
        with _cones_lock:
            held = _grants_held.get(conn)
            if held is None:
                held = _grants_held[conn] = OrderedDict()
            was = held.get(key)
            if was is not None and was[0] > h[0]:
                return                   # later grants are already held
            held[key] = h
            held.move_to_end(key)
            while len(held) > GRANTS_CACHE_SIZE:
                held.popitem(last=False)

    def _grants_for(self, principal_id: str, principal_type: str) -> list:
        """The grants this principal holds, by principal kind.

        A grant key is its own principal (see `services.acting_principal`), and
        `principal_id` is the id of its ROOT grant. Its authority is the bundle that
        root resolves to — the root's own resource plus every member, each already
        narrowed by the root's bits — which is the same function the auth path uses,
        so search and `check_access` cannot disagree about a key's reach.
        """
        if principal_type == "grant_key":
            from mantle.services import grant_key_service

            root = db_store.get_grant_by_id(self._db, principal_id)
            if root is None or not root.is_active():
                return []
            held = grant_key_service.resolve(self._db, root)
            # A key acts for its issuers, so their live denies are the key's too, as
            # `check_access` reads them.
            from mantle.entities.grant import grant_is_deny
            for issuer in sorted({str(g.granted_by) for g in held if g.granted_by}):
                held += [g for gs in self.grants_by_resource(issuer, "user").values()
                         for g in gs if grant_is_deny(g)]
            return held

        # Inside one request (`oracle.one_read`) a principal's grants are read once, whichever of
        # custody, the candidates' checks and the key checks asks first.
        from .request_scope import _ONE_READ
        scope = _ONE_READ.get()
        store = _store_of(self._db)
        sk = (id(store), "\x00seeds", principal_id, principal_type)
        if scope is not None and sk in scope:
            return scope[sk]
        # From the store's grant reach index: a range read however many grants the principal
        # holds, where parsing each grant doc cost an account holding tens of thousands seconds
        # per cone. Held across requests at the reach generation (`_held`): sqlite3 gives up the
        # GIL on every row it steps, so concurrent requests each reading tens of thousands of rows
        # wait on one another for many times the read itself. A store without the index (a test
        # double) is read by its docs.
        from mantle.db.lattice_api import LatticeDatabase
        if isinstance(store, LatticeDatabase) and self._holds_grants(principal_type):
            got = list(self._held(principal_id, principal_type)[0])
        elif isinstance(store, LatticeDatabase):
            got = db_store.active_reach_grants(
                store, principal_id, ledger_grantee_type(principal_type))
        else:
            got = db_store.get_active_grants_for_grantee(
                self._db,
                grantee_id=principal_id,
                grantee_type=ledger_grantee_type(principal_type),
            )
        if scope is not None:
            scope[sk] = got
        return got


def held_up_chain(db: Any, target: str, action: str, allow: AbstractSet[str],
                  deny: AbstractSet[str]) -> bool:
    """Is *target* held for *action* by an allow seed on it or above it on its creation chain
    (`lattice_api.origin_chain`, each creation edge carrying the action), met before any deny seed?
    No secondary edge or link is walked: the rule share and admin take (architecture §51,
    `attenuation.CREATION_ONLY`). A malformed chain holds nothing."""
    from mantle.db.lattice_api import origin_chain
    if not allow or not target:
        return False
    try:
        for node in origin_chain(db, str(target), action):
            if node in deny:
                return False
            if node in allow:
                return True
    except Exception:  # noqa: BLE001 — a malformed chain authorizes nothing
        return False
    return False


def _store_of(db: Any) -> Any:
    """The store behind *db*: a deferred handle (the oracle's grant verifier holds one, since it is
    built before the store opens) resolved to the store it stands for. Read through the wrapper,
    the store's type is hidden, so the grant reach index was passed over for a parse of every grant
    doc, and the request's grant memo, keyed on the store, missed: each key check read the
    principal's grants again, the slow way."""
    resolve = getattr(type(db), "resolve_store", None)
    return resolve(db) if resolve is not None else db


# ---------------------------------------------------------------------------
# From "what may this principal reach" to "under which key"
# ---------------------------------------------------------------------------


def _raw_artifact(store_db, artifact_id: str):
    """Raw artifact doc by id, through `db.backend.get_raw_artifact` — the one raw-doc read
    shape every call site uses. Never shape-sniff the handle: a mock has every attribute, so
    a `hasattr` branch here would take whichever path the test happened to build."""
    from mantle.db.backend import get_raw_artifact
    return get_raw_artifact(store_db, artifact_id)


def _raw_artifacts(store_db, artifact_ids):
    """Raw artifact docs for MANY ids, in as few round trips as the store allows.

    The narrowed set for an ordinary question reaches thousands — a description narrows to 4,013
    and a common phrase to 8,517 — and this loop read one document per candidate. Measured on the
    4,013 case: 1.58s of a 5.58s recall, 389us per candidate, for rows the lattice can hand over in
    one statement. The same argument `ranking._reach_rank` already makes about its own reads:
    `id` is the primary key, so `IN (...)` is that index walk done once.

    Falls back to the per-id read when the batched shape is unavailable, so a store that does not
    answer SQL — a test double, a non-lattice backend — behaves exactly as before.

    A missing id simply does not come back, which is the same absence `_raw_artifact` returned as
    `None`; the caller already skips those, and skipping is what keeps an id the narrowing named
    but the store cannot show out of an authorized set.

    Root ids resolve too, and they have to. `ingest/pipeline_unified._sse_index_artifact` indexes
    under `artifact.root_id or artifact.id`, so for a versioned artifact every posting names the
    ROOT -- and an identity-addressed member has a root that is deliberately never materialised
    ("the root is the identity and the id is the version",
    `workspace_service.upsert_identity_member`). A root is therefore an id the narrowing legitimately
    names and `SELECT ... WHERE id IN (...)` can never answer.

    Measured 2026-08-25 on 71/home: the `Claude Code` capture collection held 97 containment edges,
    NONE of whose targets existed as a vertex, and 183 captures whose roots were all unmaterialised.
    Every hook capture -- session transcripts, file mirrors, commits -- was narrowed to and then
    dropped one line later by `if not doc: continue`. `recall("Session transcript agience-build")`
    answered with canon documents and never the transcript. The lane wrote for a month and returned
    nothing it wrote.

    So a second hop resolves whatever the first could not, through `versions_of_many` -- the store's
    own batched lineage read over `ix_v_root_id`, one statement per `IN_CHUNK` roots rather than one
    per miss. It runs ONLY on the misses, so the ordinary path (every id a real vertex) pays one
    extra `dict` comparison and no query at all.
    """
    import json as _json

    wanted = [str(a) for a in artifact_ids]
    out: Dict[str, Any] = {}
    if not wanted:
        return out
    try:
        conn = store_db.artifacts.db.read()
    except Exception:  # noqa: BLE001 — no SQL handle: fall back to the point reads
        conn = None
    if conn is not None:
        try:
            for start in range(0, len(wanted), 400):
                chunk = wanted[start:start + 400]
                rows = conn.execute(
                    "SELECT id, doc FROM vertex WHERE id IN (%s)" % ",".join("?" * len(chunk)),
                    chunk,
                )
                for artifact_id, blob in rows:
                    try:
                        doc = _json.loads(blob) if isinstance(blob, (str, bytes)) else blob
                    except Exception:  # noqa: BLE001 — a malformed row is an absent row
                        continue
                    if isinstance(doc, dict):
                        out[str(artifact_id)] = doc
            _resolve_roots(store_db, wanted, out)
            return out
        except Exception:  # noqa: BLE001 — the batched shape did not work here
            out = {}
    for artifact_id in wanted:
        try:
            doc = _raw_artifact(store_db, artifact_id)
        except Exception:  # noqa: BLE001 — store reads raise broadly
            continue
        if doc:
            out[artifact_id] = doc
    _resolve_roots(store_db, wanted, out)
    return out


def _collections_of(store_db, artifact_ids) -> Dict[str, str]:
    """Each id's `collection_id` ("" when its document names none), for MANY ids; an id the store
    does not hold is absent. Custody needs only this field of each granted artifact, and a person
    holds a grant on every artifact they made, so the field is read in SQL, 400 ids a statement,
    and no document is parsed in Python: parsing 74,000 of them held a search on prod for 6.5 s.
    An id answered only by its root (`_resolve_roots`), or a store with no SQL, is read
    whole by `_raw_artifacts`, as before."""
    wanted = [str(a) for a in artifact_ids]
    out: Dict[str, str] = {}
    try:
        conn = store_db.artifacts.db.read()
    except Exception:  # noqa: BLE001 — no SQL handle: every id is read whole below
        conn = None
    if conn is not None:
        try:
            for start in range(0, len(wanted), 400):
                chunk = wanted[start:start + 400]
                for artifact_id, collection_id in conn.execute(
                        "SELECT id, json_extract(doc, '$.collection_id') FROM vertex WHERE id IN (%s) "
                        "AND json_valid(doc)" % ",".join("?" * len(chunk)), chunk):
                    out[str(artifact_id)] = str(collection_id or "")
        except Exception:  # noqa: BLE001 — the SQL shape did not work here: read them whole
            out = {}
    missing = [a for a in wanted if a not in out]
    if missing:
        for artifact_id, doc in _raw_artifacts(store_db, missing).items():
            if doc:
                out[str(artifact_id)] = str(doc.get("collection_id") or "")
    return out


def _resolve_roots(store_db, wanted, out) -> None:
    """Fill in, by ROOT, whatever `wanted` the id lookup could not answer. Mutates `out`.

    The newest non-archived version in proper time (`(_origin, _seq)`, the gap-free identity)
    wins, which is the same choice `get_latest_live_artifact` makes. `newest_of_many(live=True)`
    reads it as one row per root however long the lineage, and reads a legacy `committed` or
    `draft` row as live as `state_of` does, so a lineage that only ever held a draft resolves too.

    Never raises. A store with no `newest_of_many` (a test double, a non-lattice backend) leaves
    `out` exactly as the id lookup left it, which is the behaviour every caller had before this.
    """
    missing = [a for a in wanted if a not in out]
    if not missing:
        return
    try:
        found = store_db.artifacts.newest_of_many(missing, live=True) or {}
    except Exception:  # noqa: BLE001 — no lineage read here; the misses stay missing
        return
    for root_id, doc in found.items():
        if isinstance(doc, dict):
            out[str(root_id)] = doc


#: The no-timestamps answer, for a scope that read no docs. Read-only so the shared default
#: cannot be written through by one caller and observed by the next.
_NO_TIMESTAMPS: Mapping[str, str] = MappingProxyType({})


class AuthorizedScope(NamedTuple):
    """What a principal may search, at BOTH granularities the query path needs.

    ``contexts`` is the coarse ``(cell_principal, collection_id)`` set. It decides
    which encrypted cells / posting lists are opened at all — it is a *key custody*
    question, and it is necessarily collection-shaped because cell and SSE keys are
    derived per ``(principal, collection)``.

    ``artifact_ids`` is the fine set the light cone actually resolved: direct grants
    plus everything reachable through action-permitted containment and context edges.
    An artifact-scoped grant names one id here while widening ``contexts`` to that
    id's whole collection, because there is no narrower key. Keeping both is what
    stops the second fact from being thrown away — see
    :meth:`~mantle.search.mantle.sse.router_accessor.MantleSseSearchAccessor.search`
    for why re-applying it downstream is a meet and not a bolted-on ACL filter.

    ``updated_at`` is each surviving artifact's ``modified_time``, read in the loop below
    from the doc that loop is already holding for its ``collection_id`` — the same argument
    that puts ``artifact_predicate`` there rather than after the fact: it costs no store read.
    It is what lets a recall that narrowed to a set and has nothing to RANK that set with
    return it most-recently-updated first instead of in whatever order a set iterates. It is
    keyed by exactly the ids in ``artifact_ids`` and no others, so a consumer that walks it
    instead of them cannot widen; an id whose doc could not be read is simply absent, which
    sorts it last rather than dropping it.

    ``collections`` is each surviving artifact's collection (a root artifact names itself), read
    from the same doc, keyed by exactly the ids in ``artifact_ids``. With ``contexts`` it names a
    candidate's ``(cell_principal, collection)`` with no further read.
    """

    contexts: List[Tuple[str, str]]
    artifact_ids: FrozenSet[str]
    updated_at: Mapping[str, str] = _NO_TIMESTAMPS
    collections: Mapping[str, str] = _NO_TIMESTAMPS


#: A blind-token narrowing, expressed as a function of the CONTEXTS rather than of a doc.
#:
#: This is why token narrowing cannot be a second ``artifact_predicate``. A field filter is a
#: function of one doc, and the loop below is already holding that doc — so it composes inside
#: the loop for free. A token set is a function of the owner SSE key, which is a function of the
#: ``(cell_principal, collection_id)`` pairs, which are what the loop PRODUCES. The dependency
#: runs the other way, so the meet has to happen after the loop, and it happens HERE rather than
#: at a call site so that ``ids ⊆ authorized`` stays true by construction: there is one place the
#: two sets meet and it is an intersection.
#:
#: :class:`~mantle.search.mantle.sse.narrowing.TokenNarrower` compiles a query into one.
TokenLookup = Callable[[Sequence[Tuple[str, str]]], AbstractSet[str]]


def _token_narrowing(
    token_lookup: TokenLookup, contexts: Sequence[Tuple[str, str]],
) -> FrozenSet[str]:
    """Run the lookup over the resolved contexts. Fails CLOSED, to the empty set.

    A lookup that raises has proved nothing about any artifact, and a narrowing reports what it
    could prove — the same reading ``artifact_predicate`` gets for a doc it cannot evaluate. The
    result is intersected by the caller, so an empty answer removes everything and can never add
    anything; a swallowed failure therefore costs recall and never authority.
    """
    if not contexts:
        return frozenset()
    try:
        found = token_lookup(contexts)
    except Exception:  # noqa: BLE001 — a token lookup reads a store; those raise broadly
        logger.warning("token narrowing failed; narrowing to nothing", exc_info=True)
        return frozenset()
    return frozenset(str(a) for a in (found or ()))


#: How many ids `visible_page` asks the resolver about at a time.
VISIBLE_PAGE_BATCH = 500


def visible_page(store_db, lightcone, principal_id: str, *, action: str = "read",
                 offset: int = 0, limit: int = 100,
                 principal_type: str = "user") -> List[str]:
    """Ids this principal may `action`, in id order, without materialising the whole light cone.

    For a principal whose cone is too large to hold (`EdgesTruncated`: a grant on a collection of
    a million members). The store's ids are read in id order, a batch at a time, and each batch is
    asked of the resolver (`visible_of`, walked from both ends), so the answer is the cone's by
    the one rule, and no batch holds more than `VISIBLE_PAGE_BATCH` ids.

    It scans: fast when the caller's reach is dense (the first page fills at once), slow when it is
    sparse. That is why it serves only a cone too large to hold. Ordering is by id, which is what
    the caller sliced a sorted set by, so `offset` indexes into the same sequence.
    """
    try:
        conn = store_db.artifacts.db.read()
        rows = conn.execute("SELECT id FROM vertex ORDER BY id")
    except Exception:  # noqa: BLE001 — no SQL handle: this route cannot run
        return []
    out: List[str] = []
    passed = 0
    while len(out) < limit:
        batch = [str(r[0]) for r in rows.fetchmany(VISIBLE_PAGE_BATCH)]
        if not batch:
            break
        seen = lightcone.visible_of(principal_id, batch, action, principal_type=principal_type)
        for aid in batch:
            if aid not in seen:
                continue
            passed += 1
            if passed <= offset:
                continue
            out.append(aid)
            if len(out) >= limit:
                break
    return out


def _grant_sets(lightcone, principal_id: str, principal_type: str, action: str):
    """`(allow, deny)` — the resources this principal's grants allow or deny for `action`."""
    seeds = getattr(lightcone, "seeds", None)
    if seeds is not None:
        allow, deny = seeds(principal_id, principal_type, action)
    else:
        allow, deny = _seed_sets(lightcone._grants_for(principal_id, principal_type) or [],  # noqa: SLF001
                                 action)
    return set(map(str, allow - deny)), set(map(str, deny))


def _reaches(store_db, artifact_id: str, action: str, allow: set, deny: set,
             root_id: Optional[str] = None) -> bool:
    """Does a grant sit on this artifact, or above it on an edge that still conducts `action`?

    The same walk `check_access` and `oracle.LightConeGrantVerifier` read — `origin_chain` yields
    the artifact, its root, then each origin ancestor, stopping at the first edge whose propagate
    mask does not carry the action. Deny is checked at every level before allow, so nothing further
    up re-allows what a nearer deny refused.
    """
    from mantle.db.backend import OriginChainUnterminated, light_cone

    _lanes.checkpoint()                           # a search gives way between its walks
    own = {str(artifact_id), str(root_id or artifact_id)}
    try:
        # Every `contains` edge conducts by its mask; a deny above cuts only its paths.
        for resource in light_cone(store_db, artifact_id, action, root_id=root_id,
                                   cut=deny.__contains__):
            if resource in deny:
                if resource in own:
                    return False
                continue
            if resource in allow:
                return True
    except OriginChainUnterminated:
        return False
    except Exception:  # noqa: BLE001 — an unreadable chain under-reaches, which is fail-closed
        return False
    return False


def _collection_ids(store_db, content_type: str) -> List[str]:
    """The ids of the store's live collections, in id order: the rows `list_artifacts` would give
    for the type (archived left out), their ids read in SQL with no document parsed. Every custody
    answer lists them, and parsing every collection's document cost each first search and each
    warmed holder a fixed tenth of a second on a store of thousands of collections. A
    store with no SQL handle lists them whole."""
    try:
        conn = store_db.artifacts.db.read()
        return [str(i) for (i,) in conn.execute(
            "SELECT id FROM vertex WHERE ct = ? AND json_extract(doc, '$.state') IS NOT 'archived' "
            "ORDER BY id", (content_type,)) if i]
    except Exception:  # noqa: BLE001 — no SQL handle: the documents are read
        pass
    try:
        return [str(a.get("id")) for a in store_db.artifacts.list_artifacts(content_type=content_type)
                if a.get("id")]
    except Exception:  # noqa: BLE001 — no collection listing is an empty custody answer
        return []


def _custody_contexts(store_db, lightcone, principal_id: str, action: str,
                      principal_type: str, sets=None, collections=None) -> list:
    """The `(cell_principal, collection)` pairs this principal may hold keys for.

    Derived from the COLLECTIONS, not from every artifact the principal can reach. Those are two
    routes to one answer and only one of them scales: a collection with more members than
    `edges_of` will return makes the artifact route raise `EdgesTruncated`, and this store has
    1,841,335 members in `stage.0.lexicon` against 68 collections in total. `vertex(ct)` is
    indexed, so finding the 68 is a keyed read.

    Two sources, because a grant can confer custody two ways:

      * a collection the principal REACHES — by a grant on it or on an ancestor that still
        conducts the action;
      * the collection of an artifact granted DIRECTLY. An artifact-scoped grant widens custody to
        that artifact's whole collection, because keys are derived per collection and there is no
        narrower one. That is the existing contract, not a new allowance.
    """
    from mantle.db.constants import COLLECTION_CONTENT_TYPE

    from .principal import resolve_cell_principals

    allow, deny = sets if sets is not None else _grant_sets(lightcone, principal_id,
                                                            principal_type, action)
    if not allow:
        return []

    # Each collection's cell principal is resolved once, for all of them together, after the
    # collections are known (`resolve_cell_principals`): one origin walk each, a read per level,
    # held a first search over thousands of collections. One whose root cannot be resolved
    # confers no custody; substituting the collection id would derive the wrong key.
    wanted: list = []
    seen: set = set()
    t = [time.perf_counter()]
    parts: Dict[str, float] = {}

    def part(name: str) -> None:
        now = time.perf_counter()
        parts[name], t[0] = now - t[0], now

    def _add(collection_id: str) -> None:
        if not collection_id or collection_id in seen:
            return
        seen.add(collection_id)
        wanted.append(collection_id)

    # A caller asking for many principals at once (the warm-up) lists the collections once.
    if collections is None:
        collections = _collection_ids(store_db, COLLECTION_CONTENT_TYPE)
    part("listing")
    # Which collections the principal may read, from the diamond resolver in one call over all of
    # them (`LightConeResolver.visible_of`): the held cone when one is current, else one walk from
    # both ends, where a walk up from each collection cost a seek per node per collection.
    visible_of = getattr(lightcone, "visible_of", None)
    if visible_of is not None:
        readable = visible_of(principal_id, collections, action, principal_type=principal_type)
    else:
        readable = {c for c in collections if _reaches(store_db, c, action, allow, deny)}
    for collection_id in collections:
        if collection_id in readable:
            _add(collection_id)
    part("reachable")

    # The granted artifacts read in batches, not one read each: a person holds a grant on every
    # artifact they made, and one read per grant held a first search for seconds.
    direct_ids = frozenset(r for r in allow if r not in deny)

    def _read(ids) -> Dict[str, str]:
        try:
            return _collections_of(store_db, ids)
        except Exception:  # noqa: BLE001 — an unreadable artifact confers no custody
            return {}

    # Each granted artifact's collection, held per artifact (`held_by_id`): a new grant reads its
    # own artifact alone, and an edge or grant on one reads that one again.
    held = getattr(lightcone, "held_by_id", None)
    found = (held(principal_id, principal_type, ("collection of",), direct_ids, _read)
             if held is not None else _read(sorted(direct_ids)))
    for resource in sorted(direct_ids):
        if resource in found:
            _add(found[resource] or resource)
    part("direct")

    try:
        cells = resolve_cell_principals(store_db, wanted)
    except Exception:  # noqa: BLE001 — no principal resolved confers no custody
        cells = {}
    part("cells")
    # Custody's own parts, so a slow custody on a node names the part.
    logger.info("custody: %d collections, %d direct grants; %s", len(collections), len(direct_ids),
                " ".join("%s=%.2fs" % kv for kv in parts.items()))
    return sorted((cell, c) for c, cell in cells.items() if cell)


def resolve_authorized_scope(
    store_db,
    principal_id: str,
    *,
    lightcone: LightConeResolver,
    action: str = "read",
    principal_type: str = "user",
    artifact_predicate: Optional[Callable[[dict], bool]] = None,
    token_lookup: Optional[TokenLookup] = None,
    scope: Optional[Iterable[str]] = None,
) -> AuthorizedScope:
    """Resolve the light cone into both search granularities.

    The light-cone resolver returns a flat set of artifact ids the
    requesting principal can ``read``. Each authorized artifact's
    ``collection_id`` is the MANTLE / SSE search scope; its **cell-key
    principal** is the collection's immutable origin root, not the
    artifact's ``created_by`` — the exact same value the index path used,
    so the derived keys match. We dedupe ``(cell_principal, collection)``.

    The artifact ids are returned ALONGSIDE the pairs rather than being consumed
    and discarded. Collapsing ``{art-1}`` into ``(bob, col-bob)`` and keeping only
    the pair is an escalation: a grant on one artifact becomes recall over its
    entire collection, because ``col-bob`` is all either engine is ever told. The
    two facts are not redundant and only one of them is expressible as a key.

    ``artifact_ids`` is the resolver's set verbatim, not just the ids that mapped
    to a pair. A lattice read that fails for one id must not silently shrink the
    authorized set — it already costs that id its collection pair, which is the
    fail-closed half; narrowing the meet on the same evidence would drop results
    the principal is genuinely entitled to.

    ``artifact_predicate`` is the caller's ``field:value`` filter, compiled by
    ``search.field_filters.compile_filters``. It narrows ``artifact_ids`` ONLY, and only ever
    downward: it is evaluated against docs this function was already reading — every authorized
    id's doc is fetched here anyway, for its ``collection_id`` — so it adds no store read, and it
    is only ever shown docs of artifacts the light cone already authorized. The filtered set is
    therefore a SUBSET by construction rather than by discipline: there is no path by which a
    filter admits an id ``resolve`` did not return. ``None`` leaves the result byte-identical to
    an unfiltered resolve, which is what every non-query caller gets.

    ``contexts`` is deliberately NOT narrowed by the predicate. Those pairs are a key-custody
    answer — which collections this principal may hold keys for — and a caller's filter is not
    evidence about custody. The query path short-circuits on an empty filtered set before it
    opens anything, so nothing is decrypted for a filter that matched nothing.

    A doc that cannot be read is EXCLUDED when a predicate is supplied, where it is kept when
    one is not. The two are not in tension: keeping it is an authorization decision (the
    principal is entitled to it and a store hiccup must not revoke that), while dropping it is
    a filter decision (an unread doc cannot be shown to satisfy a predicate). A filter reports
    what it could prove, and both readings only ever narrow.

    ``token_lookup`` is the blind-token narrowing — see :data:`TokenLookup` for why it is a
    callback over the CONTEXTS and not a second doc predicate. It runs in a SECOND PHASE, after
    the loop below has produced the pairs it needs, and its answer is INTERSECTED into
    ``artifact_ids``. Intersection is the whole security argument: a token match can only remove
    ids, so a token naming an artifact outside the light cone lands in the same place as a token
    matching nothing — the empty set, with no observable between them. That makes the narrowing
    unusable as an existence oracle for content the requester cannot read. ``None`` leaves the
    result byte-identical to a resolve with no narrowing at all.

    ``contexts`` is NOT narrowed by it, for the same reason the field filter does not narrow
    them: the pairs are a key-custody answer, and what a caller searched for is not evidence
    about custody. The lookup is in fact handed those pairs, so it reads only indexes this
    principal already holds keys for.

    ``scope`` is the collections a caller named (a recall's ``query.scope``). Unlike the filter
    and the narrowing it narrows ``contexts`` too, and before the token lookup runs: the caller
    asked for those collections and no others, so no other collection's index is opened and no
    other collection's artifact is kept. ``None`` or empty means no scope.

    ``principal_type`` is the requester's acting-context entity kind. It defaults to
    ``"user"`` because the query call sites are user searches; the SYSTEM principal
    reaches this through the oracle's grant verifier with ``"service"``, and
    :func:`ledger_grantee_type` maps both onto the ledger's grantee vocabulary.

    Returns an empty scope when the principal has no authorized artifacts
    or when the lattice lookups fail. Empty result is safe — both engines
    return no hits for empty contexts.
    """

    # ── the narrowed route, when there is a narrowing to run ─────────────────────────────────────
    # Enumerating asks "what may this principal reach", materialises it, and MEETS the token
    # lookup's answer into it. On a corpus that does not survive: `stage.0.lexicon` holds 1,841,335
    # members, so the cone walk raises at the 1,000,000-edge cap and a recall by anyone
    # granted there fails — including for every OTHER collection they hold.
    #
    # The same set is `matched` filtered by authorized rather than `authorized` filtered by
    # matched, and the second form needs no set: the lookup already produced the candidates, and
    # each is checked with the walk `check_access` uses. `O(candidates x depth)` instead of
    # `O(everything authorized)`, and the meet's contract is unchanged — a token naming an artifact
    # outside the light cone is dropped by the per-candidate check exactly as intersection dropped
    # it, so the narrowing is still no existence oracle.
    #
    # `contexts` comes from the COLLECTIONS rather than from the artifacts, because it is needed
    # BEFORE any candidate exists — the lookup is keyed per `(principal, collection)`. See
    # `_custody_contexts`.
    #
    # Without a `token_lookup` there is nothing to filter. With a scope, the scope's collections
    # and their members are the candidates, and only they are asked of the light cone
    # (`_scope_candidates`), so the work follows the scope and not the cone. With neither, the
    # enumerating route answers "everything I may see", which has no smaller form.
    from .request_scope import one_read
    allowed = frozenset(str(c) for c in scope) if scope else None
    predicate = _within(artifact_predicate, allowed)
    with one_read():
        if token_lookup is not None:
            found = _narrowed_scope(store_db, principal_id, lightcone, action, principal_type,
                                    predicate, token_lookup, allowed)
        else:
            found = _enumerated_scope(store_db, principal_id, lightcone, action, principal_type,
                                      predicate, within=allowed)
    if allowed is None:
        return found
    return found._replace(contexts=[(p, c) for p, c in found.contexts if c in allowed])


def _within(predicate, allowed):
    """`predicate` met with membership of a doc's collection in `allowed`; `predicate` itself
    when `allowed` is None. A scope only narrows: a doc outside it is dropped whatever `predicate`
    says, and a doc inside it still has to pass `predicate`."""
    if allowed is None:
        return predicate

    def _scoped(doc) -> bool:
        home = _home_of(doc)
        if home is None or str(home) not in allowed:
            return False
        return predicate is None or bool(predicate(doc))

    return _scoped


def _home_of(doc) -> Optional[str]:
    """The collection a doc belongs to; a root artifact (no parent collection) names itself.
    `_key` is the legacy doc-id shape, `id` the lattice shape."""
    return doc.get("collection_id") or doc.get("_key") or doc.get("id")


def _scope_docs(store_db, ids, artifact_predicate, authorized=None, read=None):
    """The one loop both scopes run: `ids`' docs in one batched read (`_raw_artifacts`), each kept
    when `authorized` (if given) admits it and `artifact_predicate` (if given) matches it.
    Returns `(docs, kept, stamps)`, stamps being each kept id's `modified_time`. `read`, when
    given, is called once the docs are read, so a caller can time the read apart from the loop.

    An id the store cannot show is not kept: the walk needs the doc's root, and admitting it
    unchecked would let a narrowing add an id the light cone never authorized."""
    docs = _raw_artifacts(store_db, ids)
    if read is not None:
        read()
    kept: set = set()
    stamps: Dict[str, str] = {}
    for n, artifact_id in enumerate(ids):
        if n % 256 == 255:
            _lanes.checkpoint()                   # a search gives way as it walks a large scope
        doc = docs.get(str(artifact_id))
        if not doc:
            continue
        if authorized is not None and not authorized(str(artifact_id),
                                                     str(doc.get("root_id") or artifact_id)):
            continue
        if artifact_predicate is not None:
            try:
                if not artifact_predicate(doc):
                    continue
            except Exception:  # noqa: BLE001 — a malformed doc must not fail the search
                continue
        kept.add(str(artifact_id))
        modified = doc.get("modified_time")
        if modified:
            stamps[str(artifact_id)] = str(modified)
    return docs, kept, stamps


def _narrowed_scope(store_db, principal_id, lightcone, action, principal_type,
                    artifact_predicate, token_lookup, allowed=None) -> AuthorizedScope:
    """`resolve_authorized_scope` with a token lookup: custody from the resolver, the lookup over
    it, and each candidate checked by the walk `check_access` uses."""
    # Each stage's time goes to the log with the counts (never the query), so a slow search on a
    # node names the stage it spent its time in.
    clock = [time.perf_counter()]
    laps: Dict[str, float] = {}

    def lap(stage: str) -> None:
        now = time.perf_counter()
        laps[stage], clock[0] = now - clock[0], now
        _lanes.checkpoint()                       # a search gives way between its stages

    # The principal's grants are read once, for custody and for the candidates' checks alike.
    allow, deny = _grant_sets(lightcone, principal_id, principal_type, action)
    lap("grants")
    contexts = _custody_contexts(store_db, lightcone, principal_id, action, principal_type,
                                 sets=(allow, deny))
    if allowed is not None:
        contexts = [(p, c) for p, c in contexts if c in allowed]
    lap("custody")
    if not contexts:
        return AuthorizedScope([], frozenset())
    matched = _token_narrowing(token_lookup, contexts)
    lap("narrowing")

    # ── the chain above a collection is walked once, not once per artifact ──────────────
    # `origin_chain` yields `artifact_id`, then `root_id`, then each origin ancestor, stopping
    # at the first edge whose propagate mask does not carry the action. Two measurements make
    # the tail shareable:
    #
    #   * `root_id` is the artifact's version root rather than its collection, and it equals
    #     the artifact's own id for 5,000 of 5,000 sampled synsets and 3,000 of 3,000 canon
    #     rows. Keying a cache on it would give one entry per artifact and never hit.
    #   * The first true ancestor is the collection, and a narrowed set spans very few:
    #     600 sampled artifacts had 2 distinct origin parents.
    #
    # So the walk is consumed lazily and handed off at the first resource that is neither the
    # artifact nor its version root. Everything above that point is a property of the ancestor,
    # not of the artifact, and is memoised on it. The generator keeps its own mask logic — this
    # does not re-implement `_propagates`, it just stops reading.
    #
    # Scoped to this call, so a cached authorization answer cannot outlive the `allow`/`deny`
    # sets it is an answer for.
    _above: Dict[str, bool] = {}

    def _authorized(artifact_id: str, root_id: str) -> bool:
        """`_reaches`, with the shared tail memoised on the first ancestor."""
        from mantle.db.backend import OriginChainUnterminated, light_cone

        own = {str(artifact_id), str(root_id or artifact_id)}
        try:
            # Every path up, cut at a deny above; an ancestor's own answer is shared.
            for resource in light_cone(store_db, artifact_id, action, root_id=root_id,
                                       cut=deny.__contains__):
                if resource in deny:
                    if resource in own:
                        return False
                    continue
                if resource in allow:
                    return True
                if resource not in own:
                    if resource not in _above:
                        _above[resource] = _reaches(
                            store_db, resource, action, allow, deny, root_id=resource)
                    if _above[resource]:
                        return True
        except OriginChainUnterminated:
            return False
        except Exception:  # noqa: BLE001 — an unreadable chain under-reaches, fail-closed
            return False
        return False

    docs, kept, stamps = _scope_docs(store_db, matched, artifact_predicate, _authorized,
                                     read=lambda: lap("docs"))
    homes = {a: str(_home_of(docs[a])) for a in kept if _home_of(docs[a])}
    lap("authorize")
    logger.info("light cone scope: %d grants, %d contexts, %d matched, %d kept; %s",
                len(allow) + len(deny), len(contexts), len(matched), len(kept),
                " ".join("%s=%.2fs" % kv for kv in laps.items()))
    return AuthorizedScope(contexts, frozenset(kept), stamps, homes)


def _scope_candidates(store_db, collections) -> Set[str]:
    """The ids a scope of `collections` can hold: each collection (a root artifact's home is
    itself), each member of it (every outbound edge's target, the containment
    `lattice_api.list_collection_artifacts` reads), and the id and root of every doc whose
    `collection_id` names it, archived or not (the store's collection index), so an artifact that
    keeps its home after its edge is gone is still a candidate. One hop: a doc in a nested
    collection has that collection as its home, which is outside the scope unless it is named.

    A read that fails gives nothing from that collection, so an unreadable one under-reaches."""
    graph = getattr(store_db, "graph", None)
    listing = getattr(getattr(store_db, "artifacts", None), "list_artifacts", None)
    out: Set[str] = set()
    for cid in collections:
        cid = str(cid)
        out.add(cid)
        try:
            if graph is not None:
                out.update(str(e["dst"]) for e in graph.edges_of(cid, direction="out") or []
                           if e.get("dst"))
            if listing is not None:
                for doc in listing(collection_id=cid, include_archived=True):
                    out.update(str(v) for v in (doc.get("id"), doc.get("root_id")) if v)
        except Exception:  # noqa: BLE001 — an unreadable collection gives no members
            logger.warning("scope members of %s not read", cid, exc_info=True)
    return out


def _enumerated_scope(store_db, principal_id, lightcone, action, principal_type,
                      artifact_predicate, *, within=None) -> AuthorizedScope:
    """`resolve_authorized_scope` with no token lookup: everything the principal may see, read by
    the same loop as the narrowed scope (`_scope_docs`). With `within` (a scope's collections),
    only the scope's candidates are asked of the light cone (`visible_of`) and read, so the work
    is the scope's size; the answer is the same as the whole cone met with the scope."""
    from .principal import resolve_cell_principal

    if within is not None:
        candidates = _scope_candidates(store_db, within)
        visible_of = getattr(lightcone, "visible_of", None)
        if visible_of is not None:
            authorized = visible_of(principal_id, candidates, action, principal_type=principal_type)
        else:                                   # a resolver with no targeted read
            authorized = set(lightcone.resolve(principal_id, action=action,
                                               principal_type=principal_type)) & candidates
    else:
        authorized = lightcone.resolve(
            principal_id, action=action, principal_type=principal_type
        )
    if not authorized:
        return AuthorizedScope([], frozenset())

    # The resolver has already authorized every id, so the loop only filters. Its stamps are read
    # off the same doc, and `field_filters` resolves the `updated_at` filter from that
    # `modified_time`, so recall orders by the field it filters by.
    docs, kept, timestamps = _scope_docs(store_db, authorized, artifact_predicate)

    pairs: set[Tuple[str, str]] = set()
    principal_by_collection: dict[str, str] = {}
    homes: Dict[str, str] = {}
    for artifact_id in authorized:
        doc = docs.get(str(artifact_id))
        if not doc:
            continue
        # A root artifact (no parent collection) self-references its own id.
        # `_key` is the legacy doc-id shape, `id` the lattice shape — read both.
        collection_id = doc.get("collection_id") or doc.get("_key") or doc.get("id")
        if not collection_id:
            continue
        collection_id = str(collection_id)
        homes[str(artifact_id)] = collection_id
        cell_principal = principal_by_collection.get(collection_id)
        if cell_principal is None:
            cell_principal = resolve_cell_principal(store_db, collection_id)
            principal_by_collection[collection_id] = cell_principal
        if not cell_principal:
            continue
        pairs.add((cell_principal, collection_id))

    # With no filter the ids are the resolver's set verbatim; with one, only ids it kept.
    ids = frozenset(str(a) for a in authorized) if artifact_predicate is None else frozenset(kept)
    contexts = sorted(pairs)

    # Trimmed to the surviving ids LAST, after every narrowing has run. A timestamp for an id
    # a filter or a token removed would be a second, wider set travelling beside the answer,
    # and the first consumer to iterate the wrong one would undo the narrowing.
    return AuthorizedScope(
        contexts, ids, {a: t for a, t in timestamps.items() if a in ids},
        {a: c for a, c in homes.items() if a in ids},
    )


def resolve_authorized_contexts(
    store_db,
    principal_id: str,
    *,
    lightcone: LightConeResolver,
    action: str = "read",
    principal_type: str = "user",
) -> List[Tuple[str, str]]:
    """The coarse half of :func:`resolve_authorized_scope`, for key-custody callers.

    ``oracle.LightConeGrantVerifier`` answers "may this requester hold the key for
    ``(principal, collection)``", a question that has no artifact-granular form —
    keys are derived per collection. It therefore wants exactly these pairs. The
    query path must NOT use this function: dropping ``artifact_ids`` there is the
    escalation, not a simplification.
    """
    return resolve_authorized_scope(
        store_db, principal_id, lightcone=lightcone,
        action=action, principal_type=principal_type,
    ).contexts
