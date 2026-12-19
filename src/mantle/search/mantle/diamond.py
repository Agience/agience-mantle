"""The light cone of a principal, and which of a set of artifacts it holds without walking it all.

The light cone of a principal is what its allow grants reach down `contains` edges that carry the
action, the creation edge or a link, less what its deny grants reach down those and every creation
edge. This module is the one place it is walked: `cone` walks it whole, for the cone
`lightcone.LightConeResolver` holds, and `Visible` answers it at chosen artifacts. A list query that
already names its candidates (a typed listing, say) only needs the cone at those candidates.
`Reach` answers that from two ends: a walk down from the grant seeds and a walk up from the
candidates, each over the same edges the cone reads (`lattice_api.cone_neighbours`), and each step taken on the smaller frontier, the up walk on a tie: a node has few parents
and a container may have many members. The walk that closes first
settles the answer:

- the down walk closes: a candidate is reached when the down walk holds it;
- the up walk closes: every node above the candidates has been read, so a node is reached when a
  path of read child links runs to it from a seed or a node the down walk holds.

Both answers are exactly the cone's, and a large collection under a grant costs the walk up from
each candidate instead of the read of every member. A down level too wide to read
(`EdgesTruncated`) leaves the up walk to settle it alone. Verdicts are kept per node, so later
calls on the same `Reach` reuse them.

`Visible` is the cone itself at the candidates: reached by an allow seed and not by a deny seed.
`cone` is the same rule over everything: each side's down walk run to its end.
"""

from __future__ import annotations

from collections.abc import MutableSet, Set as AbstractSet
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from mantle.db import backend as db_store
from mantle.db.edge import EdgesTruncated


class _Grown:
    """A set read as *base* and what a walk adds to it, with no copy of *base*."""

    __slots__ = ("base", "_more")

    def __init__(self, base) -> None:
        self.base, self._more = base, set()

    def __contains__(self, x) -> bool:
        return x in self._more or x in self.base

    def add(self, x: str) -> None:
        self._more.add(x)

    def update(self, xs: Iterable[str]) -> None:
        self._more.update(xs)

    def __iter__(self):
        yield from (x for x in self.base if x)
        yield from (x for x in self._more if x not in self.base)


class Reach:
    """What *seeds* reach for *action*: the seeds and every node a chain of `contains` edges, each
    carrying *action*, runs to from one of them; with `deny`, each a creation edge or carrying
    *action* (`lattice_api.cone_neighbours`)."""

    def __init__(self, db, seeds: Iterable[str], action: str, *, deny: bool = False,
                 edge_memo=None) -> None:
        self._db = db
        self._edge_memo = edge_memo
        self._action = action
        self._deny = deny
        self._known: Dict[str, bool] = {}
        # Seeds that cannot change (a frozenset, or a read-only view such as the collapse pass's
        # seeds less one node) are read in place: a principal's seeds run to tens of thousands,
        # and a `Reach` made once per decision must not copy them each time (B-8098).
        if not (isinstance(seeds, AbstractSet) and not isinstance(seeds, MutableSet)):
            seeds = {s for s in seeds if s}
        self._down = _Grown(seeds)
        # Listed only when a down step reads it: most answers close on the up walk without one.
        self._front: Optional[List[str]] = None
        self._closed = not len(seeds)
        self._stuck = False

    def of(self, targets: Iterable[str]) -> Set[str]:
        """The members of *targets* the seeds reach."""
        wanted = {t for t in targets if t}
        out = {t for t in wanted if t in self._down or self._known.get(t)}
        pending = {t for t in wanted if t not in out and t not in self._known}
        if not pending:
            return out
        if self._closed:
            for t in pending:
                self._known[t] = False
            return out
        # The up walk: every node read above the pending targets, and the links read on the way.
        up: Set[str] = set(pending)
        parents: Dict[str, List[str]] = {}
        front = sorted(pending)
        while True:
            if not self._closed and not self._stuck and self._front_len() < len(front):
                self._step_down()
                hit = {t for t in pending if t in self._down}
                if hit:
                    out |= hit
                    pending -= hit
                    if not pending:
                        return out
                if self._closed:
                    for t in pending:
                        self._known[t] = False
                    return out
                continue
            front = self._step_up(front, up, parents)
            if not front:
                break
        reached = self._settle(up, parents)
        return out | (pending & reached)

    def closure(self) -> FrozenSet[str]:
        """Everything the seeds reach: the seeds and the down walk run to its end, from the
        frontier this `Reach` has walked to (`lattice_api.list_cone_descendants`, the same edges a
        level at a time). A level too wide to read raises `EdgesTruncated`, since an answer past it
        would not be the graph's."""
        if not self._closed:
            kw = {"deny": True} if self._deny else {}
            self._down.update(db_store.list_cone_descendants(self._db, self._frontier(), self._action,
                                                             **kw))
            self._front, self._closed = [], True
        return frozenset(self._down)

    def _frontier(self) -> List[str]:
        if self._front is None:
            self._front = [s for s in self._down.base if s]
        return self._front

    def _front_len(self) -> int:
        return len(self._down.base) if self._front is None else len(self._front)

    def _memo_kw(self) -> dict:
        return {"edge_memo": self._edge_memo} if self._edge_memo is not None else {}

    def _step_down(self) -> None:
        try:
            level = db_store.cone_neighbours(self._db, sorted(self._frontier()), self._action,
                                             direction="out", deny=self._deny, **self._memo_kw())
        except EdgesTruncated:
            self._stuck = True
            return
        nxt: List[str] = []
        for near in level.values():
            for dst in near:
                if dst not in self._down:
                    self._down.add(dst)
                    nxt.append(dst)
        self._front = nxt
        self._closed = not nxt

    def _step_up(self, front: List[str], up: Set[str],
                 parents: Dict[str, List[str]]) -> List[str]:
        """One level up from *front*; the nodes above it still to read. A node the down walk holds
        or whose verdict is known ends a path: its own verdict is the answer along it."""
        level = db_store.cone_neighbours(self._db, front, self._action, direction="in",
                                         deny=self._deny, **self._memo_kw())
        nxt: List[str] = []
        for node, above in level.items():
            parents[node] = above
            for src in above:
                if src in up:
                    continue
                up.add(src)
                if src not in self._down and src not in self._known:
                    nxt.append(src)
        return nxt

    def _settle(self, up: Set[str], parents: Dict[str, List[str]]) -> Set[str]:
        """Each node of the closed up walk, settled and kept: reached when a read child link runs
        to it from a node already reached."""
        children: Dict[str, List[str]] = {}
        for child, above in parents.items():
            for src in above:
                children.setdefault(src, []).append(child)
        reached = {n for n in up if n in self._down or self._known.get(n)}
        stack = list(reached)
        while stack:
            for child in children.get(stack.pop(), ()):
                if child not in reached:
                    reached.add(child)
                    stack.append(child)
        for n in up:
            if n not in self._down:
                self._known[n] = n in reached
        return reached


class Visible:
    """The light cone of a principal at chosen artifacts: reached by *allow* and not by *deny*,
    for *action*, by the rules `cone` walks. A deny reaches down every
    creation edge whatever it conducts, and down every link that carries *action*, and beats every
    allow however that allow reaches."""

    def __init__(self, db, allow: Iterable[str], deny: Iterable[str], action: str, *,
                 edge_memo=None) -> None:
        """`edge_memo` is one request's edge reads, shared with its other cones
        (`lattice_api.cone_neighbours`)."""
        self._allow = Reach(db, allow, action, edge_memo=edge_memo)
        deny = [d for d in deny if d]
        self._deny = Reach(db, deny, action, deny=True, edge_memo=edge_memo) if deny else None

    def of(self, targets: Iterable[str]) -> Set[str]:
        reached = self._allow.of(targets)
        if self._deny is None or not reached:
            return reached
        return reached - self._deny.of(reached)

    def denied(self, targets: Iterable[str]) -> Set[str]:
        """The members of *targets* a deny seed reaches, whatever the allows reach."""
        if self._deny is None:
            return set()
        return self._deny.of(targets)


def cone(db, allow: Iterable[str], deny: Iterable[str],
         action: str) -> Tuple[FrozenSet[str], FrozenSet[str]]:
    """The whole light cone for *action* from these seeds, and what the deny side reached: every
    node an allow seed reaches, less every node a deny seed reaches. A deny reaches down every
    creation edge whatever it conducts, and beats every allow however that allow reaches. A level
    too wide to read raises `EdgesTruncated`."""
    allow = [a for a in allow if a]
    if not allow:
        return frozenset(), frozenset()
    granted = Reach(db, allow, action).closure()
    deny = [d for d in deny if d]
    denied = Reach(db, deny, action, deny=True).closure() if deny else frozenset()
    return granted - denied, denied
