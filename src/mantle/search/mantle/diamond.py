"""Which of a set of artifacts a principal's grants reach, without walking the whole cone.

The light cone of a principal is what its allow grants reach down origin containment, less what
its deny grants reach the same way (`LightConeResolver.resolve_uncached`). A list query that
already names its candidates (a typed listing, say) only needs the cone at those candidates.
`Reach` answers that from two ends: a walk down from the grant seeds and a walk up from the
candidates, each over the same edges the cone reads (origin containment whose `propagate` mask
carries the action), and each step taken on the smaller frontier. The walk that closes first
settles the answer:

- the down walk closes: a candidate is reached when the down walk holds it;
- the up walk closes: every node above the candidates has been read, so a node is reached when a
  path of read child links runs to it from a seed or a node the down walk holds.

Both answers are exactly the cone's, and a large collection under a grant costs the walk up from
each candidate instead of the read of every member. A down level too wide to read
(`EdgesTruncated`) leaves the up walk to settle it alone. Verdicts are kept per node, so later
calls on the same `Reach` reuse them.

`Visible` is the cone itself at the candidates: reached by an allow seed and not by a deny seed.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Set

from mantle.db import backend as db_store
from mantle.db.edge import EdgesTruncated


class Reach:
    """What *seeds* reach for *action*: the seeds and every node a chain of origin containment
    edges, each carrying *action*, runs to from one of them."""

    def __init__(self, db, seeds: Iterable[str], action: str) -> None:
        self._db = db
        self._action = action
        self._known: Dict[str, bool] = {}
        self._down: Set[str] = {s for s in seeds if s}
        self._front: List[str] = sorted(self._down)
        self._closed = not self._front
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
            if not self._closed and not self._stuck and len(self._front) <= len(front):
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

    def _step_down(self) -> None:
        try:
            level = db_store.origin_neighbours(self._db, self._front, self._action,
                                               direction="out")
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
        level = db_store.origin_neighbours(self._db, front, self._action, direction="in")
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
    for *action*, by the rules `LightConeResolver.resolve_uncached` walks."""

    def __init__(self, db, allow: Iterable[str], deny: Iterable[str], action: str) -> None:
        self._allow = Reach(db, allow, action)
        deny = [d for d in deny if d]
        self._deny = Reach(db, deny, action) if deny else None

    def of(self, targets: Iterable[str]) -> Set[str]:
        reached = self._allow.of(targets)
        if self._deny is None or not reached:
            return reached
        return reached - self._deny.of(reached)
