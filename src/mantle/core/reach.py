"""The core's light cone (Pharos §51): who reaches a node, decided once per request.

A principal reaches a node for an action when a live grant it holds allows the action on the
node, or on a node above it reached by edges that conduct the action (share and admin by creation
edges only, §51), and no deny it holds
carrying the action sits on the node or above it. Deny comes before allow and beats it whatever
the distance (§51, "deny before allow, in two passes"). A deny's walk also follows each
creation edge whatever that edge conducts: narrowing an edge never lifts an ancestor's deny.

`Reach` is built per request and lives for it: the edges into each node, the principal's grants
on each node and each verdict are read once. The grants a verdict needs are read for the nodes its
walk meets only, in one indexed query, so a principal holding many grants costs a verdict no more
than one holding a few. The principal's denies are read once, since they are few.

A walk that does not close within `CEILING` nodes raises `Unterminated`: *not granted* and *this
lattice did not terminate* are different answers (§51).

A credential held to part of what its person reaches (a Key's reach and actions) carries a
`bound`: for each action, the nodes its reach starts from. It then reaches a node only when the
person does and one of those nodes is the node or above it along edges that conduct the action.
"""
from __future__ import annotations

from typing import Callable, Dict, FrozenSet, List, Optional, Set, Tuple

from mantle.attenuation import CREATION_ONLY, Mask
from mantle.core.store import Edge, Store

#: The most nodes one walk may meet before it is refused as not terminating.
CEILING = 10_000


class Unterminated(Exception):
    """A walk above a node met more than `CEILING` nodes."""


#: For an action, the nodes a bounded credential's reach starts from; empty reaches nothing,
#: and None leaves that action to the principal's grants alone.
Bound = Callable[[str], Optional[FrozenSet[str]]]


class Reach:
    def __init__(self, store: Store, principal: str, bound: Optional[Bound] = None) -> None:
        self.store = store
        self.principal = principal
        self.bound = bound
        self._parents: Dict[str, List[Edge]] = {}
        self._masks: Dict[str, List[Mask]] = {}
        self._verdicts: Dict[Tuple[str, str], bool] = {}
        self._denies: Optional[Dict[str, List[Mask]]] = None

    # -- reads, once each per request ---------------------------------------------------------

    def _edges_into(self, node: str) -> List[Edge]:
        if node not in self._parents:
            self._parents[node] = self.store.parents(node)
        return self._parents[node]

    def _deny_masks(self) -> Dict[str, List[Mask]]:
        if self._denies is None:
            out: Dict[str, List[Mask]] = {}
            for g in self.store.denies_of(self.principal):
                out.setdefault(g.resource, []).append(Mask(g.mask))
            self._denies = out
        return self._denies

    def _load_masks(self, nodes: Set[str]) -> None:
        missing = [n for n in nodes if n not in self._masks]
        if not missing:
            return
        for n in missing:
            self._masks[n] = []
        for g in self.store.grants_of_on(self.principal, missing):
            self._masks[g.resource].append(Mask(g.mask))

    # -- walks ----------------------------------------------------------------------------------

    def _above(self, node: str, action: str, *, deny_walk: bool) -> List[str]:
        """`node` and every node above it, nearest first: by edges that conduct `action` (share and
        admin by creation edges only, `CREATION_ONLY`), and for the deny walk by every creation
        edge too."""
        seen, order, frontier = {node}, [node], [node]
        while frontier:
            nxt = []
            for n in frontier:
                for e in self._edges_into(n):
                    if e.src in seen:
                        continue
                    if not (Mask(e.propagate).carries(action) or (deny_walk and e.origin)):
                        continue
                    if not deny_walk and action in CREATION_ONLY and not e.origin:
                        continue            # share and admin conduct down creation edges only
                    seen.add(e.src)
                    if len(seen) > CEILING:
                        raise Unterminated(f"the walk above {node!r} met over {CEILING} nodes")
                    order.append(e.src)
                    nxt.append(e.src)
            frontier = nxt
        return order

    # -- verdicts -------------------------------------------------------------------------------

    def can(self, node: str, action: str) -> bool:
        """Does the principal reach `node` for `action`?"""
        key = (node, action)
        if key not in self._verdicts:
            self._verdicts[key] = self._decide(node, action)
        return self._verdicts[key]

    def _decide(self, node: str, action: str) -> bool:
        denies = self._deny_masks()
        if denies:
            for n in self._above(node, action, deny_walk=True):
                if any(m.carries(action) for m in denies.get(n, ())):
                    return False
        walk = self._above(node, action, deny_walk=False)
        if self.bound is not None:
            seeds = self.bound(action)
            if seeds is not None and not any(n in seeds for n in walk):
                return False
        self._load_masks(set(walk))
        return any(m.allows(action) for n in walk for m in self._masks[n])

    def visible(self, nodes: List[str], action: str = "read") -> List[str]:
        """The nodes of `nodes` the principal reaches for `action`, in order. The walks above
        them share every read."""
        if not nodes:
            return []
        self._load_masks(set(nodes))
        return [n for n in nodes if self.can(n, action)]

    def held_on(self, node: str) -> FrozenSet[str]:
        """The actions the principal reaches `node` for (what a list shows next to an item)."""
        from mantle.attenuation import ACTIONS
        return frozenset(a for a in ACTIONS if self.can(node, a))


__all__ = ["CEILING", "Reach", "Unterminated"]
