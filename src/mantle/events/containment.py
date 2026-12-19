"""Which containers an event reaches: every container above its artifact, up to the shard root.

Pharos design/local-first-shard.md, 'Events up the tree, and one subscription per shard': an
event on an artifact is addressed to its container, that container's container, and so on to the
root, so one subscription on the root hears the whole shard and one on any container hears what
is inside it. The walk climbs every `contains` edge (a creation edge or a secondary one), the
edges grants propagate along, nearest first, whatever an edge's propagate mask: addressing is not
authorization, and each subscriber is still sent only the events whose artifact it may read
(`routers/events_router._event_visible_to`).

A node the core holds (`mantle.core`) is walked up the core's own edges as well, so a write the
core announces reaches the containers above it there.

Installed at startup through `event_bus.set_container_resolver`. A walk that passes `CAP`
containers stops there, with what it found, so a publish never pays for an unbounded graph.
"""
from __future__ import annotations

from typing import Any, Callable, List, Sequence

#: The most containers one event is addressed to.
CAP = 256

_CONTAINS = "contains"


def ancestors(db: Any, start: Sequence[str], cap: int = CAP) -> List[str]:
    """Every container above the nodes of `start`, nearest first, each once; `start` itself is
    left out."""
    seen = {str(n) for n in start if n}
    front = sorted(seen)
    out: List[str] = []
    while front and len(out) < cap:
        edges = db.graph.edges_of_many(front, label=_CONTAINS, direction="in")
        nxt: List[str] = []
        for n in front:
            for e in edges.get(n, ()) or ():
                src = e.get("src")
                if src and src not in seen:
                    seen.add(src)
                    nxt.append(src)
                    out.append(src)
        front = nxt
    return out[:cap]


def core_ancestors(store: Any, start: Sequence[str], cap: int = CAP) -> List[str]:
    """`ancestors`, up the core's edges (`mantle.core.store.Store.parents`)."""
    seen = {str(n) for n in start if n}
    front = sorted(seen)
    out: List[str] = []
    while front and len(out) < cap:
        nxt: List[str] = []
        for n in front:
            for e in store.parents(n):
                if e.src not in seen:
                    seen.add(e.src)
                    nxt.append(e.src)
                    out.append(e.src)
        front = nxt
    return out[:cap]


def _core_store():
    from mantle.core import router
    core = router.open_core()
    return core.store if core is not None else None


def resolver(db: Any) -> Callable[[Any], Sequence[str]]:
    """The container resolver for the store `db`: an event's artifact and its immediate container,
    walked up to the root. The immediate container is where the walk starts too, so a deleted
    artifact, whose edges are gone, still reaches every container above the one it was in."""
    def resolve(event: Any) -> Sequence[str]:
        start = [i for i in (event.artifact_id, event.container_id) if i]
        if not start:
            return ()
        found = ancestors(db, start)
        store = _core_store()
        if store is not None:
            have = set(found)
            found += [c for c in core_ancestors(store, start) if c not in have]
        return found[:CAP]
    return resolve
