"""The shard root: one node above every root on this node's core, so a walk up from anything on the
shard ends at one place (Pharos design/ownership-from-containment.md).

It is owned by the node's own principal, `PRINCIPAL`, whose grant on it is its only one. Its edge
to each root conducts nothing: it is not a creation edge, and its propagate mask is zero. A grant
on the shard root therefore reaches no root and nothing inside one, a deny on it narrows nothing,
and share and admin never conduct through it (`mantle.core.reach`). A root keeps its own owner,
its own seal and its own grants; the edge only says that the shard holds it.

`ensure` makes the shard root when the core has none and holds every root not yet held: it runs
when the node opens its core (`router.get_core`), after a migration and after a peer round, so a
fresh shard and a migrated one end the same. `Session.create` holds each new root as it makes it.
"""
from __future__ import annotations

from typing import Optional

from mantle.core.store import GrantRow, Node, Store, now

#: The node's own principal: it seals under the node's key (`Core.own_key`) and owns the root.
PRINCIPAL = "core"
CONTENT_TYPE = "application/vnd.agience.shard+json"
#: The edge from the shard root to a root: no creation edge, and no action conducted.
NO_REACH = 0


def root_of(store: Store) -> Optional[str]:
    """The shard root's id, or None while the core has none."""
    held = getattr(store, "_shard_root", None)
    if held is None:
        row = store.connect().execute(
            "SELECT id FROM nodes WHERE content_type = ? ORDER BY created_at, id LIMIT 1",
            (CONTENT_TYPE,)).fetchone()
        held = row[0] if row else None
        store._shard_root = held
    return held


def hold(store: Store, root_id: str) -> None:
    """Hold the root ``root_id`` under the shard root, when the core has one; in the caller's
    transaction."""
    shard = root_of(store)
    if shard and root_id != shard:
        store.put_edge(shard, root_id, origin=False, propagate=NO_REACH)


def hold_loose(store: Store) -> None:
    """Hold under the shard root every root it does not hold yet, when the core has one; in the
    caller's transaction."""
    shard = root_of(store)
    if shard is None:
        return
    loose = [r[0] for r in store.connect().execute(
        "SELECT n.id FROM nodes n WHERE n.id = n.root_id AND n.id != ? AND NOT EXISTS "
        "(SELECT 1 FROM edges e WHERE e.src = ? AND e.dst = n.id)", (shard, shard))]
    for rid in loose:
        store.put_edge(shard, rid, origin=False, propagate=NO_REACH)


def ensure(core) -> str:
    """The shard root's id: made when the core has none, and every root it does not yet hold
    held under it."""
    import uuid
    store = core.store
    shard = root_of(store)
    cx = store.connect()
    cx.execute("BEGIN IMMEDIATE")
    try:
        if shard is None:
            shard = str(uuid.uuid4())
            seal, t = core.seal(), now()
            record = seal.sign(shard, {"context": {"title": "Shard"}, "content": None,
                                       "created_by": PRINCIPAL}, by=PRINCIPAL, parent=None)
            store.set_owner(shard, PRINCIPAL)
            store.put_node(Node(shard, shard, CONTENT_TYPE, t, t,
                                seal.seal(shard, shard, record), None))
            store.put_grant(GrantRow(f"own:{shard}", PRINCIPAL, shard, _full(), "active"))
        store._shard_root = shard
        hold_loose(store)
        cx.execute("COMMIT")
    except BaseException:
        cx.execute("ROLLBACK")
        store._shard_root = None
        raise
    return shard


def _full() -> int:
    from mantle.attenuation import ACTIONS, Mask
    return Mask.of(ACTIONS).code
