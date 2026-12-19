"""Tombstone compaction: an accounted delete's tombstone goes once every reader of this store has
acknowledged it, so tombstones do not accumulate for ever.

A reader is a durable subscription, whose cursor is its acknowledgement
(`entities/subscription.py`), or a mesh peer this store knows (`mesh.sync.peers`). The floor is the
lowest acknowledgement over them, per origin, and `seq.compact_tombstones` removes each tombstone
at or below it, vacating its seq. A mesh peer acknowledges nothing yet, so while any is known it
holds every tombstone and nothing compacts. With no reader at all, no copy of a deleted row exists
elsewhere and every tombstone goes; a reader that enrols later starts from current state. A
creation edge's tombstone is always kept (`seq.compact_tombstones`).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

#: How often the loop compacts, in seconds.
COMPACT_INTERVAL_S = 3600.0


def reader_floor(store: Any) -> Optional[Dict[str, int]]:
    """The seq every reader of ``store`` has acknowledged, per origin; ``{}`` while a mesh peer is
    known (it holds every tombstone); ``None`` with no reader at all."""
    from mantle.entities.subscription import list_subscriptions
    from mantle.events.event_bus import Cursor
    from mantle.mesh import sync
    from mantle.mesh.identity import MeshIdentityError

    try:
        known = sync.peers(store)
    except MeshIdentityError:  # no mesh node id: this store is not on the mesh, so it has no peer
        known = []
    if known:
        return {}
    subs = list_subscriptions(store)
    if not subs:
        return None
    marks = [dict(Cursor.parse(s.cursor).marks) for s in subs]
    origins = set().union(*marks)
    return {o: min(m.get(o, 0) for m in marks) for o in origins}


def compact(store: Any) -> int:
    """Remove the tombstones every reader of ``store`` has acknowledged; answers how many went."""
    from mantle.db import seq

    return seq.compact_tombstones(store.conn, reader_floor(store))


async def run_compaction_loop(interval_s: float = COMPACT_INTERVAL_S) -> None:
    """Run :func:`compact` on the store now and then every ``interval_s``, until cancelled."""
    import asyncio
    from mantle.services.dependencies import get_store_db

    def _once() -> None:
        gen = get_store_db()
        db = next(gen)
        try:
            gone = compact(db)
        finally:
            gen.close()
        if gone:
            logger.info("tombstone compaction: %d removed", gone)

    while True:
        try:
            await asyncio.to_thread(_once)
        except Exception:
            logger.error("tombstone compaction pass failed", exc_info=True)
        await asyncio.sleep(interval_s)
