"""When a mesh node runs its next sync round: on a change, with the timed round as the repair path.

A round (`sync.reconcile_via_s3`) publishes this node's Merkle tree and pulls the leaves that differ
from each peer. Run only on a timer, a write waits up to one interval before any peer sees it. Here a
round starts as soon as there is something to exchange:

  - a local write: `nudge()`, called by `doc_boundary.emit_artifact_change` on every artifact create
    and update in this process, wakes the wait at once. A write from another process on the same
    store (the API beside the daemon) moves SQLite's `PRAGMA data_version` on this node's
    connection, which the wait reads every `LOCAL_TICK` seconds.
  - a peer's change: each peer's published summary (`mesh/merkle/<node>.json`) is read every
    `PEER_TICK` seconds, by its listing ETag where the plane gives one, else by the root inside
    it. A summary that moved means that peer has something this node has not pulled.

With no signal the wait ends after `interval`, and that timed round is the repair path: it catches
whatever a missed signal left behind, because a round is idempotent and needs no trigger to be
correct. A signal only makes the round sooner.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Any, Dict, Optional

#: How often the wait reads the local store's change counter.
LOCAL_TICK = 0.5
#: How often the wait reads the peers' published summaries.
PEER_TICK = 2.0

_signal = threading.Event()


def nudge() -> None:
    """A local write happened: wake the next wait now. Cheap, never raises."""
    _signal.set()


def _data_version(store) -> Optional[int]:
    """SQLite's change counter on this thread's connection to the store, or None off a lattice.

    It moves when any other connection commits to the file, and never for this connection's own
    commits, so the daemon's own round does not wake itself."""
    db = getattr(getattr(store, "artifacts", None), "db", None)
    try:
        return int(db.read().execute("PRAGMA data_version").fetchone()[0])
    except Exception:
        return None


def peer_marks(store) -> Dict[str, Any]:
    """Each peer's summary mark: its listing ETag, or the root its summary names. {} with no plane."""
    from . import sync
    plane = sync._mesh_s3(store)
    if plane is None:
        return {}
    me = sync._node_id()
    prefix = sync._MESH_MERKLE_PREFIX
    marks: Dict[str, Any] = {}
    try:
        pages = plane._s3.get_paginator("list_objects_v2").paginate(
            Bucket=plane.bucket, Prefix=prefix)
        for page in pages:
            for o in page.get("Contents", []) or []:
                name = o["Key"][len(prefix):]
                if "/" in name or not name.endswith(".json"):
                    continue
                node = name[: -len(".json")]
                if node == me:
                    continue
                mark = o.get("ETag")
                if mark is None:
                    raw = plane.get(o["Key"])
                    mark = json.loads(raw.decode("utf-8")).get("root") if raw else None
                marks[node] = mark
    except Exception:
        return {}
    return marks


class Waiter:
    """Waits between rounds until a local write, a peer's moved summary, or `interval`."""

    def __init__(self, store, *, interval: float):
        self.store = store
        self.interval = float(interval)
        self._version: Optional[int] = None
        self._peers: Dict[str, Any] = {}

    def before(self) -> None:
        """Before a round: read the local change counter and the peers' marks. A write from another
        connection, or a peer's publish, that lands while the round runs then still differs from
        this baseline, so the next wait starts another round at once."""
        self._version = _data_version(self.store)
        self._peers = peer_marks(self.store)

    def after(self) -> None:
        """After a round: clear the in-process signal. Writes on the daemon's own thread during the
        round nudge it, and they are the round's own; a write from anywhere else moved the
        counter, which `before` already holds the baseline for."""
        _signal.clear()

    def wait(self) -> str:
        """Block until there is a reason for a round. Returns "local", "peer" or "timer"."""
        end = time.monotonic() + self.interval
        next_peer = time.monotonic() + PEER_TICK
        while True:
            now = time.monotonic()
            if now >= end:
                return "timer"
            if _signal.wait(min(LOCAL_TICK, end - now)):
                return "local"
            v = _data_version(self.store)
            if v is not None and v != self._version:
                return "local"
            if time.monotonic() >= next_peer:
                next_peer = time.monotonic() + PEER_TICK
                if peer_marks(self.store) != self._peers:
                    return "peer"

