"""The core's peer round over the mesh plane: each node publishes its core's digest and, for each
bucket of it, the keys, fingerprints and rows it serves, and pulls from each other node's published
copy the rows that differ (`mantle.core.peer.CorePeer.pull`).

The plane is the one the lattice's merkle round uses (`mesh.sync._mesh_s3`): S3, or a spool
directory. Nothing travels box to box. Under `core/<node>/` a node keeps `digest.json`, the list of
its buckets' XOR marks, and `b/<bucket>.json`, each bucket's `keys` (key to fingerprint) and `rows`
as `CorePeer.rows` serves them: sealed records, and grants signed when the node holds the mesh
authority key. A publish writes only the buckets whose mark moved since the copy it last wrote, and
writes the digest last, so a reader never sees a mark whose bucket is not there yet.

`PlanePeer` reads a node's published copy as a `mantle.core.peer.Peer`, so the pull, its rules for
which of two rows wins, and the signature check on grants are those of the direct round.

Two things run the round, and a write wakes either (`core.router.to_bus`, `mesh.rounds.nudge`).
The mesh daemon runs `run` after the lattice's reconcile (`mesh.daemon`). A node that opts in
(`opted_in`: `EMBER_NODE_ID` names it and `MANTLE_CORE_PEERING` is on) runs `serve` from its
serve's lifespan, with no daemon: a round at start, after each write and on a timer, its core made
if it has none.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Callable, Dict, List, Optional, Sequence

from mantle.core.peer import BUCKETS, CorePeer, bucket_of

PREFIX = "core/"
DIGEST = "digest.json"


def _key(node: str, *parts: str) -> str:
    return PREFIX + node + "/" + "/".join(parts)


def _bucket(node: str, b: int) -> str:
    return _key(node, "b", "%04d.json" % b)


def _read(plane: Any, key: str) -> Optional[Any]:
    raw = plane.get(key)
    if raw is None:
        return None
    return json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)


def _write(plane: Any, key: str, value: Any) -> None:
    plane.put(key, json.dumps(value, separators=(",", ":")).encode("utf-8"),
              "application/json")


def publish(plane: Any, node: str, peer: CorePeer, buckets: int = BUCKETS) -> int:
    """Write ``peer``'s digest and each bucket whose mark moved since this node's last copy.
    Answers how many buckets were written."""
    digest = peer.digest(buckets)
    before = _read(plane, _key(node, DIGEST))
    if not isinstance(before, list) or len(before) != buckets:
        before = None
    moved = [b for b in range(buckets) if before is None or before[b] != digest[b]]
    for b in moved:
        keys = peer.keys(b, buckets)
        _write(plane, _bucket(node, b), {"keys": keys, "rows": peer.rows(list(keys))})
    if moved:
        _write(plane, _key(node, DIGEST), digest)
    return len(moved)


class PlanePeer:
    """Another node's core as it published itself on the plane: a `mantle.core.peer.Peer` that
    serves the digest, keys and rows of its last publish."""

    def __init__(self, plane: Any, node: str) -> None:
        self.plane, self.node = plane, node
        self._buckets: Dict[int, Dict[str, Any]] = {}

    def _of(self, b: int) -> Dict[str, Any]:
        if b not in self._buckets:
            self._buckets[b] = _read(self.plane, _bucket(self.node, b)) or {}
        return self._buckets[b]

    def digest(self, buckets: int = BUCKETS) -> List[int]:
        got = _read(self.plane, _key(self.node, DIGEST))
        return [int(m) for m in got] if isinstance(got, list) and len(got) == buckets \
            else [0] * buckets

    def keys(self, bucket: int, buckets: int = BUCKETS) -> Dict[str, str]:
        return dict(self._of(bucket).get("keys") or {})

    def rows(self, keys: Sequence[str]) -> List[Dict[str, Any]]:
        want = set(keys)
        out: List[Dict[str, Any]] = []
        for b in sorted({bucket_of(k) for k in want}):
            out.extend(r for r in self._of(b).get("rows") or [] if r.get("key") in want)
        return out


def nodes(plane: Any) -> List[str]:
    """The nodes that published a core digest on ``plane``."""
    out = set()
    from mantle.mesh import sync
    for key in sync._s3_keys_after(plane, PREFIX):
        rest = key[len(PREFIX):] if key.startswith(PREFIX) else None
        if rest and rest.endswith("/" + DIGEST) and rest.count("/") == 1:
            out.add(rest.split("/", 1)[0])
    return sorted(out)


def round_for(plane: Any, node: str, peer: CorePeer) -> Dict[str, Any]:
    """One core round on ``plane`` as ``node``: publish this core, then pull from every other
    node's published copy. Answers the buckets published and, per node, what its pull moved."""
    published = publish(plane, node, peer)
    pulled = {other: peer.pull(PlanePeer(plane, other))
              for other in nodes(plane) if other != node}
    if any(p["applied"] for p in pulled.values()):
        publish(plane, node, peer)
    return {"published": published, "pulled": pulled}


def run(store: Any, node: str) -> Optional[Dict[str, Any]]:
    """The daemon's core round: this node's core over its mesh plane, or None with no core or no
    plane."""
    from mantle.core.router import open_core
    core = open_core()
    return None if core is None else _round(store, node, CorePeer.of(core.store, core=core))


def _round(store: Any, node: str, peer: CorePeer) -> Optional[Dict[str, Any]]:
    """`round_for` on this node's mesh plane."""
    from mantle.mesh import sync
    plane = sync._mesh_s3(store)
    return round_for(plane, node, peer)


#: The setting that turns a node's own core round on (`opted_in`).
PEERING = "MANTLE_CORE_PEERING"
#: Seconds between rounds when no write wakes one sooner: the repair path.
INTERVAL = 30.0

logger = logging.getLogger(__name__)


def opted_in() -> Optional[str]:
    """This node's mesh id when it runs its own core round: `EMBER_NODE_ID` names it and
    `MANTLE_CORE_PEERING` is on. Else None, and the node runs none."""
    if (os.getenv(PEERING) or "").strip().lower() not in ("1", "true", "yes", "on"):
        return None
    return (os.getenv("EMBER_NODE_ID") or "").strip() or None


def _own_peer() -> CorePeer:
    """This node's core as a peer, the core made when it has none (`core.router.get_core`)."""
    from mantle.core.router import get_core
    core = get_core()
    return CorePeer.of(core.store, core=core)


async def serve(store: Any, node: str, *, peer: Optional[Callable[[], CorePeer]] = None,
                interval: float = INTERVAL, tick: float = 1.0) -> None:
    """The node's core round, run from serve's lifespan until the task is cancelled: one at once,
    then one after each write on this node (`rounds.nudge`) and at least every ``interval``.

    ``peer`` answers this node's core as a peer, by default its own core with the mesh authority
    keys the node holds. A round that fails is logged and the next runs as usual. The wait reads
    the write signal every ``tick`` seconds, so a cancel ends the task within one tick."""
    from mantle.mesh import rounds
    loop = asyncio.get_running_loop()
    peer = peer or _own_peer
    while True:
        rounds._signal.clear()
        try:
            await asyncio.to_thread(lambda: _round(store, node, peer()))
        except Exception:  # noqa: BLE001 - one failed round never stops the next
            logger.warning("core round failed", exc_info=True)
        end = loop.time() + interval
        while loop.time() < end:
            if await asyncio.to_thread(rounds._signal.wait, max(0.0, min(tick, end - loop.time()))):
                break


def upstreams(store: Any) -> List[str]:
    """The nodes this node dials: each its owner enrolled it from (`system.enrol_home`), by URL."""
    from mantle.mesh import home_lane
    return sorted({str(r["url"]).rstrip("/") for r in home_lane.registrations(store)
                   if r.get("upstream") and r.get("url")})


def dial(core: Any, url: str, token: Any, *, client: Any = None) -> Dict[str, Any]:
    """One round with the node at ``url``, which this node dials on its owner's sign-in there
    (``token``, or a callable answering a current one): for each root the owner reaches there,
    pull what it holds that this core lacks, then send what this core holds of that root and it
    lacks (`CorePeer.push`), which it applies as the owner's own writes. Nothing is shared
    between the two nodes but these calls (Pharos, peering a local shard with a hosted shard)."""
    import httpx

    from mantle.mesh import authority, upstream_trust
    from mantle.scripts.follow import HttpPeer

    ring = upstream_trust.ring_for(url, authority.keyring())
    own = client is None
    client = client if client is not None else httpx.Client(base_url=url, timeout=60.0)
    try:
        peer = HttpPeer(client, token, "")
        r = client.get("/core/roots", headers=peer.headers)
        r.raise_for_status()
        out: Dict[str, Any] = {}
        for item in r.json().get("items") or []:
            root = str(item["id"])
            shard = CorePeer(core.store, authority=ring, scope=root, core=core)
            source = HttpPeer(client, token, root)
            out[root] = {"pulled": shard.pull(source), "pushed": shard.push(source)}
        return out
    finally:
        if own:
            client.close()


def watch(url: str, token: Any, wake: Any, stop: Any, *, client: Any = None, pause: float = 5.0) -> None:
    """Wait on the change mark of the node at ``url`` (`/core/peer/{root}/wait`, any root the owner
    reaches there, since the mark is its core's) and set ``wake`` once it has the mark, then each time
    the mark moves, until ``stop`` is set: a change there starts this node's round at once (B-9243).
    A failed call is tried again after ``pause``; the round's interval covers the time between."""
    import httpx

    from mantle.scripts.follow import HttpPeer

    own = client is None
    client = client if client is not None else httpx.Client(base_url=url, timeout=60.0)
    try:
        mark = None
        while not stop.is_set():
            try:
                if mark is None:
                    r = client.get("/core/roots", headers=HttpPeer(client, token, "").headers)
                    r.raise_for_status()
                    items = r.json().get("items") or []
                    if not items:
                        stop.wait(pause)
                        continue
                    peer = HttpPeer(client, token, str(items[0]["id"]))
                    mark = peer.mark()
                    wake.set()
                now = peer.wait(mark, peer.wait_timeout)
                if now != mark:
                    mark = now
                    wake.set()
            except Exception:  # noqa: BLE001 - the interval round still runs; try the wait again
                logger.debug("waiting on %s's change mark failed", url, exc_info=True)
                mark = None
                stop.wait(pause)
    finally:
        if own:
            client.close()


async def serve_upstreams(store: Any, *, core: Optional[Callable[[], Any]] = None,
                          token: Optional[Callable[[str], Any]] = None,
                          interval: float = INTERVAL, tick: float = 1.0) -> None:
    """The dialing node's round with each node it was enrolled from (`upstreams`), run from
    serve's lifespan until cancelled: one at once, then one after each write here or there (`watch`)
    and at least every ``interval``. Each dials on the sign-in mantle-login keeps for that node."""
    import threading

    from mantle.mesh import rounds
    loop = asyncio.get_running_loop()
    if core is None:
        from mantle.core.router import get_core as core
    if token is None:
        from mantle.scripts import login

        def token(url: str) -> Callable[[], Any]:
            return lambda: login.current_token(url)
    stop, watching = threading.Event(), set()
    try:
        await _upstream_rounds(store, core, token, interval, tick, stop, watching, rounds, loop)
    finally:
        stop.set()


async def _upstream_rounds(store, core, token, interval, tick, stop, watching, rounds, loop) -> None:
    import threading

    while True:
        rounds._signal.clear()
        try:
            urls = upstreams(store)
        except Exception:  # noqa: BLE001 - registrations unread this round; the next reads again
            logger.warning("upstream registrations not read", exc_info=True)
            urls = []
        for url in urls:
            if url not in watching:
                watching.add(url)
                threading.Thread(target=watch, args=(url, token(url), rounds._signal, stop),
                                 name="upstream-watch", daemon=True).start()
            try:
                moved = await asyncio.to_thread(dial, core(), url, token(url))
                logger.info("upstream round with %s: %s", url, moved)
            except Exception:  # noqa: BLE001 - one failed round never stops the next
                logger.warning("upstream round with %s failed", url, exc_info=True)
        end = loop.time() + interval
        while loop.time() < end:
            if await asyncio.to_thread(rounds._signal.wait, max(0.0, min(tick, end - loop.time()))):
                break


__all__ = ["PlanePeer", "dial", "nodes", "opted_in", "publish", "round_for", "run", "serve",
           "serve_upstreams", "upstreams", "watch"]
