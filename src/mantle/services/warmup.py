"""A started node warms the resolver for the people who hold grants, before it reports ready.

The resolver holds each principal's grants, seed sets, cone and custody answers per store at the reach
generation (`search.mantle.lightcone`), and a fresh process holds none of them: the first search of
each principal after a restart reads and works them all out, which on a prod-sized account held a
first search for tens of seconds after every deploy.

`start` runs `run` on a thread of its own, off every request: the people who hold active grants,
each once and no more than the resolver holds (`most`), each warmed in turn (`warm_one`) until all are done or `bound_s` has
passed. `hold` is what the start-up awaits before the node takes traffic: the server opens its port
only once the start-up ends, so no request reaches a cold resolver. `ready` is what `/health` asks:
True once the warm-up is done or its bound is reached, whether or not it finished, so a slow warm-up
never keeps a node out of service. A node that started none is ready.

`start` also asks the kernel to read the search index files ahead (`read_ahead`). A search probes
the posting store at one page per blind token, and on a node whose index file sat mostly out of
the page cache (1.26 GB, 11% resident on prod, 12-17) a first query read each page from disk: 6 s
of probes that take 0.3 s cached. The kernel reads the files in the background, so it costs the
process nothing and holds no request.
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

#: The longest the warm-up holds the node out of ready, in seconds (MANTLE_WARM_BOUND_S).
WARM_BOUND_S = 60.0

_lock = threading.Lock()
_state: Dict[str, Any] = {"until": None, "done": True, "warmed": 0, "of": 0}


def bound_s() -> float:
    try:
        return max(0.0, float(os.getenv("MANTLE_WARM_BOUND_S", "") or WARM_BOUND_S))
    except ValueError:
        return WARM_BOUND_S


def most() -> int:
    """The most principals warmed: as many as the resolver holds grants for per store, so warming
    one never pushes out another warmed before it."""
    from mantle.search.mantle.lightcone import GRANTS_CACHE_SIZE
    return GRANTS_CACHE_SIZE


def grant_holders(db: Any, limit: int = 0) -> List[str]:
    """The people who hold active grants, each once, at most limit of them (0: all). Read from the
    grantee index alone, counting nothing. A store with no grants warms no one."""
    try:
        cur = db.conn.read().execute(
            "SELECT grantee_id FROM grant_reach WHERE state = 'active' AND grantee_type = 'user' "
            "AND grantee_id IS NOT NULL GROUP BY grantee_id ORDER BY grantee_id LIMIT ?", (int(limit) if limit > 0 else -1,))
        return [str(p) for (p,) in cur.fetchall()]
    except Exception:  # noqa: BLE001 — a store with no grants warms no one
        logger.debug("warm-up: the grants could not be read", exc_info=True)
        return []


def warm_one(db: Any, principal_id: str,
             clock: Callable[[], float] = time.perf_counter,
             collections: Optional[List[str]] = None) -> Dict[str, float]:
    """What a first search and a first list of principal_id work out from its grants, worked out and
    held as those reads ask for them: its grants and seed sets, its read cone, and the collections
    it holds keys for. Returns the seconds each of those stages took.

    The cone comes before custody: custody asks which collections the principal reads
    (`LightConeResolver.visible_of`), which the held cone answers at once, where with no cone held
    it walks up from every collection in the store. `collections` is the store's
    collection ids when the caller has read them for every holder (`run`)."""
    from mantle.search.mantle.lightcone import LightConeResolver, _custody_contexts, _grant_sets
    lc = LightConeResolver(db)
    t0 = clock()
    sets = _grant_sets(lc, principal_id, "user", "read")
    t1 = clock()
    lc.resolve(principal_id, "read")
    t2 = clock()
    _custody_contexts(db, lc, principal_id, "read", "user", sets=sets, collections=collections)
    return {"grants": t1 - t0, "cone": t2 - t1, "custody": clock() - t2}


def run(db: Any, principals: List[str], until: float, now: Callable[[], float] = time.monotonic,
        warm: Callable[[Any, str], Any] = warm_one, clock: Callable[[], float] = time.perf_counter) -> int:
    """Warm each of principals in turn until all are done or now() reaches until; the number warmed.
    It logs how long the warm-up took and how long its slowest holder took, by `clock`, with the
    seconds each stage of that holder took when `warm` returns them."""
    n, slowest, split = 0, 0.0, None
    began = clock()
    if warm is warm_one:
        # Every holder's custody lists the same collections: read them once for all of them.
        from mantle.db.constants import COLLECTION_CONTENT_TYPE
        from mantle.search.mantle.lightcone import _collection_ids
        collections = _collection_ids(db, COLLECTION_CONTENT_TYPE)
        warm = lambda d, p: warm_one(d, p, clock, collections)  # noqa: E731
    try:
        for principal in principals:
            if now() >= until:
                break
            started = clock()
            stages = None
            try:
                stages = warm(db, principal)
                n += 1
            except Exception:  # noqa: BLE001 — one principal that cannot be warmed is warmed by its search
                logger.debug("warm-up: %s not warmed", principal, exc_info=True)
            took = clock() - started
            if took >= slowest:
                slowest, split = took, stages if isinstance(stages, dict) else None
            with _lock:
                _state["warmed"] = n
    finally:
        with _lock:
            _state["done"] = True
    logger.info("warm-up: %d of %d grant holders warmed in %.1f s, the slowest in %.2f s%s%s", n,
                len(principals), clock() - began, slowest,
                " (%s)" % ", ".join("%s %.2f s" % kv for kv in split.items()) if split else "",
                "" if n == len(principals) else "; the rest at their first search")
    return n


def index_files() -> List[str]:
    """The local search index's files: each segment's database and its write-ahead log."""
    import glob
    from mantle.search.mantle.wiring import local_sse_root
    root = local_sse_root()
    return sorted(glob.glob(os.path.join(root, "*.db")) + glob.glob(os.path.join(root, "*.db-wal")))


def read_ahead(paths: List[str]) -> int:
    """Ask the kernel to read each of paths into the page cache in the background; how many it was
    asked for. A platform with no `posix_fadvise` reads nothing ahead, and a file that cannot be
    opened is passed over."""
    advise = getattr(os, "posix_fadvise", None)
    if advise is None:
        return 0
    asked = 0
    for path in paths:
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            advise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
            asked += 1
        except OSError:
            logger.debug("warm-up: %s was not read ahead", path, exc_info=True)
        finally:
            os.close(fd)
    return asked


def start(db: Any, bound: Optional[float] = None, now: Callable[[], float] = time.monotonic,
          principals: Optional[List[str]] = None, warm: Callable[[Any, str], None] = warm_one,
          thread: Callable[..., Any] = threading.Thread, files: Optional[List[str]] = None) -> Any:
    """Read the search index ahead, and start the warm-up of the people who hold grants on a thread of
    its own; `ready` is False until it is done or bound seconds have passed. Returns the thread, or
    None when there is no one to warm."""
    read_ahead(index_files() if files is None else files)
    bound = bound_s() if bound is None else bound
    who = (grant_holders(db, most()) if principals is None else principals)[:most()]
    until = now() + bound
    with _lock:
        _state.update(until=until, done=not who or bound <= 0, warmed=0, of=len(who))
    if _state["done"]:
        return None
    th = thread(target=run, args=(db, who, until), kwargs={"now": now, "warm": warm}, daemon=True,
                name="mantle-warmup")
    th.start()
    return th


async def hold(th: Any, now: Callable[[], float] = time.monotonic) -> None:
    """Wait, off the event loop, until the warm-up th is done or its bound passes. None waits for nothing."""
    if th is None:
        return
    with _lock:
        until = _state["until"]
    left = 0.0 if until is None else max(0.0, until - now())
    await asyncio.to_thread(th.join, left)


def ready(now: Optional[Callable[[], float]] = None) -> bool:
    """Whether the node reports ready: the warm-up is done, or its bound has passed."""
    t = (now or time.monotonic)()
    with _lock:
        return bool(_state["done"]) or _state["until"] is None or t >= _state["until"]


def status() -> Dict[str, Any]:
    with _lock:
        return {"done": bool(_state["done"]), "warmed": _state["warmed"], "of": _state["of"]}
