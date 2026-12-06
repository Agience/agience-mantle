"""A started node warms the resolver for the principals it served recently, before it reports ready.

The resolver holds each principal's grants, seed sets, cone and custody answers per store at the reach
generation (`search.mantle.lightcone`), and a fresh process holds none of them: the first search of
each principal after a restart reads and works them all out, which on a prod-sized account held a
first search for tens of seconds after every deploy.

`start` runs `run` on a thread of its own, off every request: the principals the access log
(`access_event`) names in the last `RECENT_S`, newest use first and no more than the resolver holds
(`most`), each warmed in turn (`warm_one`) until all are done or `bound_s` has passed. `ready` is what `/health` asks: True once the warm-up is
done or its bound is reached, whether or not it finished, so a slow warm-up never keeps a node out of
service. A node that started none is ready.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

#: How far back the access log is read for the principals to warm.
RECENT_S = 24 * 3600
#: The most access-log rows read, newest first: the log is append-only and has no index on time, so
#: the read is a bounded walk back from its newest row.
SCAN_ROWS = 50_000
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


def recent_principals(db: Any, since_s: float = RECENT_S, rows: int = SCAN_ROWS,
                      now: Callable[[], float] = time.time) -> List[str]:
    """The principals the access log names in the last since_s seconds, most recent use first."""
    cutoff = (datetime.fromtimestamp(now(), timezone.utc) - timedelta(seconds=since_s)).isoformat()
    try:
        cur = db.conn.read().execute(
            "SELECT principal_id, ts FROM access_event ORDER BY rowid DESC LIMIT ?", (int(rows),))
        got = cur.fetchall()
    except Exception:  # noqa: BLE001 — a store with no access log warms no one
        logger.debug("warm-up: the access log could not be read", exc_info=True)
        return []
    out: List[str] = []
    seen: set = set()
    for principal, ts in got:
        if not principal or principal in seen or not isinstance(ts, str) or ts < cutoff:
            continue
        seen.add(principal)
        out.append(str(principal))
    return out


def warm_one(db: Any, principal_id: str) -> None:
    """What a first search and a first list of principal_id work out from its grants, worked out and
    held as those reads ask for them: its grants and seed sets, the collections it holds keys for,
    and its read cone."""
    from mantle.search.mantle.lightcone import LightConeResolver, _custody_contexts, _grant_sets
    lc = LightConeResolver(db)
    sets = _grant_sets(lc, principal_id, "user", "read")
    _custody_contexts(db, lc, principal_id, "read", "user", sets=sets)
    lc.resolve(principal_id, "read")


def run(db: Any, principals: List[str], until: float, now: Callable[[], float] = time.monotonic,
        warm: Callable[[Any, str], None] = warm_one) -> int:
    """Warm each of principals in turn until all are done or now() reaches until; the number warmed."""
    n = 0
    try:
        for principal in principals:
            if now() >= until:
                break
            try:
                warm(db, principal)
                n += 1
            except Exception:  # noqa: BLE001 — one principal that cannot be warmed is warmed by its search
                logger.debug("warm-up: %s not warmed", principal, exc_info=True)
            with _lock:
                _state["warmed"] = n
    finally:
        with _lock:
            _state["done"] = True
    logger.info("warm-up: %d of %d recent principals warmed%s", n, len(principals),
                "" if n == len(principals) else ", the rest at their first search")
    return n


def start(db: Any, bound: Optional[float] = None, now: Callable[[], float] = time.monotonic,
          principals: Optional[List[str]] = None, warm: Callable[[Any, str], None] = warm_one,
          thread: Callable[..., Any] = threading.Thread) -> Any:
    """Start the warm-up of the recent principals on a thread of its own; `ready` is False until it is
    done or bound seconds have passed. Returns the thread, or None when there is no one to warm."""
    bound = bound_s() if bound is None else bound
    who = (recent_principals(db) if principals is None else principals)[:most()]
    until = now() + bound
    with _lock:
        _state.update(until=until, done=not who or bound <= 0, warmed=0, of=len(who))
    if _state["done"]:
        return None
    th = thread(target=run, args=(db, who, until), kwargs={"now": now, "warm": warm}, daemon=True,
                name="mantle-warmup")
    th.start()
    return th


def ready(now: Optional[Callable[[], float]] = None) -> bool:
    """Whether the node reports ready: the warm-up is done, or its bound has passed."""
    t = (now or time.monotonic)()
    with _lock:
        return bool(_state["done"]) or _state["until"] is None or t >= _state["until"]


def status() -> Dict[str, Any]:
    with _lock:
        return {"done": bool(_state["done"]), "warmed": _state["warmed"], "of": _state["of"]}
