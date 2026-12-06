"""Schedules: an artifact that fires a target on a cron expression.

A schedule (`SCHEDULE_CT`) lives in a collection. Its context names `cron` (`system.cron`, UTC),
`target` (the id of the operator or run it fires), `grant_key` (the id of the grant key the firing
runs under), and optionally `role` (the Role whose holders may take the firing) and `enabled`
(default true). Its type is readable: the scheduler reads it with no person's key.

Mantle runs no operator. A firing is a work item (`RUN_CT`) put in the schedule's own collection:
`pending`, its `operator` the schedule's role, its context naming the schedule, the target, the grant
key and the time it was due. A runtime takes it from the collection's queue (`work_queue.claim`) and
runs the target under the grant key; the item is the record of the firing, and the schedule keeps
the time of its last one (`last_fired_at`) and how many it has made (`fired`).

`fire_due(db, now)` is one pass: each enabled schedule due by `now` fires once. Times missed while
Mantle was down fire as one firing, not one each. `run_schedule_loop` runs the pass each minute.
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from mantle.system import cron

logger = logging.getLogger(__name__)

SCHEDULE_CT = "application/vnd.agience.schedule+json"
RUN_CT = "application/vnd.agience.scheduled-run+json"
#: How often the pass runs: cron's resolution is a minute.
INTERVAL_S = 60


def _iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _when(text: Any) -> Optional[datetime]:
    if not text:
        return None
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def _context(doc: Dict[str, Any]) -> Dict[str, Any]:
    ctx = doc.get("context")
    if isinstance(ctx, str):
        try:
            ctx = json.loads(ctx or "{}")
        except ValueError:
            return {}
    return ctx if isinstance(ctx, dict) else {}


def due_at(doc: Dict[str, Any]) -> Optional[datetime]:
    """When the schedule next fires, after its last firing (or its creation); None when it is
    disabled or malformed."""
    ctx = _context(doc)
    if ctx.get("enabled") is False or not ctx.get("target") or not doc.get("collection_id"):
        return None
    since = _when(doc.get("last_fired_at")) or _when(doc.get("created_time"))
    if since is None:
        return None
    return cron.parse(str(ctx.get("cron") or "")).next_after(since)


def _fire(db: Any, doc: Dict[str, Any], due: datetime, now: datetime) -> Dict[str, Any]:
    from mantle.db import lattice_api as store

    ctx = _context(doc)
    item = {"id": str(uuid.uuid4()), "content_type": RUN_CT, "collection_id": doc["collection_id"],
            "state": "live", "created_time": _iso(now), "created_by": doc.get("created_by"),
            "context": json.dumps({"content_type": RUN_CT, "schedule": doc["id"], "target": ctx["target"],
                                   "grant_key": ctx.get("grant_key"), "due_at": _iso(due)}),
            "status": "pending", "priority": 0}
    if ctx.get("role"):
        item["operator"] = ctx["role"]
    from mantle.db import doc_boundary

    db.artifacts.put_artifact(item)
    # The run is made in the queue: this is its creation edge, never a link that conducts.
    store.add_artifact_to_collection(db, doc["collection_id"], item["id"], origin=True)
    fired = {**doc, "last_fired_at": _iso(now), "fired": int(doc.get("fired") or 0) + 1}
    db.artifacts.put_artifact(fired)
    # Both writes are artifact changes a subscriber (a change trigger on the work item's
    # collection, a watcher of the schedule) follows: announced here, where they are made.
    doc_boundary.emit_artifact_change(item, doc_boundary.CREATED)
    doc_boundary.emit_artifact_change(fired, doc_boundary.UPDATED)
    return item


def fire_due(db: Any, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """One pass: each enabled schedule due by `now` fires once; the work items it put on queues."""
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    fired = []
    for doc in list(db.artifacts.list_artifacts(content_type=SCHEDULE_CT, state="live")):
        try:
            due = due_at(doc)
        except cron.CronError as e:
            logger.warning("schedule %s: %s", doc.get("id"), e)
            continue
        if due is None or due > now:
            continue
        try:
            fired.append(_fire(db, doc, due, now))
            logger.info("schedule %s fired %s (due %s)", doc["id"], fired[-1]["id"], _iso(due))
        except Exception:
            logger.error("schedule %s: firing failed", doc.get("id"), exc_info=True)
    return fired


async def run_schedule_loop(interval_s: float = INTERVAL_S) -> None:
    """Run :func:`fire_due` now and then every ``interval_s``, until cancelled."""
    import asyncio
    from mantle.services.dependencies import get_store_db

    def _once() -> None:
        gen = get_store_db()
        db = next(gen)
        try:
            fire_due(db)
        finally:
            gen.close()

    while True:
        try:
            await asyncio.to_thread(_once)
        except Exception:
            logger.error("schedule pass failed", exc_info=True)
        await asyncio.sleep(interval_s)
