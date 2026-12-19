"""Schedules: an artifact that fires a target on a cron expression.

A schedule (`SCHEDULE_CT`) lives in a collection. Its context names `cron` (`system.cron`) or `at`
(one time, for a one-off), `target` (the id of what it fires, or the artifact a reminder is about),
`grant_key` (the id of the grant key the firing runs under), and optionally `zone` (the IANA time
zone its cron, and an `at` with no offset, are read in; UTC when absent), `role` (the Role whose
holders take the firing), `remind` (the principal a reminder tells) and `enabled` (default true). A
schedule with `at` fires once and is then disabled. Its type is readable: the scheduler reads it with no person's key.

Mantle runs no operator. A firing is a work item (`RUN_CT`) put in the schedule's own collection:
`pending`, its `operator` the schedule's role, its context naming the schedule, the target, the grant
key and the time it was due. A runtime takes it from the collection's queue (`work_queue.claim`) and
runs the target under the grant key; the item is the record of the firing, and the schedule keeps
the time of its last one (`last_fired_at`) and how many it has made (`fired`).

A reminder (Pharos design/reminders.md) is a schedule whose `target` is the artifact it is about and
whose `remind` names whom it tells. Its firing also puts a notice in that principal's Inbox, through
the one path a workflow's notify rule uses (`workflow.Items.notify`), which asks their reach on the
target again at each firing: a principal who no longer reads it is not told, and the work item records
`refused`.

`fire_due(db, now)` is one pass over the lattice store, and `Core.fire_schedules` one over the core,
both through `fire_in`: each enabled schedule due by `now` fires once. Times missed while Mantle was
down fire as one firing, not one each. `run_schedule_loop` runs both passes each minute.
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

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


def _zone(ctx: Dict[str, Any]):
    """The schedule's time zone: its `zone`, else UTC. An unknown zone is a CronError."""
    name = ctx.get("zone")
    if not name:
        return timezone.utc
    try:
        return ZoneInfo(str(name))
    except (ZoneInfoNotFoundError, ValueError) as e:
        raise cron.CronError(f"unknown time zone {name!r}") from e


def due_at(doc: Dict[str, Any]) -> Optional[datetime]:
    """When the schedule next fires: its `at` until it has fired, else its cron after its last
    firing (or its creation); None when it is disabled, spent or malformed."""
    ctx = _context(doc)
    if ctx.get("enabled") is False or not ctx.get("target") or not doc.get("collection_id"):
        return None
    zone = _zone(ctx)
    if ctx.get("at"):
        if doc.get("last_fired_at"):
            return None
        try:
            at = datetime.fromisoformat(str(ctx["at"]).replace("Z", "+00:00"))
        except ValueError as e:
            raise cron.CronError(f"`at` is no time: {ctx['at']!r}") from e
        return (at if at.tzinfo else at.replace(tzinfo=zone)).astimezone(timezone.utc)
    since = _when(doc.get("last_fired_at")) or _when(doc.get("created_time"))
    if since is None:
        return None
    return cron.parse(str(ctx.get("cron") or "")).next_after(since, zone)


class Lattice:
    """Where `fire_in` finds and writes schedules on the lattice store."""

    def __init__(self, db: Any) -> None:
        self.db = db

    def schedules(self) -> Iterable[Dict[str, Any]]:
        return list(self.db.artifacts.list_artifacts(content_type=SCHEDULE_CT, state="live"))

    def notify(self, principal: str, target: str, title: str) -> bool:
        from mantle.services import workflow
        return workflow.Items(self.db).notify(principal, target, title, "due")

    def record(self, doc: Dict[str, Any], run: Dict[str, Any], role: Optional[str], now: datetime,
               context: Dict[str, Any]) -> Dict[str, Any]:
        from mantle.db import doc_boundary, lattice_api as store
        item = {"id": str(uuid.uuid4()), "content_type": RUN_CT, "collection_id": doc["collection_id"],
                "state": "live", "created_time": _iso(now), "created_by": doc.get("created_by"),
                "context": json.dumps(run), "status": "pending", "priority": 0}
        if role:
            item["operator"] = role
        self.db.artifacts.put_artifact(item)
        # The run is made in the queue: this is its creation edge, never a link that conducts.
        store.add_artifact_to_collection(self.db, doc["collection_id"], item["id"], origin=True)
        fired = {**doc, "last_fired_at": _iso(now), "fired": int(doc.get("fired") or 0) + 1,
                 "context": json.dumps(context)}
        self.db.artifacts.put_artifact(fired)
        # Both writes are artifact changes a subscriber (a change trigger on the work item's
        # collection, a watcher of the schedule) follows: announced here, where they are made.
        doc_boundary.emit_artifact_change(item, doc_boundary.CREATED)
        doc_boundary.emit_artifact_change(fired, doc_boundary.UPDATED)
        return item


def _fire(place: Any, doc: Dict[str, Any], due: datetime, now: datetime) -> Dict[str, Any]:
    ctx = _context(doc)
    title = str(ctx.get("title") or "").strip()[:200]
    # The run is named for its schedule, so a firing leaves no untitled artifact.
    run = {"content_type": RUN_CT, "title": title or "Scheduled run", "schedule": doc["id"],
           "target": ctx["target"], "grant_key": ctx.get("grant_key"), "due_at": _iso(due)}
    if ctx.get("remind"):
        if not place.notify(str(ctx["remind"]), str(ctx["target"]), title):
            run["refused"] = "the reminded principal does not read the target"
    # A one-off is spent once it has fired.
    return place.record(doc, run, ctx.get("role"), now, {**ctx, "enabled": False} if ctx.get("at") else ctx)


def fire_due(db: Any, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """One pass over the lattice store: each enabled schedule due by `now` fires once; the work
    items it put on queues."""
    return fire_in(Lattice(db), now)


def fire_in(place: Any, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """One pass over the schedules `place` holds (its `schedules`, `notify` and `record`): each
    enabled schedule due by `now` fires once; the work items it made."""
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    fired = []
    for doc in place.schedules():
        try:
            due = due_at(doc)
        except cron.CronError as e:
            logger.warning("schedule %s: %s", doc.get("id"), e)
            continue
        if due is None or due > now:
            continue
        try:
            fired.append(_fire(place, doc, due, now))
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
        from mantle.core.router import open_core
        core = open_core()
        if core is not None:
            core.fire_schedules()

    while True:
        try:
            await asyncio.to_thread(_once)
        except Exception:
            logger.error("schedule pass failed", exc_info=True)
        await asyncio.sleep(interval_s)
