"""Retention: an artifact past its expiry is erased, as a delete erases it.

Two policies say when an artifact expires, and the earlier one holds:

* on the artifact, ``expires_at`` (an ISO-8601 time), set with ``PUT /artifacts/{id}/retention``
  and kept on every version an update makes; the store indexes it (``listkey``), so the run reads
  only the artifacts that carry one;
* on its type, ``retention_days`` in the type's definition (``services.type_offers``, nearest in
  its lineage): an artifact of that type is kept that many days from when it was created. It reaches
  the artifacts the store files under that type, the ones `GET /artifacts/visible?content_type=`
  lists.

:func:`erase_expired` erases each expired artifact through ``artifact_erasure.erase_artifact``,
the erase a delete runs, so expiry leaves no version, blob, embedding, edge or index entry behind
that a delete would remove. It runs hourly beside the Trash purge (:func:`run_expiry_loop`).
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterator, List, Optional

from mantle.db.constants import state_of

logger = logging.getLogger(__name__)

#: The store field an artifact's own expiry is kept in.
EXPIRES_AT = "expires_at"

#: How often the expiry run goes. Retention is counted in days or set to a time, so an hour late
#: is the most an expired artifact outlives its expiry.
EXPIRY_INTERVAL_S = 3600

_ARCHIVED = "archived"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def parse(stamp: Any) -> Optional[datetime]:
    """An aware UTC time from an ISO-8601 stamp; None when there is none or it does not parse."""
    if not stamp:
        return None
    try:
        when = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def _carrying_expiry(db: Any) -> Iterator[Dict[str, Any]]:
    """Every artifact version carrying ``expires_at``, from the index; a scan where it is unbuilt."""
    from mantle.db.vertex import ListIndexUnbuilt
    try:
        after = ""
        while True:
            page = db.artifacts.lookup_with_list_field(EXPIRES_AT, after=after)
            yield from page
            if not getattr(page, "truncated", False) or not page:
                return
            after = page[-1]["id"]
    except ListIndexUnbuilt:
        yield from (d for d in db.artifacts.list_artifacts(include_archived=True) if d.get(EXPIRES_AT))


def _typed_policies() -> Dict[str, int]:
    """``{content type: retention days}`` for every known type whose lineage declares one."""
    from mantle.services import type_offers

    out = {}
    for ct in type_offers.known_types():
        days = type_offers.retention_days(ct)
        if days:
            out[ct] = days
    return out


def _head(db: Any, root: str) -> Optional[Dict[str, Any]]:
    """The lineage's head: its live version, else (an artifact archived whole) its newest."""
    newest = None
    for doc in db.artifacts.lineage_newest_first(root):
        if newest is None:
            newest = doc
        if state_of(doc) != _ARCHIVED:
            return doc
    return newest


def expired(db: Any, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """The head of every lineage past its expiry at ``now``, live or archived whole.

    Expiry is read from the head only. An earlier version keeps the ``expires_at`` it had when it
    was snapshotted, so a lineage whose person extended or cleared its expiry since is kept: the
    versions that carry an old expiry name a root to look at, never the verdict."""
    now = now or _now()
    policies = _typed_policies()
    roots = {str(d.get("root_id") or d["id"]) for d in _carrying_expiry(db)}
    for ct in policies:
        roots |= {str(d.get("root_id") or d["id"])
                  for d in db.artifacts.list_artifacts(content_type=ct, include_archived=True)}
    out = []
    for root in sorted(roots):
        head = _head(db, root)
        if head is None:
            continue
        when = parse(head.get(EXPIRES_AT))
        days = policies.get(str(head.get("content_type") or ""))
        made = parse(head.get("created_time"))
        if (when is not None and when <= now) or (
                days and made is not None and made <= now - timedelta(days=days)):
            out.append(head)
    return out


def erase_expired(db: Any, now: Optional[datetime] = None) -> Dict[str, int]:
    """Erase every artifact past its expiry through ``artifact_erasure.erase_artifact``.

    Returns ``{"erased", "failed"}``. The store is settled once, after the batch."""
    from mantle.services.artifact_erasure import erase_artifact, settle_store

    counts = {"erased": 0, "failed": 0}
    for doc in expired(db, now):
        aid = str(doc["id"])
        try:
            erase_artifact(db, aid, collection_id=doc.get("collection_id"), settle=False)
            counts["erased"] += 1
            logger.info("retention: erased %s (%s, expiry %s)", aid, doc.get("content_type"),
                        doc.get(EXPIRES_AT) or "by its type")
        except Exception:
            counts["failed"] += 1
            logger.error("retention: erasing %s failed", aid, exc_info=True)
    if counts["erased"]:
        settle_store(db)
    if any(counts.values()):
        logger.info("retention: %s", counts)
    return counts


def set_expiry(db: Any, user_id: str, artifact_id: str, expires_at: Optional[datetime]) -> Optional[Dict[str, Any]]:
    """Set (or with None clear) ``expires_at`` on the newest version of ``artifact_id``'s lineage.

    Returns the document, or None when there is no such artifact. Written through the store's
    artifact update, which announces it on the change feed."""
    from mantle.db import backend as db_store
    from mantle.db.lattice_api import from_lattice_doc
    from mantle.entities.artifact import Artifact
    from mantle.services.trash import head_of

    head = head_of(db, artifact_id)
    if not head:
        return None
    entity = from_lattice_doc(head, Artifact)
    entity.expires_at = expires_at.astimezone(timezone.utc).isoformat() if expires_at else None
    entity.modified_by = user_id
    db_store.update_artifact(db, entity)
    return entity.to_dict()


async def run_expiry_loop(interval_s: float = EXPIRY_INTERVAL_S) -> None:
    """Run :func:`erase_expired` now and then every ``interval_s``, until cancelled."""
    import asyncio
    from mantle.services.dependencies import get_store_db

    def _once() -> None:
        gen = get_store_db()
        db = next(gen)
        try:
            erase_expired(db)
        finally:
            gen.close()

    while True:
        try:
            await asyncio.to_thread(_once)
        except Exception:
            logger.error("retention pass failed", exc_info=True)
        await asyncio.sleep(interval_s)


__all__ = ["EXPIRES_AT", "EXPIRY_INTERVAL_S", "erase_expired", "expired", "parse", "run_expiry_loop",
           "set_expiry"]
