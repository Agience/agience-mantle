"""A write is refused, before it writes anything, when the disk under the store is nearly full.

A local shard runs on a person's own disk, which fills. SQLite and the CAS each fail on a full disk
in the middle of a write, and a write that stored its body and then could not write its row leaves
a blob no row names. So every write that adds an artifact or a version of one asks
:func:`require_room` first. When the free space under the store file or under the local CAS is
below the reserve, it raises :class:`StoreFull`, which the API answers 507 Insufficient Storage
with nothing written. Reads, recall and erase write no artifact, so they go on working, and an
erase is how the owner makes room.

The reserve is the platform setting ``storage.reserve_mb``, else ``MANTLE_DISK_RESERVE_MB``, else
:data:`DEFAULT_RESERVE_MB`. It is read on every check, so a change takes effect at once.

A write that fails for space after the check, part-way, is undone by its caller as one unit:
:func:`undo_blob` removes a blob it stored when its row was not written.
"""
from __future__ import annotations

import logging
import os
import shutil
from typing import Any, List, Optional

from fastapi import HTTPException

logger = logging.getLogger(__name__)

RESERVE_SETTING = "storage.reserve_mb"
RESERVE_ENV = "MANTLE_DISK_RESERVE_MB"
#: Enough for SQLite to checkpoint its WAL and for an erase to run, on any disk a shard uses.
DEFAULT_RESERVE_MB = 512


class StoreFull(HTTPException):
    """Free space under the store is below its reserve: 507, nothing written."""

    def __init__(self, path: str, free: int, reserve: int) -> None:
        super().__init__(status_code=507, detail=(
            "The disk holding this node's data has %d MB free, below its %d MB reserve, so "
            "nothing was written. Reading, searching and erasing still work: erase what is no "
            "longer needed, or free space on the disk, and send the write again."
            % (free // 2**20, reserve // 2**20)))
        self.path, self.free, self.reserve = path, free, reserve


def reserve_bytes() -> int:
    """The reserve in bytes, read now."""
    raw: Optional[str] = None
    try:
        from mantle.services.platform_settings_service import settings
        raw = settings.get(RESERVE_SETTING)
    except Exception:  # noqa: BLE001 — settings not loaded (a script, a test): the environment
        raw = None
    if raw in (None, ""):
        raw = os.environ.get(RESERVE_ENV)
    try:
        mb = float(raw) if raw not in (None, "") else float(DEFAULT_RESERVE_MB)
    except ValueError:
        logger.warning("%s is %r, not a number of MB; using %d", RESERVE_SETTING, raw,
                       DEFAULT_RESERVE_MB)
        mb = float(DEFAULT_RESERVE_MB)
    return max(0, int(mb * 2**20))


def data_dirs(db: Any) -> List[str]:
    """The directories this node writes artifacts into: the store file's, and the local CAS's."""
    out: List[str] = []
    path = getattr(getattr(getattr(db, "artifacts", None), "db", None), "path", None)
    if isinstance(path, str) and path and path != ":memory:":
        out.append(os.path.dirname(os.path.abspath(path)))
    try:
        from mantle.services import content_service
        tier = content_service.local_content_tier()
        root = getattr(getattr(tier, "cache", None), "root", None)
        if root:
            out.append(str(root))
    except Exception:  # noqa: BLE001 — no local tier: the store's directory alone
        pass
    return list(dict.fromkeys(out))


def require_room(db: Any) -> None:
    """Raise :class:`StoreFull` when any directory this node writes into has less free space than
    the reserve. A directory that cannot be measured is not refused on."""
    reserve = reserve_bytes()
    if not reserve:
        return
    for d in data_dirs(db):
        try:
            free = shutil.disk_usage(d).free
        except OSError:
            continue
        if free < reserve:
            logger.warning("write refused: %s has %d bytes free, below the %d byte reserve",
                           d, free, reserve)
            raise StoreFull(d, free, reserve)


def undo_blob(db: Any, ref: Optional[str]) -> None:
    """Remove a blob a write stored before its row failed, unless a row names it (another
    artifact with the same bytes)."""
    if not ref:
        return
    from mantle.services import artifact_erasure
    try:
        if not artifact_erasure._still_named(db, ref, column_only=False):
            artifact_erasure._drop_blob(ref)
    except Exception:  # noqa: BLE001 — the write's own error is the one the caller sees
        logger.warning("could not remove the blob %s a failed write stored", ref, exc_info=True)


__all__ = ["DEFAULT_RESERVE_MB", "RESERVE_ENV", "RESERVE_SETTING", "StoreFull", "data_dirs",
           "require_room", "reserve_bytes", "undo_blob"]
