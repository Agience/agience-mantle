"""The prod-sized account the scale suite reads: its seeding, and where the seeded store is kept.

5,000 collections and 60,000 grants, the shape of a long-lived account whose owner made an artifact
for every grant it holds. Seeding takes a minute or more, so the seeded store is kept between runs
in `~/.cache/mantle-scale` (a test run's temporary folder is new each run), named by a digest of
this file and of the code that decides what the store holds. Any change to either seeds again, and
an older store is removed.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import uuid
from pathlib import Path

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api as la
from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.entities.grant import Grant
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from ..test_there_is_no_promotion_state import USER

COLLECTIONS = 5_000
GRANTS = 60_000

#: A kept store goes once no run has used it for this long. Runs of different trees share the cache,
#: each under its own digest, so a run removes only stores nobody has used lately, never one a
#: concurrent run is timing (B-5147).
STALE_SECONDS = 24 * 3600

#: The code that decides what the seeded store holds, beside this file.
_SEEDED_BY = ("db/schema.py", "db/lattice_api.py", "db/vertex.py", "db/edge.py",
              "services/workspace_service.py", "entities/grant.py")


def kept() -> Path:
    """Where the seeded store for this code is kept."""
    import mantle
    root = Path(mantle.__file__).parent
    h = hashlib.sha256(Path(__file__).read_bytes())
    for rel in _SEEDED_BY:
        h.update((root / rel).read_bytes())
    cache = Path.home() / ".cache" / "mantle-scale"
    cache.mkdir(parents=True, exist_ok=True)
    return cache / ("%s.db" % h.hexdigest()[:16])


def use() -> Path:
    """`kept()`, marked used now (its time touched), so no other run's prune takes it."""
    path = kept()
    if path.exists():
        os.utime(path)
    return path


def prune(cache: Path, mine: Path, now: float | None = None) -> list:
    """The stores in *cache* other than *mine* that no run has used for STALE_SECONDS, removed, with
    any copy left half-written as long; returns what went."""
    import time
    now = time.time() if now is None else now
    gone = []
    for old in list(cache.glob("*.db")) + list(cache.glob("*.part")):
        if old == mine or old == mine.with_suffix(".part"):
            continue
        try:
            if now - old.stat().st_mtime > STALE_SECONDS:
                old.unlink()
                gone.append(old)
        except FileNotFoundError:
            continue
    return gone


def seed(db) -> None:
    """Write the account into *db*: the collections, then the grants an owner holds on what it made."""
    with acting_as(USER, principal_type="user"):
        for i in range(COLLECTIONS):
            ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE,
                                name="Collection %05d" % i)
    db.artifacts.put_many([la._to_grant_doc(Grant(
        id=str(uuid.uuid4()), resource_id="made-" + uuid.uuid4().hex, grantee_type="user",
        grantee_id=USER, granted_by=USER, state=Grant.STATE_ACTIVE,
        **{f"can_{a}": True for a in ACTIONS})) for _ in range(GRANTS - COLLECTIONS)])


def keep(db, live: Path) -> None:
    """Copy the seeded store at *live* to `kept()`, whole, and prune the stores no run has used
    lately (`prune`)."""
    target = kept()
    db.artifacts.db.read().execute("PRAGMA wal_checkpoint(TRUNCATE)")
    part = target.with_suffix(".part")
    src, dst = sqlite3.connect(str(live)), sqlite3.connect(str(part))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    os.replace(part, target)
    prune(target.parent, target)


def collections(db) -> list:
    """The seeded collections, oldest first: the only collections in the store, in write order."""
    return [r[0] for r in db.artifacts.db.read().execute(
        "SELECT id FROM vertex WHERE ct = ? ORDER BY _seq", (WORKSPACE_CONTENT_TYPE,)).fetchall()]
