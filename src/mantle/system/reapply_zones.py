"""Apply every live sharing zone again, as its maker: a release step for stores whose zones were
written before a zone's grants went through the one grant path, when a reader's zone, or an agent's
written with no permission slip, granted on objects made in its scope.

Each zone is applied again (`zones.reapply`): a grant it made on an object its maker does not
administer is revoked, one holding an action the zone no longer names is narrowed, and what the zone
owes and has not made is issued as its maker through the grant path. An owner's zone keeps what it
granted. A zone keeps no record of an agent that wrote it, so an agent's zone is judged by its
maker's standing alone.

Idempotent: a second run changes nothing.

    python -m mantle.system.reapply_zones
"""
from __future__ import annotations

import logging
import sys
import time

logger = logging.getLogger("reapply_zones")


def reapply_zones(db, by: str) -> dict:
    """Apply each live zone again; `{"zones", "made", "revoked"}`. `by` is recorded as the revoker."""
    from mantle.services import zones

    counts = {"zones": 0, "made": 0, "revoked": 0}
    for zone in zones.zones(db):
        made, revoked = zones.reapply(db, zone, by=by)
        counts["zones"] += 1
        counts["made"] += len(made)
        counts["revoked"] += len(revoked)
    return counts


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")             # type: ignore[attr-defined]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    from mantle.services.dependencies import get_store_db
    from mantle.services.peer_signing import get_system_principal_id
    from mantle.services.system_identity import system_acting_context

    t0 = time.perf_counter()
    with system_acting_context(scope="platform.reapply-zones"):
        counts = reapply_zones(next(get_store_db()), by=get_system_principal_id() or "system")
    print(f"sharing zones: {counts['zones']} applied again, {counts['revoked']} grants revoked, "
          f"{counts['made']} made, in {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
