"""Narrow every open link to Read: a release step for stores written before links were masked.

A link (a `contains` edge that is not the creation edge) conducts through the light cone by its
mask. A link written with no mask conducted every action, so whoever reached the container
gained Update, Delete and the rest on the linked artifact. Links are now written with their
writer's own actions (`dependencies.link_mask`); a link already in the store keeps no record of
who wrote it, so this narrows each open one to Read, the least any link shared.

Each link is rewritten through the store's own edge path (`lattice_api.add_artifact_to_collection`),
so the reach generation moves, held light cones are walked again, the change replicates as any
edge change does, and under threshold custody Origin co-signs it. Creation edges, typed links and
links that already carry a mask are left as they are. Idempotent: a second run finds nothing.

    python -m mantle.system.narrow_open_links --dry-run
    python -m mantle.system.narrow_open_links
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

logger = logging.getLogger("narrow_open_links")

#: What an open link is narrowed to.
NARROWED = ["read"]


def open_links(db) -> list:
    """`(src, dst, order_key)` of every link in the store that carries no mask."""
    return [tuple(r) for r in db.artifacts.db.read().execute(
        "SELECT src, dst, order_key FROM edge WHERE label = 'contains' "
        "AND COALESCE(is_origin, 0) = 0 AND propagate IS NULL ORDER BY src, dst").fetchall()]


def narrow_open_links(db, *, dry_run: bool = False) -> dict:
    from mantle.db import lattice_api as la

    found = open_links(db)
    counts = {"found": len(found), "narrowed": 0, "refused": 0}
    if dry_run:
        return counts
    for src, dst, order_key in found:
        try:
            ok = la.add_artifact_to_collection(db, src, dst, order_key, origin=False,
                                               propagate=list(NARROWED))
        except Exception:  # noqa: BLE001 — refused (by Origin or a type rule): left, and counted
            logger.warning("link %s -> %s was not narrowed", src, dst, exc_info=True)
            ok = False
        counts["narrowed" if ok else "refused"] += 1
    return counts


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")             # type: ignore[attr-defined]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    from mantle.services.dependencies import get_store_db

    t0 = time.perf_counter()
    counts = narrow_open_links(next(get_store_db()), dry_run=args.dry_run)
    print(f"open links: {counts['found']} found, {counts['narrowed']} narrowed to read, "
          f"{counts['refused']} refused, in {time.perf_counter() - t0:.1f} s")
    return 0 if not counts["refused"] else 1


if __name__ == "__main__":
    sys.exit(main())
