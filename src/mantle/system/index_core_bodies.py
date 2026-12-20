"""Index the words of each text body the core already holds, so every word of it finds its node.

WHY. The core's search indexes a node's text body beside its title, description and tags
(`mantle.core.search`), at each create and write. A node written before that has only its fields
indexed. This reads each node's current record and indexes it again with its body, under the
custodian's search key, exactly as a write would. Nothing else changes: no record, version or
time is written.

A node whose body is not text (`search.body_text`), or that holds its body by reference, keeps
its postings as they are (`kept`). Idempotent: a node indexed again gets the same postings.
No reverse: a search that does not read the content field ignores its postings.

    python -m mantle.system.index_core_bodies --dry-run
    python -m mantle.system.index_core_bodies
"""
from __future__ import annotations

import argparse
import logging
import sys

logger = logging.getLogger("index_core_bodies")

BATCH = 500


def index_core_bodies(core, *, dry_run: bool = False) -> dict:
    from mantle.core.search import body_text, search_key
    from mantle.core.seal import principal_only

    if principal_only():
        # Under principal custody each person's words are indexed under their own key, which
        # this pass, run with no one here, does not hold: a person's write indexes them.
        raise SystemExit("index_core_bodies: not under MANTLE_MASTER_KEY_CUSTODY=principal")
    store, seal = core.store, core.seal()
    key = search_key(core.secret())
    counts = {"indexed": 0, "kept": 0, "words": 0}
    after = ""
    while True:
        page = store.page(after=after, limit=BATCH)
        if not page:
            return counts
        after = page[-1].id
        todo = []
        for n in page:
            head = seal.open(n.root_id, n.id, n.sealed) if n.sealed else None
            body = body_text(n.content_type, (head or {}).get("content"))
            if not body:
                counts["kept"] += 1
                continue
            todo.append((n.id, head.get("context") or {}, body))
            counts["indexed"] += 1
            counts["words"] += len(body.split())
        if dry_run or not todo:
            continue
        with store.write():
            for nid, context, body in todo:
                core.index.put(key, nid, context, body)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")             # type: ignore[attr-defined]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    from mantle.core.router import open_core

    core = open_core()
    if core is None:
        logger.info("index_core_bodies: this node has no core; nothing to index")
        return 0
    counts = index_core_bodies(core, dry_run=args.dry_run)
    logger.info("%s: %s", "would index" if args.dry_run else "core bodies", counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
