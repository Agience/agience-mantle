"""Sign each core node whose record was written before the core signed its versions.

WHY. Each write on the core makes a version signed by its writer and naming its parent's digest
(`mantle.core.seal`, Pharos §24). A record written before that carries no signature, so its node
has no version to verify and its next write would start the chain afresh. This signs each such
record where it is, as its node's first version (no parent), by the core's custodian
(`CUSTODIAN`): the record is what the core held, and the custodian is who vouches for it. Nothing
else changes: the node keeps its content, its times and its History.

Idempotent: a signed record is left as it is. No reverse: a reader that does not know the
signature fields ignores them.

    python -m mantle.system.sign_core_versions --dry-run
    python -m mantle.system.sign_core_versions
"""
from __future__ import annotations

import argparse
import logging
import sys

logger = logging.getLogger("sign_core_versions")

#: Who signs a record the core held before it signed its versions.
CUSTODIAN = "core"
BATCH = 500


def sign_core_versions(core, *, dry_run: bool = False) -> dict:
    from mantle.core.seal import Seal
    from mantle.core.store import Node

    store, seal = core.store, Seal(core.secret)
    counts = {"signed": 0, "kept": 0}
    after = ""
    while True:
        page = store.page(after=after, limit=BATCH)
        if not page:
            return counts
        after = page[-1].id
        todo = []
        for n in page:
            record = seal.open(n.root_id, n.id, n.sealed) if n.sealed else None
            if record is None or record.get("sig"):
                counts["kept"] += 1
                continue
            counts["signed"] += 1
            todo.append(Node(n.id, n.root_id, n.content_type, n.created_at, n.updated_at,
                             seal.seal(n.root_id, n.id,
                                       seal.sign(n.id, record, by=CUSTODIAN, parent=None)),
                             n.content_ref))
        if todo and not dry_run:
            with store.write():
                for n in todo:
                    store.put_node(n)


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
        logger.info("sign_core_versions: this node has no core; nothing to sign")
        return 0
    counts = sign_core_versions(core, dry_run=args.dry_run)
    logger.info("%s: %s", "would sign" if args.dry_run else "core versions", counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
