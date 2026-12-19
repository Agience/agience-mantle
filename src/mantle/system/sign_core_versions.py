"""Sign each core record written before the core signed its versions, and link them into chains.

WHY. Each write on the core makes a version signed by its writer and naming its parent's digest
(`mantle.core.seal`, Pharos §24), and History and Trash read that chain. A record written before
carries no signature: a node's head, and each version the store folded into the chain from the
`versions` table it kept then (`mantle.core.store`). This signs a node's unsigned versions in the
order they were written, each naming the one before it, the oldest its node's first, and then its
unsigned head, naming the newest of them and carrying the node's archive state, all by the core's
custodian (`CUSTODIAN`): the records are what the core held, and the custodian vouches for them.
Nothing else changes: each keeps its content, its version id and its time.

A node whose head is already signed has its unsigned versions signed among themselves but not
linked to it (`detached`): a signed record is never re-signed. A node it signs has each kept
version held whole, so no delta is left against a record this changed.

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
    from mantle.core import history
    from mantle.core.seal import digest
    from mantle.core.store import Node

    store, seal = core.store, core.seal()
    counts = {"signed": 0, "versions": 0, "detached": 0, "kept": 0}
    after = ""
    while True:
        page = store.page(after=after, limit=BATCH)
        if not page:
            return counts
        after = page[-1].id
        for n in page:
            head = seal.open(n.root_id, n.id, n.sealed) if n.sealed else None
            old = store.unsigned_versions(n.id)
            if head is None or (head.get("sig") and not old):
                counts["kept"] += 1
                continue
            # Every kept version of the node is held whole from here, since a delta's base may be
            # one this signs; a version already signed keeps its record and its digest.
            unsigned = set(old)
            records = {v: history.record(store, seal, n, v)[1] for v, _ in store.versions(n.id)}
            writes, parent = [], None
            for version in old:
                record = seal.sign(n.id, records[version], by=CUSTODIAN, parent=parent)
                parent = digest(record)
                writes.append((version, record, parent))
            writes += [(v, r, digest(r)) for v, r in records.items() if v not in unsigned and r]
            counts["versions"] += len(old)
            if head.get("sig"):
                counts["detached"] += len(old)
                signed_head = None
            else:
                archived = store.archived_state(n.id)
                record = {k: v for k, v in head.items() if k != "archived"}
                if archived:
                    record["archived"] = archived
                signed_head = Node(n.id, n.root_id, n.content_type, n.created_at, n.updated_at,
                                   seal.seal(n.root_id, n.id,
                                             seal.sign(n.id, record, by=CUSTODIAN, parent=parent)),
                                   n.content_ref)
                counts["signed"] += 1
            if dry_run:
                continue
            with store.write():
                for version, record, d in writes:
                    store.rewrite_version(n.id, version, seal.seal(n.root_id, n.id, record), d)
                if signed_head is not None:
                    store.put_node(signed_head)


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
