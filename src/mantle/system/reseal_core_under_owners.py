"""Reseal each core row under its root owner's own key, and sign each version chain again under
its writers' own keys.

WHY. The core seals a root under its owner's master key, and a writer signs with a key derived
from their own, where the node holds a custody of that person (`mantle.core.seal`), so a row
copied to another node holding the same person opens and verifies there. Rows written before that
are sealed and signed under the node's `core.key`, which no other node holds.

For each node, oldest version first: its root's owner is recorded (from the root's own record,
`created_by`) where it is not, and the owner's key made in the node's custody where it holds none.
Every kept version is opened, signed again by its writer where the node holds the writer's key,
else by the root's owner, naming the version before it, and held whole, sealed under the owner's
key; then the head, naming the newest of them; then each stream segment. Content, version ids and
times are unchanged. A node already sealed under its owner's key with every version so signed is
left as it is (`kept`), so a second run changes nothing. A root with no recorded or readable
owner is left under `core.key` (`ownerless`).

Files and vector cells stay sealed under `core.key`: they open on this node as before, and a
later pass moves them.

    python -m mantle.system.reseal_core_under_owners --dry-run
    python -m mantle.system.reseal_core_under_owners
"""
from __future__ import annotations

import argparse
import logging
import sys

logger = logging.getLogger("reseal_core_under_owners")

BATCH = 500


def _owner(core, root_id: str):
    store = core.store
    owner = store.owner_of(root_id)
    if owner:
        return owner
    root = store.node(root_id)
    if root is None or not root.sealed:
        return None
    try:
        owner = core.seal().open(root.root_id, root.id, root.sealed).get("created_by")
    except Exception:  # a root that does not open: left as it is
        return None
    return owner if isinstance(owner, str) and owner and owner != "core" else None


def _done(seal, head, records) -> bool:
    from mantle.core.seal import KEYED
    return seal.by_person(head) and all(r.get(KEYED) == "person" for r in records)


def reseal_core_under_owners(core, *, dry_run: bool = False) -> dict:
    from mantle.core import history
    from mantle.core.seal import digest
    from mantle.core.store import Node

    if core.keyring is None:
        raise SystemExit("this node holds no custody of people's keys: nothing to reseal under")
    store = core.store
    counts = {"resealed": 0, "versions": 0, "segments": 0, "kept": 0, "ownerless": 0}
    owners: dict = {}
    after = ""
    while True:
        page = store.page(after=after, limit=BATCH)
        if not page:
            return counts
        after = page[-1].id
        for n in page:
            if not n.sealed:
                continue
            if n.root_id not in owners:
                owners[n.root_id] = _owner(core, n.root_id)
            owner = owners[n.root_id]
            if owner is None:
                counts["ownerless"] += 1
                continue
            if not dry_run:
                with store.write():
                    store.set_owner(n.root_id, owner)
                core.own_key(owner)
            seal = core.seal()
            head = seal.open(n.root_id, n.id, n.sealed)
            versions = [v for v, _ in reversed(store.versions(n.id))]      # oldest first
            records = {v: history.record(store, seal, n, v)[1] for v in versions}
            if _done(seal, n.sealed, [head, *records.values()]):
                counts["kept"] += 1
                continue
            counts["resealed"] += 1
            counts["versions"] += len(versions)
            segments = store.segments(n.id)
            counts["segments"] += len(segments)
            if dry_run:
                continue

            def writer(record):
                by = record.get("signed_by")
                return by if by and seal.master(by) is not None else owner

            writes, parent = [], None
            for v in versions:
                record = records[v]
                if not record:
                    continue
                signed = seal.sign(n.id, record, by=writer(record), parent=parent)
                parent = digest(signed)
                writes.append((v, seal.seal(n.root_id, n.id, signed), parent))
            signed_head = seal.sign(n.id, head, by=writer(head), parent=parent)
            new_head = Node(n.id, n.root_id, n.content_type, n.created_at, n.updated_at,
                            seal.seal(n.root_id, n.id, signed_head), n.content_ref)
            resealed = [(q, seal.seal_segment(n.root_id, n.id, q,
                                              seal.open_segment(n.root_id, n.id, q, b)))
                        for q, _, b in segments]
            with store.write():
                for v, blob, d in writes:
                    store.rewrite_version(n.id, v, blob, d)
                store.put_node(new_head)
                for q, blob in resealed:
                    store.rewrite_segment(n.id, q, blob)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")             # type: ignore[attr-defined]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    from mantle.core.router import open_core
    from mantle.search.mantle.wiring import _build_oracle

    if _build_oracle() is None:
        logger.error("reseal_core_under_owners: no oracle on this node, so no custody of keys")
        return 1
    core = open_core()
    if core is None:
        logger.info("reseal_core_under_owners: this node has no core; nothing to reseal")
        return 0
    counts = reseal_core_under_owners(core, dry_run=args.dry_run)
    logger.info("%s: %s", "would reseal" if args.dry_run else "core resealed", counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
