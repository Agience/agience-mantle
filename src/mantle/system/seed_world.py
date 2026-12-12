"""Seed a prod-shaped world on a test install, so a search is timed at prod's scale.

Prod's search narrows over thousands of collections spread across a few owners, each collection
keyed under its own key. A test install's accounts hold a handful, so a search there measures no
scale. This makes one: ``--owners`` owners, each with one workspace holding its share of
``--collections`` collections, the account given read on every collection, and in each collection
one artifact whose title carries ``--term``. A search for that term as the account opens and
narrows every collection, under the install's own keys, as a search on prod does.

Everything goes through the store's own write path (`collection_service.create_new_collection`,
`workspace_service.create_workspace_artifact`, `lattice_api.upsert_user_collection_grant`), each
step as the principal it belongs to, so keys, grants and index entries are the ones a person's
writes make. A run on a store that already holds the world makes only what is missing.

    python -m mantle.system.seed_world --account ACCOUNT_ID
    python -m mantle.system.seed_world --account ACCOUNT_ID --owners 20 --collections 4929
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time

logger = logging.getLogger("seed_world")

#: The owners' ids are ``<prefix>-NN``; the owners own nothing but the world.
OWNER_PREFIX = "world-owner"


def _share(total: int, owners: int, i: int) -> int:
    """Owner ``i``'s share of ``total`` collections, the remainder going to the first owners."""
    return total // owners + (1 if i < total % owners else 0)


def seed_world(db, account: str, *, owners: int = 20, collections: int = 4929,
               term: str = "worldseed") -> dict:
    """Make what is missing of the world and return the counts: ``owners``, ``collections`` (the
    world's, made or found), ``made`` (collections made by this run), ``grants`` and
    ``artifacts`` (made by this run)."""
    from mantle.db import lattice_api as la
    from mantle.entities.collection import COLLECTION_CONTENT_TYPE
    from mantle.services import collection_service as cs
    from mantle.services import workspace_service as ws
    from mantle.services.acting_principal import acting_as

    counts = {"owners": owners, "collections": 0, "made": 0, "grants": 0, "artifacts": 0}
    for i in range(owners):
        owner = "%s-%02d" % (OWNER_PREFIX, i + 1)
        with acting_as(owner, principal_type="user"):
            held = la.get_containers_for_user(db, owner, content_type=COLLECTION_CONTENT_TYPE)
            home = next((c for c in held if not getattr(c, "collection_id", None)), None)
            if home is None:
                home = ws.create_container(db, owner, content_type=COLLECTION_CONTENT_TYPE,
                                           name="World %02d" % (i + 1))
            found = [c for c in held if getattr(c, "collection_id", None) == home.id]
            made = []
            for n in range(len(found), _share(collections, owners, i)):
                made.append(cs.create_new_collection(
                    db, owner, "World %02d.%04d" % (i + 1, n + 1), "", container_id=home.id))
            for coll in found + made:
                old = coll not in made
                _, changed = la.upsert_user_collection_grant(
                    db, user_id=account, collection_id=coll.id, granted_by=owner)
                counts["grants"] += bool(changed)
                if old and cs.db_get_artifacts_by_collection_id(db, coll.id):
                    continue
                title = "%s %s" % (term, coll.name)
                ws.create_workspace_artifact(db, owner, coll.id, context=json.dumps({"title": title}),
                                             content=title, name=title)
                counts["artifacts"] += 1
            counts["collections"] += len(found) + len(made)
            counts["made"] += len(made)
    return counts


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")             # type: ignore[attr-defined]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--account", required=True, help="the account given read on every collection")
    ap.add_argument("--owners", type=int, default=20)
    ap.add_argument("--collections", type=int, default=4929)
    ap.add_argument("--term", default="worldseed", help="the word every artifact's title carries")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    from prism.trust.key_manager import init_encryption_key, init_nonce_secret
    init_encryption_key()
    init_nonce_secret()
    from mantle.services import peer_signing
    peer_signing.init()
    from mantle.services.authority_ledger import install_for_cli
    install_for_cli()
    from mantle.services.dependencies import get_store_db

    db = next(get_store_db())
    started = time.monotonic()
    counts = seed_world(db, args.account, owners=args.owners, collections=args.collections,
                        term=args.term)
    from mantle.services import content_crypto
    content_crypto.wait_minted()
    logger.info("seed_world: %s in %.0fs; search for %r as the account", counts,
                time.monotonic() - started, args.term)
    return 0


if __name__ == "__main__":
    sys.exit(main())
