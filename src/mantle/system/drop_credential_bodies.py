"""Drop the stored body of every credential: a release step for stores written before a credential's
secret was kept only sealed to the personas that use it.

A credential written earlier holds its secret twice: sealed to its personas (`persona_sealed`) and as
its body, encrypted in the row or addressed in the content store. Reads return no credential body
(`db.doc_boundary.is_credential`), and this pass removes the bytes: each version of each credential,
live or archived, is rewritten in place with no body and no content address in its context, and its
content-store blobs are dropped unless another row names the same bytes. A credential with no sealed copy is counted, since its secret is
then gone and its owner enters it again.

Idempotent: a second run finds nothing.

    python -m mantle.system.drop_credential_bodies --dry-run
    python -m mantle.system.drop_credential_bodies
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time

logger = logging.getLogger("drop_credential_bodies")


def credential_ids(db) -> list:
    """Every credential version in the store, live or archived."""
    from mantle.services.bootstrap_types import CREDENTIAL_CONTENT_TYPE
    return [str(r[0]) for r in db.artifacts.db.read().execute(
        "SELECT id FROM vertex WHERE ct = ? ORDER BY id", (CREDENTIAL_CONTENT_TYPE,)).fetchall()]


#: Where a credential's body was addressed in the content store, in its context.
ADDRESS_KEYS = ("content_key", "content_cas_ref")


def drop_credential_bodies(db, *, dry_run: bool = False) -> dict:
    from mantle.services.storage_room import undo_blob

    counts = {"found": 0, "dropped": 0, "unsealed": 0}
    for artifact_id in credential_ids(db):
        raw = db.artifacts.get_artifact(artifact_id) or {}
        ctx = raw.get("context")
        ctx = json.loads(ctx) if isinstance(ctx, str) and ctx else ctx
        ctx = ctx if isinstance(ctx, dict) else {}
        refs = {raw.get("content_ref"), ctx.get("content_cas_ref")} - {None, ""}
        if not (raw.get("content") or refs or any(k in ctx for k in ADDRESS_KEYS)):
            continue
        counts["found"] += 1
        if not raw.get("persona_sealed"):
            counts["unsealed"] += 1
        if dry_run:
            continue
        for k in ADDRESS_KEYS:
            ctx.pop(k, None)
        raw.update(content="", content_ref=None, content_encrypted=False,
                   context=json.dumps(ctx) if isinstance(raw.get("context"), str) else ctx)
        db.artifacts.put_artifact(raw, snapshot=False)
        for ref in refs:
            undo_blob(db, ref)
        counts["dropped"] += 1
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
    counts = drop_credential_bodies(next(get_store_db()), dry_run=args.dry_run)
    print(f"credential bodies: {counts['found']} found, {counts['dropped']} dropped, "
          f"{counts['unsealed']} with no sealed copy, in {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
