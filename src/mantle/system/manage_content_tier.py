"""Give every artifact's bytes a content address, so the lattice stops being the store.

WHY. `content_ref` — `cas/<sha256 of the plaintext>` — is what the vertex column in `db/schema.py`
holds, what `db/vertex.py` reads to tell a re-describe from a new version, and what
`shard/content_tier.promote_local_content` drains to S3 on a node with a mirror. The whole tier
was built and correct; the artifact write path never set the ref, so the bytes went into the
document instead. Measured on 71/dev before the write path was wired: 0 of 709 vertices carried a
ref, and 7.2 MB of 7.9 MB of doc bytes — 92% of the lattice — was artifact content.

This pass addresses what is already stored. New writes are handled at the source
(`workspace_service._store_content_in_s3`), and `tests/test_content_never_lives_in_the_lattice.py`
is what keeps it that way.

It addresses the bytes and the row stops carrying them. `db/doc_boundary` is the pair that makes
that safe: `encrypt_artifact_content` keeps addressed content out of the document, and
`decrypt_artifact_content` hydrates it back from the ref on every read. Because both sit at the
persistence boundary, indexing, recall previews and `GET /artifacts/{id}` still read
`artifact.content` exactly as before and never learn where it lives — nothing downstream changed.

Measured after this ran: a 9,800-character body leaves a 981-byte vertex row.

    python -m mantle.system.manage_content_tier --dry-run
    python -m mantle.system.manage_content_tier
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Optional

logger = logging.getLogger("manage_content_tier")


def _ref_for(artifact, *, owner_id: str, collection_id: Optional[str]) -> Optional[str]:
    """Write one artifact's bytes into the CAS and return the address, or None.

    Content-addressed, so this is idempotent: an artifact already in the tier dedups to the same
    address and writes nothing (`FileContentCache.put` returns False on a verified hit).
    """
    from mantle.services.content_service import put_bytes_encrypted

    body = artifact.content or ""
    if not body.strip():
        return None
    try:
        ctx = json.loads(artifact.context or "{}")
        if not isinstance(ctx, dict):
            ctx = {}
    except (TypeError, ValueError):
        ctx = {}
    content_type = ctx.get("content_type") or artifact.content_type or "text/plain"
    content_key = "artifacts/%s.content" % artifact.id
    return put_bytes_encrypted(
        content_key, body.encode("utf-8"), content_type, owner_id,
        collection_id=collection_id, cas=True,
    )


def address_stored(db, *, as_principal: Optional[str] = None, dry_run: bool = False) -> dict:
    """Give every stored artifact that holds content with no content address its address, and
    return the counts. Each is read and written as its maker (`created_by`), whose grant is what
    opens its content key, unless `as_principal` names the one caller for all; the platform reads
    no one's content. Its writes are paced (`Pace`, `MANTLE_JOB_RATE`), as every release job's are.
    An artifact its reader cannot open is counted `denied` and left as it is."""
    import contextlib

    from mantle.db import backend as store
    from mantle.services.acting_principal import acting_as
    from mantle.services.workspace_service import _record_content_address
    from mantle.system.pace import Pace

    # The handle's own enumerator, `db.artifacts.list_artifacts`, because the module-level API is
    # scoped (by collection, by content type) and this pass is not.
    todo = [doc for doc in db.artifacts.list_artifacts() if isinstance(doc, dict)
            and (doc.get("content") or "").strip() and not doc.get("content_ref")]
    logger.info("%d artifact(s) hold content with no content address", len(todo))
    counts = {"todo": len(todo), "addressed": 0, "skipped": 0, "denied": 0, "failed": 0}
    if dry_run:
        for d in todo[:8]:
            logger.info("  would address %s (%d chars)",
                        str(d.get("id"))[:8], len(d.get("content") or ""))
        return counts

    with Pace.from_env("content_tier").writes(db):
        for i, doc in enumerate(todo, 1):
            owner = as_principal or str(doc.get("created_by") or "")
            if not owner:
                counts["skipped"] += 1            # no maker, no envelope (put_bytes_encrypted)
                continue
            as_owner = (contextlib.nullcontext() if as_principal
                        else acting_as(owner, principal_type="user"))
            with as_owner:
                # The read decrypts the content, so it is refused for a reader its grants do
                # not reach: counted, and the rest of the corpus is still addressed.
                try:
                    artifact = store.get_artifact(db, str(doc.get("id")))
                except Exception as exc:
                    counts["denied"] += 1
                    logger.info("  cannot read %s (%s): left as it is",
                                str(doc.get("id"))[:8], type(exc).__name__)
                    continue
                if artifact is None:
                    counts["skipped"] += 1
                    continue
                try:
                    ref = _ref_for(artifact, owner_id=artifact.created_by or owner,
                                   collection_id=artifact.collection_id or None)
                except Exception:
                    logger.warning("could not address %s", artifact.id, exc_info=True)
                    counts["failed"] += 1
                    continue
                if not ref:
                    counts["skipped"] += 1
                    continue
                artifact.content_ref = ref
                artifact.context = _record_content_address(
                    artifact.context, "artifacts/%s.content" % artifact.id, ref)
                # A write that raises stops the run: the next run takes up what is left.
                store.update_artifact(db, artifact)
                counts["addressed"] += 1
            if i % 25 == 0:
                logger.info("  %d/%d %s", i, len(todo), counts)
    logger.info("content tier: %s", counts)
    return counts


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")             # type: ignore[attr-defined]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--as-principal", default=None, metavar="ID",
                    help="run as this principal for every artifact; by default each is read "
                         "and written as its maker, whose grant opens its content key.")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    from prism.trust.key_manager import init_encryption_key, init_nonce_secret
    init_encryption_key()
    init_nonce_secret()
    from mantle.services import peer_signing
    peer_signing.init()

    from mantle.services.dependencies import get_store_db
    from mantle.services.system_identity import system_acting_context

    db = next(get_store_db())
    with system_acting_context(scope="platform.content-tier"):
        counts = address_stored(db, as_principal=args.as_principal, dry_run=args.dry_run)
    return 0 if not counts["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
