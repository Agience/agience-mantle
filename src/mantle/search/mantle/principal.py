"""Cell-key principal resolution — the master-key root for MANTLE cells.

A MANTLE cell's master key roots at the collection's **origin root** (the
immutable top of its creation chain), NOT at provenance (``created_by``) or the
mutable grant set. Index and query both resolve the principal the same way, so
they derive the same key for the same collection. There is no "owner" — access
is by grant, not ownership.

See :func:`db.get_origin_root` and
``.dev/features/anchors-and-anchorsets.md`` §5.
"""

from __future__ import annotations

import logging

from mantle.db import backend as db_store

logger = logging.getLogger(__name__)


class CellPrincipalUnresolved(RuntimeError):
    """The collection's origin root could not be walked, so its principal is unknown.

    Distinct from "the collection has no ancestors" — that case legitimately
    resolves to the collection itself. This means the lookup failed and the
    principal that owns the cells is unknown. See :func:`resolve_cell_principal`.
    """


def resolve_cell_principal(db, collection_id: str) -> str:
    """The encrypted-search principal for ``collection_id`` — its origin root.

    Stable and single-valued for the collection's whole sub-tree, so a cell
    encrypted at index time is decryptable at query time under the same key.
    Returns ``""`` for an empty input (callers skip empty principals).

    Raises rather than substituting ``collection_id`` when the origin root
    cannot be resolved: index time and query time each call this
    independently, and a substitution at only one of those calls would derive
    a different master key than the one the collection's cells were actually
    written under — the cells would exist, the search would find nothing, and
    every metric would read healthy. A caller that cannot resolve the
    principal must fail or skip, never guess.
    """
    if not collection_id:
        return ""
    try:
        root = db_store.get_origin_root(db, collection_id)
    except Exception as exc:
        logger.error(
            "cell principal unresolved for collection %s: %s", collection_id, exc,
        )
        raise CellPrincipalUnresolved(
            f"could not resolve the origin root of collection {collection_id!r}; "
            f"refusing to substitute the collection id, which would derive a "
            f"different master key than the one its cells were written under: {exc}"
        ) from exc
    # No ancestors is a REAL answer: the collection is its own origin root.
    return root or collection_id


def resolve_cell_principals(db, collection_ids) -> dict:
    """`resolve_cell_principal` for many collections: `{collection_id: principal}`, every origin
    chain walked a level at a time in batched reads (`get_origin_roots_many`). When the batched
    walk fails each collection is resolved on its own, so one that cannot be is left out, as the
    single read leaves it out by raising."""
    ids = [str(c) for c in dict.fromkeys(collection_ids) if c]
    many = getattr(db_store, "get_origin_roots_many", None)
    if many is not None:
        try:
            roots = many(db, ids)
            return {c: (roots.get(c) or c) for c in ids}
        except Exception:  # noqa: BLE001 — read them one at a time, with that read's rules
            logger.debug("batched origin walk failed; resolving cell principals one at a time",
                         exc_info=True)
    out = {}
    for c in ids:
        try:
            out[c] = resolve_cell_principal(db, c)
        except CellPrincipalUnresolved:
            continue
    return out
