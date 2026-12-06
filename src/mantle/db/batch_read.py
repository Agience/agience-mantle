"""Read many artifacts at once: the one batch reader.

`read_many` loads a set of artifacts in at most two store reads and opens their bodies inside one
``one_read()`` scope. The `/artifacts/visible` page (`artifacts_router._hydrate_batch`) and
recall hydration (`router_accessor._hydrate`) both read through it, so neither reads or decrypts an
artifact one at a time.

It lives in `mantle.db`, below both the routers and the search package, so either can import it
without an import cycle.
"""
from __future__ import annotations

import logging
from typing import Dict, Iterable, List

from mantle.db.constants import STATE_ARCHIVED, STATE_LIVE

logger = logging.getLogger(__name__)


def without_body(doc: dict) -> None:
    """The doc with its sealed fields opened for this reader and no body read: an addressed body
    stays at its address, and an inline encrypted one is dropped with its flag kept, so a write-back
    cannot encrypt it twice."""
    from mantle.db.doc_boundary import unseal_artifact_fields
    unseal_artifact_fields(doc)
    if doc.get("content_encrypted"):
        doc["content"] = None
    elif doc.get("content_ref"):
        doc["content"] = ""


def _rows_at(db, ids: List[str]) -> Dict[str, dict]:
    """``{id: row}`` for the ids that have a row, whatever its state: one keyed read
    (``backend.get_raw_artifacts``). A store that cannot answer the batched read is read id by id,
    so a store without it still answers."""
    from mantle.db.backend import get_raw_artifact, get_raw_artifacts

    if not ids:
        return {}
    try:
        return get_raw_artifacts(db, ids) or {}
    except Exception:  # noqa: BLE001 — store reads raise broadly
        logger.warning("read_many: keyed read failed for %d ids; reading each", len(ids),
                       exc_info=True)
    out: Dict[str, dict] = {}
    for aid in ids:
        try:
            doc = get_raw_artifact(db, aid)
        except Exception:  # noqa: BLE001
            doc = None
        if doc:
            out[aid] = doc
    return out


def _newest_live(db, ids: List[str]) -> Dict[str, dict]:
    """``{root_id: newest live version}``: one lineage read (``backend.find_newest_by_roots``)."""
    from mantle.db.backend import find_newest_by_roots

    if not ids:
        return {}
    try:
        return find_newest_by_roots(db, ids) or {}
    except Exception:  # noqa: BLE001
        logger.warning("read_many: lineage read failed for %d ids", len(ids), exc_info=True)
        return {}


def _newest_archived(db, ids: List[str]) -> Dict[str, dict]:
    """``{root_id: newest archived version}``: one lineage read (``versions_of_many``)."""
    from mantle.db.constants import state_of

    try:
        lineages = db.artifacts.versions_of_many(ids) or {}
    except Exception:  # noqa: BLE001
        logger.warning("read_many: lineage read failed for %d ids", len(ids), exc_info=True)
        return {}
    out: Dict[str, dict] = {}
    for aid in ids:
        rows = [v for v in lineages.get(aid) or [] if state_of(v) == STATE_ARCHIVED]
        if rows:
            out[aid] = rows[-1]                    # proper-time order: last = newest
    return out


def _resolve(db, ids: List[str], resolve: str) -> Dict[str, dict]:
    """The version each id names under `resolve`, in at most two reads."""
    if resolve == "id":
        found = _rows_at(db, ids)
        docs = {aid: d for aid, d in found.items() if d and d.get("state") != STATE_ARCHIVED}
        docs.update(_newest_live(db, [aid for aid in ids if aid not in docs]))
        return docs
    if resolve == STATE_LIVE:
        docs = _newest_live(db, ids)
    elif resolve == STATE_ARCHIVED:
        docs = _newest_archived(db, ids)
    else:
        raise ValueError("resolve must be 'id', %r or %r, not %r"
                         % (STATE_LIVE, STATE_ARCHIVED, resolve))
    docs.update(_rows_at(db, [aid for aid in ids if aid not in docs]))
    return docs


def read_many(db, artifact_ids: Iterable[str], *, bodies: bool = True,
              resolve: str = "id") -> Dict[str, dict]:
    """``{id: doc}`` for the ids that resolve, with each body opened for this reader.

    At most two reads for the whole set, whatever its size; a duplicated id is read once.
    `resolve` says which version an id names:

    - ``"id"``: the row at the id unless it is archived, else the newest live version of the
      lineage the id roots. The keyed read (``backend.get_raw_artifacts``) for every id, then the
      lineage read (``backend.find_newest_by_roots``) for the ids it did not answer. A page of
      artifacts by id reads this way.
    - ``"live"``: the newest live version of the lineage the id roots, else the row at the id. The
      lineage read for every id, then the keyed read for the ids it did not answer. Recall reads
      its live segment this way, since both index arms key a hit by its root.
    - ``"archived"``: the newest archived version of the lineage the id roots, else the row at the
      id. The lineage read (``versions_of_many``), then the keyed read. Recall reads its archived
      segment this way.

    The bodies are opened inside one ``one_read()`` scope, so the caller's grants are read
    once for the set rather than twice per artifact (the sealed fields and the body each ask the
    oracle for a key). Every key is still checked against those grants. Decryption is non-strict:
    a body this reader cannot open is dropped from its doc, never left as ciphertext, and the rest
    of the set still answers. `bodies=False` reads no body: each doc comes back as `without_body`
    leaves it.

    The docs are the stored rows, opened and otherwise unchanged. Ids absent from the result did
    not resolve; each caller decides what an absent id means.
    """
    ids = list(dict.fromkeys(str(a) for a in (artifact_ids or ()) if a))
    if not ids:
        return {}

    from mantle.db.backend import _decrypt_artifact_content as _decrypt_doc
    from mantle.search.mantle.request_scope import one_read

    docs = _resolve(db, ids, resolve)
    out: Dict[str, dict] = {}
    with one_read():
        for aid in ids:
            doc = docs.get(aid)
            if doc:
                _decrypt_doc(doc, strict=False) if bodies else without_body(doc)
                out[aid] = doc
    return out
