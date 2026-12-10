"""The persona tools' operator definitions, as the host that serves the personas publishes them.

Each persona declares its tools as operator definitions (`id` `op.*`, the tool it runs, its inputs).
The host sends every one it serves to `PUT /operator-definitions/{server}`, and each is stored here
as a system-owned `application/vnd.agience.operator-definition+json` artifact: no collection, no
grant and no edge, as a type definition is stored (`type_offers.publish`). A definition is the
platform's description of a tool, not something a person reaches, so it changes no one's reach and
the authority ledger never sees it. It persists in this store, so a restart serves every
definition before the host publishes again. `GET /operator-definitions` lists them.

The operators a person invokes are the platform's own operators (`platform_operators`), granted
one by one; this registry only describes the tools.
"""
from __future__ import annotations

import json
import logging
import uuid
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

OPERATOR_DEFINITION_CONTENT_TYPE = "application/vnd.agience.operator-definition+json"


def _system_principal_id() -> Optional[str]:
    try:
        from mantle.services.peer_signing import get_system_principal_id
        return get_system_principal_id()
    except Exception:  # noqa: BLE001 — no namespace: no system principal
        return None


def _context(art: Any) -> dict:
    raw = getattr(art, "context", None)
    if isinstance(raw, dict):
        return raw
    try:
        ctx = json.loads(raw or "")
    except (TypeError, ValueError):
        return {}
    return ctx if isinstance(ctx, dict) else {}


def _stored(db: Any, system_id: str) -> List[Tuple[Any, dict]]:
    from mantle.db import backend as db_store
    return [(art, _context(art)) for art in db_store.list_live_artifacts_by_context_content_type(
        db, OPERATOR_DEFINITION_CONTENT_TYPE, created_by=system_id)]


def _problem(definition: Any) -> Optional[str]:
    if not isinstance(definition, dict):
        return "not an object"
    if not str(definition.get("id") or "").startswith("op."):
        return "its id does not start with 'op.'"
    return None


def publish(db: Any, server: str, definitions: List[dict]) -> Dict[str, Any]:
    """Store ``server``'s definitions, replacing what it published before: an unchanged one is
    left alone, and one it no longer sends is archived. Returns ``{"stored", "unchanged",
    "archived", "refused"}``; ``refused`` maps each refused definition's id (or position) to why."""
    from mantle.db import backend as db_store
    from mantle.entities.artifact import Artifact

    system_id = _system_principal_id()
    if not system_id:
        from mantle.services.acting_principal import SystemPrincipalUnavailable
        raise SystemPrincipalUnavailable("system principal unavailable: cannot own operator "
                                         "definitions")
    wanted: Dict[str, dict] = {}
    refused: Dict[str, str] = {}
    for n, definition in enumerate(definitions or []):
        why = _problem(definition)
        if why:
            key = str(definition.get("id")) if isinstance(definition, dict) else ""
            refused[key or f"#{n}"] = why
            continue
        wanted[str(definition["id"])] = definition

    stored: Dict[Tuple[str, str], Tuple[Any, dict]] = {}
    for art, ctx in _stored(db, system_id):
        op = str((ctx.get("definition") or {}).get("id") or "")
        if op:
            stored[(str(ctx.get("source") or ""), op)] = (art, ctx)

    counts = {"stored": 0, "unchanged": 0, "archived": 0}
    for op, definition in wanted.items():
        ctx = {"content_type": OPERATOR_DEFINITION_CONTENT_TYPE, "definition": definition,
               "source": server}
        existing = stored.get((server, op))
        if existing is not None:
            art, old = existing
            if old.get("definition") == definition:
                counts["unchanged"] += 1
                continue
            art.context = json.dumps(ctx)
            art.modified_by = system_id
            db_store.update_artifact(db, art)
        else:
            db_store.create_artifact(db, Artifact(
                id=str(uuid.uuid4()), collection_id="", state="live",
                created_by=system_id, modified_by=system_id, context=json.dumps(ctx),
                content_type=OPERATOR_DEFINITION_CONTENT_TYPE, name=op))
        counts["stored"] += 1

    for (source, op), (art, _ctx) in stored.items():
        if source == server and op not in wanted:
            art.state = "archived"
            art.modified_by = system_id
            db_store.update_artifact(db, art)
            counts["archived"] += 1

    logger.info("operator definitions: %s published %d, unchanged %d, archived %d, refused %d",
                server, counts["stored"], counts["unchanged"], counts["archived"], len(refused))
    return {**counts, "refused": refused}


def definitions(db: Any, server: Optional[str] = None) -> List[dict]:
    """Every stored definition, or only ``server``'s, each as it was published."""
    system_id = _system_principal_id()
    if not system_id:
        return []
    out = []
    for _art, ctx in _stored(db, system_id):
        if server is not None and str(ctx.get("source") or "") != server:
            continue
        if isinstance(ctx.get("definition"), dict):
            out.append(ctx["definition"])
    return sorted(out, key=lambda d: str(d.get("id")))
