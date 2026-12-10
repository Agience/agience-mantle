"""`PUT /operator-definitions/{server}`: the host that serves the personas publishes their tools'
operator definitions. `GET /operator-definitions` lists them for it.

The definitions are stored system-owned, with no grant or edge (`services/operator_definitions.py`),
as type definitions are (`type_definitions_router`). A service's route, not the platform admin's.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from mantle.api.errors import ERROR_DESCRIPTIONS
from mantle.api.unknown_fields import CountsUnknownFields
from mantle.db.store import Database
from mantle.services import operator_definitions
from mantle.services.acting_principal import SystemPrincipalUnavailable
from mantle.services.dependencies import AuthContext, get_auth, get_store_db, offload_sync

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Operators"])

#: The services that publish operator definitions: the host that serves the personas, under
#: either name it signs as.
OPERATOR_PUBLISHERS = {"crystal", "chorus"}


class OperatorsPublishRequest(CountsUnknownFields):
    """Every operator definition one server's personas declare."""
    operators: List[Dict[str, Any]] = Field(default_factory=list)


class OperatorsPublishResponse(BaseModel):
    server: str
    stored: int
    unchanged: int
    archived: int
    refused: Dict[str, str] = Field(default_factory=dict)


class OperatorDefinitionsResponse(BaseModel):
    operators: List[Dict[str, Any]]


def _publisher(auth: AuthContext) -> None:
    if auth.principal_type != "service" or auth.authority not in OPERATOR_PUBLISHERS:
        raise HTTPException(status_code=403, detail="Only the persona host publishes operator "
                            "definitions")


def _publish(store_db: Database, server: str, definitions: List[dict]) -> dict:
    from mantle.services.system_identity import system_acting_context
    with system_acting_context(scope="platform.operator-definitions"):
        return operator_definitions.publish(store_db, server, definitions)


@router.put(
    "/operator-definitions/{server}",
    responses={c: {"description": ERROR_DESCRIPTIONS[c]} for c in (401, 403, 500, 503)},
    response_model=OperatorsPublishResponse,
    summary="Publish a server's operator definitions",
    description=(
        "Store every operator definition `server`'s personas declare as a system-owned artifact, "
        "with no grant or edge, replacing what it published before; one it no longer sends is "
        "archived. The persona host only."
    ),
)
async def publish_operator_definitions(
    server: str,
    body: OperatorsPublishRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
) -> OperatorsPublishResponse:
    _publisher(auth)
    try:
        result = await offload_sync(_publish, store_db, server, body.operators)
    except SystemPrincipalUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception:
        logger.error("operator definitions publish failed for %s", server, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to publish the operator definitions")
    return OperatorsPublishResponse(server=server, **result)


@router.get(
    "/operator-definitions",
    responses={c: {"description": ERROR_DESCRIPTIONS[c]} for c in (401, 403)},
    response_model=OperatorDefinitionsResponse,
    summary="List the published operator definitions",
    description="Every stored operator definition, or only `server`'s. The persona host only.",
)
async def list_operator_definitions(
    server: Optional[str] = None,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
) -> OperatorDefinitionsResponse:
    _publisher(auth)
    found = await offload_sync(operator_definitions.definitions, store_db, server)
    return OperatorDefinitionsResponse(operators=found)
