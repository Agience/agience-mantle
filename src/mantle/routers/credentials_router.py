"""What the caller's credential is.

``GET /credentials/self`` answers who an artifact token (`services.artifact_tokens`) speaks for:
the person, the agent acting (none for the person's own key), the ids it reaches, what it may do
there, when it ends and the Key artifact that holds it. Origin's token exchange reads it to verify an agent's key as the actor
token; an agent reads it to know its own bounds. Any other credential is 404: it is not an
artifact's token, and its bounds are read where it was issued.

``GET /credentials/whoami`` (MCP ``whoami``) answers any credential with the caller's own ids: the
principal it acts as, that principal's kind, and the person behind it. A grant key acts for no
person, so it is its own principal and has no user id. Nothing but the caller's own ids is read.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException

from mantle.api.errors import ERROR_DESCRIPTIONS
from mantle.services.dependencies import AuthContext, get_auth

router = APIRouter(prefix="/credentials", tags=["Credentials"])


@router.get("/self", summary="What this artifact token is",
            responses={c: {"description": ERROR_DESCRIPTIONS[c]} for c in (401, 404)})
async def credential_self(auth: AuthContext = Depends(get_auth)) -> Dict[str, Any]:
    """The bounds of the artifact token the caller presented; 404 for any other credential."""
    if not auth.token_artifact:
        raise HTTPException(status_code=404, detail="this credential is not an artifact's token")
    return {"person": auth.user_id, "actor": auth.actor, "artifact": auth.token_artifact,
            "reach": list(auth.job_reach or ()), "actions": sorted(auth.reach_actions or ()),
            "ends": auth.token_ends, "scope": auth.scope}


def whoami_of(auth: AuthContext) -> Dict[str, Optional[str]]:
    """The caller's own ids: the principal it acts as, its kind, and its person (None for a grant
    key or a service, which act for no person)."""
    return {"principal_id": auth.principal_id or None, "principal_type": auth.principal_type,
            "user_id": auth.user_id or None}


@router.get("/whoami", summary="Who the caller is",
            responses={c: {"description": ERROR_DESCRIPTIONS[c]} for c in (401,)})
async def whoami(auth: AuthContext = Depends(get_auth)) -> Dict[str, Optional[str]]:
    """The caller's own principal id, its kind and its user id, for any credential."""
    return whoami_of(auth)
