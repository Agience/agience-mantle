"""The owner enrols their home node with their own keys.

``POST /keys/home-enrol`` takes ``{"recipient": "age1...", "node": "<id>"}``, the home node's
age recipient and, optionally, its mesh node id, and returns the owner's master key and the collection key of each collection they
created, each sealed whole to that recipient (`services.home_enrol`). The caller must be a
person on their own sign-in; the home node opens the bundle with `mantle.system.enrol_home`.
With a node id, the source also registers that node for the owner's home lane
(`mesh.home_lane`): the owner's private rows, sealed to the same recipient, each mesh round.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Body, Depends, HTTPException

from mantle.api.errors import ERROR_DESCRIPTIONS
from mantle.services.dependencies import AuthContext, get_auth, offload_sync

router = APIRouter(prefix="/keys", tags=["Keys"])


@router.post("/home-enrol", summary="Seal the owner's keys to their home node",
             responses={c: {"description": ERROR_DESCRIPTIONS[c]} for c in (401, 403)})
async def home_enrol(recipient: str = Body(..., embed=True),
                     node: Optional[str] = Body(None, embed=True),
                     auth: AuthContext = Depends(get_auth)) -> Dict[str, Any]:
    """The caller's own keys, sealed to `recipient`; 403 for any credential but a person's own."""
    from mantle.services.home_enrol import EnrolRefused, export_bundle

    if not auth.user_id or auth.principal_type != "user" or auth.grant_key_id \
            or auth.token_artifact:
        raise HTTPException(status_code=403, detail="a home node is enrolled on the owner's own "
                                                    "sign-in only")
    try:
        return await offload_sync(export_bundle, auth.user_id, recipient, node=node)
    except EnrolRefused as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from None
