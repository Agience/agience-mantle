"""The owner enrols their home node with their own keys.

``POST /keys/home-enrol`` takes ``{"recipient": "age1...", "node": "<id>"}``, the home node's
age recipient and, optionally, its mesh node id, and returns the owner's master key and the
collection key of each collection they created or reach, each sealed whole to that recipient
(`services.home_enrol`). The caller must be a
person on their own sign-in; the home node opens the bundle with `mantle.system.enrol_home`.
With a node id, the source also registers that node for the owner's home lane
(`mesh.home_lane`): the owner's private rows, sealed to the same recipient, each mesh round.

``GET``, ``HEAD`` and ``PUT /mesh/plane/<key>`` serve this node's plane to such a home node on a
person's own machine, on the owner's own sign-in: the lane sealed to a node they enrolled, and that
node's lane up to here, and no other key (`mesh.home_lane.plane_call`).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Request, Response

from mantle.api.errors import ERROR_DESCRIPTIONS
from mantle.services.dependencies import AuthContext, get_auth, offload_sync

router = APIRouter(prefix="/keys", tags=["Keys"])
plane_router = APIRouter(prefix="/mesh/plane", tags=["Keys"])

#: The largest lane a home node puts: its owner's own writes since its last round, sealed.
PLANE_PUT_MAX = 256 * 1024 * 1024


def _own_sign_in(auth: AuthContext) -> str:
    if not auth.user_id or auth.principal_type != "user" or auth.grant_key_id \
            or auth.token_artifact:
        raise HTTPException(status_code=403, detail="a home node's lane is reached on the "
                                                    "owner's own sign-in only")
    return auth.user_id


def _plane(owner: str, key: str, data: Optional[bytes] = None) -> Optional[bytes]:
    from mantle.db import backend
    from mantle.mesh.home_lane import LaneRefused, plane_call

    try:
        return plane_call(backend.store_handle(), owner, key, data)
    except LaneRefused as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from None


@plane_router.get("/{key:path}", summary="A lane for the caller's home node",
                  responses={c: {"description": ERROR_DESCRIPTIONS[c]} for c in (401, 403)})
async def plane_get(key: str, auth: AuthContext = Depends(get_auth)) -> Response:
    data = await offload_sync(_plane, _own_sign_in(auth), key)
    if data is None:
        raise HTTPException(status_code=404, detail="no lane at that key yet")
    return Response(content=data, media_type="application/octet-stream")


@plane_router.head("/{key:path}", include_in_schema=False)
async def plane_head(key: str, auth: AuthContext = Depends(get_auth)) -> Response:
    """Whether the lane at `key` is there: `GET`'s answer without its body."""
    resp = await plane_get(key, auth)
    return Response(status_code=200, headers={"content-length": str(len(resp.body))})


@plane_router.put("/{key:path}", status_code=204, summary="The caller's home node's lane up",
                  responses={c: {"description": ERROR_DESCRIPTIONS[c]} for c in (401, 403)})
async def plane_put(key: str, request: Request, auth: AuthContext = Depends(get_auth)) -> Response:
    owner = _own_sign_in(auth)
    if int(request.headers.get("content-length") or 0) > PLANE_PUT_MAX:
        raise HTTPException(status_code=413, detail="a lane is at most %d bytes" % PLANE_PUT_MAX)
    data = await request.body()
    if len(data) > PLANE_PUT_MAX:
        raise HTTPException(status_code=413, detail="a lane is at most %d bytes" % PLANE_PUT_MAX)
    await offload_sync(_plane, owner, key, data)
    return Response(status_code=204)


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
