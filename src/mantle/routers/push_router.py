"""/push: the key a device subscribes to web push with (`services.webpush`).

Any signed-in person reads it: it is the public half of this node's VAPID key pair, which Mantle
alone holds. A device subscribes with it and saves its subscription as a push subscription artifact
in the person's Inbox, and each notice put there is pushed to it.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends

from mantle.api.errors import ERROR_DESCRIPTIONS
from mantle.services.dependencies import AuthContext, get_auth, offload_sync

router = APIRouter(prefix="/push", tags=["Push"])


@router.get(
    "/key",
    responses={401: {"description": ERROR_DESCRIPTIONS[401]}},
    summary="The key a device subscribes to push with",
    description=("This node's web push (VAPID) public key, base64url: the `applicationServerKey` a "
                 "browser subscribes with."),
)
async def push_key(auth: AuthContext = Depends(get_auth)) -> dict:
    from mantle.services import webpush
    return {"public_key": await offload_sync(webpush.public_key)}
