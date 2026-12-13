"""/device-seal: a person seals the keys they open to this device, and unseals them after a restart.

See `mantle.search.mantle.device_seal`. Both routes act for the signed-in person alone, on their
own credential: a grant key, a delegation, a persona and background work are refused, as the
device seal serves none of them. The passphrase is never stored or logged.
"""
from __future__ import annotations

from typing import Dict

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from mantle.api.errors import ERROR_DESCRIPTIONS
from mantle.services.dependencies import AuthContext, get_auth, offload_sync

router = APIRouter(prefix="/device-seal", tags=["Device seal"])

_ERRORS = {c: {"description": ERROR_DESCRIPTIONS[c]} for c in (401, 403)}


class Passphrase(BaseModel):
    passphrase: str = Field(..., min_length=8, max_length=1024)


def _owner(auth: AuthContext) -> str:
    from mantle.search.mantle.threshold_custody import is_persons_own_credential
    from mantle.services.acting_principal import current_acting_principal

    acting = current_acting_principal()
    if (auth.principal_type != "user" or not auth.user_id
            or (acting is not None and not is_persons_own_credential(acting))):
        raise HTTPException(403, "only a person, on their own sign-in, seals their keys here")
    return str(auth.user_id)


@router.post("", responses={**_ERRORS, 409: {"description": "the passphrase does not match"}})
async def arm(body: Passphrase, auth: AuthContext = Depends(get_auth)) -> Dict[str, bool]:
    """Seal the keys you open on this device from now on, under `passphrase`. Once sealed, you
    unseal them after a restart with the same passphrase, and read your content while Origin
    cannot be reached."""
    from mantle.search.mantle.device_seal import SealRefused, device_seal

    owner = _owner(auth)
    try:
        await offload_sync(device_seal().arm, owner, body.passphrase)
    except SealRefused as e:
        raise HTTPException(409, str(e)) from e
    return {"armed": True}


@router.post("/unseal", responses={**_ERRORS, 409: {"description": "nothing unsealed"}})
async def unseal(body: Passphrase, auth: AuthContext = Depends(get_auth)) -> Dict[str, int]:
    """Open the keys you sealed to this device, after a restart, with your passphrase."""
    from mantle.search.mantle.device_seal import SealRefused, device_seal

    owner = _owner(auth)
    try:
        n = await offload_sync(device_seal().unseal, owner, body.passphrase)
    except SealRefused as e:
        raise HTTPException(409, str(e)) from e
    return {"opened": n}
