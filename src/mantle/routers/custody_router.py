"""/custody: a principal opens their own master key for a holder, and closes it (architecture §61).

Under `MANTLE_MASTER_KEY_CUSTODY=principal` the node keeps each master key wrapped under the
principal's own secrets (`principal_custody`). The signed-in person's client derives a secret (a
passkey's PRF output, or a passphrase joined with its device secret) and opens their key for a
holder: the sign-in the request comes from (the Origin session its token names, the same through
every renewal), or a delegation's own token, until a time at most `MAX_OPEN_S` away. Only that
holder's requests are served the key. With their key open, the person opens it for a delegation
they issued (`/delegation`, by its `jti`), for no longer than their own open; its requests act for
the person, within its grant's reach. Closing the holder drops it, and every delegation opened from
it, from this process. Only the person, on their own sign-in, opens or closes their own key; the
secret is never stored or logged.
A person approving a job (`/job`) makes the job's own key on this node and wraps to it the keys
of the collections its job grant reaches; each firing opens keys with that key alone. On the
operator's hosted node (`MANTLE_HOSTED_NODE`) that needs the person's approval that the operator's
node holds the job's key for the job's life.
A platform admin reads how many principals' keys the node still opens (`/remaining`): counts,
naming no one.
"""
from __future__ import annotations

import base64
import time
from typing import Dict, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from mantle.api.errors import ERROR_DESCRIPTIONS
from mantle.db.store import Database
from mantle.services.dependencies import (AuthContext, get_auth, get_store_db, offload_sync,
                                          require_platform_admin)

router = APIRouter(prefix="/custody", tags=["Key custody"])

_ERRORS = {c: {"description": ERROR_DESCRIPTIONS[c]} for c in (401, 403)}
#: The longest a holder stays open: a working day.
MAX_OPEN_S = 12 * 3600


class OpenRequest(BaseModel):
    secret: str = Field(..., min_length=44, max_length=4096,
                        description="The client-derived secret, base64: 32 bytes or more.")
    for_s: int = Field(3600, ge=60, le=MAX_OPEN_S, description="How long it stays open, in seconds.")
    add_secret: Optional[str] = Field(
        None, min_length=44, max_length=4096,
        description="Another secret of yours, base64, to wrap the opened key under as well: a "
                    "second device's, or a recovery secret. Either then opens it alone.")


class DelegationRequest(BaseModel):
    jti: str = Field(..., min_length=1, max_length=256,
                     description="The delegation's id (its token's `jti`) to open your key for.")
    for_s: int = Field(3600, ge=60, le=MAX_OPEN_S,
                       description="How long it stays open, in seconds; never past your own open.")


class JobRequest(BaseModel):
    job_grant: str = Field(..., min_length=1, max_length=256,
                           description="The job grant the job runs on, made at Origin's page.")
    approve_hosted: bool = Field(
        False, description="On the operator's hosted node: your approval that the operator's node "
                           "holds the job's key for the job's life.")


def _holder() -> str:
    """The sign-in or delegation this request comes from, which the key opens or closes for."""
    from mantle.services.acting_principal import current_acting_principal
    holder = getattr(current_acting_principal(), "holder", None)
    if not holder:
        raise HTTPException(403, "this request names no sign-in to open the key for")
    return holder


def _person(auth: AuthContext) -> str:
    from mantle.search.mantle.threshold_custody import is_persons_own_credential
    from mantle.services.acting_principal import current_acting_principal
    acting = current_acting_principal()
    if (auth.principal_type != "user" or not auth.user_id
            or (acting is not None and not is_persons_own_credential(acting))):
        raise HTTPException(403, "only a person, on their own sign-in, opens their key")
    return str(auth.user_id)


def _store():
    from mantle.search.mantle import principal_custody
    held = principal_custody.store()
    if held is None:
        raise HTTPException(409, "this node does not keep keys in the principal's custody")
    return held


@router.post("/open", responses={**_ERRORS, 409: {
    "description": "no principal custody here; or, with `error: secret_refused`, the secret opens no key"}})
async def open_key(body: OpenRequest, auth: AuthContext = Depends(get_auth)) -> Dict[str, object]:
    """Open your key for this sign-in until `for_s` seconds from now: every request of the same
    sign-in (the Origin session its token names), and no other, is served it. `existed` is false for a person
    with no key yet: their first write mints one, wrapped under this secret. With `add_secret`, the
    opened key is also wrapped under that secret, so a second device or a recovery secret opens it
    once this one is lost. `secrets` is how many secrets now open the key: with one alone, its loss
    loses the key, so the app asks the person for a recovery secret."""
    from mantle.search.mantle.principal_custody import SecretRefused
    person, store = _person(auth), _store()
    try:
        secret, added = (base64.b64decode(s, validate=True) if s else None
                         for s in (body.secret, body.add_secret))
    except ValueError:
        raise HTTPException(422, "the secret is not base64") from None
    holder = _holder()
    try:
        existed = await offload_sync(store.open_for, person, holder, secret, time.time() + body.for_s)
    except SecretRefused as e:
        raise HTTPException(409, {"error": "secret_refused", "message": str(e)}) from e
    if added is not None:
        if not existed:
            raise HTTPException(409, "there is no key yet to wrap; add a secret once it exists")
        await offload_sync(store.add_wrap, person, holder, added)
    return {"existed": existed, "secrets": await offload_sync(store.secrets, person)}


@router.post("/delegation", responses={**_ERRORS, 409: {"description": "your key is not open here"}})
async def open_for_delegation(body: DelegationRequest,
                              auth: AuthContext = Depends(get_auth)) -> Dict[str, bool]:
    """Open your key, open for this sign-in, for an agent's delegation you issued, named by its
    `jti`, until `for_s` seconds from now and never past this sign-in's own open; closing this
    sign-in closes it too. The delegation's requests are served it while they act for you, so a
    delegation someone else issued is never served it, and a delegation whose token has ended is
    refused before it reaches the key."""
    from mantle.search.mantle.principal_custody import KeyClosed
    person, store = _person(auth), _store()
    try:
        await offload_sync(store.open_from, person, _holder(), "jti:" + body.jti,
                           time.time() + body.for_s)
    except KeyClosed as e:
        raise HTTPException(409, str(e)) from e
    return {"opened": True}


@router.post("/job", responses={**_ERRORS, 409: {"description": "your key is not open here"}})
async def approve_job(body: JobRequest, auth: AuthContext = Depends(get_auth)) -> Dict[str, object]:
    """Approve a job on your job grant to run on this node: its own key is made here, sealed to
    this device, and the newest key of each collection the grant reaches is wrapped to it through
    your open key. Its firings open those keys with the job's key alone, until the grant ends. On
    the operator's hosted node it is refused unless `approve_hosted` says the operator's node may
    hold the job's key. Returns the job's principal and the collections wrapped to it."""
    from mantle import config
    from mantle.search.mantle.principal_custody import JOB_PREFIX, KeyClosed
    person, store = _person(auth), _store()
    if config.hosted_node() and not body.approve_hosted:
        raise HTTPException(403, "this is the operator's hosted node: a job's key is held here only "
                                 "with your approval that the operator's node holds it")
    try:
        wrapped = await offload_sync(store.approve_job, body.job_grant, person)
    except PermissionError as e:
        raise HTTPException(403, str(e)) from e
    except KeyClosed as e:
        raise HTTPException(409, str(e)) from e
    return {"job": JOB_PREFIX + body.job_grant, "collections": wrapped}


@router.get("/remaining", responses={**_ERRORS, 409: {"description": "no principal custody here"}})
async def still_with_node(auth: AuthContext = Depends(get_auth),
                          store_db: Database = Depends(get_store_db)) -> Dict[str, int]:
    """How many principals' keys the node still opens, for a platform admin: `node`, not yet
    opened by their principal, and `moving`, kept with the node until a second sign-in confirms
    the principal's secret. Counts only; no one is named."""
    await offload_sync(require_platform_admin, auth, store_db)
    return await offload_sync(_store().still_with_node)


@router.post("/close", responses=_ERRORS)
async def close_key(auth: AuthContext = Depends(get_auth)) -> Dict[str, bool]:
    """Close your key for this sign-in: its requests are not served it from now on."""
    _person(auth)
    await offload_sync(_store().close, _holder())
    return {"closed": True}
