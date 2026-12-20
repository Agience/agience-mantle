"""Grant and revoke requests (`/grants/requests`): a change to reach that waits for an admin.

A request is a grant in the `requested` state: it confers nothing, and it is written through the
authority ledger like any grant, so the ledger holds the request itself, then what became of it.

* `POST /grants/requests` files one. A grant request names the grantee, the resource and the
  actions (a role or the flags); a revoke request names the grant to revoke (`revokes`), and
  copies its grantee, resource and actions. Whoever holds something on the resource may ask, as
  may the grantee of the grant a revoke request names.
* `GET /grants/requests` lists the grant requests waiting for the caller's answer: those on a
  resource they administer, each with the entry its approval writes, for their proof.
* `POST /grants/requests/{id}/approve`, by an admin of the resource, applies it: a grant request
  becomes the grant, `active`, narrowed to what the approver holds; a revoke request revokes its
  grant and is itself `applied`. Like any grant change, it carries the approver's proof
  (`X-Grant-Proof`) where the ledger asks for one.
* `POST /grants/requests/{id}/refuse`, by an admin of the resource or by the one who asked, drops
  it: `refused`, and nothing else changes.

A request is answered once: one no longer `requested` is refused with 409.
"""
from __future__ import annotations

import uuid
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Path, status
from pydantic import Field

from mantle.api.unknown_fields import CountsUnknownFields
from mantle.attenuation import Mask
from mantle.db import reach_journal
from mantle.db.backend import create_grant, get_grant_by_id, get_requested_grants, update_grant
from mantle.db.store import Database
from mantle.entities.grant import Grant as GrantEntity
from mantle.services.dependencies import AuthContext, get_auth, get_store_db, offload_sync

router = APIRouter(prefix="/grants/requests", tags=["Grant requests"])

#: The grantee types a request may name: a person or a provider group.
_GRANTEES = (GrantEntity.GRANTEE_USER, GrantEntity.GRANTEE_GROUP)
#: Marks a revoke request: its `target_entity` is the grant it revokes.
REVOKES = "grant"


class GrantRequestBody(CountsUnknownFields):
    resource_id: Optional[str] = Field(None, description="The resource a grant request is on.")
    grantee_id: Optional[str] = Field(None, description="Who would hold it; the caller when left out.")
    grantee_type: str = Field(GrantEntity.GRANTEE_USER, description="user or group.")
    role: Optional[str] = Field(None, description="A role the grant would carry, in place of the flags.")
    can_create: bool = False
    can_read: bool = False
    can_update: bool = False
    can_delete: bool = False
    can_evict: bool = False
    can_invoke: bool = False
    can_add: bool = False
    can_share: bool = False
    can_admin: bool = False
    expires_at: Optional[str] = None
    notes: Optional[str] = Field(None, max_length=2000, description="Why it is asked.")
    revokes: Optional[str] = Field(None, description="A revoke request: the grant it revokes.")


def _now() -> str:
    from mantle.routers.grants_router import _now_iso
    return _now_iso()


def _flags(body: GrantRequestBody, db: Database) -> dict:
    if body.role:
        from mantle.services import role_presets
        try:
            preset = role_presets.permissions_for_role(db, body.role)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return Mask.from_flags(preset).to_flags()
    asked = Mask.from_flags(body)
    if not asked.actions:
        raise HTTPException(status_code=400, detail="a grant request asks for a role or at least one action")
    return asked.to_flags()


def _holds_something(db: Database, user_id: str, resource_id: str) -> bool:
    from mantle.services import grant_service
    return any(grant_service.effective_flags(db, user_id, resource_id).values())


def _grant_request(body: GrantRequestBody, auth: AuthContext, db: Database) -> GrantEntity:
    resource_id = (body.resource_id or "").strip()
    if not resource_id:
        raise HTTPException(status_code=400, detail="a grant request names its resource (resource_id)")
    if body.grantee_type not in _GRANTEES:
        raise HTTPException(status_code=400, detail="a request names a user or a group")
    if not _holds_something(db, auth.user_id, resource_id):
        raise HTTPException(status_code=403, detail="you hold nothing on this resource to ask from")
    grantee_id = (body.grantee_id or auth.user_id).strip()
    if body.grantee_type == GrantEntity.GRANTEE_GROUP:
        from mantle.db import group_claims
        tenant = (auth.authority or "").strip()
        if not tenant or not body.grantee_id:
            raise HTTPException(status_code=400, detail="a group request names the group, and is "
                                "made on a token from its issuer")
        grantee_id = group_claims.group_id(tenant, grantee_id)
    now = _now()
    return GrantEntity(
        id=str(uuid.uuid4()), resource_id=resource_id, grantee_type=body.grantee_type,
        grantee_id=grantee_id, granted_by=auth.user_id, effect=GrantEntity.EFFECT_ALLOW,
        state=GrantEntity.STATE_REQUESTED, notes=body.notes, expires_at=body.expires_at,
        created_time=now, modified_time=now, **_flags(body, db))


def _revoke_request(body: GrantRequestBody, auth: AuthContext, db: Database) -> GrantEntity:
    target = get_grant_by_id(db, body.revokes)
    if target is None or target.state != GrantEntity.STATE_ACTIVE or not (
            target.grantee_id == auth.user_id or _holds_something(db, auth.user_id, target.resource_id)):
        raise HTTPException(status_code=404, detail="no live grant of that id that you may ask to revoke")
    now = _now()
    return GrantEntity(
        id=str(uuid.uuid4()), resource_id=target.resource_id, grantee_type=target.grantee_type,
        grantee_id=target.grantee_id, granted_by=auth.user_id, effect=target.effect,
        state=GrantEntity.STATE_REQUESTED, notes=body.notes, target_entity=target.id,
        target_entity_type=REVOKES, created_time=now, modified_time=now,
        **Mask.from_flags(target).to_flags())


def _file(body: GrantRequestBody, auth: AuthContext, db: Database) -> GrantEntity:
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    from mantle.services.dependencies import is_narrowed
    if is_narrowed(auth):
        raise HTTPException(status_code=403, detail="a narrowed delegation asks for no grant")
    request = _revoke_request(body, auth, db) if body.revokes else _grant_request(body, auth, db)
    return create_grant(db, request)


def _answer(db: Database, auth: AuthContext, request_id: str, *, approve: bool) -> GrantEntity:
    from mantle.services import grant_service

    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    request = get_grant_by_id(db, request_id)
    admin = request is not None and grant_service.can_admin(db, auth.user_id, request.resource_id)
    asker = request is not None and request.granted_by == auth.user_id and not approve
    if request is None or not (admin or asker):
        raise HTTPException(status_code=404, detail="Request not found")
    if request.state != GrantEntity.STATE_REQUESTED:
        raise HTTPException(status_code=409, detail=f"the request is already {request.state}")
    now = _now()
    request.modified_time = now
    if not approve:
        request.state, request.revoked_by, request.revoked_at = GrantEntity.STATE_REFUSED, auth.user_id, now
        return update_grant(db, request)
    if request.target_entity_type == REVOKES:
        target = get_grant_by_id(db, request.target_entity)
        if target is not None and target.state == GrantEntity.STATE_ACTIVE:
            target.state, target.revoked_by, target.revoked_at = GrantEntity.STATE_REVOKED, auth.user_id, now
            target.modified_time = now
            update_grant(db, target)
            _invalidate(db, target)
        request.state = GrantEntity.STATE_APPLIED
        return update_grant(db, request)
    request = grant_service.clamp_grant_to_issuer(db, request, auth.user_id)
    request.state, request.granted_by, request.granted_at = GrantEntity.STATE_ACTIVE, auth.user_id, now
    update_grant(db, request)
    _invalidate(db, request)
    return request


def _invalidate(db: Database, grant: GrantEntity) -> None:
    from mantle.routers.grants_router import _invalidate_cache_for
    _invalidate_cache_for(db, grant)


def _response(grant: GrantEntity) -> dict:
    from mantle.routers.grants_router import _grant_response
    return _grant_response(grant)


_ID = Annotated[str, Path(description="The request's id.")]


def _errors(*codes: int) -> dict:
    from mantle.routers.grants_router import _errors as declared
    return declared(*codes)


@router.post("", status_code=status.HTTP_201_CREATED, responses=_errors(400, 401, 403, 404))
async def file_request(body: GrantRequestBody, auth: AuthContext = Depends(get_auth),
                       store_db: Database = Depends(get_store_db)):
    """File a grant or revoke request; it waits, `requested`, for an admin of the resource."""
    return _response(await offload_sync(_file, body, auth, store_db))


def _waiting_for(db: Database, auth: AuthContext) -> list:
    from mantle.services import grant_service

    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    out = []
    for request in get_requested_grants(db):
        if request.target_entity_type == REVOKES:
            continue
        if not grant_service.can_admin(db, auth.user_id, request.resource_id):
            continue
        # The approval narrows the grant to what the approver holds: the entry is that grant.
        approved = grant_service.clamp_grant_to_issuer(db, GrantEntity.from_dict(request.to_dict()),
                                                       auth.user_id)
        out.append({**_response(request),
                    "entry": reach_journal.grant_entry(approved, state=GrantEntity.STATE_ACTIVE)})
    return out


@router.get("", responses=_errors(401))
async def list_waiting(auth: AuthContext = Depends(get_auth), store_db: Database = Depends(get_store_db)):
    """The grant requests waiting for the caller's answer, oldest first: each on a resource they
    administer, with `entry`, the grant its approval writes, which their proof names."""
    return {"items": await offload_sync(_waiting_for, store_db, auth)}


@router.post("/{request_id}/approve", responses=_errors(401, 403, 404, 409))
async def approve_request(request_id: _ID, auth: AuthContext = Depends(get_auth),
                          store_db: Database = Depends(get_store_db),
                          grant_proof: Annotated[Optional[str], Header(alias="X-Grant-Proof")] = None):
    """Apply a request, as an admin of its resource: the grant made, or the grant revoked."""
    with reach_journal.proof(**({"person": grant_proof} if grant_proof else {})):
        return _response(await offload_sync(_answer, store_db, auth, request_id, approve=True))


@router.post("/{request_id}/refuse", responses=_errors(401, 404, 409))
async def refuse_request(request_id: _ID, auth: AuthContext = Depends(get_auth),
                         store_db: Database = Depends(get_store_db)):
    """Drop a request, as an admin of its resource or the one who asked; nothing else changes."""
    return _response(await offload_sync(_answer, store_db, auth, request_id, approve=False))
