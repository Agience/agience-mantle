"""Mantle ``/system`` — the platform-admin surface, in one place.

Everything that administers the node rather than its contents lives here: trusted
issuers, platform users and their admin status, the seed corpus, and erasure. They
were two routers; they are one namespace because they answer to one predicate. Every
endpoint below gates on ``require_platform_admin`` and there is no second definition
of who that is — ``services.dependencies.is_platform_admin`` (an active ``can_admin``
grant on the authority collection ``agience-authorities``, or the bootstrap operator
while no such grant exists yet) is the only one.

Routes
------
- ``GET    /system/issuers``                     — list trusted issuers
- ``POST   /system/issuers``                     — add a trusted issuer
- ``DELETE /system/issuers/{artifact_id}``       — revoke trust in an issuer
- ``GET    /system/users``                       — list users + admin status
- ``POST   /system/seed``                        — start applying the platform seed corpus (202)
- ``GET    /system/seed/{run_id}``               — follow a seed run
- ``POST   /system/users/{user_id}/grant-admin``
- ``DELETE /system/users/{user_id}/revoke-admin``
- ``POST   /system/erasure``                     — inventory (default) or erase one artifact, or one type in a collection
- ``POST   /system/erasure/{person_id}``         — inventory (default) or erase one person
- ``GET    /system/metrics``                     — each route's latency, as Prometheus text

Why issuers are not just ``POST /artifacts`` with a content type
----------------------------------------------------------------
The trust boundary is OWNERSHIP, not this endpoint. ``services.issuers.load_issuer_configs``
queries ``created_by=<system principal>``, and ``CreateArtifactRequest`` has no ``created_by``
field — the generic create path stamps the authenticated caller. So ``/artifacts`` can
produce something shaped exactly like an issuer (context and content_type are
caller-supplied) and the loader will never read it. Minting a *trusted* issuer means
creating a system-owned artifact, which only this router does; it records the
authorizing admin in ``authorized_by``, so ownership roots to the system while provenance
still roots to a person.

That is deliberately stronger than blocking the content type on the generic API would
be: it holds for every write path, including ones added later, rather than depending on
each of them remembering a rule.

It also enforces two rules the generic path has no concept of (``services/issuers.py``):
``role`` is ``external`` or ``platform``, and an external issuer MUST bind an ``audience`` —
without that bind, one tenant's IdP can mint tokens Mantle accepts for another.

Why grant-admin is not just ``POST /grants`` on the authority collection
------------------------------------------------------------------------
It usually could be — but not when it matters. ``POST /grants`` gates on
``grant_service.can_admin``, which requires an existing ``can_admin`` grant and has no
creator fast-path. The bootstrap operator holds no grant at all, so that route refuses
them and the FIRST admin could never be minted. This endpoint is the only path open in
that window, and it closes the window safely by persisting the operator as a real admin
before appointing anyone else.

``revoke-admin`` likewise carries the two guards nothing else enforces: no self-revoke,
no revoking the operator — i.e. the lockout protection.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import asyncio
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from mantle.api.errors import ERROR_DESCRIPTIONS
from mantle.api.unknown_fields import CountsUnknownFields
from mantle.db.store import Database
from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, Field

from mantle.db import backend as db_store
from mantle.services import issuers as issuers_svc
from mantle.services.bootstrap_types import AUTHORITY_COLLECTION_SLUG


from mantle.services.dependencies import (
    AuthContext,
    get_store_db,
    get_auth,
    is_platform_admin,
    offload_sync,
    require_platform_admin,
    authority_admin_holders,
    direct_admins,
)
from mantle.services.operator import resolve_operator_id
from mantle.services.platform_topology import get_id_optional




#: `responses=` for one route, applied to `/system` 2026-08-26.
#:
#: A LOCAL BUILDER, ON PURPOSE. `mantle/api/errors.py` says why in its own words: *"one home
#: for the prose, not one home for the builder — the per-route assembly is three lines and each
#: surface's differs, so the builders stay local and only this table is shared."* What must never
#: be duplicated is what a code MEANS on this node.
#:
#: Every route here is admin-gated, and that is where most of the missing codes came from.
#: `get_auth` answers `401` before a handler runs, and `require_platform_admin` raises `403` —
#: neither appears as a `raise` in these handlers, so a sweep that reads only handler bodies
#: reports "this operation cannot fail" about a surface where the two commonest failures are
#: authentication and authorisation.
def _errors(*codes: int, ok: Optional[type] = None, ok_code: int = 200) -> dict:
    out = {c: {"description": ERROR_DESCRIPTIONS[c]} for c in codes}
    if ok is not None:
        out[ok_code] = {"model": ok}
    return out

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/system", tags=["System"])

# Every handler here is `async def` over a synchronous store, so the store work runs through
# `offload_sync` — one whole call per hop, never a fragment of a transaction (see
# `db/seq.py`). `require_platform_admin` is offloaded on every route because it is the
# gate on every route: it resolves the operator, scans the authority collection's grants, and
# then asks the grant store again for the caller.


# =============================================================================
# Schemas
# =============================================================================

class IssuerCreateRequest(CountsUnknownFields):
    """Declare a token issuer this node will trust."""
    issuer: str = Field(..., description="The `iss` claim value to trust.")
    audience: Optional[str] = Field(
        None,
        description="Required for an external issuer — the `aud` this node accepts from it.",
    )
    jwks: Optional[Dict[str, Any]] = Field(None, description="Inline JWKS document.")
    jwks_uri: Optional[str] = Field(None, description="Where to fetch the issuer's JWKS.")
    namespace: Optional[str] = Field(None, description="Tenant namespace this issuer maps into.")
    role: str = Field("external", description="`external` or `platform`.")


class IssuerCreatedResponse(BaseModel):
    """The trusted-issuer artifact that was minted."""
    id: str
    issuer: str
    role: str


class IssuerResponse(BaseModel):
    """One trusted issuer, as recorded on its artifact."""
    id: str
    issuer: Optional[str] = None
    role: Optional[str] = None
    audience: Optional[str] = None
    namespace: Optional[str] = None
    authorized_by: Optional[str] = None


class IssuerListResponse(BaseModel):
    issuers: List[IssuerResponse]


class IssuerRevokedResponse(BaseModel):
    revoked: str


class PlatformUserResponse(BaseModel):
    """A person Origin knows, plus whether this node treats them as a platform admin."""
    id: str
    email: str = ""
    name: str = ""
    picture: Optional[str] = None
    is_platform_admin: bool = False
    created_time: Optional[str] = None


class PlatformUserListResponse(BaseModel):
    users: List[PlatformUserResponse]
    #: Every person Origin knows, before the page was taken — so a caller knows
    #: whether another page exists without asking for it.
    total: int
    limit: int
    offset: int


class SeedResponse(BaseModel):
    """One seed run. ``POST /system/seed`` answers with it at once; ``follow`` reports it until
    ``state`` is ``done`` or ``failed``."""
    run_id: str
    state: Literal["running", "done", "failed"]
    follow: str = Field(..., description="Path that reports this run: `GET /system/seed/{run_id}`.")
    started_at: str
    finished_at: Optional[str] = None
    applied: bool = Field(False, description="True once the run is done.")
    summary: str = ""
    errors: List[str] = Field(default_factory=list)


class AdminChangeResponse(BaseModel):
    status: str
    user_id: str


# =============================================================================
# Issuers
# =============================================================================

# Issuers come from configuration alone: the authority manifest pins the platform's own, and
# `AGIENCE_TRUSTED_ISSUERS` names the external ones. No route adds one (review 12, H1).


@router.get(
    "/issuers",
    responses=_errors(401, 403),
    response_model=IssuerListResponse,
    summary="List trusted issuers",
    description="Every issuer this node accepts tokens from, with the admin who authorized it. Admin-only.",
)
async def list_issuers(
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
) -> IssuerListResponse:
    await offload_sync(require_platform_admin, auth, store_db)
    out: List[IssuerResponse] = []
    for a in await offload_sync(issuers_svc.list_issuer_artifacts, store_db):
        try:
            ctx = json.loads(a.context) if isinstance(a.context, str) else (a.context or {})
        except (json.JSONDecodeError, TypeError):
            ctx = {}
        out.append(IssuerResponse(
            id=a.id, issuer=ctx.get("issuer"), role=ctx.get("role"),
            audience=ctx.get("audience"), namespace=ctx.get("namespace"),
            authorized_by=ctx.get("authorized_by"),
        ))
    return IssuerListResponse(issuers=out)


@router.delete(
    "/issuers/{artifact_id}",
    responses=_errors(401, 403, 404),
    response_model=IssuerRevokedResponse,
    summary="Revoke trust in an issuer",
    description="Takes effect immediately; tokens from this issuer stop verifying. Admin-only.",
)
async def revoke_issuer(
    artifact_id: str,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
) -> IssuerRevokedResponse:
    admin_id = await offload_sync(require_platform_admin, auth, store_db)
    if not await offload_sync(issuers_svc.revoke_issuer_artifact, store_db, artifact_id, by=admin_id):
        raise HTTPException(status_code=404, detail="Trusted issuer not found")
    return IssuerRevokedResponse(revoked=artifact_id)


# =============================================================================
# Platform administration
# =============================================================================

def _authority_id(db: Database) -> str:
    # Ensure the authority collection exists (idempotent runtime provisioning) —
    # it's the canonical resource platform-admin grants root to.
    authority_id = get_id_optional(AUTHORITY_COLLECTION_SLUG)
    if authority_id:
        return authority_id
    from mantle.services.seed_provisioning.user_provisioning import ensure_authority_collection
    #: NO GUARD — the C-4 family, one instance further out than the grants audit measured.
    #: `ensure_authority_collection` is annotated `-> str` and its id is
    #: `derive_uuid(...)` — a uuid5 string, never empty — so `if not authority_id` could not
    #: fire and the `503` was unreachable.
    #:
    #: C-4 swept for callers of three named functions and this one is a caller of a FOURTH,
    #: so the sweep could not see it. The shape is not "the annotation says Optional" — here
    #: the annotation is honest — it is "the caller guards against a value the callee cannot
    #: produce". That is the wider class, and it is not detectable by looking at annotations.
    authority_id = ensure_authority_collection(db)
    return authority_id


def _grant_admin_flags(db, *, user_id: str, authority_id: str, granted_by: str, is_admin: bool, name: str) -> bool:
    """Set or clear a user's admin flags on the authority collection. False, with nothing written,
    when clearing them for a user who holds no grant there: a revoke changes only a grant that
    exists, so a mistyped id is not given read on the authority collection.

    The single choke point for both `grant-admin` and `revoke-admin`, so the cache invalidation
    below covers both directions from one place.
    """
    grant, _changed = db_store.upsert_user_collection_grant(
        db,
        user_id=user_id,
        collection_id=authority_id,
        granted_by=granted_by,
        can_read=True,
        can_update=is_admin,
        can_admin=is_admin,
        name=name,
        create=is_admin,
    )
    if grant is None:
        return False

    # The light-cone verdict is memoized per principal, so a revoke that only rewrites the ledger
    # keeps issuing keys until the entry lapses. Revocation is the direction that matters: the
    # grant direction merely delays an admin's own access, while the revoke direction leaves
    # authority standing after it was taken away. The grantee is a plain user id, so it is the
    # memo key as-is and needs no translation.
    try:
        from mantle.search.mantle.wiring import invalidate_grant_cache
        invalidate_grant_cache(user_id)
    except Exception:
        logger.warning("grant cache invalidation failed after admin flag change", exc_info=True)
    return True


@router.get(
    "/users",
    responses=_errors(401, 403),
    response_model=PlatformUserListResponse,
    summary="List platform users",
    description=(
        "Origin's person records, each with its platform-admin status on this node. "
        "Paginated at Origin. Origin lists them only for a platform admin, decided on its own "
        "replica from the caller's own credential; 503 when no Origin is configured."
    ),
)
async def list_users(
    limit: int = Query(100, ge=1, le=1000, description="Page size."),
    offset: int = Query(0, ge=0, description="How many users to skip."),
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
) -> PlatformUserListResponse:
    await offload_sync(require_platform_admin, auth, store_db)
    from mantle.services.acting_principal import current_acting_principal
    acting = current_acting_principal()
    credential = acting.credential.token if acting and acting.credential else ""
    # One hop for the whole listing: one call to Origin, then the admin predicate once per user
    # on the page.
    users, total = await offload_sync(_platform_user_page, store_db, limit, offset,
                                      credential=credential)
    return PlatformUserListResponse(users=users, total=total, limit=limit, offset=offset)


def _platform_user_page(
    store_db: Database, limit: int, offset: int, *, credential: str, custodian=None,
) -> tuple[List[PlatformUserResponse], int]:
    """One page of Origin's person records, each with this node's admin verdict, plus Origin's
    total. Origin already knows every sign-up, so nothing here reads a card.

    Origin pages them, and lists them only for a platform admin by its own replica (an Admin
    grant on the Authorities collection it has pinned, or the operator while no one holds one),
    on the caller's own credential: Mantle's check above is not the one that decides."""
    from mantle.clients.origin_key_share_client import (
        AuthorityRefused, CustodianUnavailable, OriginShareCustodian,
    )
    if custodian is None:
        try:
            custodian = OriginShareCustodian()
        except ValueError:
            raise HTTPException(status_code=503, detail="the user list is Origin's, and no "
                                "Origin is configured (ORIGIN_URI)")
    try:
        page = custodian.platform_users(credential=credential, limit=limit, offset=offset)
    except AuthorityRefused as exc:
        raise HTTPException(status_code=403 if exc.status in (401, 403) else 502,
                            detail=f"Origin refused the user list: {exc.detail}")
    except CustodianUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    authority_id = _authority_id(store_db)
    operator_id = resolve_operator_id(store_db)
    # Resolved once and reused across the page: the authority collection's admin holders answer
    # both whether the bootstrap window is open and who can be admin at all, so a listed user who
    # holds no admin grant there is not read.
    holders = authority_admin_holders(store_db)
    bootstrap_open = not holders
    admins = direct_admins(holders)
    users: List[PlatformUserResponse] = []
    for person in page.get("users") or []:
        uid = str(person.get("id") or "")
        if not uid:
            continue
        users.append(PlatformUserResponse(
            id=uid,
            email=person.get("email") or "",
            name=person.get("name") or "",
            picture=person.get("picture"),
            # The SAME predicate the write endpoints gate on.
            is_platform_admin=is_platform_admin(
                store_db, uid, operator_id=operator_id,
                authority_id=authority_id, bootstrap_open=bootstrap_open, admins=admins,
            ),
            created_time=person.get("created_time"),
        ))
    return users, int(page.get("total") or 0)


#: Seed passes one call may make; each must clear errors for the next to run.
_SEED_MAX_PASSES = 4


#: Seed runs this process remembers, newest last. Mantle is one process (`main.py`, workers=1).
_SEED_RUNS: Dict[str, Dict[str, Any]] = {}
_SEED_RUNS_KEPT = 8
#: The running task, held so it is not collected before it finishes.
_SEED_TASKS: set = set()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


@router.post(
    "/seed",
    status_code=status.HTTP_202_ACCEPTED,
    responses=_errors(401, 403, 409),
    response_model=SeedResponse,
    summary="Start applying the platform seed corpus",
    description=(
        "Admin-only. Idempotent. Answers 202 at once with the run and its `follow` path (also the "
        "`Location` header); the seed runs on, and `GET /system/seed/{run_id}` reports it until "
        "`state` is `done` or `failed`. While a run is going, a second call answers with that run "
        "and starts nothing. 409 when this node is bare (no seed corpus mounted)."
    ),
)
async def seed_platform(
    response: Response,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
) -> SeedResponse:
    """Start applying the platform seed corpus (the ``platform/`` artifacts + grants that the
    user/admin grant seeds target).

    Mantle bundles no seeds and does not apply them at boot (bare). The seed corpus
    is an install-package artifact, mounted at ``AGIENCE_SEEDS_ROOT``; the install
    package calls this endpoint once (after the operator is established, before
    users) so Mantle applies the platform artifacts on explicit request — the
    application on top drives seeding via the API, not the data layer at boot.

    On a fresh store the seed takes longer than a caller or a proxy waits for one answer, so it
    runs as a task. The task is created inside this request, so it carries the request's context,
    the caller's acting principal and credential among it.
    """
    await offload_sync(require_platform_admin, auth, store_db)

    base = os.getenv("AGIENCE_SEEDS_ROOT")
    if not base:
        raise HTTPException(
            status_code=409,
            detail="No seed corpus configured (AGIENCE_SEEDS_ROOT unset) — Mantle is bare.",
        )
    root = Path(base) / "platform"
    if not root.is_dir():
        raise HTTPException(status_code=409, detail=f"Platform seed tree not found at {root}")

    run = next((r for r in _SEED_RUNS.values() if r["state"] == "running"), None)
    if run is None:
        run_id = str(uuid.uuid4())
        run = {"run_id": run_id, "state": "running", "follow": f"/system/seed/{run_id}",
               "started_at": _now(), "finished_at": None, "applied": False, "summary": "",
               "errors": []}
        _SEED_RUNS[run_id] = run
        while len(_SEED_RUNS) > _SEED_RUNS_KEPT:
            oldest = next(k for k, r in _SEED_RUNS.items() if r["state"] != "running")
            del _SEED_RUNS[oldest]
        task = asyncio.create_task(_run_seed(run, store_db, base, root))
        _SEED_TASKS.add(task)
        task.add_done_callback(_SEED_TASKS.discard)
    response.headers["Location"] = run["follow"]
    return SeedResponse(**run)


@router.get(
    "/seed/{run_id}",
    responses=_errors(401, 403, 404),
    response_model=SeedResponse,
    summary="Follow a seed run",
    description="Admin-only. The run `POST /system/seed` started: `running`, then `done` or `failed`.",
)
async def seed_run(
    run_id: str,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
) -> SeedResponse:
    await offload_sync(require_platform_admin, auth, store_db)
    run = _SEED_RUNS.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="No such seed run on this node.")
    return SeedResponse(**run)


async def _run_seed(run: Dict[str, Any], store_db: Database, base: str, root: Path) -> None:
    try:
        summary, errors = await _apply_seed(store_db, base, root)
        run.update(state="done", applied=True, summary=summary, errors=errors)
    except Exception as exc:  # noqa: BLE001 — the run reports it; nothing else is waiting on it
        logger.exception("platform seed run %s failed", run["run_id"])
        run.update(state="failed", errors=[f"seed: {type(exc).__name__}: {exc}"])
    finally:
        run["finished_at"] = _now()


async def _apply_seed(store_db: Database, base: str, root: Path):
    """Apply the seed tree, provision the platform operators and the accounts that signed in
    before it. Answers ``(summary, errors)``."""
    from mantle.services.seed_provisioning import seed_from_artifacts
    # Reads a whole seed tree off disk and writes every artifact and grant in it — the
    # longest-running call in this service, and it must run start to finish in one thread.
    report = await offload_sync(seed_from_artifacts, store_db, root)
    # On a fresh store a card can be written before its collection's Add seal exists; the next
    # pass finds the seal. Passes repeat while each one clears errors, so one call converges.
    first = report.summary()
    passes = 1
    while report.errors and passes < _SEED_MAX_PASSES:
        again = await offload_sync(seed_from_artifacts, store_db, root)
        passes += 1
        cleared = len(again.errors) < len(report.errors)
        report = again
        if not cleared:
            break

    logger.info("platform seed applied in %d pass(es): %s", passes, report.summary())
    errors = list(report.errors)
    summary = report.summary() + (f" | passes {passes} (first: {first})" if passes > 1 else "")
    # The platform operators, provisioned on the calling admin's own request, so on their
    # credential. Mantle's startup provisions them too, but on a fresh node it can start before
    # Origin answers and find no operator; a job grant is the other way, and this is the one
    # taken. Every account is granted them only by the call that creates them: a later call
    # converges the operators and grants nothing, so a grant withheld from an account stays
    # withheld, and a store's grants are not rescanned on every seed (review, 2026-11-11). A new
    # account is granted them at its first sign-in. A failure here is reported, never a failed seed.
    from mantle.db.backend import get_artifact as _get_artifact
    from mantle.services.seed_provisioning import platform_operators as platform_ops
    try:
        coll = platform_ops.ids().get(platform_ops._COLLECTION_SLUG)
        existed = bool(coll) and await offload_sync(_get_artifact, store_db, coll) is not None
        if await offload_sync(platform_ops.ensure_platform_operators, store_db):
            if existed:
                summary += " | operators converged"
            else:
                def _grant_as_operator(db):
                    # The grants record the operator as granting them, so the operator grants
                    # them: the caller's own principal when that is the operator, else as startup.
                    from mantle.services.seed_provisioning.platform_email import _operator_id
                    with platform_ops._as_operator(_operator_id(db)):
                        return platform_ops.grant_to_every_account(db)
                counts = await offload_sync(_grant_as_operator, store_db)
                summary += f" | operators granted {counts.get('granted', 0)} of {counts.get('accounts', 0)}"
        else:
            errors.append("platform operators: no operator or instance namespace yet")
    except Exception as exc:  # noqa: BLE001 — reported in the response, as the seed's own errors are
        logger.exception("platform operators could not be provisioned from the seed route")
        hint = ""
        if type(exc).__name__ == "AddSealPending":
            # The operators' collection exists but no reader can open its key, so no Add seal can
            # be made for it. That happens when something without a credential created it; a store
            # where this route creates it, on the admin's own credential, has its key and seal.
            hint = (" (the operators' collection was created without a key any reader holds; "
                    "on this store it can't be repaired from here)")
        errors.append(f"platform operators: {type(exc).__name__}: {exc}{hint}")
        summary += " | operators: not provisioned"
    # The platform's own secrets (its mail sender's, its OAuth clients'), sealed to Iris, with their
    # seals recorded at Origin on the caller's credential, which startup does not hold: a secret is
    # released only on Origin's verdict, which needs them.
    from mantle.services.seed_provisioning import operator_seeds
    try:
        left = await offload_sync(operator_seeds.on_request, store_db)
        summary += " | platform secrets: " + ("sealed and recorded" if not left else "not all recorded")
        errors.extend(f"platform secrets: {item} not done" for item in left)
    except Exception as exc:  # noqa: BLE001 — reported in the response, as the seed's own errors are
        logger.exception("the platform secrets could not be provisioned from the seed route")
        errors.append(f"platform secrets: {type(exc).__name__}: {exc}")
    # Accounts that signed in before this seed found nothing to be granted then.
    try:
        from mantle.services.seed_provisioning.user_provisioning import provision_existing_accounts
        done = await offload_sync(provision_existing_accounts, store_db, Path(base))
        if done.get("accounts"):
            summary += f" | accounts provisioned {done['accounts']}"
    except Exception as exc:  # noqa: BLE001 — reported, never a failed seed
        logger.exception("existing accounts could not be provisioned from the seed route")
        errors.append(f"existing accounts: {type(exc).__name__}: {exc}")
    if len(errors) != len(report.errors):
        # The seed's own summary counts the seed's errors only; say how many this answer holds.
        summary += f" | errors {len(errors)} in all"
    return summary, errors


@router.post(
    "/users/{user_id}/grant-admin",
    responses=_errors(401, 403),
    response_model=AdminChangeResponse,
    summary="Grant a user platform admin",
    description=(
        "Writes an admin grant on the authority collection. Also persists the bootstrap "
        "operator as a real admin first, so the fast-path can close without locking them out. "
        "Admin-only."
    ),
)
async def grant_platform_admin(
    user_id: str,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
) -> AdminChangeResponse:
    admin_id = await offload_sync(require_platform_admin, auth, store_db)
    authority_id = await offload_sync(_authority_id, store_db)

    # Self-retire the bootstrap fast-path: persist the operator as a real admin
    # before the first grant closes the bootstrap window — otherwise the operator
    # (who was admin only via the fast-path) would lose access.
    operator_id = await offload_sync(resolve_operator_id, store_db)
    if operator_id:
        await offload_sync(
            _grant_admin_flags,
            store_db, user_id=operator_id, authority_id=authority_id,
            granted_by=admin_id, is_admin=True, name="Platform admin (operator)",
        )

    await offload_sync(
        _grant_admin_flags,
        store_db, user_id=user_id, authority_id=authority_id,
        granted_by=admin_id, is_admin=True, name="Platform admin",
    )
    logger.info("platform admin granted: user=%s by=%s", user_id, admin_id)
    return AdminChangeResponse(status="granted", user_id=user_id)


@router.delete(
    "/users/{user_id}/revoke-admin",
    responses=_errors(400, 401, 403, 404),
    response_model=AdminChangeResponse,
    summary="Revoke a user's platform admin",
    description=(
        "Downgrades them to read on the authority collection. Refuses to revoke the caller "
        "themselves or the platform operator — the lockout guards. 404 when the user holds no "
        "grant on the authority collection, and nothing is written. Admin-only."
    ),
)
async def revoke_platform_admin(
    user_id: str,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
) -> AdminChangeResponse:
    admin_id = await offload_sync(require_platform_admin, auth, store_db)
    authority_id = await offload_sync(_authority_id, store_db)

    if user_id == admin_id:
        raise HTTPException(status_code=400, detail="Cannot revoke your own platform admin access")
    operator_id = await offload_sync(resolve_operator_id, store_db)
    if operator_id and user_id == operator_id:
        raise HTTPException(status_code=400, detail="Cannot revoke the platform operator")

    if not await offload_sync(
        _grant_admin_flags,
        store_db, user_id=user_id, authority_id=authority_id,
        granted_by=admin_id, is_admin=False, name="Platform user (admin revoked)",
    ):
        raise HTTPException(status_code=404, detail="Not found")
    logger.info("platform admin revoked: user=%s by=%s", user_id, admin_id)
    return AdminChangeResponse(status="revoked", user_id=user_id)


# =============================================================================
# Erasure
# =============================================================================

@router.post(
    "/erasure",
    responses=_errors(400, 401, 403),
    summary="Inventory or erase one artifact, or every artifact of one type in a collection",
    description=(
        "Name `artifact_id`, or `collection_id` with `content_type`. A dry run unless "
        "`apply=true`, with the inventory in the same shape either way. In a collection, only "
        "members homed there are taken; a member linked in from elsewhere, and a container, are "
        "listed under `refused` with why. Each artifact goes as `DELETE /artifacts/{id}` erases "
        "it: every version, its content blobs, edges and index entries. It runs in the server, "
        "under the store's write lock, while other requests are answered. Admin-only."
    ),
)
async def erase_scoped(
    apply: bool = Query(False, description="Execute the erasure. Omitted or false, this reports only."),
    artifact_id: Optional[str] = Query(None, description="Erase this one artifact."),
    collection_id: Optional[str] = Query(None, description="With `content_type`: the collection "
                                         "whose members of that type are erased."),
    content_type: Optional[str] = Query(None, description="With `collection_id`: the type erased."),
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
) -> dict:
    admin_id = await offload_sync(require_platform_admin, auth, store_db)
    from mantle.shard import erasure
    try:
        report = await offload_sync(
            erasure.erase_scoped, store_db, apply=apply, artifact_id=artifact_id,
            collection_id=collection_id, content_type=content_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    report["dry_run"] = not apply
    report["requested_by"] = admin_id
    logger.info("scoped erasure %s by=%s: total=%d removed=%s refused=%d",
                "APPLIED" if apply else "dry-run", admin_id, report.get("total", 0),
                report.get("removed", "-"), len(report.get("refused") or ()))
    return report


@router.post(
    "/erasure/{person_id}",
    responses=_errors(400, 401, 403),
    summary="Inventory or erase everything grounded at one person",
    description=(
        "A dry run unless `apply=true`. The inventory comes back in the same shape either "
        "way, so a dry run can be diffed against the real one. Admin-only."
    ),
)
async def erase_person(
    person_id: str,
    apply: bool = Query(False, description="Execute the erasure. Omitted or false, this reports only."),
    include_identity: bool = Query(
        False,
        description="Also remove the person artifact and, when applying, the identity record. "
                    "Off means RESET: the person stays, everything they made goes.",
    ),
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
) -> dict:
    """The front door to ``shard/erasure.py`` — the right-to-erasure primitive.

    **A dry run by default.** ``apply`` must be sent explicitly and true for anything to be
    deleted; the inventory comes back in the same shape either way, so an operator can diff a
    dry run against the real one and see exactly what changed. That ordering is the module's
    own contract: the inventory is the product, the deletion is a separate decision made by a
    human who has read it.

    ``include_identity`` chooses between two genuinely different acts. Off is a RESET — the
    person keeps their identity, everything grounded at them goes. On is a full erasure: the
    person artifact goes with it, and an applied run also drops the standalone identity record
    (email, provider subject, password hash), which lives on the identity plane and is not an
    artifact, so the erasure primitive cannot reach it.

    Erasure is defined positively — what is provably grounded at this person — so the report
    also lists what was found and deliberately left alone (``not_yours``: the commons, the
    registry, the operators). Reading "I found these and they are not yours to erase" is part
    of the answer, not noise. A container the person created that holds anything this does not
    erase is listed under ``refused`` with why, and the erasure is not complete.

    The response is an open dict rather than a declared model: it is the erasure module's own
    inventory, and pinning a schema here would silently drop any category the module learns to
    report. An erasure report that quietly omits a category is the one failure mode this
    endpoint must not have.
    """
    admin_id = await offload_sync(require_platform_admin, auth, store_db)
    if not person_id:
        raise HTTPException(status_code=400, detail="person_id required")

    from mantle.shard import erasure
    # A whole-store sweep, and on `apply` a whole-store delete. Offloaded as one call: the
    # inventory and the deletion it authorises are one operation and cannot be split.
    report = await offload_sync(
        erasure.erase, store_db, person_id, apply=apply, include_identity=include_identity
    )
    report["dry_run"] = not apply
    report["requested_by"] = admin_id

    # The identity record is a separate plane, so an applied full erasure has to say so
    # separately — reporting the artifact sweep as complete while the email row survives
    # would be the one claim this endpoint must never make.
    if include_identity and apply:
        from mantle.db import identity_backend as identity_store
        try:
            report["identity_record_removed"] = bool(identity_store.delete_person(store_db, person_id))
        except Exception:
            logger.warning("erasure: identity record delete failed for %s", person_id, exc_info=True)
            report["identity_record_removed"] = False
            report["complete"] = False

    logger.info("erasure %s for person=%s by=%s: total=%d removed=%s",
                "APPLIED" if apply else "dry-run", person_id, admin_id,
                report.get("total", 0), report.get("removed", "-"))
    return report


@router.get(
    "/backup",
    responses={**_errors(401, 403), 200: {
        "content": {"application/vnd.sqlite3": {"schema": {"type": "string", "format": "binary"}}},
        "description": "A consistent copy of the store, as one SQLite file."}},
    response_class=Response,
    summary="Download a consistent copy of the store",
    description=(
        "Admin-only. A copy of the node's store taken with SQLite's `VACUUM INTO` while it runs: "
        "the store as of one moment, never a copy of the live database file, and writers are not "
        "held. Sealed fields stay sealed. The keys are not in it; back them up apart. The content "
        "blobs (`cas/`, or the bucket) are files a backup copies as they are."
    ),
)
async def backup_store(
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    from datetime import datetime as _dt
    from starlette.responses import StreamingResponse

    from mantle.services.backup import snapshot, store_path, stream_once

    await offload_sync(require_platform_admin, auth, store_db)
    out = await offload_sync(snapshot, store_path(store_db))
    size = out.stat().st_size
    stamp = _dt.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return StreamingResponse(stream_once(out), media_type="application/vnd.sqlite3", headers={
        "Content-Disposition": 'attachment; filename="mantle-store-%s.db"' % stamp,
        "Content-Length": str(size)})


@router.get(
    "/backup/core",
    responses={**_errors(401, 403, 404), 200: {
        "content": {"application/vnd.sqlite3": {"schema": {"type": "string", "format": "binary"}}},
        "description": "A consistent copy of the core's store, as one SQLite file."}},
    response_class=Response,
    summary="Download a consistent copy of the core's store",
    description=(
        "Admin-only. A copy of the core's store (`mantle-core.db`: its nodes, versions, grants and "
        "search index) taken with SQLite's `VACUUM INTO` while it runs, recording a check value "
        "for `core.key` and `content.key` so a restore can tell its keys. Sealed fields stay sealed "
        "and the keys are not in it. 404 on a node with no core. `python -m "
        "mantle.scripts.restore --core FILE` puts it back beside the store's copy."
    ),
)
async def backup_core(
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    from datetime import datetime as _dt
    from pathlib import Path as _Path
    from starlette.responses import StreamingResponse

    from mantle.core.router import core_path
    from mantle.services.backup import CORE_KEY_NAMES, snapshot, stream_once

    await offload_sync(require_platform_admin, auth, store_db)
    source = _Path(core_path())
    if not source.is_file():
        raise HTTPException(status_code=404, detail="this node has no core store")
    out = await offload_sync(lambda: snapshot(source, key_names=CORE_KEY_NAMES))
    size = out.stat().st_size
    stamp = _dt.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return StreamingResponse(stream_once(out), media_type="application/vnd.sqlite3", headers={
        "Content-Disposition": 'attachment; filename="mantle-core-%s.db"' % stamp,
        "Content-Length": str(size)})


@router.get(
    "/metrics",
    responses={**_errors(401, 403), 200: {
        "content": {"text/plain": {"schema": {"type": "string"}}},
        "description": "Each route's latency histogram, in the Prometheus text format."}},
    response_class=Response,
    summary="Each route's latency, as Prometheus text",
    description=(
        "Admin-only. One histogram series per route template, method and status class, with "
        "buckets from 50 ms to 30 s (`services.route_metrics`). It names no id, principal or "
        "query text. The counts are this process's, from its start."
    ),
)
async def route_latency_metrics(
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    from mantle.services import route_metrics

    await offload_sync(require_platform_admin, auth, store_db)
    return Response(route_metrics.render(), media_type="text/plain; version=0.0.4")
