"""Grant management endpoints (`/grants`) — sovereign, the lattice-backed.

Direct user→user grants, invite creation + claim, list, read, revoke, accept.
Mantle owns grants in its own lattice (`db.backend`), so the whole
sharing surface lives here; Origin stays identity-only. Authorization for managing
grants is decided by `services.grant_service` (creator OR can_admin/can_share).
"""
import contextvars
import logging
import uuid
from datetime import datetime, timezone
from typing import Annotated, Callable, Dict, List, Literal, Optional, Tuple

#: Imported at module scope so `/my-access` can publish the same derived `action` enum that
#: `/artifacts/visible` does. `attenuation` is stdlib-only, so there is no cycle to defer around.
from mantle.attenuation import ACTIONS
from mantle.db import reach_journal
from mantle.db.store import Database
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status, Path
from pydantic import BaseModel, Field

from mantle.services import agent_slip
from mantle.services.dependencies import get_store_db, get_auth, AuthContext, offload_sync
from mantle.db.backend import (
    create_grant,
    get_grant_by_id,
    update_grant,
)
from mantle.entities.grant import Grant as GrantEntity, grant_is_deny, mask_of
from mantle.api.errors import ERROR_DESCRIPTIONS
from mantle.api.unknown_fields import CountsUnknownFields

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/grants", tags=["Grants"])


def keys_are_minted_at_origin() -> None:
    """A grant key is minted, given what it carries, and revoked at Origin's own page, in the
    person's Origin session (`POST /auth/me/keys`); this node applies it from
    Origin's ledger. Without the ledger, Mantle decides alone."""
    from mantle.db import reach_journal
    if reach_journal.installed():
        raise HTTPException(
            status_code=409,
            detail="keys are minted and revoked at Origin (POST /auth/me/keys), in your Origin "
                   "session; this node applies them from Origin's ledger")


#: `responses=` for one route. Declaration only, no runtime effect.
#:
#: Declaring only `422` when the handlers raise 400, 401, 403, 404 and 410 would leave a
#: generated client a case for validation failure and nothing else — including no branch for
#: `410 Gone` on a claimed or expired invite, which is the one answer on this surface a person
#: actually needs to be shown.
#:
#: Each set is derived from its handler by AST — the `HTTPException` codes reachable from
#: it — never typed from the table, with one subtraction: the four explicit `500`s are
#: not declared, because they are unreachable. `update_grant` always returns
#: the entity and `GrantEntity` defines no `__bool__`, so `if not update_grant(...)` is dead
#: in all four. Declaring a code a handler cannot produce tells every client to write a branch
#: it will never enter — the same defect as omitting one, pointed the other way.
#:
#: The prose lives in `mantle/api/errors.py`, shared with `/artifacts`. Two homes for what a
#: `404` means is what that module exists to prevent.
#: What each path id names on this surface — measured 2026-08-26, because all eight were bare
#: `str` with no description while every query parameter had one.
#:
#: The three are not interchangeable, and `grant_id` is the one that surprises: it accepts a
#: user grant, a grant key, or a bundle member. The router says so where it matters — "this path
#: reaches a grant key (`DELETE /grants/{id}` matches a key's own id) and a bundle member as
#: readily as a user grant" — and a caller reading only the parameter name would not guess it.
_GRANT_PARAM = (
    "The grant to act on. Accepts three kinds of id: an ordinary user grant, a grant key, or a "
    "bundle member — revocation reaches all three by the same path. A `404` here therefore means "
    "'no grant, key or member with this id that you may see'."
)
_KEY_PARAM = (
    "The grant KEY — the shareable credential itself, not the grant it was minted from and not a "
    "member hanging off it."
)
_MEMBER_PARAM = (
    "The member within the key named by `key_id`. Removing a member is a soft revoke that leaves "
    "the row in place: the bundle it hangs off is what stops resolving, so the member stays where "
    "it is rather than being deleted."
)


def _errors(*codes: int, ok: Optional[type] = None, ok_code: int = 200) -> dict:
    #: `ok=` documents the success body. Deliberately `responses={200:
    #: {"model": …}}` and not `response_model=`, following the `/artifacts` P-1 decision the
    #: audit points at: `response_model` filters, so a handler that returns a field the model
    #: has not caught up with would silently stop sending it. Under-describing a response is a
    #: documentation bug; silently truncating one is data loss whose symptom is a missing key
    #: nobody can trace.
    out = {c: {"description": ERROR_DESCRIPTIONS[c]} for c in codes}
    #: `ok_code`, because four of these routes answer `201` and not `200`. Declaring the body
    #: under `200` on a `status_code=201` route documents a response the route never sends and
    #: leaves the one it does send undeclared — the defect wearing a disguise. The success
    #: ratchet carries the same warning from an earlier sweep that measured 12 here instead of
    #: 16 by looking only at `200`.
    if ok is not None:
        out[ok_code] = {"model": ok}
    return out




# =============================================================================
# Request / Response Models
# =============================================================================

class ClaimInviteRequest(CountsUnknownFields):
    token: str


def _issued_person(issuer: str, name: str) -> str:
    """The user id a trusted issuer's person signs in as, from the name the issuer gives them
    (`oidc.OidcVerifier.person_id`); 400 for an issuer this node does not trust."""
    from mantle.services.oidc import get_oidc_verifier
    got = get_oidc_verifier().person_id(issuer.strip(), name)
    if not got:
        raise HTTPException(status_code=400, detail=(
            "grantee_issuer %r is not an issuer this node trusts, or names no one by %r"
            % (issuer, name)))
    return got


class CreateGrantRequest(CountsUnknownFields):
    resource_id: str
    # CRUDEASIO
    can_create: bool = False
    can_read: bool = True
    can_update: bool = False
    can_delete: bool = False
    can_invoke: bool = False
    can_add: bool = False
    can_share: bool = False
    can_admin: bool = False
    can_evict: bool = False
    #: `allow`, or `deny`: a deny forbids the actions it names, over any allow on the same verb.
    #: A direct grant only; an invite is always an allow.
    effect: Literal["allow", "deny"] = "allow"
    # Invite targeting (optional — makes this an invite grant)
    grantee_type: str = Field("user", description="`user`, `group` or `invite`.")
    grantee_id: Optional[str] = Field(None, description=(
        "The user id, or the provider group's name. Omitted for an invite."))
    #: For a person who signs in through a trusted external issuer: that issuer, and `grantee_id`
    #: is the name it gives them, their address or their subject as the issuer names people. The
    #: grant names them by the id their own sign-in derives, so it needs no identity service and
    #: reaches them before they have ever signed in.
    grantee_issuer: Optional[str] = Field(None, description=(
        "A person's issuer; grantee_id is then their email or subject there."))
    #: For a group grant, the issuer tenant the group belongs to; the granting person's own when
    #: omitted. The group's principal id is made from the two (`db.group_claims.group_id`).
    group_authority: Optional[str] = Field(None, description=(
        "A group's issuer tenant; yours when omitted."))
    target_entity: Optional[str] = Field(None, description=(
        "An invite's target, such as an email address."))
    target_entity_type: Optional[str] = None
    #: An invite's address as Origin digests it (`POST /auth/me/authority/invite-target`), in place
    #: of `target_entity`: the address never reaches Mantle, and Origin mails the invite.
    target_digest: Optional[str] = None
    max_claims: Optional[int] = Field(None, ge=1, description=(
        "How many times an invite may be claimed; once when omitted."))
    requires_identity: bool = False
    name: Optional[str] = None
    notes: Optional[str] = None
    expires_at: Optional[str] = Field(None, description="ISO 8601; never when omitted.")
    state: str = "active"
    role: Optional[str] = None
    #: The id `POST /grants/prepare` gave, and the person's proof for that entry, issued in their
    #: Origin session (`POST /auth/me/authority/grant-proof`). A direct grant or an invite takes effect only on
    #: a proof the authority accepts.
    grant_id: Optional[str] = None
    proof: Optional[str] = None
    #: An agent acting for the person (any caller with an actor) shares only on the person's
    #: permission slip for this very request (`services.agent_slip`): the signed slip, or its chain,
    #: as JSON. Without one, the request goes to the person's Inbox to sign and the grant is refused.
    permission_slip: Optional[str] = Field(None, description="An agent's share: the person's signed "
                                           "permission slip for this request, as JSON.")
    #: A share to a person (`services.person_share`): the person, and the caller's own same-as link
    #: that names this grantee by a verified sign-in handle (`GET /grants/to-person/{id}`). Both or
    #: neither; a pair that does not name the grantee is refused (400).
    via_person: Optional[str] = Field(None, description="A share to a person: the person artifact.")
    via_link: Optional[str] = Field(None, description="A share to a person: the caller's own same-as "
                                    "link that joins this grantee's verified sign-in to the person.")
    #: For a node only the core holds: the digest of the preview the owner confirmed
    #: (`POST /grants/preview`); a make whose preview no longer matches is refused (409).
    preview: Optional[str] = None
    #: No `max_length` here: a model limit answers 422 before the handler runs, and the limit is
    #: refused 400 naming it (`_require_message_within_limit`).
    message: Optional[str] = Field(None, description=(
        "A personal note for the invite mail, at most 500 characters. It arrives as plain text: "
        "anything in it shaped like a link is rewritten so no mail client links it."))


# =============================================================================
# Helpers
# =============================================================================

def _verified_sender(auth: AuthContext, store_db: Database) -> str:
    """The address an invite mail names its sender by: the person's, as their issuer verified it.

    An invite reaches a stranger's inbox, and the invitee decides whether to trust it by who sent
    it; an address the sender merely typed would let anyone sign as anyone. A person's own token
    carries it. A Key's carries none: the sender is the person who made the Key, by the address
    their issuer verified in the session that made it, which the Key keeps sealed to them
    (`artifact_tokens.sender_of`). Refused 403 before anything is recorded or mailed."""
    if getattr(auth, "token_artifact", None):
        from mantle.services import artifact_tokens
        email = (artifact_tokens.sender_of(store_db, auth) or "").strip()
        if not email:
            raise HTTPException(status_code=403, detail="this Key keeps no verified address for "
                                "the person who made it, and an invite names its sender by one: "
                                "make a new Key from a session whose email address is verified")
        return email
    email = (auth.email or "").strip()
    if not (email and auth.email_verified):
        raise HTTPException(status_code=403, detail="verify your email address first: an invite "
                            "names its sender by their verified address")
    return email


def _within_key(auth: AuthContext, store_db: Database, role: Optional[str],
                flags: Optional[Dict[str, bool]]) -> Tuple[Optional[str], Optional[Dict[str, bool]]]:
    """An invite's ``(role, flags)``, met with the actions the caller's Key holds: an invite made
    with a Key never grants what the Key may not do. A person's own token, or a Key that names no
    actions, leaves them as asked."""
    held = getattr(auth, "reach_actions", None)
    if not getattr(auth, "token_artifact", None) or not held:
        return role, flags
    from mantle.attenuation import Mask
    if flags is None:
        from mantle.services import role_presets
        flags = role_presets.permissions_for_role(store_db, role or "viewer")
    met = (Mask.from_flags(flags) & Mask.of(held)).to_flags()
    met = {f: met.get(f, False) for f in flags}
    if not any(met.values()):
        raise HTTPException(status_code=403, detail="this Key may do none of what the invite "
                            "grants, and an invite made with a Key grants no more than the Key")
    return None, met


def _require_message_within_limit(message: Optional[str]) -> None:
    """Refuse 400 an invite's personal message longer than `email_service.MESSAGE_LIMIT`."""
    from mantle.services.email_service import MESSAGE_LIMIT
    if message is not None and len(message) > MESSAGE_LIMIT:
        raise HTTPException(status_code=400, detail=f"an invite's message is at most "
                            f"{MESSAGE_LIMIT} characters; this one has {len(message)}")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


#: Grantee types whose `grantee_id` is a hashed SECRET rather than a principal id
#: (a bearer token for `grant_key`, a claim token for `invite`). Serializing one would
#: publish the stored form of a live credential to anyone who can list grants.
_SECRET_GRANTEE_TYPES = {GrantEntity.GRANTEE_GRANT_KEY, GrantEntity.GRANTEE_INVITE}


class GrantResponse(BaseModel):
    """A grant as this API returns it.

    ALL 16 OPERATIONS DECLARED AN EMPTY SUCCESS SCHEMA, so a generated client got `any` for
    every response on this surface and could not name one key it would be handed. That is the same
    defect `/artifacts` fixed as P-1, and the reasoning transfers whole.

    DECLARED, NOT ENFORCED — `responses={200: {"model": …}}`, never `response_model=`. The latter
    FILTERS: the day a handler returns a field this model has not caught up with, that field
    silently stops reaching clients. A response that is under-described is a documentation bug; one
    that is silently truncated is a data-loss bug whose symptom is a missing key nobody can trace.

    The key set is DERIVED from `Grant.__init__`, checked against a live `to_dict` — 37 fields,
    and the generator asserts the two agree rather than trusting either. `_grant_response` returns
    `to_dict()` whole, so declaring a SUBSET would have documented a smaller response than the one
    actually sent, which is the failure this is meant to end.

    Every field is Optional in the SCHEMA and that is deliberate: it describes what a client may
    receive, and a grant mid-lifecycle genuinely has `null` in most of the timestamp and
    `*_requires_identity` slots. Optionality here is not laxity — it is the honest shape.
    """

    accepted_at: Optional[str] = None
    accepted_by: Optional[str] = None
    can_add: Optional[bool] = None
    can_admin: Optional[bool] = None
    can_create: Optional[bool] = None
    can_delete: Optional[bool] = None
    can_evict: Optional[bool] = None
    can_invoke: Optional[bool] = None
    can_read: Optional[bool] = None
    can_share: Optional[bool] = None
    can_update: Optional[bool] = None
    claims_count: Optional[int] = Field(
        None,
        description="How many times an invite has been claimed, against `max_claims`.",
    )
    created_time: Optional[str] = None
    effect: Optional[str] = Field(
        None,
        description="`allow` or `deny`. A deny wins over any allow on the same verb.",
    )
    expires_at: Optional[str] = Field(
        None,
        description="ISO-8601, or `null` for a grant that does not expire on its own.",
    )
    granted_at: Optional[str] = None
    granted_by: Optional[str] = None
    grantee_id: Optional[str] = Field(
        None,
        description="Who the grant is for. `null` for a grant key or an invite: those hold a token "
                    "hash here and the router redacts it, so on those two grantee types a `null` "
                    "means withheld rather than absent.",
    )
    grantee_type: Optional[str] = None
    id: Optional[str] = None
    invoke_requires_identity: Optional[bool] = None
    key_hint: Optional[str] = Field(
        None,
        description="A non-secret fragment for recognising a grant key. Never the key.",
    )
    last_used_at: Optional[str] = None
    max_claims: Optional[int] = None
    modified_time: Optional[str] = None
    name: Optional[str] = None
    notes: Optional[str] = None
    read_requires_identity: Optional[bool] = None
    requires_identity: Optional[bool] = None
    requires_nonce: Optional[bool] = None
    resource_id: Optional[str] = None
    revoked_at: Optional[str] = None
    revoked_by: Optional[str] = None
    state: Optional[str] = Field(
        None,
        description="Lifecycle: active, revoked, expired or pending acceptance.",
    )
    target_entity: Optional[str] = None
    target_entity_type: Optional[str] = None
    write_requires_identity: Optional[bool] = None


class GrantWithClaimResponse(GrantResponse):
    """A freshly created INVITE — the grant, plus the one-time claim material.

    `claim_token` and `claim_url` are returned EXACTLY ONCE, on creation. They are not stored in
    retrievable form and no read path returns them, which is why they are a separate model rather
    than nullable fields on `GrantResponse`: a schema that offered them on every grant would invite
    a client to look for them on a read and find `null` for ever."""

    claim_token: Optional[str] = Field(None, description="The invite secret. Shown once.")
    claim_url: Optional[str] = Field(None, description="The link a person follows to claim it.")
    email_sent: Optional[bool] = Field(None, description=(
        "Whether the invitation was mailed to its address. False when it has no address, mail is "
        "not configured, or the send failed: the invite stands, and `claim_url` is to be passed on."))


class GrantKeyResponse(GrantResponse):
    """A grant key and the members it bundles."""

    members: List[GrantResponse] = Field(
        default_factory=list,
        description="The grants this key bundles. Empty for a key that bundles none.")


class GrantKeyCreatedResponse(GrantKeyResponse):
    """A grant key at creation — the only response that carries the key itself.

    Separate from `GrantKeyResponse` on purpose. The secret exists in the response to exactly
    one request and is never retrievable again; declaring it on the read model would document a
    field that is always `null` there, which teaches a client to check for something it can never
    be given."""

    key: Optional[str] = Field(
        None, description="The grant key. Returned once, at creation, and never again.")


class PreparedGrantResponse(BaseModel):
    """A grant change prepared and not written: its id, and the entry the person proves."""

    grant_id: str = Field(..., description="The id the change keeps when it is sent.")
    entry: dict = Field(..., description="The entry the change makes, as the authority sees it.")


class RevokedResponse(BaseModel):
    """What a revoke answers: the thing acted on, and the state it is now in."""

    id: Optional[str] = Field(None, description="The grant or key that was revoked.")
    state: Optional[str] = Field(None, description="Its lifecycle state after the call.")


class MyAccessResponse(BaseModel):
    """Whether this caller may perform one action on one resource.

    Answers a stranger too — see the note on the route. `allowed: false` is a real answer, not a
    refusal, which is why this operation declares no errors."""

    resource_id: Optional[str] = Field(None, description="The resource asked about, echoed back.")
    action: Optional[str] = Field(None, description="The CRUDEASIO verb asked about, echoed back.")
    allowed: Optional[bool] = Field(None, description="Whether this principal may do it.")


class InviteContextResponse(BaseModel):
    """The little a stranger holding an invite link may be told BEFORE authenticating.

    Deliberately thin. It says whether the link is live and what KIND of thing it points at,
    never what or whose — anything more would make an unauthenticated endpoint a lookup."""

    valid: Optional[bool] = Field(None, description="Whether the invite is still claimable.")
    has_target: Optional[bool] = Field(None, description="Whether it names a specific target.")
    target_type: Optional[str] = Field(None, description="The KIND of target, never its id.")


class InviteDetailsResponse(BaseModel):
    """What an AUTHENTICATED caller may learn about an invite.

    TWO BRANCHES, and the fields differ between them — which is why every field is optional and
    the shape is documented rather than enforced. A caller whose identity does not match the
    invite gets `{valid, identity_mismatch}` and none of the descriptive fields: telling them who
    granted what would answer, for someone the invite was not for, the question the invite exists
    to answer for someone it was."""

    valid: Optional[bool] = Field(None, description="Whether the invite is still claimable.")
    identity_mismatch: Optional[bool] = Field(
        None, description="Set when the invite is bound to a different identity than the caller.")
    granted_by: Optional[str] = Field(None, description="Who issued it. Absent on a mismatch.")
    name: Optional[str] = Field(None, description="Its name, if it has one. Absent on a mismatch.")
    resource_id: Optional[str] = Field(
        None, description="What it grants on. Absent on a mismatch.")


def _grant_response(grant: GrantEntity) -> dict:
    """Serialize a grant for the API, with credential material redacted."""
    data = grant.to_dict()
    if data.get("grantee_type") in _SECRET_GRANTEE_TYPES:
        data.pop("grantee_id", None)
    return data


# The handlers below are `async def` and the grant store is synchronous, so anything that
# issues more than one query runs through `offload_sync` — a whole call per hop, never a
# fragment of a transaction (`db/seq.py`). `get_grant_by_id` stays on the loop: it is
# one indexed seek, and the hop would cost more than the read.


def _invalidate_cache_for(store_db: Database, grant: GrantEntity) -> None:
    """Drop the oracle's memoized light-cone decisions for whoever *grant* affects.

    Every path in this file that changes what a grant authorizes — create, claim, accept,
    revoke — ends here, because the memo is read by every key derivation and every cell
    decryption. Revocation is the direction that matters: the ledger already says
    `revoked` while a memo entry keeps issuing content keys until its TTL lapses.

    Which principal to name is `grant_key_service.principal_ids_for`'s job and not this
    file's: for a bearer key it is the root grant's id, not `grantee_id` (which holds the
    token hash), and for a bundle member it is the root at the top of the chain. Naming
    the wrong id fails silently — the call is made, the entry stays.

    Best-effort: a stale cache is a delay for the create path, and the TTL still bounds
    it for the revoke path. Logged at warning for revocations by the caller when it is
    the security-relevant direction.
    """
    try:
        from mantle.services import grant_key_service
        grant_key_service.invalidate_for(store_db, grant)
    except Exception:
        logger.warning("grant-cache invalidation failed for grant %s", grant.id, exc_info=True)
    if grant.resource_id:
        from mantle.search.mantle.wiring import _build_oracle
        oracle = _build_oracle()
        if oracle is not None:      # principal custody: the key's wraps follow the grant now
            oracle.wrap_readers(str(grant.resource_id))


def _require_admin(auth: AuthContext, resource_id: str, store_db: Database) -> None:
    """Raise 403 unless the caller can manage grants on the resource (creator OR can_admin).

    Stays synchronous so it can be handed to `offload_sync` whole — it resolves the resource's
    creator and then walks the light cone, which is several queries, and an `HTTPException`
    raised in the worker still becomes its response.
    """
    from mantle.services import grant_service
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    if not grant_service.can_admin(store_db, auth.user_id, resource_id):
        raise HTTPException(
            status_code=403,
            detail="Only the resource creator or an admin can manage grants",
        )
    _within_reach(auth, resource_id, ("admin",), store_db)


def _within_reach(auth: AuthContext, resource_id: str, actions: tuple, store_db: Database) -> None:
    """Raise 403 unless a credential held to a reach (a Key's token, a timer's or an agent
    session's delegation) carries one of ``actions`` on the resource: the person's own rights are
    its ceiling, never its measure. A person's own session holds no reach and passes."""
    if getattr(auth, "job_reach", None) is None:
        return
    from mantle.services.dependencies import check_access
    for action in actions:
        try:
            check_access(auth, resource_id, action, store_db)
            return
        except HTTPException:
            continue
    raise HTTPException(status_code=403, detail="this credential's reach does not carry "
                        f"{' or '.join(actions)} on the resource")


async def _grant_for(store_db: Database, auth: AuthContext, grant_id: str, *,
                     mine: Callable[[GrantEntity], bool] = lambda grant: False,
                     detail: str = "Grant not found") -> GrantEntity:
    """The grant ``grant_id``, when the caller may act on it: ``mine(grant)`` holds for them, or
    they administer its resource. Otherwise one 404, the same whether or not the grant exists, so
    a caller learns nothing of the grants it cannot act on, neither their ids nor their state."""
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    grant = get_grant_by_id(store_db, grant_id)
    if grant is not None and not mine(grant):
        try:
            await offload_sync(_require_admin, auth, grant.resource_id, store_db)
        except HTTPException as exc:
            if exc.status_code != 403:
                raise
            grant = None
    if grant is None:
        raise HTTPException(status_code=404, detail=detail)
    return grant


def _require_artifact_grant(auth: AuthContext, body, store_db: Database) -> None:
    """Raise unless the caller may give the parent artifact (`grantee_id`) these actions on the
    child (`resource_id`), by the ledger's rule (`prism.trust.rules._decide_artifact_grant`): allow
    only, of create, read, update, invoke or add, reaching each on the child and update on the
    parent. Reaching is what `check_access` answers, a container's grant conducting to its members,
    as the rule's `rc.reaches` reads it: a person holds what is in their workspace through their
    grant on the workspace, not through one on each artifact. The authority decides it again on
    the person's proof."""
    from mantle.services.dependencies import check_access
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    actions = [a for a in ("create", "read", "update", "delete", "invoke", "add", "share",
                           "admin", "evict") if getattr(body, f"can_{a}", False)]
    if (body.effect != GrantEntity.EFFECT_ALLOW or not actions
            or not set(actions) <= set(GrantEntity.ARTIFACT_ACTIONS)):
        raise HTTPException(status_code=400, detail="an artifact holds create, read, update, "
                            "invoke or add on another, allow only")
    if body.grantee_id == body.resource_id:
        raise HTTPException(status_code=400, detail="an artifact holds no grant on itself")

    def reaches(resource_id: str, action: str) -> bool:
        # A node only the core holds is reached as the core answers.
        from mantle.core import bridge
        core = bridge.core_session(auth, store_db, resource_id)
        if core is not None:
            return bridge.allows(core, resource_id, action)
        try:
            check_access(auth, resource_id, action, store_db)
            return True
        except HTTPException:
            return False

    missing = [a for a in actions if not reaches(body.resource_id, a)]
    if missing:
        raise HTTPException(status_code=403, detail=f"you hold no {missing[0]} on the child")
    if not reaches(str(body.grantee_id), "update"):
        raise HTTPException(status_code=403, detail="you hold no update on the parent")


def _require_some_hold(auth: AuthContext, resource_id: str, store_db: Database) -> None:
    """Raise 403 unless the caller holds some allowed action on the resource — what a key of
    theirs may carry there, clamped to exactly that."""
    from mantle.services import grant_service
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    if not any(grant_service.effective_flags(store_db, auth.user_id, resource_id).values()):
        raise HTTPException(status_code=403, detail="You hold nothing on this resource for a key to carry")


def _require_share_or_admin(auth: AuthContext, resource_id: str, store_db: Database) -> None:
    """Raise 403 unless the caller can create invites (creator OR can_share/can_admin)."""
    from mantle.services import grant_service
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    if not grant_service.can_share(store_db, auth.user_id, resource_id):
        raise HTTPException(
            status_code=403,
            detail="You need share or admin permission on this resource",
        )
    _within_reach(auth, resource_id, ("share", "admin"), store_db)


# =============================================================================
# Endpoints
# =============================================================================

# An invite's context, details and claim are Origin's (round 13): Origin makes the invite for one
# address and mails its link, and the claim page asks Origin, in the person's Origin session. No
# route here takes an invite's raw claim token.


@router.get("/mine-sent",
    responses=_errors(401, ok=List[GrantResponse]),
)
async def list_invites_sent_endpoint(
    include_revoked: bool = Query(False, description="Include revoked / exhausted invites."),
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """List invite grants the caller has created (claim tokens never exposed)."""
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    from mantle.services import grant_service
    grants = await offload_sync(
        grant_service.list_invites_sent, store_db, auth.user_id,
        include_revoked=include_revoked,
    )
    return [_grant_response(g) for g in grants]


#: Set while `POST /grants/prepare` runs the create path: it stops before the write.
_preparing: contextvars.ContextVar[bool] = contextvars.ContextVar("grant_preparing", default=False)


class RequireSlipRequest(BaseModel):
    on: str = Field(..., description="The artifact the write is on: the resource, or the authorizer a send goes through.")
    op: str = Field(..., description="The write: `send`, `grant` and the like.")
    args: Dict = Field(default_factory=dict, description="The request's arguments, which the slip names by their digest.")
    permission_slip: Optional[str] = Field(None, description="The person's signed slip for it, as JSON.")


@router.post("/require-slip", status_code=status.HTTP_204_NO_CONTENT, responses=_errors(401, 403))
async def require_slip_endpoint(body: RequireSlipRequest, auth: AuthContext = Depends(get_auth),
                                store_db: Database = Depends(get_store_db)):
    """Whether a write that leaves the person's store (a send) may go: always in their own session;
    for an agent acting for them, only on their permission slip for this request
    (`services.agent_slip`). Without one the request is put in their Inbox to sign and this answers
    403 `slip_required`, naming it. A service asks this before such a write, and writes only on 204."""
    from mantle.services import agent_slip
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    try:
        await offload_sync(agent_slip.require, store_db, auth, body.on, body.op, body.args,
                           body.permission_slip)
    except agent_slip.SlipRequired as refused:
        raise HTTPException(status_code=403, detail={"error": "slip_required", "message": str(refused),
                                                     "request": refused.request})
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/prepare", responses=_errors(400, 401, 403, ok=PreparedGrantResponse))
async def prepare_grant_endpoint(
    body: CreateGrantRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """The entry a direct grant or an invite would make, and its id, with nothing written. The
    person proves that entry in their Origin session (`POST /auth/me/authority/grant-proof`) and
    sends the grant again with `grant_id` and `proof`. An invite's claim token comes from its id
    (`grant_service.prepared_claim_token`), so it is shown only once the invite is made."""
    held = _preparing.set(True)
    try:
        return await create_grant_endpoint(body, auth, store_db)
    finally:
        _preparing.reset(held)


@router.post("/{grant_id}/prepare-revoke",
    responses=_errors(401, 403, 404, ok=PreparedGrantResponse))
async def prepare_revoke_endpoint(
    grant_id: Annotated[str, Path(description=_GRANT_PARAM)],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """The entry revoking a grant would make, with nothing written: proved as for a grant, then
    sent as `DELETE /grants/{grant_id}` with the proof in `X-Grant-Proof`."""
    grant = await _grant_for(store_db, auth, grant_id)
    return {"grant_id": grant_id,
            "entry": reach_journal.grant_entry(grant, state=GrantEntity.STATE_REVOKED)}


class ChangeGrantRequest(CountsUnknownFields):
    """The actions and expiry a grant is changed to. A field left out keeps the grant's own value;
    `expires_at` sent as `null` makes the grant not expire on its own."""

    can_create: Optional[bool] = None
    can_read: Optional[bool] = None
    can_update: Optional[bool] = None
    can_delete: Optional[bool] = None
    can_invoke: Optional[bool] = None
    can_add: Optional[bool] = None
    can_share: Optional[bool] = None
    can_admin: Optional[bool] = None
    can_evict: Optional[bool] = None
    expires_at: Optional[str] = Field(
        None, description="ISO-8601, or `null` for a grant that does not expire on its own. Left "
                          "out, the grant keeps its expiry.")


def _expiry(value: Optional[str]) -> Optional[str]:
    """`value` as a stored expiry: None, or an ISO-8601 time with its zone (UTC when none is
    given). Anything else is 422."""
    if value is None or not str(value).strip():
        return None
    try:
        at = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except ValueError:
        raise HTTPException(status_code=422, detail="expires_at is an ISO-8601 time or null")
    return (at if at.tzinfo else at.replace(tzinfo=timezone.utc)).isoformat()


async def _changed(grant_id: str, body: ChangeGrantRequest, auth: AuthContext,
                   store_db: Database) -> GrantEntity:
    """The grant as the change makes it, not written: admin on its resource, an active direct
    grant, and an allow narrowed to what the caller holds (`clamp_grant_to_issuer`), so a proved
    change never gives more than the person may."""
    from mantle.services import grant_service

    grant = await _grant_for(store_db, auth, grant_id)
    if grant.state != GrantEntity.STATE_ACTIVE or grant.grantee_type not in (
            GrantEntity.GRANTEE_USER, GrantEntity.GRANTEE_GROUP):
        raise HTTPException(status_code=409, detail="only an active direct grant changes its "
                            "actions; revoke it and make another")
    for flag, value in body.model_dump(exclude_none=True, exclude={"expires_at"}).items():
        setattr(grant, flag, bool(value))
    if "expires_at" in body.model_fields_set:
        grant.expires_at = _expiry(body.expires_at)
    grant.modified_time = _now_iso()
    return await offload_sync(grant_service.clamp_grant_to_issuer, store_db, grant, auth.user_id)


@router.post("/{grant_id}/prepare-change",
    responses=_errors(401, 403, 404, 409, ok=PreparedGrantResponse))
async def prepare_change_endpoint(
    grant_id: Annotated[str, Path(description=_GRANT_PARAM)],
    body: ChangeGrantRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """The entry changing a grant's actions or expiry would make, with nothing written: proved as for a
    grant, then sent as `PATCH /grants/{grant_id}` with the same body and the proof in
    `X-Grant-Proof`."""
    grant = await _changed(grant_id, body, auth, store_db)
    return {"grant_id": grant_id, "entry": reach_journal.grant_entry(grant)}


def _core_preview(auth: AuthContext, resource_id: str, store_db: Database) -> Optional[dict]:
    """The core's preview of `resource_id` when it is a node only the core holds, else None."""
    from mantle.core import bridge, share_preview
    from mantle.core.router import open_core
    if not bridge.core_only(store_db, resource_id):
        return None
    return share_preview.preview(store_db, open_core(), resource_id)


def _require_core_preview(auth: AuthContext, body, store_db: Database) -> None:
    """A make on a node only the core holds that names a preview is made on that picture alone."""
    if not body.preview:
        return
    seen = _core_preview(auth, body.resource_id, store_db)
    if seen is not None and seen["preview"] != body.preview:
        raise HTTPException(status_code=409, detail="what is shared there changed since the preview "
                            "was shown; show it again")


class PreviewRequest(BaseModel):
    resource_id: str


class PreviewDetail(BaseModel):
    id: str
    creator: str = ""
    created_at: Optional[str] = None
    members: int = 0
    grantees: int = 0


class PreviewGrantee(BaseModel):
    resource_id: str
    grantee_id: str
    grantee_type: str
    effect: str
    actions: List[str] = Field(default_factory=list)
    target_kind: Optional[str] = None


class PreviewResponse(BaseModel):
    """Origin's preview shape: the item, its parents nearest first, the active grants on them, and
    the digest a make names."""
    resource_id: str
    parents: List[str] = Field(default_factory=list)
    parent_details: List[PreviewDetail] = Field(default_factory=list)
    resource_detail: PreviewDetail
    grantees: List[PreviewGrantee] = Field(default_factory=list)
    preview: str


@router.post("/preview", responses=_errors(401, 403, 404, ok=PreviewResponse))
async def preview_endpoint(
    body: PreviewRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """What the owner of a node only the core holds is shown before sharing it: its parents, the
    active grants on it and on them, and the digest a make names (`core/share_preview.py`), in the
    shape Origin answers for an item its replica holds. 404 for any other item: Origin answers
    those."""
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    await offload_sync(_require_share_or_admin, auth, body.resource_id, store_db)
    seen = await offload_sync(_core_preview, auth, body.resource_id, store_db)
    if seen is None:
        raise HTTPException(status_code=404, detail="Origin previews this item")
    return seen


class OriginClaimRequest(BaseModel):
    #: sha256 of the invite token, as Mantle stores it. Always present: an Accept in the app
    #: carries no token, and Origin keeps only this hash.
    invite_hash: str
    principal_id: str
    address_digest: str = ""
    #: The raw token, when the claimant came by the mailed link. It must hash to invite_hash.
    token: Optional[str] = None


@router.post("/claim/origin", status_code=status.HTTP_201_CREATED,
    responses=_errors(401, 403, 404, 410, ok=GrantResponse, ok_code=201),
)
async def claim_for_origin_endpoint(
    body: OriginClaimRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """A claim Origin hands over for an invite it keeps as a record about the person: the
    claimant's principal and the digest of their verified address, as Origin vouches for them,
    and the invite's hash, with the token when the claimant came by the mailed link. The invite
    and its reach are Mantle's: the hash finds Mantle's own invite and the grant is written
    here, never at Origin. Origin's service identity only."""
    if auth.principal_type != "service" or auth.authority != "origin":
        raise HTTPException(status_code=403, detail="Only Origin hands over a claim")
    from mantle.services.grant_key_service import hash_token
    if body.token is not None and hash_token(body.token) != body.invite_hash:
        raise HTTPException(status_code=403, detail="The token does not match the invite")
    from mantle.services import grant_service
    from mantle.services.grant_service import InviteNotFound, InviteExhausted, InviteIdentityMismatch
    try:
        created = await offload_sync(grant_service.claim_invite, store_db, body.principal_id,
                                     "", "", body.address_digest, body.invite_hash)
    except InviteIdentityMismatch as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except InviteExhausted as exc:
        raise HTTPException(status_code=410, detail=str(exc))
    except InviteNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    _invalidate_cache_for(store_db, created)
    return _grant_response(created)


@router.post("/claim", status_code=status.HTTP_201_CREATED,
    responses=_errors(401, 403, 404, 410, ok=GrantResponse, ok_code=201),
)
async def claim_invite_endpoint(
    body: ClaimInviteRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Claim an invite grant by presenting the raw invite token."""
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    from mantle.services import grant_service
    from mantle.services.grant_service import InviteNotFound, InviteExhausted, InviteIdentityMismatch
    try:
        # The address is passed only if the issuer vouched for it. Unverified, it is a string the
        # user chose, and matching an invite on it would let anyone claim an invite addressed to
        # anyone else. Withheld, an email or domain invite does not match.
        _claimant_email = auth.email if getattr(auth, "email_verified", False) else ""
        created = await offload_sync(
            grant_service.claim_invite, store_db, auth.user_id, body.token, _claimant_email
        )
    except InviteIdentityMismatch as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except InviteExhausted as exc:
        raise HTTPException(status_code=410, detail=str(exc))
    except InviteNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    # The claimant now holds a grant they did not hold a moment ago, and a memo entry warmed
    # by their own pre-claim request would keep refusing them for the rest of the TTL — the
    # claim → open-the-resource sequence is one click, well inside it.
    _invalidate_cache_for(store_db, created)
    return _grant_response(created)


#: A page of `GET /grants` holds this many grants unless the caller asks for fewer, and never more
#: than `LIST_LIMIT_MAX`.
LIST_LIMIT = 50
LIST_LIMIT_MAX = 200


def _grants_to_list(store_db: Database, auth: AuthContext, resource_id: Optional[str],
                    grantee: Optional[str], grantee_type: str) -> list:
    """The grants the caller may see listed: every grant on a resource they administer, or a
    grantee's grants on the resources among them that they administer, oldest first; or, when the
    grantee is the caller, what is shared with them: the active grants that reach them, their
    groups' included, that someone else made, newest first."""
    from mantle.db.backend import (get_active_grants_for_grantee, get_grants_for_collection,
                                   get_grants_for_grantee)
    from mantle.services import grant_service

    if grantee and grantee == auth.user_id and grantee_type == "user":
        shared = [g for g in get_active_grants_for_grantee(store_db, grantee, "user")
                  if g.granted_by != grantee]
        return sorted(shared, key=lambda g: (str(g.created_time or ""), str(g.id)), reverse=True)
    if resource_id:
        _require_admin(auth, resource_id, store_db)
        grants = get_grants_for_collection(store_db, resource_id)
    else:
        held = get_grants_for_grantee(store_db, grantee, grantee_type)
        administered: dict = {}
        grants = [g for g in held if administered.setdefault(
            g.resource_id, grant_service.can_admin(store_db, auth.user_id, g.resource_id))]
        if not grants:
            raise HTTPException(status_code=403,
                                detail="You administer none of the resources this grantee holds grants on")
    return sorted(grants, key=lambda g: (str(g.created_time or ""), str(g.id)))


@router.get("",
    responses=_errors(400, 401, 403, ok=List[GrantResponse]),
)
async def list_grants_endpoint(
    response: Response = None,
    resource_id: Annotated[Optional[str], Query(description="List the grants on this resource")] = None,
    grantee: Annotated[Optional[str], Query(description="Or list the grants naming this grantee")] = None,
    grantee_type: Annotated[str, Query(description="The grantee's type, with `grantee`")] = "user",
    limit: Annotated[int, Query(ge=1, le=LIST_LIMIT_MAX, description="Grants per page")] = LIST_LIMIT,
    after: Annotated[Optional[str], Query(description="The last grant id of the page before")] = None,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """List grants, one page at a time: those on a resource (`resource_id`), which only its
    creator or an admin of it may list, or those naming a grantee (`grantee`), each on a resource
    the caller administers; a caller who administers none of them is refused. Oldest first. The
    caller naming themselves as `grantee` gets what is shared with them instead: the active grants
    that reach them, their groups' included, made by someone else, newest first, each with its
    `granted_by`. When more remain, the `Link` header names the next page (`rel="next"`, its
    `after`)."""
    page, more = await grant_list(store_db, auth, resource_id=resource_id, grantee=grantee,
                                  grantee_type=grantee_type, limit=limit, after=after)
    if more and response is not None:
        by = f"resource_id={resource_id}" if resource_id else f"grantee={grantee}&grantee_type={grantee_type}"
        response.headers["Link"] = f'</grants?{by}&limit={limit}&after={page[-1]["id"]}>; rel="next"'
    return page


async def grant_list(store_db: Database, auth: AuthContext, *, resource_id: Optional[str] = None,
                     grantee: Optional[str] = None, grantee_type: str = "user",
                     limit: int = LIST_LIMIT, after: Optional[str] = None):
    """One page of the grants `GET /grants` lists, and whether more remain: the op its route and
    the `list_grants` tool both call."""
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    if bool(resource_id) == bool(grantee):
        raise HTTPException(status_code=400, detail="Name one of resource_id or grantee")
    grants = await offload_sync(_grants_to_list, store_db, auth, resource_id, grantee, grantee_type)
    start = 0
    if after:
        ids = [str(g.id) for g in grants]
        if after not in ids:
            raise HTTPException(status_code=400, detail="after names no grant in this list")
        start = ids.index(after) + 1
    page = grants[start:start + limit]
    return [_grant_response(g) for g in page], start + limit < len(grants)


class ReadReceiptResponse(BaseModel):
    """One read of a collection's content by someone other than its owner, through a grant."""
    id: int = Field(..., description="The receipt's id; pass the last one as `before` for older ones.")
    collection_id: str = Field(..., description="The collection the artifact was read in.")
    artifact_id: str = Field(..., description="The artifact whose content was read.")
    reader_id: str = Field(..., description="Who read it: a person, or a key acting for one.")
    reader_type: str = Field(..., description="`user` or `grant_key`.")
    at: str = Field(..., description="When, in UTC.")


@router.get("/receipts",
    responses=_errors(401, 403, ok=List[ReadReceiptResponse]),
)
async def list_read_receipts_endpoint(
    resource_id: Annotated[str, Query(description="The collection whose reads to list")],
    limit: Annotated[int, Query(ge=1, le=LIST_LIMIT_MAX, description="Receipts per page")] = LIST_LIMIT,
    before: Annotated[Optional[int], Query(description="The last receipt id of the page before")] = None,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """The reads others made of a collection's content through a grant, newest first: who read
    which artifact, and when, with nothing of what they asked. Only the collection's creator or an
    admin of it may list them."""
    return await receipt_list(store_db, auth, resource_id, limit=limit, before=before)


async def receipt_list(store_db: Database, auth: AuthContext, resource_id: str, *,
                       limit: int = LIST_LIMIT, before: Optional[int] = None) -> List[dict]:
    """One page of `GET /grants/receipts`: the op its route and the `list_read_receipts` tool both
    call."""
    from mantle.db import read_receipts
    await offload_sync(_require_admin, auth, resource_id, store_db)
    return await offload_sync(read_receipts.list_for, store_db, resource_id, limit=limit,
                              before=before)


#: No `responses=` here, and that is the measured answer, and it asks
#: in as many words that this asymmetry is never "tidied up by someone matching it to its
#: fifteen siblings". This is that note.
#:
#: It raises nothing. The missing auth guard is load-bearing rather than forgotten: a
#: request with no credentials becomes an anonymous principal and is answered by the access
#: rules — "may this principal do this?" is a question a stranger is entitled to ask about
#: itself, and the honest answer is `false`, not `401`. Declaring a 401 here would advertise
#: a refusal this endpoint deliberately does not make.
class RoleResponse(BaseModel):
    name: str = Field(..., description="The role preset's name, as `role` takes it.")
    actions: List[str] = Field(..., description="The CRUDEASIO actions the role grants, in "
                                                "the vocabulary's order.")


class RolesResponse(BaseModel):
    roles: List[RoleResponse]


def roles(db: Optional[Database] = None) -> List[dict]:
    """Every Role with the actions it grants, fewest actions first (`services.role_presets`)."""
    from mantle.services import role_presets
    return [{"name": name, "actions": [a for a in ACTIONS if preset.get(f"can_{a}")]}
            for name, preset in role_presets.presets(db).items()]


#: Registered before `/{grant_id}`, which would otherwise take `roles` as a grant id.
@router.get("/roles", responses=_errors(401, ok=RolesResponse))
async def list_roles(auth: AuthContext = Depends(get_auth), store_db: Database = Depends(get_store_db)):
    """The role presets a share or invite offers, each with the actions it grants. A client
    names a grant by the role whose actions it holds exactly, and sends the role's actions."""
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    return {"roles": await offload_sync(roles, store_db)}


@router.get("/my-access",
    #: Success only — no error codes, and that is C-3's measured answer, not an omission.
    responses=_errors(ok=MyAccessResponse),
)
async def my_access_endpoint(
    resource_id: str = Query(..., description="Resource to evaluate"),
    action: str = Query(
        ...,
        #: Was "(read/update/invoke/…)" — three of the nine, with an ellipsis for the rest.
        #: `check_access` rejects anything outside `ACTIONS` with `400 Unknown action`, so an
        #: unpublished vocabulary is a 400 the caller could not have avoided. Derived, never typed.
        description=(
            "CRUDEASIO action to evaluate. Permitted values, published as this parameter's "
            "enum: " + ", ".join(ACTIONS) + "."
        ),
        json_schema_extra={"enum": list(ACTIONS)},
    ),
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """The caller's effective verdict for ONE action on ONE resource — server-derived.

    Serves crystal's op-level `requires_grant` gate: the gateway needs to ask "may the CALLER do X
    here", and grant listing alone can't answer it (it's admin-only, and effective access is a
    light-cone computation that must never be re-derived client-side). This delegates to
    `check_access` — the same chokepoint every enforcing route uses, so the verdict here can never
    drift from the verdict at the data path. Denial and nonexistence both return allowed=false — no
    existence oracle."""
    from mantle.core import bridge
    from mantle.services.dependencies import check_access
    try:
        core = await offload_sync(bridge.core_session, auth, store_db, resource_id)
    except HTTPException:
        core = None
    if core is not None:
        allowed = await offload_sync(bridge.allows, core, resource_id, action)
        return {"resource_id": resource_id, "action": action, "allowed": allowed}
    try:
        await offload_sync(check_access, auth, resource_id, action, store_db)
        allowed = True
    except HTTPException:
        allowed = False
    return {"resource_id": resource_id, "action": action, "allowed": allowed}


@router.post("", status_code=status.HTTP_201_CREATED,
    responses=_errors(400, 401, 403, ok=GrantWithClaimResponse, ok_code=201),
)
async def create_grant_endpoint(
    body: CreateGrantRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Create a new grant or invite.

    - Invite grants (``grantee_type == "invite"``) need can_share OR can_admin.
    - Direct user→user grants need can_admin (they bypass the claim/identity flow).
    """
    return await grant_issue(store_db, auth, body)


def _require_agent_slip(store_db: Database, auth: AuthContext, body: Optional[CreateGrantRequest]) -> None:
    """An agent's grant or invite goes through only on the person's slip for the request ``body``;
    without one the request is put in the person's Inbox and refused (403, naming the request)."""
    from mantle.services import agent_slip
    if agent_slip.agent(auth) is None:
        return
    if body is None:
        raise HTTPException(status_code=403, detail="an agent's grant goes through only on a request "
                            "the person's slip can name")
    try:
        agent_slip.require(store_db, auth, body.resource_id, "grant",
                           agent_slip.arguments(body, ("grant_id", "proof", "permission_slip")),
                           body.permission_slip)
    except agent_slip.SlipRequired as refused:
        raise HTTPException(status_code=403, detail={"error": "slip_required", "message": str(refused),
                                                     "request": refused.request})


def _require_through_person(auth: AuthContext, body: CreateGrantRequest, grantee_id: str) -> None:
    """A grant that says it came through a person names a grantee the caller's own same-as link
    joins to that person by a verified sign-in handle; anything else is refused (400)."""
    from mantle.services import person_share
    ok = (body.grantee_type == GrantEntity.GRANTEE_USER and body.via_person and body.via_link
          and (body.via_link, grantee_id) in person_share.signed_in_principals(auth.user_id,
                                                                               body.via_person))
    if not ok:
        raise HTTPException(status_code=400, detail="via_person and via_link name a person and the "
                            "caller's own same-as link that joins this grantee's verified sign-in")


class ToPersonGrantee(BaseModel):
    principal: str = Field(..., description="The principal a verified sign-in handle names.")
    via_link: str = Field(..., description="The caller's own same-as link it comes through.")


class ToPersonHandle(BaseModel):
    channel: str
    value: str
    via_link: str = Field(..., description="The caller's own same-as link that joins it.")


class ToPersonOwed(BaseModel):
    resource_id: str
    principal: str
    via_link: str
    flags: Dict[str, bool] = Field(..., description="The actions the share gave, as can_* flags.")


class ToPersonResponse(BaseModel):
    person: str
    grantees: List[ToPersonGrantee]
    invitable: List[ToPersonHandle] = Field(..., description="The person's handles the caller's joins "
                                            "give that no proof has verified: an invite goes to one, "
                                            "and its claim joins the claimant's sign-in.")
    owed: List[ToPersonOwed] = Field(..., description="The caller's shares to this person that a "
                                     "sign-in joined since does not hold yet: one grant each.")


@router.get("/to-person/{person_id}", responses=_errors(401, 404, ok=ToPersonResponse))
async def to_person_endpoint(
    person_id: Annotated[str, Path(description="The person artifact a share is made to.")],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Whom a share to this person reaches: each principal a verified sign-in handle names
    through the caller's own same-as links, with that link, and each unverified handle an invite
    can go to. The web makes one grant to each
    (`POST /grants` with `via_person` and `via_link`), on the person's proof as for any grant, and
    makes each owed grant the same way: a sign-in joined after a share extends it."""
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    from mantle.core.service import NotFound
    from mantle.services import person_share
    try:
        joined = await offload_sync(person_share.joined_handles, auth.user_id, person_id)
    except (NotFound, LookupError):
        raise HTTPException(status_code=404, detail="no such person")
    found = person_share.signed_in(joined)
    invitable = [{"channel": str(h["channel"]), "value": str(h["value"]), "via_link": link}
                 for link, h in joined if h.get("verified") is not True
                 and h.get("channel") != person_share.SIGN_IN and h.get("value") and h.get("channel")]
    owed = await offload_sync(lambda: person_share.owed(store_db, sharer=auth.user_id,
                                                        person_id=person_id))
    return {"person": person_id, "grantees": [{"principal": p, "via_link": link} for link, p in found],
            "invitable": invitable, "owed": owed}


async def grant_issue(store_db: Database, auth: AuthContext, body: CreateGrantRequest):
    """The grant or invite `POST /grants` makes: the op its route and the `issue_grant` tool both
    call."""
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    # A narrowed delegation (Ember's, a persona's) makes no grant at all: sharing happens only in
    # the person's own session (review 11).
    from mantle.services.dependencies import is_narrowed
    if is_narrowed(auth):
        raise HTTPException(status_code=403, detail="a narrowed delegation makes no grant; "
                            "sharing happens only in the person's own session")

    await offload_sync(_require_core_preview, auth, body, store_db)
    if body.grantee_type == GrantEntity.GRANTEE_INVITE:
        if body.effect != GrantEntity.EFFECT_ALLOW:
            raise HTTPException(status_code=400, detail="an invite is an allow; a deny is a direct "
                                "grant that names its grantee")
        await offload_sync(_require_share_or_admin, auth, body.resource_id, store_db)
        from_email = await offload_sync(_verified_sender, auth, store_db)
        _require_message_within_limit(body.message)
        from mantle.services import grant_service

        target_email = None
        if (body.target_entity_type or "").lower() == "email":
            target_email = body.target_entity
        digest = (body.target_digest or "").strip().lower() or None
        if digest is not None:
            if target_email or (body.target_entity_type or "").lower() != "email"                     or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise HTTPException(status_code=400, detail="target_digest is an email address's "
                                    "64-hex digest, sent in place of the address")

        # A named role, else the role that grants exactly the actions asked, else exactly those
        # actions: an invite never grants other actions than the person asked for.
        role = body.role or _role_from_bits(body, store_db)
        asked = {f: bool(getattr(body, f)) for f in _INVITE_FLAGS}
        flags = asked if role is None and any(asked.values()) else None
        role, flags = _within_key(auth, store_db, role, flags)
        # Last of the checks, so the person is asked only for what would otherwise go through.
        await offload_sync(_require_agent_slip, store_db, auth, body)
        invite = dict(user_id=auth.user_id, resource_id=body.resource_id,
                      role=role or "viewer", flags=flags,
                      target_email=target_email, target_digest=digest,
                      max_claims=body.max_claims if body.max_claims is not None else 1,
                      name=body.name, notes=body.notes, expires_at=body.expires_at,
                      via_person=body.via_person, via_link=body.via_link)
        try:
            if _preparing.get():
                grant, _ = await offload_sync(grant_service.invite_grant, store_db,
                                              grant_id=str(uuid.uuid4()), **invite)
                return {"grant_id": grant.id, "entry": reach_journal.grant_entry(grant)}
            with reach_journal.proof(**({"person": body.proof} if body.proof else {})):
                created, raw_token = await offload_sync(
                    grant_service.create_invite, store_db, grant_id=body.grant_id, **invite)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        email_sent = bool(target_email) and await offload_sync(
            grant_service.send_invite_email, store_db, auth.user_id, body.resource_id,
            target_email, raw_token, body.message, from_email=from_email)
        response = _grant_response(created)
        response["claim_token"] = raw_token
        response["claim_url"] = grant_service.build_claim_url(raw_token)
        response["email_sent"] = email_sent
        return response

    # A direct grant names its grantee, and is issued as every direct grant is (`issue`).
    if not (body.grantee_id or "").strip():
        raise HTTPException(status_code=400, detail="a direct grant names its grantee (grantee_id)")
    grantee_id = body.grantee_id or ""
    if body.grantee_type == GrantEntity.GRANTEE_GROUP:
        # A provider group, named within its issuer tenant: its members reach the resource while
        # their tokens' groups claim names it (`db.group_claims`).
        from mantle.db import group_claims
        tenant = (body.group_authority or auth.authority or "").strip()
        if not tenant:
            raise HTTPException(status_code=400, detail="a group grant names the group's issuer "
                                "tenant (group_authority)")
        grantee_id = group_claims.group_id(tenant, grantee_id.strip())
    elif body.grantee_issuer:
        grantee_id = _issued_person(body.grantee_issuer, grantee_id)
    if (body.via_person or body.via_link) and body.grantee_type != GrantEntity.GRANTEE_INVITE:
        await offload_sync(_require_through_person, auth, body, grantee_id)

    now = _now_iso()
    grant = GrantEntity(
        id=body.grant_id or str(uuid.uuid4()),
        resource_id=body.resource_id,
        grantee_type=body.grantee_type,
        grantee_id=grantee_id,
        granted_by=auth.user_id,
        can_create=body.can_create,
        can_read=body.can_read,
        can_update=body.can_update,
        can_delete=body.can_delete,
        can_invoke=body.can_invoke,
        can_add=body.can_add,
        can_share=body.can_share,
        can_admin=body.can_admin,
        can_evict=body.can_evict,
        effect=body.effect,
        requires_identity=body.requires_identity,
        target_entity=body.target_entity,
        target_entity_type=body.target_entity_type,
        max_claims=body.max_claims,
        state=body.state,
        name=body.name,
        notes=body.notes,
        via_person=body.via_person,
        via_link=body.via_link,
        granted_at=now,
        expires_at=body.expires_at,
        created_time=now,
        modified_time=now,
    )
    with reach_journal.proof(**({"person": body.proof} if body.proof else {})):
        grant = await offload_sync(issue, store_db, auth, grant, body)
    if _preparing.get():
        return {"grant_id": grant.id, "entry": reach_journal.grant_entry(grant)}
    return _grant_response(grant)


def issue(store_db: Database, auth: AuthContext, grant: GrantEntity,
          asked: Optional[CreateGrantRequest] = None) -> GrantEntity:
    """Issue the direct grant ``grant`` as ``auth``: the one path every direct grant takes, a
    person's request (`grant_issue`, which passes it as ``asked``) and a sharing zone's
    (`services.zones`, as its maker) alike.

    Refused (403) unless ``auth`` administers the resource (`_require_admin`); an artifact's grant
    on another is the ledger's own rule instead (`_require_artifact_grant`). An agent's is refused
    without the person's slip for ``asked`` (`_require_agent_slip`). Then narrowed to what
    ``auth`` holds there, pending on a node whose origin signs grants until the origin signs it
    (`mesh.home_lane.signed_requests`), and written, its grantee's cached reach dropped. While a
    grant is only prepared (`_preparing`) it is returned unwritten."""
    if grant.grantee_type == GrantEntity.GRANTEE_ARTIFACT:
        _require_artifact_grant(auth, grant, store_db)
    else:
        _require_admin(auth, grant.resource_id, store_db)
    _require_agent_slip(store_db, auth, asked)

    from mantle.mesh.authority import signs_elsewhere
    from mantle.services import grant_service
    if grant.state == GrantEntity.STATE_ACTIVE and signs_elsewhere():
        grant.state = GrantEntity.STATE_PENDING
    # `_require_admin` answers whether this caller may manage grants here and says nothing about
    # how much they may hand out: without this clamp, `can_admin` mints every other right. An
    # artifact's grant was checked action by action against what the caller reaches; the clamp
    # reads only grants on the resource itself, so it would cut an action held through a container.
    if grant.grantee_type != GrantEntity.GRANTEE_ARTIFACT:
        grant = grant_service.clamp_grant_to_issuer(store_db, grant, auth.user_id)
    if not grant_is_deny(grant) and not mask_of(grant):
        raise HTTPException(status_code=403, detail="the issuer holds none of the actions asked")
    if _preparing.get():
        return grant
    created = create_grant(store_db, grant)
    # `LightConeGrantVerifier` memoizes (requester, type, action) for its TTL, so a person refused
    # the resource within that window stays refused after being granted it unless their entry is
    # dropped: scoped to the affected principals (`principal_ids_for`), not the whole cache.
    _invalidate_cache_for(store_db, created)
    return created


#: The actions an invite may carry, as the request's flags.
_INVITE_FLAGS = ("can_create", "can_read", "can_update", "can_delete", "can_evict", "can_invoke",
                 "can_add", "can_share", "can_admin")


def _role_from_bits(body: CreateGrantRequest, db: Optional[Database] = None) -> Optional[str]:
    """Reverse-map CRUDEASIO bits on the request to the Role that grants exactly them, if any."""
    from mantle.services import role_presets
    actual = {
        "can_create": body.can_create, "can_read": body.can_read,
        "can_update": body.can_update, "can_delete": body.can_delete,
        "can_invoke": body.can_invoke, "can_add": body.can_add,
        "can_share": body.can_share, "can_admin": body.can_admin,
    }
    enabled = {k for k, v in actual.items() if v}
    for role_name, preset in role_presets.presets(db).items():
        if enabled == {k for k, v in preset.items() if v}:
            return role_name
    return None


# =============================================================================
# Grant keys and grant bundles
# =============================================================================
#
# These are registered BEFORE `/{grant_id}` — FastAPI matches in declaration order,
# and a path parameter would otherwise swallow `/keys` as a grant id.
#
# A grant key is a bearer credential that IS a grant (see services/grant_key_service).
# A bundle is one with members, so a single key can carry several resources at
# different permission levels; the bundle's own bits are the ceiling over all of them.


class CreateGrantKeyRequest(CountsUnknownFields):
    name: str
    #: Omit for a bundle — a bundle root reaches nothing itself and exists to carry
    #: members. Provide one for a plain single-resource key.
    resource_id: Optional[str] = None
    role: Optional[str] = None              # role preset; mutually exclusive with the bits
    can_create: Optional[bool] = None
    can_read: Optional[bool] = None
    can_update: Optional[bool] = None
    can_delete: Optional[bool] = None
    can_evict: Optional[bool] = None
    can_invoke: Optional[bool] = None
    can_add: Optional[bool] = None
    can_share: Optional[bool] = None
    can_admin: Optional[bool] = None
    expires_at: Optional[str] = None
    notes: Optional[str] = None


class AddBundleMemberRequest(CountsUnknownFields):
    resource_id: str
    role: Optional[str] = None
    can_create: bool = False
    can_read: bool = True
    can_update: bool = False
    can_delete: bool = False
    can_evict: bool = False
    can_invoke: bool = False
    can_add: bool = False
    can_share: bool = False
    can_admin: bool = False
    name: Optional[str] = None
    expires_at: Optional[str] = None


def _explicit_bits(body: BaseModel) -> Optional[dict]:
    """The CRUDEASIO flags the caller actually set, or None if they set none."""
    bits = {
        flag: getattr(body, flag)
        for flag in GrantEntity.PERMISSION_FLAGS
        if getattr(body, flag, None) is not None
    }
    return bits or None


def _require_key_owner(grant: GrantEntity, auth: AuthContext) -> None:
    """Only the issuer manages a key. 404 rather than 403 — someone who does not hold
    the key has no business learning that this id names one."""
    if grant.grantee_type != GrantEntity.GRANTEE_GRANT_KEY or grant.granted_by != auth.user_id:
        raise HTTPException(status_code=404, detail="Grant key not found")


@router.post("/keys", status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(keys_are_minted_at_origin), Depends(agent_slip.needed("grant key", "resource_id"))],
    responses=_errors(400, 401, 403, ok=GrantKeyCreatedResponse, ok_code=201),
)
async def create_grant_key_endpoint(
    body: CreateGrantKeyRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Mint a grant key. The raw token is returned EXACTLY once.

    With `resource_id`, the key carries that one resource at the given permissions —
    which requires can_admin on it. Without, it is an empty bundle; add resources with
    `POST /grants/keys/{id}/members`, each of which is admin-checked in its own right.
    """
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    if auth.principal_type == "grant_key":
        # A key that could mint keys would let a leaked credential outlive its own
        # revocation by issuing a fresh one.
        raise HTTPException(status_code=403, detail="Grant keys cannot mint grant keys")

    if body.resource_id:
        await offload_sync(_require_admin, auth, body.resource_id, store_db)

    from mantle.services import grant_key_service
    try:
        grant, raw_token = await offload_sync(
            grant_key_service.mint,
            store_db,
            user_id=auth.user_id,
            name=body.name,
            resource_id=body.resource_id,
            flags=_explicit_bits(body),
            role=body.role,
            expires_at=body.expires_at,
            notes=body.notes,
        )
    except ValueError as exc:                 # unknown role preset
        raise HTTPException(status_code=400, detail=str(exc))

    response = _grant_response(grant)
    response["key"] = raw_token
    response["members"] = []
    return response


@router.get("/keys",
    responses=_errors(401, ok=List[GrantResponse]),
)
async def list_grant_keys_endpoint(
    include_revoked: bool = Query(False, description="Include revoked keys."),
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """List the grant keys the caller has minted (token hashes never exposed)."""
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    from mantle.services import grant_key_service
    keys = await offload_sync(
        grant_key_service.list_keys_issued_by,
        store_db, auth.user_id, include_revoked=include_revoked,
    )
    return [_grant_response(k) for k in keys]


@router.get("/keys/{key_id}",
    responses=_errors(401, 404, ok=GrantKeyResponse),
)
async def read_grant_key_endpoint(
    key_id: Annotated[str, Path(description=_KEY_PARAM)],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Read one key and its direct members."""
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    grant = get_grant_by_id(store_db, key_id)
    if not grant:
        raise HTTPException(status_code=404, detail="Grant key not found")
    _require_key_owner(grant, auth)

    from mantle.services import grant_key_service
    response = _grant_response(grant)
    members = await offload_sync(grant_key_service.list_members, store_db, key_id)
    response["members"] = [_grant_response(m) for m in members]
    return response


@router.delete("/keys/{key_id}",
    dependencies=[Depends(keys_are_minted_at_origin)],
    responses=_errors(401, 404, ok=RevokedResponse),
)
async def revoke_grant_key_endpoint(
    key_id: Annotated[str, Path(description=_KEY_PARAM)],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Revoke a key. Members are left in place — with the bundle carrying them revoked,
    they resolve to nothing, and the key can be reconstructed if it was revoked in error."""
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    grant = get_grant_by_id(store_db, key_id)
    if not grant:
        raise HTTPException(status_code=404, detail="Grant key not found")
    _require_key_owner(grant, auth)

    from mantle.services import grant_key_service
    #: `revoke` returns nothing, deliberately: a guard computed as `update_grant(...) is not None`
    #: is always true, since `update_grant` always returns the entity, so such a check can never
    #: be false. A failed persist reaches the client by `put_artifact` raising, not by a guard here.
    await offload_sync(grant_key_service.revoke, store_db, grant, auth.user_id)
    return {"id": key_id, "state": "revoked"}


@router.post("/keys/{key_id}/members", status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(keys_are_minted_at_origin), Depends(agent_slip.needed("grant key member", "key_id"))],
    responses=_errors(400, 401, 404, ok=GrantResponse, ok_code=201),
)
async def add_bundle_member_endpoint(
    key_id: Annotated[str, Path(description=_KEY_PARAM)],
    body: AddBundleMemberRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Attach a resource to the bundle with its own permissions.

    The key's owner may put on it anything they hold there: the member is clamped to what they
    hold (`clamp_to_issuer`), and narrowed again at every use to what they hold then
    (`grant_key_service.resolve`), so a key carries its owner's authority and never more. A
    timer's key reaches the operators its workflow runs, which an account holds as read and
    invoke, not admin. With nothing held there, it is refused.
    """
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    bundle = get_grant_by_id(store_db, key_id)
    if not bundle:
        raise HTTPException(status_code=404, detail="Grant key not found")
    _require_key_owner(bundle, auth)
    await offload_sync(_require_some_hold, auth, body.resource_id, store_db)

    from mantle.services import grant_key_service
    try:
        member = await offload_sync(
            grant_key_service.add_member,
            store_db,
            bundle_id=key_id,
            resource_id=body.resource_id,
            granted_by=auth.user_id,
            flags={flag: getattr(body, flag) for flag in GrantEntity.PERMISSION_FLAGS},
            role=body.role,
            name=body.name,
            expires_at=body.expires_at,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _grant_response(member)


@router.delete("/keys/{key_id}/members/{member_id}",
    dependencies=[Depends(keys_are_minted_at_origin)],
    responses=_errors(401, 404, ok=RevokedResponse),
)
async def remove_bundle_member_endpoint(
    key_id: Annotated[str, Path(description=_KEY_PARAM)],
    member_id: Annotated[str, Path(description=_MEMBER_PARAM)],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Detach a resource from the bundle."""
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    bundle = get_grant_by_id(store_db, key_id)
    if not bundle:
        raise HTTPException(status_code=404, detail="Grant key not found")
    _require_key_owner(bundle, auth)

    member = get_grant_by_id(store_db, member_id)
    # Verify the member actually hangs off THIS bundle, or one bundle's owner could
    # revoke a member of another's by id.
    if (not member
            or member.grantee_type != GrantEntity.GRANTEE_GRANT
            or member.grantee_id != key_id):
        raise HTTPException(status_code=404, detail="Bundle member not found")

    from mantle.services import grant_key_service
    #: No guard. Same shape as the key revocation above: `not True`, every call.
    await offload_sync(grant_key_service.revoke, store_db, member, auth.user_id)
    return {"id": member_id, "state": "revoked"}


@router.get("/{grant_id}",
    responses=_errors(401, 404, ok=GrantResponse),
)
async def read_grant(
    grant_id: Annotated[str, Path(description=_GRANT_PARAM)],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Read a single grant. Visible to the grantee, the granter, or a resource admin."""
    grant = await _grant_for(store_db, auth, grant_id, mine=lambda g: auth.user_id in (
        g.grantee_id, g.granted_by))
    return _grant_response(grant)


@router.delete("/{grant_id}",
    responses=_errors(401, 404, ok=RevokedResponse),
)
async def revoke_grant(
    grant_id: Annotated[str, Path(description=_GRANT_PARAM)],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
    grant_proof: Annotated[Optional[str], Header(alias="X-Grant-Proof")] = None,
):
    """Revoke a grant (soft-delete → state=revoked). A revoke of anything but the caller's own
    pending invite carries the person's proof for it (`POST /grants/{id}/prepare-revoke`)."""
    return await grant_revoke(store_db, auth, grant_id, grant_proof)


async def grant_revoke(store_db: Database, auth: AuthContext, grant_id: str,
                       grant_proof: Optional[str] = None):
    """The revoke `DELETE /grants/{id}` makes: the op its route and the `revoke_grant` tool both
    call."""
    # Granters may revoke their own pending invites; revoking anything else needs can_admin.
    def is_revocable_invite(g: GrantEntity) -> bool:
        return g.granted_by == auth.user_id and g.grantee_type == GrantEntity.GRANTEE_INVITE

    grant = await _grant_for(store_db, auth, grant_id, mine=is_revocable_invite)

    now = _now_iso()
    grant.state = GrantEntity.STATE_REVOKED
    grant.revoked_by = auth.user_id
    grant.revoked_at = now
    grant.modified_time = now
    #: `update_grant` has one `return entity` and no error path, so a guard computed as
    #: `not update_grant(...)` is always false: the annotation says `Optional`, but the body
    #: never produces `None`.
    with reach_journal.proof(**({"person": grant_proof} if grant_proof else {})):
        update_grant(store_db, grant)

    # Revocation is the direction that matters — see `_invalidate_cache_for`. This path reaches
    # a grant KEY (`DELETE /grants/{id}` matches a key's own id) and a bundle MEMBER as readily
    # as a user grant, which is exactly where `grantee_id` is the token hash or an inner bundle
    # rather than the memo's key; the offload is because the bundle walk is several seeks.
    await offload_sync(_invalidate_cache_for, store_db, grant)

    return {"id": grant_id, "state": "revoked"}


@router.patch("/{grant_id}", responses=_errors(401, 403, 404, 409, ok=GrantResponse),
              dependencies=[Depends(agent_slip.needed("change grant", "grant_id"))])
async def change_grant_endpoint(
    grant_id: Annotated[str, Path(description=_GRANT_PARAM)],
    body: ChangeGrantRequest,
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
    grant_proof: Annotated[Optional[str], Header(alias="X-Grant-Proof")] = None,
):
    """Change a grant's actions or expiry on the person's proof for the entry `prepare-change`
    gave. A later expiry widens the grant, so Origin co-signs it as it does a new action."""
    grant = await _changed(grant_id, body, auth, store_db)
    with reach_journal.proof(**({"person": grant_proof} if grant_proof else {})):
        update_grant(store_db, grant)
    await offload_sync(_invalidate_cache_for, store_db, grant)
    return _grant_response(grant)


@router.post("/{grant_id}/resend",
    responses=_errors(401, 403, 404, 410, ok=GrantWithClaimResponse),
    dependencies=[Depends(agent_slip.needed("resend invite", "grant_id"))],
)
async def resend_invite(
    grant_id: Annotated[str, Path(description=_GRANT_PARAM)],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Send a pending invite again, with a new claim link; the link sent before stops working.

    Who may revoke an invite may resend it: its granter, or an admin of its resource. Only the
    store's hash of a link is kept, so a resend is a new link, returned once here like a new
    invite's, with `email_sent` saying whether it was mailed.
    """
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    from mantle.services import grant_service
    from mantle.services.grant_service import InviteExhausted
    grant = await _grant_for(store_db, auth, grant_id, detail="Invite not found",
                             mine=lambda g: g.granted_by == auth.user_id)
    if grant.grantee_type != GrantEntity.GRANTEE_INVITE:
        raise HTTPException(status_code=404, detail="Invite not found")
    from_email = await offload_sync(_verified_sender, auth, store_db)
    try:
        raw_token = await offload_sync(grant_service.reissue_invite, store_db, grant)
    except InviteExhausted as exc:
        raise HTTPException(status_code=410, detail=str(exc))
    target = grant.target_entity if (grant.target_entity_type or "").lower() == "email" else None
    email_sent = bool(target) and await offload_sync(
        grant_service.send_invite_email, store_db, auth.user_id, grant.resource_id,
        target, raw_token, None, from_email=from_email)
    response = _grant_response(grant)
    response["claim_token"] = raw_token
    response["claim_url"] = grant_service.build_claim_url(raw_token)
    response["email_sent"] = email_sent
    return response


@router.post("/{grant_id}/accept",
    responses=_errors(400, 401, 403, 404, ok=GrantResponse),
)
async def accept_grant(
    grant_id: Annotated[str, Path(description=_GRANT_PARAM)],
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
):
    """Accept a pending_accept direct grant (grantee only)."""
    grant = await _grant_for(store_db, auth, grant_id,
                             mine=lambda g: g.grantee_id == auth.user_id)
    if grant.grantee_id != auth.user_id:
        raise HTTPException(status_code=403, detail="Only the grantee can accept this grant")
    if grant.state != GrantEntity.STATE_PENDING_ACCEPT:
        raise HTTPException(status_code=400, detail="Grant is not pending acceptance")

    now = _now_iso()
    grant.state = GrantEntity.STATE_ACTIVE
    grant.accepted_by = auth.user_id
    grant.accepted_at = now
    grant.modified_time = now
    #: No guard. Same as the revoke path above.
    update_grant(store_db, grant)

    # `pending_accept` → `active` is a reachability change like any other: the store filters
    # non-active grants at read, so a memo warmed while this grant was pending answers without
    # it for the rest of the TTL, and the grantee who just accepted stays refused.
    _invalidate_cache_for(store_db, grant)
    return _grant_response(grant)
