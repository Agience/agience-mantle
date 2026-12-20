"""Grant service — sovereign invite creation + claim logic (lattice-backed).

Mantle owns grants in its own lattice, so grant management and the invite/claim
flow live here, next to the light-cone enforcement in `services.dependencies`.
Origin stays identity-only.

Identity semantics on claim:
- When an invite declares a ``target_entity`` (email / domain / user_id), only the
  authenticated user that matches that target may claim it. Forwarding a link
  doesn't grant access.
- When no ``target_entity`` is set (open invite), ``max_claims`` controls who may
  claim.

Email delivery: Mantle has no email service. Invites are created without sending
mail — the caller receives the raw claim token + URL and delivers it.
`send_email=True` is best-effort and simply no-ops if no mail service is
importable.
"""
from __future__ import annotations

import logging

from mantle.db import seq as _seq
import secrets
import uuid
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

from mantle.db.store import Database

from mantle.db.backend import (
    create_grant,
    update_grant,
    get_active_grants_for_grantee,
)
from mantle.attenuation import ACTIONS, CREATION_ONLY, FLAG_OF, Mask
from mantle.entities.grant import grant_is_deny, Grant as GrantEntity, mask_of
from mantle.services.grant_key_service import hash_token

logger = logging.getLogger(__name__)


# Distinct from the grant-key prefix: an invite is claimed at /grants/claim, never
# presented as a Bearer credential, and the two must not be confusable by eye.
_INVITE_TOKEN_PREFIX = "agi_"
_INVITE_TOKEN_BYTES = 32


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _generate_claim_token() -> str:
    """Return a raw, unhashed invite claim token."""
    return f"{_INVITE_TOKEN_PREFIX}{secrets.token_urlsafe(_INVITE_TOKEN_BYTES)}"


def prepared_claim_token(grant_id: str) -> str:
    """The claim token of the invite `POST /grants/prepare` named `grant_id`: derived from the id
    under the node's key, so the prepared entry (which carries its hash) and the invite sent after
    the person's proof agree, with nothing kept between the two calls and no token the caller
    chose."""
    from mantle.db import node_seal
    derived = node_seal.keyed_token("invite-claim", str(grant_id)).split(":", 1)[1]
    return f"{_INVITE_TOKEN_PREFIX}{derived}"


# ---------------------------------------------------------------------------
#  Permission helpers
# ---------------------------------------------------------------------------

# There is no `is_creator` predicate here: `created_by` is provenance only and grants
# no access (OPERATOR-ARCHITECTURE.md §13.2 "no owner fast-path"; agience-baseline.md
# §14). Access always requires an explicit grant, even for the creator. `created_by`
# is still on the artifact for provenance; read it directly if you need to display it.


def _direct(db: Database, user_id: str, resource_id: str, actions) -> Tuple[set, set]:
    """Which of *actions* *user_id* holds on *resource_id*, and which a deny grant names there, as
    the diamond resolver seeds its cone (`LightConeResolver.seeds`), the one reader that turns
    grants into access.

    An action is held by an allow on the resource or reaching it. Share and admin reach it only up
    its creation chain (`LightConeResolver.held_up_chain`, each creation edge carrying the action), never
    down a secondary edge or a link (`CREATION_ONLY`); every other action reaches it through the
    light cone, as `check_access` reads it. A deny is the one deny rule: on the resource, up its
    creation chain whatever each edge conducts, or down any edge that carries the action
    (`diamond.Reach(deny=True)`), and it beats every allow. Origin co-signs each grant change by the
    same rule (`authority_reach.Reach.has_any_action`, `effective_actions`), so Mantle and Origin
    answer alike. A deny grant's bits name what it denies; an action outside the CRUDEASIO
    vocabulary is held by nobody. The principal's grants are read once for all of *actions*
    (`oracle.one_read`)."""
    if not user_id or not resource_id:
        return set(), set()
    from mantle.search.mantle.diamond import Reach
    from mantle.search.mantle.lightcone import LightConeResolver
    from mantle.search.mantle.oracle import one_read

    resolver = LightConeResolver(db)
    allowed, denied = set(), set()
    with one_read():
        for a in actions:
            if a not in ACTIONS:
                continue
            allow, deny = resolver.seeds(user_id, "user", a)
            if resource_id in deny or (deny and Reach(db, deny, a, deny=True).of({resource_id})):
                denied.add(a)
            if not allow:
                continue
            if resource_id in allow:
                allowed.add(a)
            elif a in CREATION_ONLY:
                if resolver.held_up_chain(user_id, resource_id, a):
                    allowed.add(a)
            elif resource_id in resolver.visible_of(user_id, [resource_id], a):
                allowed.add(a)
    return allowed, denied


def user_has_any_action(db: Database, user_id: str, resource_id: str, *actions: str) -> bool:
    """True when *user_id* holds any of *actions* on the resource, read through the diamond
    resolver (:func:`_direct`). There is no creator fast-path: access is the grant, and only the
    grant.

    Deny first: a deny grant on the resource naming any of *actions* refuses, whichever order the
    store returns the grants in, as Origin's `has_any_action` does."""
    allowed, denied = _direct(db, user_id, resource_id, actions)
    return not denied and bool(allowed)


def user_has_any_flag(db: Database, user_id: str, resource_id: str, *flags: str) -> bool:
    """Back-compat shim: the same question spelled with ``can_*`` column names.

    Kept because callers outside this module name the stored columns. It translates to the
    action vocabulary rather than re-deriving the decision, so there is exactly one
    implementation. An unknown flag name maps to no action and therefore contributes nothing —
    a typo denies rather than opening a hole.
    """
    actions = [a for a in ACTIONS if FLAG_OF[a] in flags]
    return user_has_any_action(db, user_id, resource_id, *actions)


def core_actions(user_id: str, resource_id: str) -> frozenset:
    """What *user_id* may do to *resource_id* when the core holds it: its `allowed_actions` there,
    which the core decides from its own roots and the grants mirrored into it. Empty when this
    node has no core or the core does not hold it (or holds it out of the person's reach). A
    resource made on the core has no grant here for its maker: the core's answer is the one that
    knows it."""
    if not user_id or not resource_id:
        return frozenset()
    try:
        from mantle.core.router import open_core
        from mantle.core.service import NotFound
        core = open_core()
        if core is None:
            return frozenset()
        try:
            node = core.session(str(user_id)).read(str(resource_id))
        except NotFound:
            return frozenset()
    except Exception:
        logger.warning("core actions unread for %s on %s", user_id, resource_id, exc_info=True)
        return frozenset()
    return frozenset(a for a in (node.get("allowed_actions") or ()) if a in ACTIONS)


def can_share(db: Database, user_id: str, resource_id: str) -> bool:
    """Can *user_id* create invites on this resource? A GRANT with can_share OR can_admin — never a
    creator fast-path (provenance grants no access; the creator's explicit grant carries these) —
    or, for a resource the core holds, the core's word that they may share or administer it."""
    return (user_has_any_action(db, user_id, resource_id, "share", "admin")
            or bool(core_actions(user_id, resource_id) & {"share", "admin"}))


def can_admin(db: Database, user_id: str, resource_id: str) -> bool:
    """Can *user_id* manage grants on this resource? A GRANT with can_admin — no creator fast-path
    — or, for a resource the core holds, the core's word that they administer it."""
    return (user_has_any_action(db, user_id, resource_id, "admin")
            or "admin" in core_actions(user_id, resource_id))


# ---------------------------------------------------------------------------
#  Invite creation
# ---------------------------------------------------------------------------

#: The nine stored column names, in CRUDEASIO order. Derived from the attenuation vocabulary
#: rather than typed out again: a hand-written copy that disagreed about which columns exist
#: would silently drop a permission from every invite this module mints.
_ALL_FLAGS = tuple(FLAG_OF[a] for a in ACTIONS)


def effective_flags(db: Database, user_id: str, resource_id: str) -> Dict[str, bool]:
    """Every CRUDEASIO flag *user_id* actually holds on *resource_id*, read through the diamond
    resolver (:func:`_direct`): what their allow grants on it authorize, minus what a deny grant
    there names. There is no creator fast-path: `created_by` is provenance and grants no access,
    so the creator holds exactly what their explicit grant gives.

    This is the ceiling `create_invite` clamps a role preset against, so a flag that is wrong here
    becomes a real grant on somebody's account one claim later: a deny carrying `can_admin` must
    never read as admin held, or a holder of `can_share` could mint an admin invite, claim it, and
    turn a denial into an allow grant. Origin's `effective_actions` answers the same."""
    allowed, denied = _direct(db, user_id, resource_id, ACTIONS)
    held = {a for a in ACTIONS if a in allowed and a not in denied}
    if not held:
        held = set(core_actions(user_id, resource_id))
    return {FLAG_OF[a]: a in held for a in ACTIONS}


def clamp_to_issuer(db: Database, *, issuer_id: str, resource_id: str,
                    requested: Dict[str, bool]) -> Dict[str, bool]:
    """Narrow *requested* to what *issuer_id* actually holds on *resource_id*.

    Nobody grants what they do not hold. Attenuation is the whole authority model — a grant
    composes down the lattice and never up — but the operator governs only authority already in the
    graph. Minting is where new authority enters, so it is checked here; unchecked, `can_admin` is a
    universal solvent, the only right needed to mint every other
    right, for yourself or anyone else.

    `_require_admin` is not that check. It asks whether the caller may manage grants here, which is
    a question about the ISSUER'S standing, not about the SIZE of what they are handing out. Both
    are needed, and only the first was being asked.

    This is the same clamp `create_invite` has always applied, lifted out so the direct path and
    the grant-key paths cannot drift from it. It is deliberately a meet against `effective_flags`
    — allow grants joined, deny grants subtracted after — so a deny on the issuer narrows what the
    issuer can pass on, which is the property that makes deny worth writing down at all.

    Flags absent from *requested* stay absent; a caller asking for nothing still gets nothing.
    """
    # THE OPERATOR, not a hand-written intersection. `Mask.__and__` is the meet the whole
    # authority model is defined by; a dict comprehension that happens to compute the same thing
    # is a second implementation that can drift, which is the defect
    # `test_attenuation_is_single_sourced` names.
    held = Mask.from_flags(effective_flags(db, issuer_id, resource_id))
    allowed = (Mask.from_flags(requested) & held).to_flags()
    # Narrowed back to what was actually asked for: `to_flags()` emits all nine, and feeding a
    # flag the caller never mentioned into a `Grant` is how the constructor's `can_read=True`
    # default silently widens.
    granted = {f: allowed[f] for f in requested}
    dropped = sorted(f for f, v in requested.items() if v and not allowed[f])
    if dropped:
        logger.warning(
            "grant on %s by %s requested %s but the issuer does not hold %s — clamped",
            resource_id, issuer_id, sorted(f for f, v in requested.items() if v),
            ", ".join(dropped),
        )
    return granted


def clamp_grant_to_issuer(db: Database, grant: GrantEntity, issuer_id: str) -> GrantEntity:
    """Narrow *grant*'s CRUDEASIO bits to what *issuer_id* holds on its resource, in place.

    The entity form of :func:`clamp_to_issuer`, and the one the routers use: it takes the grant
    the caller asked for and returns the grant they are entitled to mint. Working on the entity
    rather than on a flag dict keeps the bits inside `mask_of` / `Mask.to_flags` end to end, so
    no caller has to read a `can_*` field to make an authority decision.

    A deny grant is returned untouched. Its bits name what it FORBIDS, so meeting them with the
    issuer's held authority would narrow a prohibition — an issuer holding little could then only
    deny little, which is backwards. Nothing in the product mints deny grants today
    (`CreateGrantRequest` has no `effect` field); this is here so that stays true if one does.
    """
    if grant_is_deny(grant):
        return grant
    held = Mask.from_flags(effective_flags(db, issuer_id, grant.resource_id))
    for flag, value in (mask_of(grant) & held).to_flags().items():
        setattr(grant, flag, value)
    return grant


def create_invite(
    db: Database,
    *,
    user_id: str,
    resource_id: str,
    role: str = "viewer",
    target_email: Optional[str] = None,
    max_claims: Optional[int] = 1,
    name: Optional[str] = None,
    notes: Optional[str] = None,
    expires_at: Optional[str] = None,
    grant_id: Optional[str] = None,
    target_digest: Optional[str] = None,
    flags: Optional[Dict[str, bool]] = None,
    via_person: Optional[str] = None,
    via_link: Optional[str] = None,
) -> Tuple[GrantEntity, str]:
    """Create an invite grant using a named role preset, or exactly `flags` where no role grants
    the actions asked.

    Returns ``(grant, raw_claim_token)``. The raw token is returned exactly once;
    the grant stores only a SHA-256 hash. Raises :class:`ValueError` for an
    unknown role. Mailing it is :func:`send_invite_email`'s, so the caller learns whether it went.
    With `grant_id`, the invite is the one prepared under that id (`prepared_claim_token`).
    """
    grant, raw_token = invite_grant(
        db, user_id=user_id, resource_id=resource_id, role=role, target_email=target_email,
        max_claims=max_claims, name=name, notes=notes, expires_at=expires_at, grant_id=grant_id,
        target_digest=target_digest, flags=flags, via_person=via_person, via_link=via_link)
    # On a node that does not sign grants the invite is a request, pending until the origin answers
    # it with an invite of its own under the same token hash (`mesh.home_lane.signed_requests`).
    from mantle.mesh.authority import signs_elsewhere
    if signs_elsewhere():
        grant.state = GrantEntity.STATE_PENDING
    with _seq.caused("grant.invite.created"):
        created = create_grant(db, grant)

    _emit_invite_event(
        resource_id, "grant.invite.created",
        {"grant_id": created.id, "role": None if flags is not None else role,
         "has_target": bool(target_email)},  # never the address
        actor_id=user_id,
    )

    return created, raw_token


def invite_grant(
    db: Database,
    *,
    user_id: str,
    resource_id: str,
    role: str = "viewer",
    target_email: Optional[str] = None,
    max_claims: Optional[int] = 1,
    name: Optional[str] = None,
    notes: Optional[str] = None,
    expires_at: Optional[str] = None,
    grant_id: Optional[str] = None,
    target_digest: Optional[str] = None,
    flags: Optional[Dict[str, bool]] = None,
    via_person: Optional[str] = None,
    via_link: Optional[str] = None,
) -> Tuple[GrantEntity, str]:
    """The invite `create_invite` writes, and its raw claim token, with nothing written. A new id
    takes a random token; a prepared one (`grant_id`) its derived token. An invite for an address
    Origin mails names it by its digest alone (`target_digest`, as Origin digests the canonical
    address), so the address never reaches Mantle (review 19). `flags`, where given, are the
    actions asked in place of a role's, clamped to the issuer's as a role's are. `via_person` and
    `via_link` name the person a share to a person invites, and the sharer's join it went out
    through: its claim joins the claimant's sign-in to that person (`claim_invite`)."""
    from mantle.services import role_presets
    preset = dict(flags) if flags is not None else role_presets.permissions_for_role(db, role)

    held = effective_flags(db, user_id, resource_id)
    granted = {f: bool(preset.get(f, False)) and held[f] for f in _ALL_FLAGS}
    dropped = sorted(f for f in _ALL_FLAGS if preset.get(f, False) and not held[f])
    if dropped:
        logger.warning(
            "invite on %s by %s requested role %r but the issuer does not hold %s — clamped",
            resource_id, user_id, role, ", ".join(dropped),
        )

    raw_token = prepared_claim_token(grant_id) if grant_id else _generate_claim_token()
    token_hash = hash_token(raw_token)
    now = _now_iso()

    grant = GrantEntity(
        id=grant_id or str(uuid.uuid4()),
        resource_id=resource_id,
        grantee_type=GrantEntity.GRANTEE_INVITE,
        grantee_id=token_hash,
        granted_by=user_id,
        can_create=granted["can_create"],
        can_read=granted["can_read"],
        can_update=granted["can_update"],
        can_delete=granted["can_delete"],
        can_evict=granted["can_evict"],
        can_invoke=granted["can_invoke"],
        can_add=granted["can_add"],
        can_share=granted["can_share"],
        can_admin=granted["can_admin"],
        requires_identity=bool(target_email),
        target_entity=target_email.lower() if target_email else None,
        target_entity_type="email" if target_email else None,
        max_claims=max_claims,
        state=GrantEntity.STATE_ACTIVE,
        name=name,
        notes=notes,
        via_person=via_person,
        via_link=via_link,
        granted_at=now,
        expires_at=expires_at,
        created_time=now,
        modified_time=now,
    )
    if target_digest and not target_email:
        grant.target_entity_type = "email"
        grant.target_digest = target_digest
        grant.requires_identity = True
    return grant, raw_token


def reissue_invite(db: Database, invite: GrantEntity) -> str:
    """Give a pending invite a new claim token and return it; the old link stops working.

    The store keeps only a token's hash, so an invite cannot be sent again with the link it was
    first sent with. Raises :class:`InviteExhausted` for an invite that is no longer pending.
    """
    if invite.grantee_type != GrantEntity.GRANTEE_INVITE or invite.state != GrantEntity.STATE_ACTIVE:
        raise InviteExhausted("Invite is no longer active")
    raw_token = _generate_claim_token()
    invite.grantee_id = hash_token(raw_token)
    invite.modified_time = _now_iso()
    update_grant(db, invite)
    return raw_token


def build_claim_url(raw_token: str) -> str:
    """Public claim URL for an invite token. Central so every surface agrees."""
    try:
        from mantle.config import FACET_URI as _BASE
    except Exception:
        try:
            from mantle.config import AUTHORITY_ISSUER as _BASE
        except Exception:
            _BASE = ""
    return f"{str(_BASE).rstrip('/')}/invite/{raw_token}"


def send_invite_email(db, user_id, resource_id, target_email, raw_token, message, *,
                      from_email: str) -> bool:
    """Mail the invitation (`services/email_service`), from *user_id* at *from_email*, the
    address their issuer verified, which the mail names. False when mail is not configured or the
    send failed; the invite stands either way, and its claim link is in the response."""
    from mantle.services import email_service
    from mantle.services.person_service import get_user_by_id, own_subject_token
    try:
        # The inviter's display name for the salutation, on the inviter's own access token, the
        # request this runs in (review 21, F4). Without one Origin is asked nothing, and the mail
        # says "Someone".
        token = own_subject_token(user_id)
        person = get_user_by_id(db=db, id=user_id, subject_token=token) if token else None
        from_name = (getattr(person, "name", None) or "").strip() or "Someone"
    except Exception:
        from_name = "Someone"
    claim_url = build_claim_url(raw_token)
    try:
        return _run_async(email_service.send_invite(target_email, from_name,
                                                    _resource_name(db, resource_id), claim_url,
                                                    message, from_email=from_email))
    except Exception as exc:
        logger.warning("send_invite email delivery failed: %s", exc)
        return False


def _resource_name(db, resource_id: str) -> str:
    """What the invitation names: the resource's title, else "a workspace"."""
    try:
        from mantle.db import lattice_api as store
        from mantle.search.field_filters import parse_context
        doc = store.get_artifact(db, resource_id)
        raw = doc.to_dict() if hasattr(doc, "to_dict") else (doc or {})
        title = (parse_context(raw).get("title") or raw.get("name") or "").strip()
        return title or "a workspace"
    except Exception:
        return "a workspace"


def _run_async(coro):
    import asyncio
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _emit_invite_event(resource_id: str, event_name: str, data: dict, *, actor_id: Optional[str] = None) -> None:
    """Emit a grant.invite.* event. Never raises."""
    try:
        from mantle.events.event_bus import emit_artifact_event_sync
        emit_artifact_event_sync(resource_id, event_name, data, actor_id=actor_id)
    except Exception as exc:
        logger.debug("invite event emission failed: %s", exc)


# ---------------------------------------------------------------------------
#  Claim
# ---------------------------------------------------------------------------

class InviteClaimError(Exception):
    """Base for expected claim failures. Subclasses map to HTTP statuses."""


class InviteNotFound(InviteClaimError):
    """Token doesn't match any active invite grant. → 404."""


class InviteExhausted(InviteClaimError):
    """Invite has been revoked or reached its claim limit. → 410."""


class InviteIdentityMismatch(InviteClaimError):
    """Authenticated user doesn't match the invite's target identity. → 403."""


def claim_invite(db: Database, user_id: str, raw_token: str,
                 claimant_email: str = "", claimant_digest: str = "",
                 token_hash: str = "") -> GrantEntity:
    """Claim an invite for *user_id* using *raw_token*, or by its stored hash *token_hash* when
    the caller holds only that. Returns the new user grant.

    `claimant_digest` is the digest of the claimant's verified address, as Origin vouches for it on
    a claim it hands over (`POST /grants/claim/origin`): Origin keeps the address, Mantle only its
    digest.

    Raises InviteNotFound / InviteExhausted / InviteIdentityMismatch.
    """
    invite = _lookup_active_invite(db, raw_token, token_hash)

    if invite.target_entity_type and (invite.target_entity or getattr(invite, "target_digest", None)):
        _verify_target_match(db, user_id, invite, claimant_email, claimant_digest)

    if invite.max_claims is not None and invite.claims_count >= invite.max_claims:
        raise InviteExhausted("Invite has reached its claim limit")

    now = _now_iso()
    # On a node that does not sign grants the claim is a request, pending until the origin answers
    # it (`mesh.home_lane.signed_requests`), as a share made there is.
    from mantle.mesh.authority import signs_elsewhere
    new_grant = GrantEntity(
        id=str(uuid.uuid4()),
        resource_id=invite.resource_id,
        grantee_type=GrantEntity.GRANTEE_USER,
        grantee_id=user_id,
        granted_by=invite.granted_by,
        can_create=invite.can_create,
        can_read=invite.can_read,
        can_update=invite.can_update,
        can_delete=invite.can_delete,
        can_evict=invite.can_evict,
        can_invoke=invite.can_invoke,
        can_add=invite.can_add,
        can_share=invite.can_share,
        can_admin=invite.can_admin,
        requires_identity=True,
        state=GrantEntity.STATE_PENDING if signs_elsewhere() else GrantEntity.STATE_ACTIVE,
        # The address the inviter typed names the member they see in the access list.
        name=invite.name or invite.target_entity,
        notes=f"Claimed from invite {invite.id}",
        granted_at=now,
        expires_at=invite.expires_at,
        created_time=now,
        modified_time=now,
    )
    # The claim token goes to the authority ledger as proof (`reach_journal.proof`): Origin
    # checks it against the hash the invite entry carries, and the target against the claimant's
    # own verified identity, and counts the claims itself. It is not stored there.
    from mantle.db import reach_journal

    if getattr(invite, "via_person", None):
        new_grant.via_person, new_grant.via_link = invite.via_person, _joined_on_claim(invite, user_id)
    with reach_journal.proof(invite_id=invite.id, token=raw_token):
        # The claim is the new grant: the invite's own count moving is a plain update.
        with _seq.caused("grant.invite.claimed"):
            created = create_grant(db, new_grant)

        invite.claims_count += 1
        invite.modified_time = now
        if invite.max_claims == 1:
            invite.state = GrantEntity.STATE_REVOKED
            invite.revoked_at = now
            invite.revoked_by = user_id
        update_grant(db, invite)

    logger.info("invite claimed: invite=%s resource=%s user=%s", invite.id, invite.resource_id, user_id)
    _emit_invite_event(
        invite.resource_id, "grant.invite.claimed",
        {"grant_id": created.id, "invite_id": invite.id, "user_id": user_id},
        actor_id=user_id,
    )
    return created


def _joined_on_claim(invite: GrantEntity, user_id: str) -> Optional[str]:
    """The same-as link a claim of a share to a person writes for the claimant's sign-in
    (`person_share.joined_on_claim`), or None. A failure is logged and the claim still grants."""
    from mantle.services import person_share
    try:
        return person_share.joined_on_claim(sharer=invite.granted_by, person_id=invite.via_person,
                                            via_link=invite.via_link or "", principal=user_id,
                                            invite_id=invite.id)
    except Exception:  # noqa: BLE001
        logger.warning("invite %s: the claimant's sign-in was not joined to its person", invite.id,
                       exc_info=True)
        return None


def list_invites_sent(db: Database, user_id: str, include_revoked: bool = False) -> list[GrantEntity]:
    """List invite grants created by *user_id* (default: active only)."""
    from mantle.db.backend import query_documents, COLLECTION_GRANTS

    filters: dict = {"grantee_type": GrantEntity.GRANTEE_INVITE, "granted_by": user_id}
    if not include_revoked:
        filters["state"] = GrantEntity.STATE_ACTIVE
    return query_documents(db, GrantEntity, COLLECTION_GRANTS, filters)


# ---------------------------------------------------------------------------
#  Pre/post-auth context
# ---------------------------------------------------------------------------

def get_invite_context(db: Database, raw_token: str) -> Optional[dict]:
    """Non-PII invite metadata. Safe pre-auth. None if invalid."""
    try:
        invite = _lookup_active_invite(db, raw_token)
    except InviteClaimError:
        return None
    return {"valid": True, "has_target": bool(invite.target_entity),
            "target_type": invite.target_entity_type}


def get_invite_details(db: Database, raw_token: str, user_id: str,
                       claimant_email: str = "") -> Optional[dict]:
    """Full invite details after verifying caller identity. None if invalid.

    ``claimant_email`` must be a verified address (the caller names that gate — see
    `_verify_target_match`). Empty, an email or domain invite reports an identity mismatch.
    """
    try:
        invite = _lookup_active_invite(db, raw_token)
    except InviteClaimError:
        return None
    if invite.target_entity and invite.target_entity_type:
        try:
            _verify_target_match(db, user_id, invite, claimant_email)
        except InviteIdentityMismatch:
            return {"valid": True, "identity_mismatch": True}
    return {"valid": True, "resource_id": invite.resource_id,
            "granted_by": invite.granted_by, "name": invite.name}


# ---------------------------------------------------------------------------
#  Internal helpers
# ---------------------------------------------------------------------------

def _lookup_active_invite(db: Database, raw_token: str, token_hash: str = "") -> GrantEntity:
    token_hash = token_hash or hash_token(raw_token)
    candidates = get_active_grants_for_grantee(db, token_hash, "invite")
    if not candidates:
        raise InviteNotFound("Invite not found or expired")
    invite = candidates[0]
    if invite.grantee_type != GrantEntity.GRANTEE_INVITE:
        raise InviteNotFound("Not an invite grant")
    if invite.state != GrantEntity.STATE_ACTIVE:
        raise InviteExhausted("Invite is no longer active")
    return invite


def _verify_target_match(db: Database, user_id: str, invite: GrantEntity,
                        claimant_email: str = "", claimant_digest: str = "") -> None:
    """Raise InviteIdentityMismatch unless *user_id* matches the invite target.

    `claimant_email` is the caller's own verified address — the only address an email or
    domain invite is matched against. Mantle already verified a token carrying it, so claim
    resolution needs no round trip to Origin.

    With no verified address an email or domain invite does not match. The address on the
    Origin person record is not a substitute: `/internal/persons/{id}` returns the address
    without saying whether it was verified, and matching an invite on an unverified address
    lets anyone who can put an arbitrary address on an account claim an invite sent to it.

    The caller must pass only a verified address. `grants_router` gates on
    `auth.email_verified`; this function trusts what it is handed, which is why the
    gate is named at the call site rather than left implicit.
    """
    del db
    match = False
    target_type = invite.target_entity_type
    target = invite.target_entity or ""

    if target_type == "user_id":
        match = user_id == target
    elif target_type in ("email", "domain"):
        email = (claimant_email or "").strip().lower()
        if email:
            if target_type == "email" and not target:
                # Held only as its digest: the claimant's verified address digested the same way.
                from mantle.db import reach_journal
                match = reach_journal.target_digest("email", email) == getattr(
                    invite, "target_digest", None)
            elif target_type == "email":
                match = email == target.lower()
            else:  # domain
                match = email.endswith("@" + target.lower())

        elif claimant_digest and target_type == "email":
            from mantle.db import reach_journal
            want = getattr(invite, "target_digest", None) or (
                reach_journal.target_digest("email", target.lower()) if target else None)
            match = bool(want) and claimant_digest.strip().lower() == want

    if not match:
        raise InviteIdentityMismatch("You are not the intended recipient of this invite")
