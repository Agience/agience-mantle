# /services/dependencies.py
#
# Unified auth dependency layer.
#
# Public API:
# AuthContext — dataclass returned by get_auth
# get_auth — single FastAPI dependency for all endpoints
# get_person — load Person entity for the authenticated user
# resolve_auth — plain-function core (usable outside FastAPI DI)
# require_platform_admin — post-auth guard
# get_end_user_claims — user-only JWT guard (rejects retired API-key JWTs)
# check_access — verify principal has permission on an artifact
# _check_grant_permission — grant permission helper

import hashlib
import logging
import re
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Dict, List, Optional

from fastapi import HTTPException, Depends, Security, Request
from fastapi.security import (
    OAuth2AuthorizationCodeBearer,
)
from mantle.db.store import Database

from typing import Generator

from mantle import config
from mantle.services.acting_principal import (
    acting_from_auth, forwardable_credential, set_acting_principal,
)
from mantle.services.person_service import get_user_by_id  # expects Database
from mantle.services.auth_service import verify_token
from mantle.db import backend as db_store
from mantle.services.bootstrap_types import AUTHORITY_COLLECTION_SLUG
from mantle.services.platform_topology import get_id
from mantle.entities.person import Person
from mantle.entities.grant import Grant as GrantEntity, grant_is_deny, mask_of
from mantle.services import grant_key_service

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DB connection (FastAPI dependency)
# ---------------------------------------------------------------------------


def get_store_db() -> Generator[Database, None, None]:
    """The store handle for FastAPI dependency injection — backend-selected (see `db.backend`).

    Yields Mantle's own store (`db.lattice_api.LatticeDatabase`, one SQLite file opened once
    per process — the standalone DB; the same handle startup uses).

    Deliberately a synchronous generator, and it must stay one. FastAPI runs a sync generator
    dependency in its worker thread pool; rewriting it as `async def` would move
    `store_handle` — which opens the SQLite file and runs `ensure_schema` on the first
    request of a process — onto the event loop, where it would block every other request.
    "Make the dependency async" is the wrong direction here: the offload is `offload_sync`
    below, applied to the work, not to the handle.
    """
    from mantle.db import backend
    yield backend.store_handle()


async def offload_sync(fn, *args, **kwargs):
    """Run a synchronous store call in a worker thread — the request-path offload primitive.

    Nothing in the store is awaitable: SQLite and the content stores are synchronous, so a
    `async def` handler that calls them directly holds the event loop for the whole call and
    every other in-flight request waits behind it, including ones that would have finished in
    microseconds. One slow read makes the process look single-threaded because, for the
    duration, it is.

    Applied, not merely available: `get_auth` / `get_person` here, and in the routers the
    list / read / search / create handlers plus the byte path (see `routers/artifacts_router.py`,
    `grants_router.py`, `system_router.py`). It is not applied to every store touch — the rule
    is that a call earns a hop by issuing more than one query or doing file/network/crypto I/O.
    A single indexed seek (`_artifact_exists`, `has_children`, `get_grant_by_id`) costs less than
    the thread hop that would wrap it, so those stay on the loop. Nor does a router whose handlers
    are plain `def` need it: FastAPI already runs a sync handler in its own worker pool, so
    wrapping there would be a hop taken inside a thread.

    Safe for this store, for reasons that are properties of `db/seq.py` rather than
    assumptions about it:

      * `LatticeConn` keeps its `sqlite3.Connection` in a `threading.local`, so a worker thread
        gets its own connection and none is ever used from two threads at once — the thing
        sqlite3 refuses to allow.
      * Writers serialise on a process-wide `RLock` plus `BEGIN IMMEDIATE`, so concurrent
        workers queue on a cheap mutex instead of racing to `SQLITE_BUSY`.
      * A transaction never spans threads. `write`'s re-entrancy depth and every
        `SeqAllocator`'s in-transaction cache are thread-local, so one whole store call must
        run in one thread — which is exactly what this does. Splitting a transaction across
        threads would break gap-free `_seq` allocation; passing a *whole* call across one does
        not.

    Correctness notes for callers:

      * Contextvars are COPIED into the worker, not shared. A value the callee sets — the
        acting principal, notably — does not come back. Set those in the caller, after the
        awaited call returns, which is what `get_auth` does.
      * Exceptions propagate unchanged, so an `HTTPException` raised inside still becomes its
        response.
      * Each call runs under `stall_watchdog.track`, so a call that runs past `STALL_S` gets
        every thread's stack written to the log.
      * The pool is bounded, which bounds the number of live thread-local SQLite connections
        too. It is the limiter of the request's lane (`services.thread_lanes`): /mcp requests run
        on a small bulk lane of their own, the /events websocket on an events lane, every other
        request on anyio's default limiter, so machine traffic never holds the threads a
        person's reads need. A bulk call also gives way
        to the interactive calls in flight at its checkpoints, so it does not take their share of
        the core either; it does so once, before it starts.

    This is single-process and needs no coordination. It is NOT the multi-worker change: the
    event bus is in-process, so running multiple uvicorn workers without a back-plane silently
    breaks the change feed. That is a separate change with its own precondition.
    """
    import anyio.to_thread
    from mantle.services import stall_watchdog, thread_lanes

    if kwargs:
        fn, args = partial(fn, *args, **kwargs), ()
    fn = stall_watchdog.track(fn)
    with thread_lanes.other_call():
        if thread_lanes.gives_way():
            return await anyio.to_thread.run_sync(thread_lanes.bulk_call(fn), *args,
                                                  limiter=thread_lanes.limiter())
        with thread_lanes.interactive_call():
            return await anyio.to_thread.run_sync(fn, *args, limiter=thread_lanes.limiter())


async def offload_search(fn, *args, **kwargs):
    """`offload_sync` for a search: on the search lane (`thread_lanes.SEARCH`) whatever the request's
    lane, so searches never hold the threads another store call needs, and giving way at their
    checkpoints to every other store call in flight."""
    import anyio.to_thread
    from mantle.services import stall_watchdog, thread_lanes

    if kwargs:
        fn, args = partial(fn, *args, **kwargs), ()
    fn = stall_watchdog.track(fn)
    return await anyio.to_thread.run_sync(thread_lanes.search_call(fn), *args,
                                          limiter=thread_lanes.search_limiter())


# ---------------------------------------------------------------------------
# AuthContext
# ---------------------------------------------------------------------------

#: The commons. Imported rather than re-spelled: `AuthContext.__post_init__` refuses to let anything
#: authenticate as it, and `check_access` reads a Read grant to it as publicity — two enforcement
#: points that must be talking about the same id or the reservation means nothing. `db.access` has
#: no module-level import of this module (its lattice reach is lazy, through `_api`), so this
#: direction is the safe one.
from mantle.db.access import PUBLIC_PRINCIPAL as _PUBLIC_PRINCIPAL      # noqa: E402


@dataclass
class AuthContext:
    """Unified auth context returned by ``get_auth``.

    A single consistent shape for every auth path. Field names follow
    the Unified Artifact API spec.
    """

    #: Who the work is done on behalf of: user_id | grant_id | service name. For every
    #: principal that acts FOR someone — ``delegation``, ``mcp_client`` — this is the
    #: SUBJECT, not the machine; the machine is:attr:`actor`. A grant key is the
    #: exception that proves the rule: it acts for nobody, so it is its own subject.
    principal_id: str = ""
    principal_type: str = "user"                        # "user" | "grant_key" | "service" | "mcp_client"
    user_id: Optional[str] = None                       # present for user, mcp_client, delegation
    #: For a grant key this is the RESOLVED bundle — the root plus every member,
    #: each already narrowed by the root's bits. Consumers read it as a flat list.
    grants: List[GrantEntity] = field(default_factory=list)  # loaded server-side
    grant_key_id: Optional[str] = None                  # id of the root grant, if auth was via grant key
    #: The machine acting FOR the subject, when one is: the acting server for a
    #: delegation (``act.sub``), the OAuth client id for an ``mcp_client`` (``aud``).
    #: It gains no reach: naming an actor only narrows what the caller may do on its own, since a
    #: write that widens access by an actor needs the person's permission slip (`agent_slip`).
    actor: Optional[str] = None
    #: Which service's signature asked Origin for this delegation (`act.iss`): the persona itself
    #: when it signed with its own enrolled key, `chorus` when the shared identity asked. The actor
    #: is PROVEN only when this names it (`agience-server-<signer>` == `actor`); the release of a
    #: secret (`POST /artifacts/{id}/use`) demands that, and nothing else reads it.
    actor_signer: Optional[str] = None
    #: The person's permission slip an agent sent with this request (`agent_slip.HEADER`), for a
    #: write below the route that asks one (`agent_slip.require`).
    permission_slip: Optional[str] = None
    authority: Optional[str] = None                     # issuer / authority identity (external IdP = tenant)
    host_id: Optional[str] = None                       # host identity (platform instance)
    email: Optional[str] = None                         # profile email from token claims (external IdP login)
    #: Did the issuer vouch for that address? Not the same as merely having one.
    #:
    #: `_claim_email` accepts `email` / `upn` / `preferred_username` — none of which is a claim that
    #: the address was verified, and `email_verified` covers only the first (see
    #: `_claim_email_verified`). Matching an invite on an unverified address is the classic
    #: "Sign in with X" takeover: any IdP that lets a user type an arbitrary address becomes a way
    #: to claim an invite addressed to someone else. Anything that decides access from the email
    #: must read this too; anything merely displaying it need not.
    email_verified: bool = False
    name: Optional[str] = None                          # profile display name from token claims
    bearer_grant: Optional[GrantEntity] = None           # convenience: grant resolved from Bearer grant key
    target_artifact_id: Optional[str] = None             # artifact scoping from prefixed Bearer token ({id}:agk_xxx)
    #: The ``scope`` claim, when the token carries one. Origin issues system delegations under a
    #: named purpose and stamps the matching scope — ``platform.credential.use``,
    #: ``platform.stripe.resolve`` — and its purpose table says why: "Scoped to one capability,
    #: like every entry here, so it cannot be widened into a general secret-reader."
    #:
    #: This field is half of making that true. Measured 2026-08-26: ``payload.get("scope")``
    #: appeared nowhere in ``agience-mantle/src``. The delegation branch below returns
    #: ``principal_type="user"``, so a scoped platform token became an ordinary user principal
    #: carrying `platform-system`'s full grants — a `platform-credential` token authenticated
    #: identically to a `platform-stripe` one, and both reached whatever that principal reached.
    #:
    #: Recorded here; enforced by :func:`_enforce_token_scope`. Provenance alone would repeat the
    #: gap — the claim was always present, it was never consulted.
    scope: Optional[str] = None
    #: A delegation's `aud`, as Origin issued it; None for anything that is not a delegation.
    delegation_aud: Optional[str] = None
    #: Origin's `narrowed` claim: this delegation, or the persona server delegation exchanged
    #: from one, is narrowed (review 12, H5).
    narrowed: bool = False
    #: Origin's `job_reach` claim: a timer's delegation, or one exchanged from it, reaches only
    #: these ids and what they contain (`within_job_reach`), on the routes a timer's work calls
    #: (`enforce_job_reach_routes`), and never more than the person holds there. None for every
    #: other credential; an unreadable claim is an empty reach, which reaches nothing.
    job_reach: Optional[tuple] = None
    #: Origin's `reach_actions` claim: the actions an agent session's delegation conducts inside
    #: its `job_reach`, from the approval it was exchanged for. None when the token carries none;
    #: an unreadable claim conducts nothing.
    reach_actions: Optional[frozenset] = None
    #: Origin's `reach_by` claim: the actions conducted on each id in `job_reach`, as
    #: {id: frozenset}. None when the token carries none; an unreadable claim conducts nothing.
    reach_by: Optional[dict] = None
    #: The actions an agent's provider token names in its scopes (`scope_actions_of`): it may do
    #: those and no other, and never more than the person in ``sub`` holds. None for every other
    #: credential.
    scope_actions: Optional[frozenset] = None
    #: The artifact whose token authenticated this caller (`services.artifact_tokens`): a Key
    #: artifact, an agent's or the person's own. None for every other credential.
    token_artifact: Optional[str] = None
    #: When that token ends, as its artifact says; None when it names no end.
    token_ends: Optional[str] = None

    @property
    def narrowed_audience(self) -> Optional[str]:
        """The audience Origin narrowed this delegation to (`is_narrowed`), or None."""
        return (narrowed_for(self) or "?") if is_narrowed(self) else None

    def __post_init__(self) -> None:
        """Nobody authenticates as the commons.

        `db/access.py` calls `PUBLIC_PRINCIPAL` a reserved principal, and this is where the
        reservation is enforced. It is a plain string, and `user_id` on the default JWT path is
        `str(payload.get("sub"))` — passed through from the token untouched. So a token whose `sub`
        is the literal `public` produced a caller whose grant lookups return the COMMONS' grants as
        its own grants: `check_access` seeds its cone from the grants held by `auth.user_id`, and
        every grant that made something public is a grant to exactly that id.

        Enforced here rather than at the five `AuthContext(...)` sites in `get_auth`, because here it
        covers all five and the sixth that gets added later. The commons is a grantEE and never a
        grantOR or a caller: granting TO `public` stays the documented way to publish (no copy, no
        re-key), and that is untouched.

        Raises 401 rather than 403: this is not a caller being refused an action, it is a token that
        does not name a principal that may act.
        """
        for label, value in (("sub", self.principal_id), ("user", self.user_id)):
            if value and str(value) == _PUBLIC_PRINCIPAL:
                raise HTTPException(
                    status_code=401,
                    detail=f"{_PUBLIC_PRINCIPAL!r} is the reserved commons principal and cannot "
                           f"authenticate ({label})",
                )


# ---------------------------------------------------------------------------
# Schemes & helpers
# ---------------------------------------------------------------------------

#: The authorization server, absolute. Mantle serves NEITHER of the paths below — it is a
#: protected RESOURCE, and `/auth/authorize` + `/auth/token` are Origin's endpoints (see
#: `main.py`: "the /auth/authorize authorization endpoint lives in Origin"). Declared against
#: Origin's public URI for exactly that reason: a RELATIVE url here is resolved by Swagger
#: against Mantle's own host, so the Authorize button posts to a 404 on this service.
#:
#: A node with no authority configured names no endpoint at all rather than inventing one, and a
#: deployment fronted by an external IdP authenticates against that IdP's own endpoints — neither
#: is knowable here, and `/.well-known/oauth-protected-resource` (RFC 9728, built from
#: `config.authorization_servers`) is the machine-readable answer in both cases. This scheme is
#: Swagger affordance only; it is not a second claim about who the issuer is.
_AUTHORITY = (config.AUTHORITY_ISSUER or "").rstrip("/")

class _BearerOrDPoP(OAuth2AuthorizationCodeBearer):
    """The access token from `Authorization: Bearer`, or from `Authorization: DPoP` (RFC 9449),
    the scheme a client sends a key-bound token with. Its proof is checked in `resolve_auth`."""

    async def __call__(self, request: Request) -> Optional[str]:
        scheme, _, param = (request.headers.get("Authorization") or "").partition(" ")
        if scheme.lower() == "dpop" and param.strip():
            return param.strip()
        return await super().__call__(request)


oauth2_scheme = _BearerOrDPoP(
    authorizationUrl=f"{_AUTHORITY}/auth/authorize" if _AUTHORITY else "",
    tokenUrl=f"{_AUTHORITY}/auth/token" if _AUTHORITY else "",
)


def is_retired_api_key_jwt(payload: Optional[dict]) -> bool:
    """True for a JWT minted against the decommissioned API-key system.

    Such a token cannot be honoured — the keys behind it are gone — but it must be
    rejected on its own terms rather than treated as an ordinary user JWT, whose `sub`
    it would otherwise be read as.
    """
    if not payload:
        return False
    return bool(payload.get("api_key_id"))


def _claim_email_verified(payload: dict) -> bool:
    """Did the issuer assert `email_verified`? Absence means false.

    It is an optional OIDC claim. A provider that never sends it is not saying "verified", it is
    saying nothing, and collapsing the two is how an unverified address becomes an identity. The
    string form is accepted because claims survive JSON round-trips as strings — and `bool("false")`
    is `True`, so a naive cast would read an explicit denial as approval.

    It vouches for the `email` claim and for nothing else. OIDC defines `email_verified` as a
    statement about `email`; `_claim_email` falls back to `upn` / `preferred_username` when
    `email` is absent, and an issuer's `email_verified` says nothing about those. So a token
    whose address came from a fallback claim is unverified, whatever `email_verified` says.
    """
    email = payload.get("email")
    if not (isinstance(email, str) and "@" in email):
        return False
    v = payload.get("email_verified")
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes")
    return False


def _external_actor(payload: dict) -> Optional[str]:
    """`act.sub` of an external issuer's exchanged token (RFC 8693): the client acting for the
    person. It is recorded, never consulted for access."""
    act = payload.get("act")
    sub = act.get("sub") if isinstance(act, dict) else None
    return str(sub) if isinstance(sub, str) and sub else None


class _SpentProofs:
    """The one-use check for DPoP proofs (`prism...agent_credentials.SeenProofs`' method), kept in
    the store's challenge ledger, which every worker of the process shares: a proof replayed to
    another worker is refused there too."""

    def __init__(self, store_db: Any) -> None:
        self._store_db = store_db

    def first_use(self, jti: str, now: float) -> bool:
        from prism.trust.identity.agent_credentials import PROOF_WINDOW_SECONDS
        digest = "dpop:" + hashlib.sha256(jti.encode()).hexdigest()
        return _spend_challenge(self._store_db, digest, now + 2 * PROOF_WINDOW_SECONDS)


def _require_dpop(payload: dict, token: str, request: Optional[Request], store_db: Any) -> None:
    """An external issuer's token bound to a key (`cnf.jkt`, RFC 9449) is taken only with a fresh
    DPoP proof from that key, made for this request and this token, and used once. The proof names
    the node's declared address (`MANTLE_URI`) and the path, so a proxy in front changes nothing.
    A token bound to no key passes unchanged."""
    cnf = payload.get("cnf")
    if not (isinstance(cnf, dict) and cnf.get("jkt")):
        return
    from prism.trust.identity import ProviderError
    from prism.trust.identity.agent_credentials import require_bound, verify_dpop_proof
    proof = (getattr(request, "headers", None) or {}).get("DPoP", "") if request is not None else ""
    try:
        thumbprint = None
        if proof:
            base = config.declared_public_uri()
            url = base + request.url.path if base else str(request.url)
            thumbprint = verify_dpop_proof(proof, request.method, url, seen=_SpentProofs(store_db),
                                           access_token=token)
        require_bound(payload, thumbprint)
    except ProviderError as e:
        raise HTTPException(status_code=401, detail=str(e),
                            headers={"WWW-Authenticate": 'DPoP error="invalid_dpop_proof"'}) from None


def _claim_email(payload: dict) -> Optional[str]:
    """Best-effort email from standard OIDC claims (email, then upn /
    preferred_username when they look like an address)."""
    for k in ("email", "upn", "preferred_username"):
        v = payload.get(k)
        if isinstance(v, str) and "@" in v:
            return v
    return None


def _claim_name(payload: dict) -> Optional[str]:
    """Best-effort display name from standard OIDC claims."""
    for k in ("name", "given_name", "preferred_username"):
        v = payload.get(k)
        if isinstance(v, str) and v.strip():
            return v
    return None


def _claim_aud_str(payload: dict) -> Optional[str]:
    """``aud`` as a single readable string, for the audit field it is recorded in.

    RFC 7519 allows ``aud`` to be an array, and a naive ``str`` would render one as
    ``"['a', 'b']"`` — a Python repr in an audit log, and a name that matches no client id
    anyone could search for. Only ever read for provenance, never to decide access, so the
    ambiguous multi-audience case is spelled out rather than resolved.
    """
    aud = payload.get("aud")
    if isinstance(aud, (list, tuple)):
        return ",".join(str(a) for a in aud) or None
    return str(aud) if aud else None


def _refuse_a_delegation_mantle_signed(payload: dict) -> None:
    """Mantle mints no delegation (review 19, H2), so one its own key signed names a person nobody
    handed it: refused, whatever else it carries."""
    if str(payload.get("iss") or "") == "mantle":
        raise HTTPException(status_code=401, detail="Mantle signs no delegation; this one is "
                            "no one's")


def _validate_aud_for_principal(payload: dict) -> None:
    """Post-decode audience validation for multi-type token paths."""
    principal_type = payload.get("principal_type", "user")
    aud = payload.get("aud")
    if principal_type == "service":
        # Platform mutual JWT: a peer service (origin) calling Mantle with
        # `aud="mantle"`.
        if aud != "mantle":
            raise HTTPException(status_code=401, detail="Invalid token audience for platform service")
    elif principal_type == "mcp_client":
        if not aud:
            raise HTTPException(status_code=401, detail="Missing aud in mcp_client token")
    elif principal_type == "delegation":
        # Delegation JWTs have aud=server_client_id (the server they were issued
        # TO).  When a persona server calls Core on behalf of a user, Core
        # accepts these because the JWT is Core-signed and carries sub=user_id
        # + act.sub=server_client_id.  Only require aud to be present.
        if not aud:
            raise HTTPException(status_code=401, detail="Missing aud in delegation token")
        # A persona's own delegation (its actor proven by its own key, `act.iss`) is addressed to
        # Mantle (review 22): one addressed to the persona is what the persona itself takes, and
        # Mantle never holds it.
        act = payload.get("act") if isinstance(payload.get("act"), dict) else {}
        if (str(act.get("sub") or "").startswith(_SERVER_PREFIX) and act.get("iss")
                and aud != "mantle"):
            raise HTTPException(status_code=401,
                                detail="a persona's delegation is addressed to Mantle")
    else:
        # External OIDC IdP tokens carry the IdP's own audience (already validated
        # by the OidcVerifier against the configured client id), not AUTHORITY_ISSUER
        # — so don't re-check it here.
        from mantle.services.oidc import get_oidc_verifier
        # A person's Origin token is taken only addressed to Mantle (review 23, H1): the web app
        # gets that one in the person's Origin session, and it mints nothing. One addressed to
        # Origin is what Origin exchanges, and Mantle never holds it.
        if payload.get("iss") == config.AUTHORITY_ISSUER or get_oidc_verifier().is_upstream(
                payload.get("iss")):
            if aud != "mantle":
                raise HTTPException(status_code=401, detail="a person's token is taken here "
                                    "only addressed to Mantle")
            return
        if get_oidc_verifier().is_trusted(payload.get("iss", "")):
            return
        if aud != config.AUTHORITY_ISSUER:
            raise HTTPException(status_code=401, detail="Invalid token audience")


#: What each named platform scope is allowed to reach, as ``scope -> (method, path predicate)``.
#:
#: Default-deny, and that is the whole point: a scope this table does not know is a bound Mantle
#: cannot honour, and honouring it as "unrestricted" is how the claim became decorative in the
#: first place. An unknown ``platform.*`` scope is refused, so adding a purpose to Origin's table
#: without adding it here fails closed and loudly, rather than silently granting everything.
#:
#: Only ``platform.*`` scopes are governed. Ordinary OIDC tokens carry `scope` claims full of
#: things Mantle has never interpreted (`openid`, `profile`, `email`, an IdP's own vocabulary), and
#: refusing those would break every external-IdP login. The narrow prefix is what makes this
#: enforceable today instead of a migration.
_PLATFORM_SCOPE_PREFIX = "platform."


def _scope_allows(scope: str, method: str, path: str) -> bool:
    """Is *scope* permitted to make this request? Each platform scope is pinned to the routes and
    ids its one caller reaches; any other scope reaches nothing.

        platform.credential.use (Iris)   GET an authorizer, POST /artifacts/{credential}/use
        platform.stripe.resolve (Ophan)  POST /secrets/reveal
    """
    if scope == "platform.credential.use":
        # The platform's own credentials: its mail sender (`seed_provisioning/platform_email`) and
        # its OAuth clients (`seed_provisioning/platform_oauth`). Read each authorizer, and have
        # each of its credentials released for use, sealed to Iris, where the credential names.
        # Pinned to those ids, so the token reaches nothing else in the store.
        from mantle.services.seed_provisioning.platform_email import platform_mail_ids
        from mantle.services.seed_provisioning.platform_oauth import platform_oauth_ids
        for ids in [platform_mail_ids()] + platform_oauth_ids():
            if not ids:
                continue
            if method == "GET" and path.rstrip("/") == f"/artifacts/{ids['authorizer']}":
                return True
            if method == "POST" and path in {f"/artifacts/{v}/use" for k, v in ids.items() if k != "authorizer"}:
                return True
        return False
    if scope == "platform.stripe.resolve":
        return method == "POST" and path.rstrip("/") == "/secrets/reveal"
    return False


def _enforce_token_scope(auth: "AuthContext", request: Optional[Request]) -> None:
    """Refuse a platform-scoped token on anything its scope does not name.

    `aud` and `act.sub` sit inside the same Core-signed token, so a stolen delegation carries both
    unchanged — a presenter-replay check on those fields cannot distinguish platform automation
    from a genuine user delegation. What actually constrains a platform-scoped token is its shape:
    the only tokens whose `aud` and `act.sub` differ are system delegations, and the rule this
    enforces is that platform automation may not read a credential; only a user-delegated call may.

    This lives at the authorizing layer rather than as a Chorus-side replay rule: it covers both
    purposes, and it does not care which service presents the token.

    Not established: the system principal's id derives from the instance namespace and needs
    Origin's key material, so what it can reach is not resolved here. On the live store: 3,637
    grants, 12 grantees, exactly one naming a platform principal (`platform.consolidate`) —
    suggestive of a small blast radius, not proof.
    """
    scope = (auth.scope or "").strip()
    if not scope or not scope.startswith(_PLATFORM_SCOPE_PREFIX):
        return
    # No request means no path to judge. Fail CLOSED: a scoped token whose target cannot be
    # determined is exactly the case this exists to refuse.
    method = (request.method if request is not None else "") or ""
    path = (request.url.path if request is not None else "") or ""
    if _scope_allows(scope, method, path):
        return
    logger.warning(
        "refused a platform-scoped token: scope=%r may not reach %s %s (principal=%s actor=%s)",
        scope, method or "?", path or "?", auth.principal_id, auth.actor,
    )
    raise HTTPException(
        status_code=403,
        detail=f"token scope {scope!r} does not permit this operation",
    )


#: The audience Origin narrows a delegation to for Ember (`aud` = `act.sub`). Review 8, R3.
EMBER_ACTOR = "ember"
EMBER_MEMORY_IDENTITY = "ember:memory"
#: What a memory Ember writes may be: text, nothing typed (review 11).
EMBER_MEMORY_CONTENT_TYPES = ("text/markdown", "text/plain")
#: The narrow audiences Origin's token exchange issues (`NARROW_AUDIENCES` there): Ember and the
#: persona servers (review 11, H3). `MANTLE_NARROW_AUDIENCES` (comma-separated, or a JSON list)
#: names them here.
DEFAULT_NARROW_AUDIENCES = ("ember", "aria", "astra", "iris", "lumen", "ophan", "sage", "seraph", "crystal")

_ID = r"(?!visible$|trash$|platform-operators$|recall$|batch$)[^/]+"
#: What each narrowed scope reaches, as explicit (method, route) allowlists (review 9, M7). A
#: narrowed delegation reaches only the union of its scopes' routes, and a scope this table does
#: not know reaches nothing. Ember shares nothing (review 11): sharing happens
#: only in the person's own session. A persona's narrowed delegation reaches no Mantle route: a
#: persona calls Mantle on its own server delegation, which it obtains from Origin for that
#: narrowed delegation (`persona:<name>` scopes are listed here, empty, so the rule is explicit).
#: The operators the platform offers, and whether the caller may invoke each: a verdict about the
#: caller, never content. Crystal's operator gate asks it with the delegation the app sends a persona
#: (narrowed to that persona, or to Crystal) before every persona tool call (2026-11-10: refused
#: here, every persona tool call through Crystal answered 503, timers' arm among them).
_PLATFORM_OPERATORS = ("GET", re.compile(r"^/artifacts/platform-operators/?$"))
NARROWED_SCOPE_ROUTES = {
    "ember:memory": (("POST", re.compile(r"^/artifacts/?$")),),
    # Ember's read check is a verdict, never content (review 10): Ember opens no person's key.
    "ember:read": (("GET", re.compile(r"^/grants/my-access/?$")),),
    "persona:aria": (_PLATFORM_OPERATORS,),
    "persona:astra": (_PLATFORM_OPERATORS,),
    "persona:iris": (_PLATFORM_OPERATORS,),
    "persona:lumen": (_PLATFORM_OPERATORS,),
    "persona:ophan": (_PLATFORM_OPERATORS,),
    "persona:sage": (_PLATFORM_OPERATORS,),
    "persona:seraph": (_PLATFORM_OPERATORS,),
    "persona:crystal": (_PLATFORM_OPERATORS,),
    # A native client's sign-in Origin narrows to Mantle (`NARROW_CLIENTS` there, mantle-login's):
    # the owner's home node, enrolled, dialled and kept in step on their own sign-in (the upstream
    # round lists the owner's roots and reads and applies rows under each, `mesh.core_plane`), and
    # nothing else.
    "mantle:home": (("POST", re.compile(r"^/keys/home-enrol/?$")),
                    *((m, re.compile(r"^/mesh/plane/.+$")) for m in ("GET", "HEAD", "PUT")),
                    ("GET", re.compile(r"^/core/roots/?$")),
                    ("GET", re.compile(r"^/core/peer/[^/]+/(digest|keys/\d+|wait)/?$")),
                    ("POST", re.compile(r"^/core/peer/[^/]+/(rows|apply)/?$"))),
}

_GET_ID = ("GET", re.compile(rf"^/artifacts/{_ID}/?$"))
_PATCH_ID = ("PATCH", re.compile(rf"^/artifacts/{_ID}/?$"))
_GET_CHILDREN = ("GET", re.compile(rf"^/artifacts/{_ID}/children/?$"))
_GET_CONTENT = ("GET", re.compile(rf"^/artifacts/{_ID}/content/?$"))
_GET_CONTENT_URL = ("GET", re.compile(rf"^/artifacts/{_ID}/content-url/?$"))
_USE = ("POST", re.compile(rf"^/artifacts/{_ID}/use/?$"))
_OP = ("POST", re.compile(rf"^/artifacts/{_ID}/op/[^/]+/?$"))
#: A collection's queue (`services/work_queue`): claim from it, renew, release and settle a claim.
_QUEUE = ("POST", re.compile(rf"^/artifacts/{_ID}/(claim|lease|release|settle)/?$"))
_CREATE = ("POST", re.compile(r"^/artifacts/?$"))
_VISIBLE = ("GET", re.compile(r"^/artifacts/visible/?$"))
_OPERATORS = ("GET", re.compile(r"^/artifacts/platform-operators/?$"))
_MY_ACCESS = ("GET", re.compile(r"^/grants/my-access/?$"))
_RECALL = ("POST", re.compile(r"^/artifacts/recall/?$"))
_EVENTS = ("GET", re.compile(r"^/events/?$"))
#: The core's routes (`core/router.py`) that answer what the `/artifacts` routes above answer:
#: Crystal's client reads and writes the core (`crystal/mantle.py`), so its reach is listed on both.
#: A core create files its node with a second call (`children` or `links`), where `/artifacts`
#: took the container in the create.
_CORE_NODE = r"^/core/nodes/[^/]+"
_CORE_GET_ID = ("GET", re.compile(_CORE_NODE + r"/?$"))
_CORE_PUT_ID = ("PUT", re.compile(_CORE_NODE + r"/?$"))
_CORE_GET_CHILDREN = ("GET", re.compile(_CORE_NODE + r"/(children|links)/?$"))
_CORE_VISIBLE = ("GET", re.compile(r"^/core/(visible|roots)/?$"))
_VISIBLE = ("GET", re.compile(r"^/artifacts/visible/?$"))
_CORE_SEARCH = ("GET", re.compile(r"^/core/search/?$"))
_CORE_CREATE = ("POST", re.compile(r"^/core/nodes/?$"))
_CORE_FILE = ("POST", re.compile(_CORE_NODE + r"/(children|links)/?$"))
#: What a persona's own server delegation reaches when Origin exchanged it from a delegation
#: narrowed to that persona (review 12, H5): the routes that persona's code calls on Mantle, and
#: nothing else. No grant, no delete, no platform route, and an update only where its persona writes.
NARROWED_SERVER_ROUTES = {
    "iris": (_GET_ID, _MY_ACCESS, _CREATE, _USE, ("POST", re.compile(r"^/mcp/?$"))),
    "lumen": (_GET_ID, _GET_CHILDREN, _VISIBLE, _OPERATORS, _MY_ACCESS, _CREATE, _USE, _OP,
              ("POST", re.compile(r"^/artifacts/batch/?$"))),
    # Sage answers from what a linked collection or workspace holds, so it lists one's children;
    # each child is still decided by `check_access` and, on a run, by the job's reach. Refused
    # here, the collection would read as empty and the run would have no evidence.
    "sage": (_GET_ID, _GET_CHILDREN, _VISIBLE, _RECALL, _CREATE, _USE),
    # The app calls these directly. Aria and Ophan call nothing on Mantle
    # of their own: the operators' verdict alone. Seraph reads (an artifact, a container's
    # children); its archive goes through the person, never its own delegation: no write.
    "aria": (_OPERATORS,),
    # Astra writes a document with its authorship record (`write_document`): it reads the
    # artifact and its text, then PATCHes both under the read's ETag; `check_authorship_claim`
    # reads the same and may keep its result as a new artifact. Each is still the person's access.
    "astra": (_GET_ID, _GET_CONTENT_URL, _PATCH_ID, _CREATE, _OPERATORS),
    "ophan": (_OPERATORS,),
    "seraph": (_GET_ID, _GET_CHILDREN, _OPERATORS),
    "crystal": (_GET_ID, _GET_CHILDREN, _GET_CONTENT, _VISIBLE, _OPERATORS, _MY_ACCESS, _CREATE,
                _RECALL, _OP, ("GET", re.compile(r"^/type-definitions/[^/]+/?$")),
                ("GET", re.compile(r"^/status/?$")),
                _CORE_GET_ID, _CORE_GET_CHILDREN, _CORE_VISIBLE, _CORE_SEARCH, _CORE_CREATE,
                _CORE_FILE,
                # A type's operation that writes as the person (a notice's Done and Snooze, an
                # update that keeps a blanked title): Mantle decides it by the person's Update.
                _CORE_PUT_ID),
}
_SERVER_PREFIX = "agience-server-"
#: The desktop relay a person connects (`relay`, scope `relay:host`) is served by Crystal: Origin
#: exchanges a delegation narrowed to the relay, from Crystal only, for Crystal's server delegation
#: with that scope. It writes the person's relay server artifact and nothing else (`relay_write_allowed`).
RELAY_SCOPE = "relay:host"
RELAY_HOST = "crystal"
#: On the core the relay finds its node among the person's roots, makes it, reads and writes it;
#: `relay_core_allowed` holds each to that one node, as `relay_write_allowed` does here.
RELAY_SERVER_ROUTES = (_CREATE, _PATCH_ID, _CORE_CREATE, _CORE_PUT_ID, _CORE_GET_ID,
                       ("GET", re.compile(r"^/core/roots/?$")))
RELAY_CONTENT_TYPE = "application/vnd.agience.mcp-server+json"


def narrow_audiences() -> Optional[frozenset]:
    """The narrow audiences, or None when `MANTLE_NARROW_AUDIENCES` does not parse: then every
    delegation is treated as narrowed, and reaches nothing (fails closed)."""
    import json as _json
    import os as _os

    raw = (_os.getenv("MANTLE_NARROW_AUDIENCES") or "").strip()
    if not raw:
        return frozenset(DEFAULT_NARROW_AUDIENCES)
    if raw[:1] in "[{":
        try:
            parsed = _json.loads(raw)
        except ValueError:
            return None
        names = list(parsed) if isinstance(parsed, (list, dict)) else None
        if names is None or not all(isinstance(n, str) and n for n in names):
            return None
        return frozenset(names)
    names = [n.strip() for n in raw.split(",")]
    if not all(names):
        return None
    return frozenset(names)


def is_narrowed(auth: "AuthContext") -> bool:
    """A delegation Origin's token exchange narrowed, recognised from Origin's claims: a delegation
    whose `aud` is its own actor (`act.sub`) and a narrow audience, or one carrying any scope that is
    not a platform purpose. The actor's name alone decides nothing."""
    aud = getattr(auth, "delegation_aud", None)
    if not aud:
        return False                          # not a delegation
    if getattr(auth, "narrowed", False) is True:
        return True                           # Origin says so (review 12, H5)
    auds = narrow_audiences()
    if auds is None:
        return True
    # Addressed to itself as a narrow audience, or to a page's own origin (a facet Origin narrowed
    # a sign-in to): a persona server's own delegation is addressed to its client id, never these.
    if aud == str(getattr(auth, "actor", None) or "") and (
            aud in auds or aud.startswith(("https://", "http://"))):
        return True
    scopes = (getattr(auth, "scope", None) or "").split()
    return any(not s.startswith(_PLATFORM_SCOPE_PREFIX) for s in scopes)


def narrowed_for(auth) -> Optional[str]:
    """Whom a narrowed delegation is narrowed to: its audience, or Ember for the one Origin
    addresses to Mantle when Ember exchanges its own (`aud` `mantle`, actor `ember`, review 21,
    F6). Ember never forwards the delegation addressed to itself."""
    aud = getattr(auth, "delegation_aud", None)
    actor = str(getattr(auth, "actor", "") or "")
    if aud == "mantle" and getattr(auth, "narrowed", False) is True and (
            actor == EMBER_ACTOR or actor.startswith(_SERVER_PREFIX)):
        return actor          # Ember's, or a persona's server delegation (review 22)
    return aud


def is_ember(auth) -> bool:
    """A delegation Origin narrowed to Ember: addressed to Ember, or Origin's exchange of it
    addressed to Mantle."""
    return is_narrowed(auth) and narrowed_for(auth) == EMBER_ACTOR


def enforce_narrowed_bounds(auth: "AuthContext", request: Optional[Request]) -> None:
    """A narrowed delegation reaches only what its declared scopes list; anything else is 403."""
    if not is_narrowed(auth):
        return
    method = (request.method if request is not None else "") or ""
    path = (request.url.path if request is not None else "") or ""
    aud = narrowed_for(auth)
    # A persona's own server delegation exchanged from one narrowed to it: that persona's routes.
    if (getattr(auth, "narrowed", False) is True and (aud or "").startswith(_SERVER_PREFIX)
            and aud == str(getattr(auth, "actor", "") or "")):
        persona = aud[len(_SERVER_PREFIX):]
        scopes = (getattr(auth, "scope", None) or "").split()
        routes = NARROWED_SERVER_ROUTES.get(persona, ())
        if job_reach_of(auth) is not None:
            # A timer's own delegation also writes the timer's state, inside its reach.
            routes = (*routes, *JOB_SERVER_ROUTES.get(persona, ()))
        if (not scopes or f"persona:{persona}" in scopes) and any(
                method == m and rx.match(path) for m, rx in routes):
            return
        if persona == RELAY_HOST and scopes == [RELAY_SCOPE] and any(
                method == m and rx.match(path) for m, rx in RELAY_SERVER_ROUTES):
            return
    for scope in (getattr(auth, "scope", None) or "").split():
        # A scope counts only for its own audience: `ember:*` for Ember, `persona:<n>` for n.
        owner = scope.split(":", 1)[0] if ":" in scope else ""
        if owner == "persona":
            owner = scope.split(":", 1)[1]
        if owner != aud:
            continue
        if any(method == m and rx.match(path) for m, rx in NARROWED_SCOPE_ROUTES.get(scope, ())):
            return
    logger.warning("refused a narrowed delegation on %s %s (aud=%s scope=%r principal=%s)",
                   method or "?", path or "?", aud, auth.scope, auth.principal_id)
    raise HTTPException(status_code=403, detail="this delegation's scope does not reach this route")


#: The name earlier callers use; the bound is now the scope's, whatever the audience.
enforce_ember_bounds = enforce_narrowed_bounds


def ember_create_allowed(auth: "AuthContext", body: dict) -> None:
    """On an Ember delegation, a create is the caller's memory collection (`identity`
    `ember:memory`, no container) or a memory inside that collection; nothing else."""
    if not is_ember(auth):
        return
    from mantle.services.artifact_identity import derive_artifact_id
    mine = derive_artifact_id(str(auth.user_id or auth.principal_id), EMBER_MEMORY_IDENTITY)
    b = body or {}
    if b.get("source_artifact_id"):
        raise HTTPException(status_code=403, detail="an Ember delegation links nothing")
    # The memory collection is the person's own, made by Mantle at their sign-in on their own
    # token (review 10): Ember only writes into it, as a drop, and only a plain memory: never a
    # collection, a credential or any other typed artifact (review 11).
    ct = str(b.get("content_type") or "text/markdown")
    if (not b.get("identity") and b.get("container_id") == mine
            and ct in EMBER_MEMORY_CONTENT_TYPES):
        return
    raise HTTPException(status_code=403, detail="an Ember delegation creates only in the "
                                                "caller's own memory collection")


def is_relay_host(auth) -> bool:
    """Crystal's server delegation exchanged from one narrowed to the person's desktop relay."""
    return (getattr(auth, "narrowed", False) is True
            and narrowed_for(auth) == _SERVER_PREFIX + RELAY_HOST
            and (getattr(auth, "scope", None) or "").split() == [RELAY_SCOPE])


def relay_identity(user_id: str) -> str:
    """The identity of a person's relay server artifact: one per owner (Crystal's `relay_registry`)."""
    return f"relay:{user_id}"


def _relay_context_only(context: Any) -> bool:
    if not isinstance(context, dict) or set(context) != {"mcp_server"}:
        return False
    block = context["mcp_server"]
    return (isinstance(block, dict) and block.get("kind") == "relay"
            and set(block) <= {"kind", "online"} and isinstance(block.get("online", False), bool))


def relay_write_allowed(auth: "AuthContext", body: dict, artifact_id: Optional[str] = None) -> None:
    """On the relay host's delegation, a write is the person's own relay server artifact and nothing
    else: a create of it (its identity, its type, a relay `mcp_server` block, no container, no link),
    or an update of that block alone on it."""
    if not is_relay_host(auth):
        return
    from mantle.services.artifact_identity import derive_artifact_id
    user = str(auth.user_id or "")
    b = {k: v for k, v in (body or {}).items() if v is not None}
    if artifact_id is None:
        if (user and b.get("identity") == relay_identity(user)
                and b.get("content_type") == RELAY_CONTENT_TYPE
                and set(b) <= {"identity", "content_type", "name", "context"}
                and _relay_context_only(b.get("context"))):
            return
    elif (user and artifact_id == derive_artifact_id(user, relay_identity(user))
          and set(b) == {"context"} and _relay_context_only(b["context"])):
        return
    raise HTTPException(status_code=403, detail="the relay host writes only the person's own "
                                                "relay server artifact")


def _relay_core_context(user: str, context: Any) -> bool:
    """A relay node's context: the person's relay identity, a title, a relay `mcp_server` block,
    and the keys the store keeps; nothing else."""
    from mantle.services.mint_context import SERVER_OWNED_KEYS
    if not isinstance(context, dict) or context.get("identity") != relay_identity(user):
        return False
    rest = {k: v for k, v in context.items()
            if k not in SERVER_OWNED_KEYS and k not in ("identity", "title")}
    return _relay_context_only(rest) and isinstance(context.get("title", ""), str)


def relay_core_allowed(auth: "AuthContext", *, create: Optional[dict] = None,
                       node: Optional[dict] = None, update: Optional[dict] = None,
                       roots_of: Any = False) -> None:
    """On the relay host's delegation, the core reaches the person's own relay server node and
    nothing else: a listing of their roots of its type, a create of it (its identity, its type, a
    relay `mcp_server` block, no parent, no content), and a read or update of a node of its type
    they made that carries their relay identity, the update writing that context alone."""
    if not is_relay_host(auth):
        return
    user = str(auth.user_id or "")
    ok = bool(user)
    if roots_of is not False:
        ok = ok and roots_of == RELAY_CONTENT_TYPE
    if create is not None:
        ok = ok and (create.get("content_type") == RELAY_CONTENT_TYPE
                     and not create.get("parent") and not create.get("before")
                     and create.get("content") is None and not create.get("vectors")
                     and _relay_core_context(user, create.get("context")))
    if node is not None:
        ok = ok and (node.get("content_type") == RELAY_CONTENT_TYPE
                     and node.get("created_by") == user
                     and _relay_core_context(user, node.get("context")))
    if update is not None:
        ok = ok and (update.get("content") is None and not update.get("vectors")
                     and _relay_core_context(user, update.get("context")))
    if not ok:
        raise HTTPException(status_code=403, detail="the relay host writes only the person's own "
                                                    "relay server artifact")


def enforce_token_bounds(auth: "AuthContext", request: Optional[Request], *,
                         nonce_source: Any = None, store_db: Any = None) -> None:
    """Every bound a resolved credential carries beyond its grants: its scope and its key's nonce.

    Called by every path that authenticates a caller — `get_auth` for HTTP, the `/events`
    handshake for the WebSocket — so a bound holds on every route rather than on the routes that
    remembered to ask. `nonce_source` is what carries the challenge header when it is not
    `request`: a WebSocket has headers but no method, and the scope check needs the method.
    `store_db` holds the ledger that spends a key's challenge.
    """
    _enforce_token_scope(auth, request)
    enforce_narrowed_bounds(auth, request)
    enforce_job_reach_routes(auth, request)
    check_inbound_nonce(nonce_source if nonce_source is not None else request, auth,
                        store_db=store_db)


# -- a timer's delegation: its reach -------------------------------------------

def job_reach_of(auth: Any) -> Optional[tuple]:
    """The reach a credential is held to (`AuthContext.job_reach`), or None when it carries none."""
    reach = getattr(auth, "job_reach", None)
    return reach if isinstance(reach, tuple) else None


def _job_reach_claim(payload: dict) -> Optional[tuple]:
    """Origin's `job_reach` claim as a tuple of ids, None when the token carries none, and an empty
    tuple (which reaches nothing) when it carries one that is not a list of ids."""
    if "job_reach" not in payload:
        return None
    raw = payload.get("job_reach")
    if not isinstance(raw, list) or not all(isinstance(r, str) and r for r in raw):
        return ()
    return tuple(raw)


def _reach_actions_claim(payload: dict) -> Optional[frozenset]:
    """Origin's `reach_actions` claim as a set of actions, None when the token carries none, and
    an empty set (which conducts nothing) when it carries one that is not a list of names."""
    if "reach_actions" not in payload:
        return None
    raw = payload.get("reach_actions")
    if not isinstance(raw, list) or not all(isinstance(r, str) and r for r in raw):
        return frozenset()
    return frozenset(raw)


def _reach_by_claim(payload: dict) -> Optional[dict]:
    """Origin's `reach_by` claim as {id: frozenset of actions}, None when the token carries
    none, and an empty map (which conducts nothing) when it is not a map of id to names."""
    if "reach_by" not in payload:
        return None
    raw = payload.get("reach_by")
    if not isinstance(raw, dict) or not all(
            isinstance(k, str) and k and isinstance(v, list)
            and all(isinstance(a, str) and a for a in v) for k, v in raw.items()):
        return {}
    return {k: frozenset(v) for k, v in raw.items()}


def reach_by_of(auth: Any) -> Optional[dict]:
    """The actions a credential's reach conducts on each id (`AuthContext.reach_by`), or None."""
    by = getattr(auth, "reach_by", None)
    return by if isinstance(by, dict) else None


#: An agent's provider token names what it may do in its ``scope`` claim (space-separated, or a
#: ``scp`` list), one scope per action: ``agience:read``, ``agience:update`` and so on, for each of
#: `mantle.attenuation.ACTIONS` (EXTERNAL-ISSUERS.md).
SCOPE_PREFIX = "agience:"


def _scope_actions(payload: dict) -> frozenset:
    """The actions an agent's token names in its scopes; other scopes name none."""
    from mantle.attenuation import ACTIONS
    raw = payload.get("scope", payload.get("scp"))
    names = raw.split() if isinstance(raw, str) else (
        [str(n) for n in raw] if isinstance(raw, (list, tuple)) else [])
    return frozenset(n[len(SCOPE_PREFIX):] for n in names
                     if n.startswith(SCOPE_PREFIX) and n[len(SCOPE_PREFIX):] in ACTIONS)


def scope_actions_of(auth: Any) -> Optional[frozenset]:
    """The actions an agent's provider token may take (`AuthContext.scope_actions`), or None
    for a credential its scopes do not limit."""
    actions = getattr(auth, "scope_actions", None)
    return actions if isinstance(actions, frozenset) else None


def reach_actions_of(auth: Any) -> Optional[frozenset]:
    """The actions a credential's reach conducts (`AuthContext.reach_actions`), or None."""
    actions = getattr(auth, "reach_actions", None)
    return actions if isinstance(actions, frozenset) else None


#: What a persona's own delegation reaches beyond `NARROWED_SERVER_ROUTES` when it is a timer's
#: (`job_reach`): Lumen writes the timer's state back and listens on the event stream for what a
#: trigger watches, and Crystal closes the run record it opened inside the reach. No other
#: delegation of Lumen's patches or listens, and none of Crystal's patches.
JOB_SERVER_ROUTES = {"lumen": (_PATCH_ID, _EVENTS), "crystal": (_PATCH_ID,)}

#: What a timer's work calls, each addressed by id or creating inside one, so that every one is
#: decided by `check_access` against the reach. The event stream is among them because it asks
#: `check_access` of each event it delivers, so a job hears only what its reach holds. The listings
#: a step lists with (`_VISIBLE`, and the core's `_CORE_VISIBLE`) answer only inside the reach
#: (`artifacts_router._visible_within_job_reach`, the core session's seeds). Search routes and
#: grants are not: those answer from the person's whole reach.
#: `_MY_ACCESS`: Crystal's gate asks it before running a timer's target (every
#: firing failed "upstream 403 from /grants/my-access"). It answers through `check_access`, which
#: holds the job to its reach, so it says yes only within what the grant reaches.
#: `_QUEUE`: a claim asks `check_access` of the collection, a renewal, release or settle of the item.
#: The core's routes for the same work (`core/router.py`), each held to the reach by the session's
#: seeds (`reach_seeds`): a node read and written, its children and links read, a node made and
#: filed or linked inside one. Crystal's client reads and writes the core, so without them every
#: run answered 403. Not the core's search or Trash.
JOB_REACH_ROUTES = (_GET_ID, _PATCH_ID, _GET_CHILDREN, _GET_CONTENT, _CREATE, _USE, _OP, _QUEUE,
                    _OPERATORS, _MY_ACCESS, _EVENTS, ("POST", re.compile(r"^/artifacts/batch/?$")),
                    ("GET", re.compile(r"^/type-definitions/[^/]+/?$")),
                    _CORE_GET_ID, _CORE_PUT_ID, _CORE_GET_CHILDREN, _CORE_CREATE, _CORE_FILE,
                    _VISIBLE, _CORE_VISIBLE)

#: The actions a reach conducts when its credential names none (a timer's): it reads, writes, adds
#: and runs; it never deletes, evicts, shares or administers. A credential that names its actions (a
#: Key's, an agent session's `reach_actions`) conducts those, and never more than its person holds.
JOB_REACH_ACTIONS = frozenset({"create", "read", "update", "invoke", "add"})

#: The scope of an agent session's delegation: the person's (`sub`), acted by the agent
#: (`act.sub`), held to the approval's collections (`job_reach`) and actions (`reach_actions`).
AGENT_SCOPE = "mantle:agent"
#: What an agent session's delegation reaches: a timer's routes, and an artifact's links, which
#: name its inbox and whom it may message. Each is decided by `check_access` against the reach.
#: A Key artifact's token (`services.artifact_tokens`) also speaks MCP, whose tools dispatch
#: into these same handlers, and reads what it is (`GET /credentials/self`) and whose ids it acts
#: with (`GET /credentials/whoami`).
AGENT_ROUTES = (*JOB_REACH_ROUTES, ("GET", re.compile(rf"^/artifacts/{_ID}/links/?$")),
                ("POST", re.compile(r"^/mcp/?$")), ("GET", re.compile(r"^/credentials/(self|whoami)/?$")))
NARROWED_SCOPE_ROUTES[AGENT_SCOPE] = AGENT_ROUTES


def enforce_job_reach_routes(auth: "AuthContext", request: Optional[Request]) -> None:
    """A timer's delegation reaches only `JOB_REACH_ROUTES`; anything else is 403."""
    if job_reach_of(auth) is None:
        return
    method = (request.method if request is not None else "") or ""
    path = (request.url.path if request is not None else "") or ""
    scopes = (getattr(auth, "scope", None) or "").split()
    routes = AGENT_ROUTES if AGENT_SCOPE in scopes else JOB_REACH_ROUTES
    if any(method == m and rx.match(path) for m, rx in routes):
        return
    logger.warning("refused a timer's delegation on %s %s (principal=%s)", method or "?",
                   path or "?", auth.principal_id)
    raise HTTPException(status_code=403, detail="a timer's delegation reaches only the items it "
                        "was granted")


def reach_seeds(action: str, reach: tuple, actions: Optional[frozenset] = None,
                by: Optional[dict] = None) -> frozenset:
    """The ids of `reach` a credential's `action` starts from: none for an action the credential's
    `actions` leave out (`JOB_REACH_ACTIONS` when it names none), and of the rest those `by` lets
    conduct it. One rule for the current store and the core (`mantle.core.reach`)."""
    if not reach or action not in (JOB_REACH_ACTIONS if actions is None else actions):
        return frozenset()
    return frozenset(str(r) for r in reach if r and (by is None or action in by.get(r, ())))


def within_job_reach(store_db: Database, artifact_id: str, action: str, doc: dict,
                     reach: tuple, actions: Optional[frozenset] = None,
                     by: Optional[dict] = None, memo: Optional[dict] = None) -> bool:
    """Is `artifact_id` (or its root) one of `reach`, or under one along edges that conduct
    `action`? Diamond's answer (`diamond.Reach`), seeded from the reach, so the reach is a light
    cone exactly as a grant over those ids would be. `actions`, when given (`reach_actions`),
    narrows what the reach conducts further, and `by` (`reach_by`) what each id in it conducts.
    `memo` is the request's, keeping one walk per reach and action across a page."""
    seeds = reach_seeds(action, reach, actions, by)
    if not seeds:
        return False
    from mantle.search.mantle.diamond import Reach
    key = (seeds, action)
    walk = memo.get(key) if memo is not None else None
    if walk is None:
        walk = Reach(store_db, sorted(seeds), action)
        if memo is not None:
            memo[key] = walk
    targets = {str(artifact_id), str(doc.get("root_id") or artifact_id)}
    return bool(walk.of(targets))


def _check_grant_permission(grants: List[GrantEntity], action: str, resource_id: str = None) -> bool:
    """Check if any allow-effect grant permits the requested action.

    Deny-effect grants are excluded — callers that need deny semantics
    should use check_access instead.
    """
    perm_attr = f"can_{action}"
    for grant in grants:
        if grant_is_deny(grant):
            continue
        if not getattr(grant, perm_attr, False):
            continue
        if resource_id and getattr(grant, "resource_id", None) != resource_id:
            continue
        return True
    return False


def _get_end_user_token_payload(token: str) -> dict:
    """Decode user-only JWT, rejecting API-key JWTs."""
    payload = verify_token(token, expected_audience=config.AUTHORITY_ISSUER)
    if not payload or "sub" not in payload:
        raise HTTPException(status_code=401, detail="Invalid or malformed token")
    if is_retired_api_key_jwt(payload):
        raise HTTPException(status_code=401, detail="API keys have been retired; use a grant key")
    return payload


async def get_end_user_claims(
    token: str = Security(oauth2_scheme)
) -> dict:
    return _get_end_user_token_payload(token)


# ---------------------------------------------------------------------------
# Core resolution
# ---------------------------------------------------------------------------

#: The 401 detail for each reason Origin's sign-in bounds refuse a token: stale bounds
#: say so, since signing in again does not help while this node cannot read them.
_BOUND_DETAIL = {
    "stale": "this node's copy of Origin's sign-in bounds is stale, so no token can be checked "
             "against them; retry shortly",
    "no_iat": "this token has no issue time, so it cannot be checked against Origin's sign-in "
              "bounds; sign in again",
}
_SIGNED_OUT = "this token was issued before its person signed out; sign in again"


def _issued_before_its_bound(payload: dict) -> Optional[str]:
    """Why Origin's published sign-in bounds end a token with these claims, as a 401 detail, or
    None (`prism.trust.not_before`, polled from Origin and checked against its signature). Only a
    token Origin issued is bounded: a person token or delegation whose `iss` is the authority
    issuer. Such a token with no `iat` is refused (review 12, M8)."""
    if str(payload.get("iss") or "") != str(getattr(config, "AUTHORITY_ISSUER", "") or "~"):
        return None
    try:
        from prism.trust import not_before
    except Exception:                                             # noqa: BLE001 — no prism here
        return None
    try:
        from mantle.services import authority_ledger as _al
        _al.listen_for_sign_in_bounds()
    except Exception:                                             # noqa: BLE001
        pass
    if not hasattr(not_before, "refusal"):                        # an older prism
        return _SIGNED_OUT if not_before.refused(payload) else None
    why = not_before.refusal(payload)
    return None if why is None else _BOUND_DETAIL.get(why, _SIGNED_OUT)


def resolve_auth(
    token: str,
    store_db: Database,
    request: Optional[Request] = None,
) -> AuthContext:
    """Core auth resolution — usable from both FastAPI deps and ASGI middleware.

    Token dispatch:
    1. Parse optional artifact-id prefix (``{artifact_id}:agk_xxx``).
    2. ``agk_`` prefix → grant key: the bearer acts AS a grant (see
       :mod:`services.grant_key_service`).
    3. JWT (``ey`` prefix) → decode + dispatch by ``principal_type``.

    First, a token shaped ``<prefix><root id>.<secret>`` is an artifact's token
    (:mod:`services.artifact_tokens`).
    """
    if not token:
        raise HTTPException(status_code=401, detail="Missing Bearer token")

    raw_token = token.strip()
    target_artifact_id: Optional[str] = None

    # --- An artifact's token: `<prefix><root id>.<secret>` (`services.artifact_tokens`) ---
    # The person who created the Key artifact, acted by its agent if it names one, held to its
    # reach. A token of
    # this shape that does not resolve is refused here; it never falls through.
    from mantle.services import artifact_tokens
    if artifact_tokens.looks_like(raw_token):
        resolved = artifact_tokens.auth_of(store_db, raw_token)
        if resolved is None:
            raise HTTPException(status_code=401, detail="Invalid or ended artifact token")
        return resolved

    # --- prefix parsing: {artifact_id}:agk_xxx ---
    if ":" in raw_token and not raw_token.startswith("ey"):
        parts = raw_token.split(":", 1)
        if len(parts) == 2 and parts[1].startswith(grant_key_service.KEY_PREFIX):
            target_artifact_id = parts[0]
            raw_token = parts[1]

    # --- Grant key path ---
    #
    # The credential resolves to a grant, and the grant is the whole authorization —
    # there is no scope grammar layered on top of it. A bundle expands here, once, so
    # every downstream consumer sees a flat list of effective grants and none of them
    # needs to know whether the key was a single-resource key or a bundle.
    if raw_token.startswith(grant_key_service.KEY_PREFIX):
        root = grant_key_service.authenticate(store_db, raw_token)
        if root is None:
            raise HTTPException(status_code=401, detail="Invalid grant key")
        grants = grant_key_service.resolve(store_db, root)

        return AuthContext(
            principal_id=root.id or "",
            principal_type="grant_key",
            # A key is not a person. It carries no user_id, so nothing downstream can
            # mistake it for the issuing user and hand it that user's full light cone —
            # `check_access` resolves it through `ledger_identity` instead.
            user_id=None,
            grants=grants,
            grant_key_id=root.id or None,
            bearer_grant=root,
            target_artifact_id=target_artifact_id,
        )

    # A retired credential must say so. Falling through to the JWT branch would report
    # a decommissioned API key as a malformed token, which sends the holder looking in
    # the wrong place.
    if raw_token.startswith("agc_"):
        raise HTTPException(
            status_code=401,
            detail="API keys have been retired; use a grant key (see POST /grants/keys)",
        )

    # --- JWT path ---
    payload = verify_token(raw_token)
    if payload is None and raw_token.count(".") == 2:
        # A well-formed JWT from an UNKNOWN issuer may be a newly-added issuer
        # artifact the verifier hasn't loaded yet — refresh trust from the store
        # (throttled, fail-open) and retry once.
        try:
            from mantle.services.oidc import get_oidc_verifier
            if get_oidc_verifier().refresh_if_unknown_iss(store_db, raw_token):
                payload = verify_token(raw_token)
        except Exception:
            logger.debug("issuer refresh-on-miss failed", exc_info=True)
    if payload and "sub" in payload:
        # Origin's sign-in bounds (review 11, M2): a token issued before its person signed out,
        # or before a signing-key rollover, is no longer good here either.
        bound = _issued_before_its_bound(payload)
        if bound:
            raise HTTPException(status_code=401, detail=bound)
        # A token with a purpose (Origin's refresh, email-verification and password-reset tokens,
        # a use verdict) is no bearer (review 22, F6): it is signed with the same key as an access
        # token and marked only by `token_type`.
        if payload.get("token_type"):
            raise HTTPException(status_code=401, detail=f"a {payload.get('token_type')!r} token "
                                "is not an access token")
        jwt_principal_type = payload.get("principal_type", "user")

        # A `server` names nothing here. Mantle registers no servers, issues no server
        # credentials and keeps no server JWK plane — a server is an ordinary
        # `vnd.agience.server+json` artifact, and an artifact is not a principal. Such a
        # token resolved to a principal that held no grants and no user id, so
        # `check_access` refused it on every route.
        #
        # Rejected by name, and before the audience rule, rather than deleted and left to
        # fall through: the default branch below is the user branch, which would read
        # `sub` — the string `server/<client_id>` — as a person and hand it a user's
        # identity. A principal type this node cannot resolve is a 401, not a user.
        if jwt_principal_type == "server":
            raise HTTPException(
                status_code=401,
                detail="Server principals are not accepted; use a grant key (see POST /grants/keys)",
            )

        _validate_aud_for_principal(payload)

        if is_retired_api_key_jwt(payload):
            raise HTTPException(status_code=401, detail="API keys have been retired; use a grant key")

        if jwt_principal_type == "service":
            # Platform mutual JWT — a peer service (origin) identifying itself to
            # Mantle. `iss` carries the service name (verified by the dispatch in
            # `verify_token`).
            return AuthContext(
                principal_id=str(payload.get("iss", "")),
                principal_type="service",
                authority=str(payload.get("iss", "")) or None,
            )

        if jwt_principal_type == "mcp_client":
            # The subject is the user, the client is the actor — the same shape as
            # `delegation` below, because it is the same situation: a machine calling on a
            # person's behalf, where `sub` names the person and a second claim names the
            # machine. Origin mints exactly that (`auth_router`: `sub` = user id, `aud` =
            # the client), so `aud` is an audience, not an identity to hold grants under.
            #
            # Reading `aud` as `principal_id` would split this principal in two: everything
            # that keys on `user_id` — `check_access`, and `list_visible`'s light cone, which
            # resolves `auth.user_id` as a plain `"user"` — sees the person, but
            # `acting_principal.acting_from_auth` reads `principal_id`, so the key oracle
            # alone would resolve a light cone for the client id, find no grants under it,
            # and refuse every content key — a client could list artifacts and never read one.
            #
            # This widens nothing: it does not hand the client a reach it lacks, it makes key
            # custody agree with the authorization decision two other call sites in the same
            # request already make against `sub`. The reachable set is unchanged — a request
            # that is allowed stays allowed, a request that is denied stays denied — and what
            # changes is that content under an allowed artifact decrypts instead of failing
            # closed.
            #
            # `scopes` is deliberately not consulted: Origin records it as "a record of the
            # request and not a per-client entitlement", so narrowing by it would read an
            # unvouched-for client's own ask as authority.
            #
            # `principal_type` stays `"mcp_client"` rather than collapsing to `"user"` as
            # delegation does. `ledger_grantee_type` already maps it onto the ledger's
            # `"user"` grantee vocabulary, so the grant lookup is identical either way —
            # and keeping the name means the audit trail says which KIND of caller acted,
            # and that a `principal_type == "user"` gate (Origin has two) can still tell a
            # machine from a person.
            mcp_sub = payload.get("sub")
            return AuthContext(
                principal_id=str(mcp_sub) if mcp_sub else "",
                principal_type="mcp_client",
                user_id=str(mcp_sub) if mcp_sub else None,
                # `aud` is retained here and nowhere else: WHICH client acted for this user
                # is worth keeping even though it is not the authorization key. `actor` is
                # the field that already means exactly that (`ActingPrincipal.actor`: "NOT
                # consulted for the authorization decision"), `acting_from_auth` carries it
                # into the acting principal, and nothing in Mantle reads it to decide access.
                actor=_claim_aud_str(payload),
            )

        if jwt_principal_type == "delegation":
            _refuse_a_delegation_mantle_signed(payload)
            # All four identity-chain entities are required:
            # User (sub), Server (act.sub), Authority (iss), Host (host_id)
            d_sub = payload.get("sub")
            d_act_sub = (payload.get("act") or {}).get("sub")
            d_host = payload.get("host_id")
            if not d_sub:
                raise HTTPException(status_code=401, detail="Delegation token missing sub (user)")
            if not d_act_sub:
                raise HTTPException(status_code=401, detail="Delegation token missing act.sub (server)")
            if not d_host:
                raise HTTPException(status_code=401, detail="Delegation token missing host_id")
            return AuthContext(
                principal_id=str(d_sub),
                principal_type="user",
                user_id=str(d_sub),
                actor=str(d_act_sub),
                actor_signer=(str((payload.get("act") or {}).get("iss") or "") or None),
                authority=str(payload.get("iss", "")) or None,
                host_id=str(d_host),
                # Carried through so `_enforce_token_scope` can honour it. Origin stamps this from
                # its purpose table; a token without one is an ordinary user delegation and is
                # unaffected.
                scope=(str(payload.get("scope")) if payload.get("scope") else None),
                delegation_aud=_claim_aud_str(payload),
                narrowed=payload.get("narrowed") is True,
                job_reach=_job_reach_claim(payload),
                reach_actions=_reach_actions_claim(payload),
                reach_by=_reach_by_claim(payload),
            )

        # Default: user JWT.
        #
        # Multi-tenant: an external IdP's `sub` is unique only within its issuer,
        # so namespace it by (tenant, sub) to keep tenants isolated. Origin's own
        # user tokens already carry a globally-unique Agience UUID as `sub`, so
        # they pass through unchanged (external_user_id returns None for them).
        from mantle.services.oidc import get_oidc_verifier

        _oidc = get_oidc_verifier()
        ext_uid = _oidc.external_user_id(payload)
        if not ext_uid and _oidc.is_trusted(payload.get("iss", "")):
            # A trusted issuer's token that names no one by the issuer's subject claim (no `sub`,
            # or no verified `email`) is refused; its raw `sub` is never taken as an Agience id.
            raise HTTPException(status_code=401, detail="token names no subject this issuer maps")
        if ext_uid:
            _require_dpop(payload, raw_token, request, store_db)
            # An agent's token (`act.sub`, RFC 8693) does only what its scopes name. Every request
            # reads, so one whose scopes do not name read reaches nothing and is refused here.
            actor = _external_actor(payload)
            scoped = _scope_actions(payload) if actor else None
            if scoped is not None and "read" not in scoped:
                raise HTTPException(status_code=401, detail="an agent's token reaches only what "
                                    "its scopes name, and these name no read (agience:read)")
            # The provider's groups, within its tenant, until this token expires: a group grant
            # reaches the person while the provider says they are a member (`db.group_claims`).
            from mantle.db import group_claims
            _tenant = _oidc.tenant_for(payload.get("iss"))
            group_claims.record(ext_uid, group_claims.ids_from_claim(_tenant, payload.get("groups")),
                                payload.get("exp") if isinstance(payload.get("exp"), (int, float)) else None)
            return AuthContext(
                principal_id=ext_uid,
                principal_type="user",
                user_id=ext_uid,
                authority=_oidc.tenant_for(payload.get("iss")),  # tenant key
                # An issuer's RFC 8693 exchange names the client acting for the person in
                # `act.sub`: the actor, held to the actions its scopes name.
                actor=actor,
                scope_actions=scoped,
                email=_claim_email(payload),
                email_verified=_claim_email_verified(payload),
                name=_claim_name(payload),
            )

        user_id = str(payload.get("sub")) if payload.get("sub") else None
        return AuthContext(
            principal_id=user_id or "",
            principal_type="user",
            user_id=user_id,
            # Capture profile from claims for platform users too (Origin tokens carry
            # email/name). tenant stays None — platform users are the native tenant.
            email=_claim_email(payload),
            email_verified=_claim_email_verified(payload),
            name=_claim_name(payload),
        )

    raise HTTPException(status_code=401, detail="Invalid token")


# ---------------------------------------------------------------------------
# FastAPI dependencies
# ---------------------------------------------------------------------------

async def get_auth(
    token: str = Security(oauth2_scheme),
    store_db: Database = Depends(get_store_db),
    request: Request = None,
) -> AuthContext:
    """Single auth dependency for all endpoints.

    Also publishes the authenticated caller to the acting-principal contextvar, which
    is what lets the key oracle check who is asking (see
    :mod:`services.acting_principal`).

    Set here rather than in an ASGI middleware because this dependency is where the
    caller is actually resolved, and ``test_auth_policy_matrix`` asserts every
    critical route depends on it. A route that does not use it publishes nothing, and
    key issuance then fails closed rather than running under a stale or absent
    identity.

    Resolution runs in a worker thread (see:func:`offload_sync`): it verifies a JWT, and on
    the grant-key path reads and writes the store, none of it awaitable. On the event loop
    that work blocks every concurrent request, and it is on the front of every authenticated
    one. The acting principal is published below, back on the loop, because a contextvar set
    inside a worker thread does not survive the return.
    """
    auth = await offload_sync(
        resolve_auth,
        token=token or "",
        store_db=store_db,
        request=request,
    )
    if request is not None:
        # The rate limit counts this request's credential in a window of its own from now on.
        request.state.credential_accepted = True
        if auth.user_id:
            request.state.user_id = auth.user_id
        from mantle.services.agent_slip import HEADER
        auth.permission_slip = request.headers.get(HEADER)

    # Before the acting principal is published, deliberately. `set_acting_principal` is what lets
    # the key oracle issue material to this caller — so a token being refused for scope must not
    # first be installed as the identity that may ask for keys. The whole point of the bound is that
    # platform automation does not get to read a credential.
    enforce_token_bounds(auth, request, store_db=store_db)

    # Each request runs in its own task with its own context copy, so this cannot
    # leak into another request; it is deliberately not reset, because it must stay
    # readable for the whole handler including anything it awaits.
    if auth.principal_id or auth.user_id:
        set_acting_principal(acting_from_auth(auth, forwarded_credential(token, auth),
                                              key_credential=grant_key_credential(token, auth)))
    return auth


def grant_key_credential(token: Optional[str], auth: AuthContext):
    """A grant key's own token (without an `{artifact_id}:` prefix), held for Origin's authority
    ledger alone, which co-signs the key's changes to reach by what the key carries; None for any
    other caller."""
    if auth.principal_type != "grant_key":
        return None
    raw = (token or "").strip()
    if raw[:7].lower() == "bearer ":
        raw = raw[7:].strip()
    if ":" in raw and not raw.startswith(grant_key_service.KEY_PREFIX):
        raw = raw.split(":", 1)[1]
    if not raw.startswith(grant_key_service.KEY_PREFIX):
        return None
    from mantle.services.acting_principal import ForwardedCredential
    return ForwardedCredential(raw)


def forwarded_credential(token: Optional[str], auth: AuthContext):
    """The caller's bearer to forward to Origin for a key-share release (threshold custody), when
    it is an Origin-issued person token or delegation. See `acting_principal.forwardable_credential`."""
    from mantle import config

    return forwardable_credential(token, auth, getattr(config, "AUTHORITY_ISSUER", "") or "")


async def get_person(
    auth: AuthContext = Depends(get_auth),
    store_db: Database = Depends(get_store_db),
    token: str = Security(oauth2_scheme),
) -> Person:
    """Load the Person entity for the authenticated user.

    Use as a second dependency alongside ``get_auth`` when a router needs
    Person fields (email, name, preferences, etc.) — not just ``user_id``.

    ``token`` is declared again here, rather than reached for through ``auth``, because
    :class:`AuthContext` is the RESULT of verification and deliberately carries no credential.
    It is forwarded to Origin as the subject token (see
    :data:`services.person_service.SUBJECT_TOKEN_HEADER`), and this is the one call site where
    doing so is sound without a further check: the person being read is ``auth.user_id``, which
    is the subject ``resolve_auth`` derived from this very token, so "the caller's bearer" and
    "the subject's own token" are the same string by construction rather than by coincidence.

    A grant key is never forwarded. ``resolve_auth`` gives a ``grant_key`` context
    ``user_id=None`` ("a key is not a person"), so the 401 below is reached first — an opaque
    ``agk_`` credential of this node's cannot leave it through this path.
    """
    if not auth.user_id:
        raise HTTPException(status_code=401, detail="User identification required")
    person = await offload_sync(get_user_by_id, db=store_db, id=auth.user_id,
                                subject_token=token or None)
    if not person:
        raise HTTPException(status_code=404, detail="User not found")
    return person


# ---------------------------------------------------------------------------
# Post-auth guards
# ---------------------------------------------------------------------------

def _authority_bootstrap_complete(store_db: Database) -> bool:
    """True once a real platform admin exists on the authority collection.

    The bootstrap window (during which the ``platform.operator_id`` config fast-path
    is honored) is OPEN until this is true. Fail OPEN on error (return False) so a
    genuinely-bootstrapping operator isn't locked out by a transient query failure —
    the canonical grant check still gates everyone else.

    Matches:func:`is_platform_admin` on ``can_admin`` deliberately. A weaker condition
    here would let the window close on a grant that confers no admin — leaving the
    operator retired and nobody able to appoint anyone, which is unrecoverable through
    the API.
    """
    return bool(authority_admin_holders(store_db))


def authority_admin_holders(store_db: Database) -> Optional[list]:
    """`[(grantee_id, grantee_type)]` holding an allow `admin` grant on the authority collection
    itself, or None when they cannot be read (the bootstrap check then fails open, as above)."""
    try:
        from mantle.search.mantle.lightcone import LightConeResolver
        return LightConeResolver(store_db).holders(
            get_id(AUTHORITY_COLLECTION_SLUG), "admin", "allow")
    except Exception:
        logger.debug("authority bootstrap-complete check failed", exc_info=True)
        return None


def direct_admins(holders: Optional[list]) -> Optional[frozenset]:
    """The user ids among `holders` when every holder is a user, else None: a group's grant makes
    its members admin without naming them, so then no one can be ruled out by id."""
    if holders is None or any(kind != "user" for _gid, kind in holders):
        return None
    return frozenset(str(gid) for gid, _kind in holders)


def is_platform_admin(
    store_db: Database,
    user_id: Optional[str],
    *,
    operator_id: Optional[str] = None,
    authority_id: Optional[str] = None,
    bootstrap_open: Optional[bool] = None,
    admins: Optional[frozenset] = None,
) -> bool:
    """THE platform-admin predicate — one answer, for gating and for reporting alike.

    Platform admin is an active, allow-effect ``can_admin`` grant on the authority
    collection, plus a bootstrap fast-path for the configured operator while no such
    grant exists yet (someone has to be able to appoint the first admin).

    ``can_admin`` and NOT ``can_update``: write access to the authority collection is
    permission to edit a container, and must not escalate to permission to appoint
    administrators. See ``tests/test_platform_admin_predicate.py``, which pins this.

    The optional arguments let a caller that already resolved these values reuse them —
    ``list_users`` evaluates this once per user and would otherwise re-scan the whole
    grant set every iteration. ``admins`` is `direct_admins` of the authority collection's
    holders: a user not in it holds no admin grant there, so their grants are not read. They
    are an optimization only; omitted, each is resolved here and the answer is identical.
    """
    if not user_id:
        return False

    if operator_id is None:
        from mantle.services.operator import resolve_operator_id
        operator_id = resolve_operator_id(store_db, fresh=True)

    # `operator_id and` is the whole safety of this line, not defensive noise: on a
    # part-provisioned store an unresolved operator and an unidentified caller are both
    # commonly "" or None, and `"" == ""` would make an anonymous caller platform admin
    # exactly when the system is least set up.
    if operator_id and user_id == operator_id:
        if bootstrap_open is None:
            bootstrap_open = not _authority_bootstrap_complete(store_db)
        if bootstrap_open:
            return True

    # `get_id` raises when the platform topology has not been resolved, so it belongs
    # inside the guard: an unresolved slug must deny (and be visible as a 403) rather
    # than escape as a 500 from the most privileged predicate in the service.
    try:
        if admins is not None and str(user_id) not in admins:
            return False
        if authority_id is None:
            authority_id = get_id(AUTHORITY_COLLECTION_SLUG)
        # The resolver answers: an admin grant seeded on the authority collection itself (one on
        # a collection above it is not platform admin), and the collection still in the caller's
        # admin cone, so a deny that reaches it wins.
        from mantle.search.mantle.lightcone import LightConeResolver
        resolver = LightConeResolver(store_db)
        allow, _deny = resolver.seeds(str(user_id), "user", "admin")
        if str(authority_id) not in allow:
            return False
        return str(authority_id) in resolver.visible_of(str(user_id), [str(authority_id)], "admin")
    except Exception:
        logger.debug("the lattice grant check failed in is_platform_admin", exc_info=True)
        return False


def require_platform_admin(
    auth: AuthContext, store_db: Database
) -> str:
    """Post-auth guard: require platform admin. The raising form of
    :func:`is_platform_admin`, which holds the policy — this adds only the HTTP shape.

    The bootstrap fast-path lives there too: the initial operator recorded in
    ``platform.operator_id`` is admin only while no real admin grant exists, so the
    config-flag bypass retires once the grant system can serve them and even the
    operator then acts through a revocable, authority-rooted grant. Genesis (writing
    the manifest) is irreducible; standing runtime trust is not. See
    .dev/features/issuer-merge-bootstrap.md §3b. Operator resolution is
    sovereign-capable: Mantle setting → env (AGIENCE_OPERATOR_ID, standalone) →
    Origin fallback.

    Returns the user_id on success, raises HTTP 403 otherwise.
    """
    if not auth.user_id:
        raise HTTPException(status_code=403, detail="Platform admin access required")
    # A delegation (any actor acting for the person) is never a platform admin: administering
    # the platform is the person's own act, on their own token (review 8, R3).
    if getattr(auth, "actor", None):
        raise HTTPException(status_code=403, detail="Platform admin access required")
    if is_platform_admin(store_db, auth.user_id):
        return auth.user_id
    raise HTTPException(status_code=403, detail="Platform admin access required")


# ---------------------------------------------------------------------------
# Access check
# ---------------------------------------------------------------------------

# Map action names to CRUDEASIO grant flag attributes.
#: Re-exported from the entity, which owns it. Kept as a module name because the
#: resolver and several routers import it from here.
_ACTION_FLAG_MAP = GrantEntity.ACTION_FLAGS

#
# This is an operational bound, not a claim about lattice shape: a malformed store that
# returns an endless chain of fresh ids would hang an auth request. It is deliberately far above
# any real chain, and exceeding it raises 500 rather than 404 — "you are not granted" and
# "this lattice did not terminate" are different answers.
_ORIGIN_WALK_CEILING = 10_000


def _grant_from_check_response(response: dict) -> GrantEntity:
    """Construct a synthetic GrantEntity from a /grants/check response.

    The response carries `{allowed, grant_id, flags, effect}` — enough for
    callers that just need a non-None signal. Fields not in the response
    (granted_by, target_*, etc.) are left as their entity defaults.
    """
    flags = set(response.get("flags") or [])
    return GrantEntity(
        id=response.get("grant_id") or "",
        resource_id="",
        grantee_type="user",
        grantee_id="",
        granted_by="",
        effect=response.get("effect", "allow"),
        can_create="create" in flags,
        can_read="read" in flags,
        can_update="update" in flags,
        can_delete="delete" in flags,
        can_evict="evict" in flags,
        can_invoke="invoke" in flags,
        can_add="add" in flags,
        can_share="share" in flags,
        can_admin="admin" in flags,
        state="active",
    )


def _as_grant_entity(g: Any) -> GrantEntity:
    """*g* as a `GrantEntity`: a grant from the resolver's reach rows carries its authority as one
    mask, which this spreads back over the nine flags."""
    if isinstance(g, GrantEntity):
        return g
    return GrantEntity(
        id=getattr(g, "id", "") or "", resource_id=str(getattr(g, "resource_id", "") or ""),
        grantee_type=getattr(g, "grantee_type", None) or "user", grantee_id="", granted_by="",
        effect=getattr(g, "effect", None) or "allow", state="active",
        expires_at=getattr(g, "expires_at", None),
        **mask_of(g).to_flags(),
    )


def _allow_set(held, action: str):
    """The resources a principal's held grants allow *action* on: the allow seeds of its cone.
    Read once per held grant set, as `_deny_set` is."""
    if hasattr(held, "allows"):
        return held.allows(action)
    return {r for r, gs in (held or {}).items()
            if any(not grant_is_deny(g) and mask_of(g).allows(action) for g in gs)}


def _deny_set(held, action: str):
    """The resources a principal's held grants (`resource id -> [grant]`) deny *action* on. The
    resolver's held grants keep their deny sets for as long as they are held: that set is
    returned as it is, never copied, so a check that reads it costs nothing per artifact."""
    if hasattr(held, "denies"):
        return held.denies(action)
    return {r for r, gs in (held or {}).items()
            if any(grant_is_deny(g) and mask_of(g).carries(action) for g in gs)}


def check_access(
    auth: AuthContext,
    artifact_id: str,
    action: str,
    store_db: Database,
    *,
    read_memo: Optional[Dict[str, dict]] = None,
    consult_origin: bool = True,
) -> GrantEntity:
    """Verify *auth* has permission to perform *action* on *artifact_id*.

    ``consult_origin=False`` decides by the store's co-signed grants alone, for a principal this
    request holds no credential of (a persona whose own Read a credential's use needs); the store
    is held to Origin's replica by the feed's digest check.

    CRUDEASIO lives in Mantle (the lattice grants collection). The caller's light cone decides,
    by the one rule the list and search paths ask (`diamond.Visible`): reached by an allow, not by
    a deny. Workspace IS A Collection IS An Artifact — all addressed by artifact _key.

    Two kinds of principal reach this, and they differ only in where their grants
    come from: a user's are looked up by ``user_id``, a grant key's were already
    resolved (and narrowed by the bundle ceiling) at authentication. Everything after
    that — the deny rule, root, light cone — is identical, which is the point: a
    bearer key gets no separate, weaker enforcement path.

    The caller's grants come from the light-cone resolver (`LightConeResolver.grants_by_resource`),
    the same grants search and the key checks read, held between requests until a grant step names
    the caller. They seed the cone, never a grant read per node, however many nodes the cone
    visits or artifacts a page asks about. A deny reaching the artifact beats every allow, however
    near.

    ``read_memo`` holds what one request reads: the artifact's document (under ``"doc"``), each
    node's inbound edges for a timer's reach (under ``"edges"``), the resources the caller's denies
    sit on for each action (under ``"denies"``), and the caller's cone for each action (under
    ``"visible"``, a `diamond.Visible`, which keeps the nodes it has settled). `allowed_actions`
    asks every action of one artifact, and a page asks it of every member, so without it the same
    document is read, and the same cone walked, once per action per member. It dies with the
    request.
    """
    flag_attr = _ACTION_FLAG_MAP.get(action)
    if not flag_attr:
        raise HTTPException(status_code=400, detail=f"Unknown action: {action}")
    scoped = scope_actions_of(auth)
    if scoped is not None and action not in scoped:
        raise HTTPException(status_code=404, detail="Not found")   # an agent's scopes name it not

    docs = read_memo.setdefault("doc", {}) if read_memo is not None else {}
    if artifact_id in docs:
        doc = docs[artifact_id]
    else:
        try:
            from mantle.db.backend import get_raw_artifact
            doc = get_raw_artifact(store_db, artifact_id)
        except Exception:
            doc = None
        if read_memo is not None:
            docs[artifact_id] = doc
    if not doc:
        raise HTTPException(status_code=404, detail="Not found")

    is_key = auth.principal_type == "grant_key"
    # A principal with neither identity holds nothing. Nonexistence and denial return
    # the same 404 throughout this function — no existence oracle.
    if not auth.user_id and not is_key:
        raise HTTPException(status_code=404, detail="Not found")
    if is_key and not auth.grants:
        raise HTTPException(status_code=404, detail="Not found")

    held: Optional[Dict[str, list]] = None

    def _grants_at(resource_id: str) -> list:
        nonlocal held
        if held is None:
            if is_key:
                # Already resolved and masked at authentication — re-querying by grantee
                # would find the members UNMASKED and hand back more than the bundle allows.
                held = {}
                for g in auth.grants:
                    held.setdefault(str(g.resource_id), []).append(g)
            else:
                # Read once per request: a page asks every action of every member, and each
                # check would otherwise read the caller's grants again.
                memo = read_memo.setdefault("grants", {}) if read_memo is not None else {}
                held = memo.get(auth.user_id)
                if held is None:
                    from mantle.search.mantle.lightcone import LightConeResolver
                    held = memo[auth.user_id] = LightConeResolver(store_db).grants_by_resource(
                        auth.user_id, "user")
        return held.get(str(resource_id), [])

    def _direct(resource_id: str) -> Optional[GrantEntity]:
        """An allow sitting on this resource itself."""
        for g in _grants_at(resource_id):
            if not grant_is_deny(g) and mask_of(g).allows(action):
                return _as_grant_entity(g)
        return None

    # --- A timer's delegation: within its reach, or nothing ---
    #
    # Decided before the person's grants, and in addition to them: inside the reach the person's
    # own grants and denies still decide, so the timer never does more than its owner may.
    reach = job_reach_of(auth)
    if reach is not None:
        try:
            inside = within_job_reach(store_db, artifact_id, action, doc, reach,
                                      reach_actions_of(auth), reach_by_of(auth),
                                      memo=read_memo.setdefault("job_reach", {})
                                      if read_memo is not None else None)
        except db_store.OriginChainUnterminated:
            inside = False
        if not inside:
            raise HTTPException(status_code=404, detail="Not found")

    # --- The light cone, at this artifact ---
    #
    # One rule decides, the one the list and search paths ask (`diamond.Visible`): the artifact is
    # reached when an allow seed reaches it down `contains` edges that carry the action, and a deny
    # seed reaching it down every creation edge, or a link that carries the action, beats every
    # allow, however near. The seeds are the caller's grants; a key acts for its issuer, so its
    # deny seeds are its own denies and its issuers' live ones: a deny the issuer holds below a
    # key's member, or one put on them after minting, reaches the key. Grants sit on an
    # artifact's root, and on a version id only for that version, so the cone is asked at both.
    #
    # The seeds and the `Visible` are the caller's, the same for every artifact of the request:
    # made once per action and kept in `read_memo`, so a page of members walks from the caller's
    # seeds once and every later member reuses the nodes already settled.
    root = str(doc.get("root_id") or artifact_id)
    memo_denies = read_memo.setdefault("denies", {}) if read_memo is not None else {}
    denies = memo_denies.get(action)
    if denies is None:
        _grants_at(artifact_id)
        denies = _deny_set(held, action)
        if is_key:
            from mantle.search.mantle.lightcone import LightConeResolver
            denies = set(denies)
            for issuer in sorted({str(g.granted_by) for g in auth.grants if g.granted_by}):
                denies |= _deny_set(LightConeResolver(store_db).grants_by_resource(issuer, "user"),
                                    action)
        memo_denies[action] = denies
    memo_visible = read_memo.setdefault("visible", {}) if read_memo is not None else {}
    visible = memo_visible.get(action)
    if visible is None:
        from mantle.search.mantle.diamond import Visible
        cone_edges = None
        if read_memo is not None:
            # The inbound edges are the page prefetch's and the timer walk's, the same rows.
            cone_edges = read_memo.setdefault("cone_edges", {
                "in": read_memo.setdefault("edges", {}), "out": {}})
        from mantle.search.mantle import request_scope
        allow = _allow_set(held, action)
        # Held for the whole request (`one_read`), so every check it makes for these seeds, with
        # its own read_memo or none, walks from them once and reuses what is settled.
        visible = memo_visible[action] = request_scope.held(
            (id(store_db), "\x00visible", action, frozenset(allow), frozenset(denies)),
            lambda: Visible(store_db, allow, denies, action, edge_memo=cone_edges))

    own = {str(artifact_id), root}
    if str(artifact_id) in denies or visible.denied(own):
        raise HTTPException(status_code=404, detail="Not found")
    allowed = _direct(artifact_id) or (_direct(root) if root != str(artifact_id) else None)
    if allowed is None and visible.of(own):
        # Reached through the cone: the grant carries the action asked, and nothing more.
        allowed = GrantEntity(id="", resource_id=str(artifact_id),
                              grantee_type="grant_key" if is_key else "user",
                              grantee_id=str(auth.principal_id or auth.user_id or ""),
                              granted_by="", **{flag_attr: True})
    if allowed is not None:
        # Under threshold custody Origin's own walk must agree, for every action: a store that
        # drifted from what Origin co-signed decides nothing alone (§51).
        from mantle.services.authority_ledger import origin_allows
        if consult_origin and not origin_allows(root, action):
            raise HTTPException(status_code=404, detail="Not found")
        return allowed

    # --- The commons: made public, so no grant is needed ---
    #
    # The API agrees with the mesh about what is public. `mesh/sync._withheld_lattice` stops
    # withholding an artifact the moment `PUBLIC_PRINCIPAL` holds a Read grant reaching it, which is
    # how "made public" publishes off-node with no copy and no re-key. Without this check a resource
    # replicates to every peer while every API read of it 404s.
    #
    # Placed last. A deny reaching the artifact has already refused, so by the time control
    # reaches here no deny naming this principal reaches it. Publicity therefore cannot overturn a
    # deny: it answers only the case where nothing said anything. Placed before the cone it would
    # make a public resource unrevokable for a named principal.
    #
    # `is_made_public` rather than `is_public`. The latter also answers True for "born public" —
    # ungrounded, or grounded in a collection no grant gates — which is the ordinary state of a
    # private thing here and of any artifact whose `origin_root` could not be stamped, so reading it
    # in this function would make the API fail open by default. See `db/access.py`.
    #
    # A read only. Publicity is a Read grant to the commons; it says nothing about writing, and the
    # synthesized grant below carries exactly one bit so no caller can read more out of it than the
    # commons was given.
    if action == "read":
        try:
            from mantle.db import access as _access

            if _access.is_made_public(store_db, doc):
                return GrantEntity(
                    id="", resource_id=artifact_id,
                    grantee_type="user", grantee_id=_access.PUBLIC_PRINCIPAL,
                    granted_by="", can_read=True,
                )
        except HTTPException:
            raise
        except Exception:
            # The grant subsystem could not answer whether this is public. Fall through to the 404
            # below rather than allow: an unresolvable publicity question is not a publication.
            logger.debug("publicity check failed for %s", artifact_id, exc_info=True)
    raise HTTPException(status_code=404, detail="Not found")


def allowed_actions(auth: AuthContext, artifact_id: str, store_db: Database, *,
                    read_memo: Optional[Dict[str, dict]] = None) -> List[str]:
    """Every action *auth* may take on *artifact_id*, in `ACTIONS` order.

    The same walk `check_access` makes, once per action, unwitnessed, so a client shows exactly
    the controls the caller may use and never decides that itself. A refusal of any kind leaves
    the action out.

    Decided by the store's co-signed grants alone (`consult_origin=False`). The answer says which
    controls to show and admits nothing: the act itself goes through `check_access`, which asks
    Origin under threshold custody. Asking Origin here as well cost one round trip per action per
    listed artifact, five or more for every member of a page.

    The actions share one ``read_memo``, the caller's or a fresh one, so the document and the
    edges above it are read once for all of them.
    """
    from mantle.attenuation import ACTIONS
    if read_memo is None:
        read_memo = {}
    out: List[str] = []
    for action in ACTIONS:
        try:
            check_access(auth, artifact_id, action, store_db, read_memo=read_memo,
                         consult_origin=False)
        except HTTPException:
            continue
        out.append(action)
    return out


def prefetch_access(auth: AuthContext, artifact_ids, store_db: Database, *,
                    read_memo: Optional[Dict[str, dict]]) -> None:
    """Fill a page's ``read_memo`` in a few batched store reads before `check_access` runs once
    per member.

    Without it each member costs its own reads: its document and the inbound edges where its walk
    starts. A page of N members is then about 2N store calls, each of which can wait on the
    store's lock. Here they are one `IN (...)` read per kind: the documents, and the inbound
    `contains` edges of each walk's first node. The caller's grants are the resolver's, read once.

    The memo holds the same rows the per-member reads would have read, never a verdict, so every
    deny-first scan and walk still runs per member in `check_access`. A batch read that fails, or
    a node with more edges than one read returns, is left unseeded and read the usual way."""
    ids = list(dict.fromkeys(str(a) for a in (artifact_ids or ()) if a))
    if not ids or read_memo is None:
        return
    docs = read_memo.setdefault("doc", {})
    want = [a for a in ids if a not in docs]
    if want:
        try:
            got = db_store.get_raw_artifacts(store_db, want)
        except Exception:  # noqa: BLE001 — each member then reads its own document
            got = None
        if got is not None:
            for a in want:
                docs[a] = got.get(a)
    starts = []
    for a in ids:
        doc = docs.get(a)
        if doc:
            starts.append(str(doc.get("root_id") or a))
    edges = read_memo.setdefault("edges", {})
    todo = [n for n in dict.fromkeys(starts) if n not in edges]
    if todo:
        try:
            edges.update(store_db.graph.edges_of_many(todo, label="contains", direction="in"))
        except Exception:  # noqa: BLE001 — EdgesTruncated included: the walk reads and raises it
            pass
def link_mask(auth: AuthContext, artifact_id: str, store_db: Database) -> List[str]:
    """What a link to *artifact_id* written by *auth* may conduct: `prism.trust.rules.link_mask`
    over the actions *auth* holds on it, which is those actions less Share and Admin, and nothing
    unless *auth* holds Share, since only a Share holder may pass the artifact on at all. The
    operator's restatement of an existing link is decided by the same function, so a link conducts
    the same whoever writes its mask.

    Never wider than its writer's own authority. A link conducts through the light cone like any
    containment edge, so a link with no mask carried every action to everyone who reaches the
    container: a holder of Read and Share alone gained Update and Delete by linking the artifact
    into a collection of its own. A link is written with this mask, never with none.

    A narrowed delegation (Crystal's or a persona's server delegation, Ember's) links with the empty
    mask: passing an artifact on is a share, which happens only in the person's own session, and
    Origin co-signs a link made on such a delegation only when it conducts nothing. The link still
    lists the artifact in the container, and it opens for those who already reach it."""
    if is_narrowed(auth):
        return []
    from prism.trust.rules import link_mask as _link_mask

    return _link_mask(allowed_actions(auth, artifact_id, store_db))


def check_inbound_nonce(request: Optional[Request], auth: AuthContext, *,
                        store_db: Any = None) -> None:
    """Enforce nonce validation for keys with ``requires_nonce=True``.

    Applied to every authenticated request by :func:`enforce_token_bounds`, so a nonce-gated key
    reaches no route without a challenge. No-ops for principals whose key does not have
    ``requires_nonce=True``, so the same endpoint can serve both authenticated users and
    nonce-gated callers. `request` is anything with ``headers``; with none there is no challenge,
    which refuses a nonce-gated key.

    A challenge works once, within its time window: a valid one is spent in `store_db`'s ledger
    (`spend_challenge`), and a second use is refused. With no ledger to spend it in, the
    challenge is refused.

    Raises 403 if the nonce is absent, invalid, expired or already used.
    """
    if auth.principal_type != "grant_key":
        return
    root = auth.bearer_grant
    if not root or not getattr(root, "requires_nonce", False):
        return

    from mantle.services.auth_service import verify_nonce as _verify_nonce
    from mantle import config

    headers = getattr(request, "headers", None) or {}
    nonce = headers.get("X-Agience-Challenge", "")
    if not nonce:
        raise HTTPException(status_code=403, detail="Nonce required for inbound access")

    artifact_id = auth.target_artifact_id or ""
    key_id = auth.grant_key_id or ""

    if not _verify_nonce(
        token=nonce,
        key_id=key_id,
        artifact_id=artifact_id,
        secret=config.INBOUND_NONCE_SECRET,
    ):
        raise HTTPException(status_code=403, detail="Invalid or expired nonce")
    from mantle.services.auth_service import challenge_spend
    digest, until = challenge_spend(nonce)
    if not _spend_challenge(store_db, digest, until):
        raise HTTPException(status_code=403, detail="Challenge already used")


def _spend_challenge(store_db: Any, digest: str, until: float) -> bool:
    """Spend a challenge in the store's ledger; False when it was spent before, or when there is
    no store to hold the ledger (a used challenge must not pass for want of one)."""
    if not hasattr(getattr(getattr(store_db, "artifacts", None), "db", None), "write"):
        logger.warning("an inbound challenge was refused: no store holds the challenge ledger")
        return False
    from mantle.db import lattice_api
    return lattice_api.spend_challenge(store_db, digest, until)

