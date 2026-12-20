"""Platform outbound-email provisioner.

Provisions the composable platform email sender from the deployment's Gmail OAuth
env (``EMAIL_PROVIDER=gmail`` + ``GMAIL_OAUTH_CLIENT_ID`` / ``_CLIENT_SECRET`` /
``_REFRESH_TOKEN`` + ``PLATFORM_EMAIL_ADDRESS``) as a graph of canonical artifacts:

    operator  (vnd.agience.operator+json)  "Platform Email Sender"
      └─(rel: authorizer)→ authorizer (vnd.agience.authorizer+json)  Gmail OAuth client
                              ├─ client_secret_artifact_id → credential (vnd.agience.credential+json)
                              └─ refresh_token_artifact_id → credential (vnd.agience.credential+json)

A credential is an ordinary artifact and nothing more. Its value is the artifact's
``content``, so the write goes through the same envelope every other artifact's content
does (``db/doc_boundary.encrypt_artifact_content`` → ``services/content_crypto``:
AES-256-GCM under a key rooted at the artifact's ``origin_root``, which for a top-level
artifact is its own id, with the (principal, scope) pair bound in as AAD). So each
credential gets its own key, exactly as wide as the grant it came from — one leaked grant
reaches one credential. Reading it back is the ordinary artifact read,
and the light cone is the only thing that decides who may do it — there is no second
store, no second cipher, and no bespoke check. ``context`` is plaintext, so it carries the
label/provider/kind and nothing else.

Invoking the operator runs ``iris:send_email`` with the authorizer attached by
edge; ``send_email`` reads the authorizer config, reads the two credential artifacts
under the caller's delegation (for platform sends that is the operator, who holds read
on them), performs the OAuth exchange, and sends. The credentials are never returned to
the caller. There is NO token-minting op on any user-facing artifact (the banned
``invoke → provide_access_token`` is not used).

All artifacts are created_by + granted to the platform operator. Deterministic ids (uuid5
by slug) so the graph is stable and re-runs are idempotent. Structure is created once.
Types stay declarative; this provisions the one platform instance.

Idempotent, non-fatal; runs at startup and on the admin's platform seed. No-op until the
operator is designated and ``EMAIL_PROVIDER=gmail`` with creds is configured. Rotate creds by
updating the env and running the platform seed as the admin: a secret sealed again has new
digests, which Origin holds only once the admin's seed records them (`record_seals`), so a
startup run keeps the sealed copy Origin knows.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone

from mantle.db.store import Database

from mantle.db.backend import (
    add_artifact_to_collection as db_add_edge,
    create_artifact as db_create_artifact,
    get_artifact as db_get_artifact,
    update_artifact as db_update_artifact,
    upsert_user_collection_grant as db_upsert_user_collection_grant,
)
from mantle.entities.artifact import Artifact as ArtifactEntity
from mantle.services import mint_context as _mc
from mantle.services.bootstrap_types import CREDENTIAL_CONTENT_TYPE
from mantle.services.platform_topology import register_id
from mantle.services.seed_provisioning.loader import derive_uuid, get_instance_namespace

logger = logging.getLogger(__name__)

_NS = "platform"
_OPERATOR_SLUG = "platform-email-sender"
_AUTHORIZER_SLUG = "platform-email-authorizer"
_CLIENT_SECRET_SLUG = "platform-email-client-secret"
_REFRESH_TOKEN_SLUG = "platform-email-refresh-token"
#: The platform collection the two credentials are members of (review 26, M1). The system
#: principal holds Admin on it, so Origin counts a credential whose creation edge from it the
#: cutover bootstrap stated as the system's (`use_verdict.system_written`), and a seed may record
#: its seals.
_CREDENTIALS_SLUG = "platform-email-credentials"

_OPERATOR_CT = "application/vnd.agience.operator+json"
_AUTHORIZER_CT = "application/vnd.agience.authorizer+json"
_CREDENTIAL_CT = CREDENTIAL_CONTENT_TYPE
COLLECTION_CT = "application/vnd.agience.collection+json"

_GMAIL_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
_GMAIL_SEND_SCOPE = "https://www.googleapis.com/auth/gmail.send"


def _operator_id(db: Database) -> str:
    """The designated platform admin — created_by + grantee of the email graph.
    Sovereign-capable resolution (Mantle setting → env → Origin fallback)."""
    from mantle.services.operator import resolve_operator_id

    return resolve_operator_id(db)


def _ensure_artifact(
    db: Database, artifact_id: str, *, content_type: str, name: str,
    description: str, context: dict, content: str, owner: str,
) -> bool:
    """Upsert a live artifact, CONVERGING its content/context to the current
    values (so config like the authorizer's client_id updates when env changes —
    "agnostic to what exists"). Returns True if it already existed."""
    now = datetime.now(timezone.utc).isoformat()
    ctx_json = json.dumps(context, separators=(",", ":"))
    # A credential's secret is sealed to the personas that use it and stored nowhere else
    # (`doc_boundary.is_credential`), for the endpoints its context names.
    from mantle.services.workspace_service import _persona_sealed, credential_endpoints
    endpoints = credential_endpoints(content_type, context)
    sealed = _persona_sealed(content_type, artifact_id, content, endpoints)
    existing = db_get_artifact(db, artifact_id)
    if existing is not None:
        # Reconcile content/context/labels to current; preserve identity + provenance. The
        # context's keys replace the stored ones over its server-owned facets
        # (`mint_context.with_client_keys`).
        existing.context = _mc.with_client_keys(getattr(existing, "context", None), context)
        existing.content = content
        # A copy sealed again has new digests, and a use verdict needs Origin to hold them, which it
        # does only once they are recorded on a credential (`record_seals`): a run with none keeps the
        # copy Origin knows, and the operator's own seed run seals the current value again.
        if endpoints is not None and (carries_credential() or not getattr(existing, "persona_sealed", None)):
            existing.persona_sealed, existing.credential_endpoints = sealed, endpoints
        existing.name = name
        existing.description = description
        existing.modified_by = owner
        existing.modified_time = now
        db_update_artifact(db, existing)
        return True
    db_create_artifact(db, ArtifactEntity(
        id=artifact_id, root_id=artifact_id,
        state=ArtifactEntity.STATE_LIVE,
        context=ctx_json,
        content=content,
        content_type=content_type,
        name=name, description=description,
        created_by=owner, created_time=now,
        persona_sealed=sealed, credential_endpoints=endpoints,
    ))
    return False


def as_operator(operator: str):
    """Act as the operator for a seed's writes. When the operator is already acting, on their own
    request through the admin seed route, keep that principal and the credential it carries: under
    custody a bare principal of the same id is given no key, and the seals are recorded on it."""
    from contextlib import nullcontext

    from mantle.services.acting_principal import acting_as, current_acting_principal

    current = current_acting_principal()
    if (current is not None and str(getattr(current, "principal_id", "")) == str(operator)
            and getattr(current, "principal_type", "") == "user"):
        return nullcontext()
    return acting_as(operator, principal_type="user", scope="platform.operators-provisioning")


def carries_credential() -> bool:
    """The acting principal carries a credential of its own that Origin can verify."""
    from mantle.services.acting_principal import current_acting_principal
    return getattr(current_acting_principal(), "credential", None) is not None


def record_seals(db: Database, ids) -> list:
    """Record at Origin, on the acting credential, the digests of the sealed copies of each
    credential in `ids` that exists: a use verdict needs them. The ids not recorded; none on a store
    with no Origin, which gives no verdict to need them."""
    from mantle.services.credential_sealing import _seal_custodian, record_at_origin

    if _seal_custodian() is None:
        return []
    missing = []
    for cid in ids:
        art = db_get_artifact(db, cid)
        if art is not None and not record_at_origin(cid, getattr(art, "persona_sealed", None),
                                                    getattr(art, "credential_endpoints", None)):
            missing.append(cid)
    return missing


def persona_principal() -> str:
    """The principal of the persona that uses an authorizer's secrets (`type_offers.secrets_used_by`),
    "" when no type names one. The release of a secret to it takes its own Read on the credential
    (`artifacts_router.use_credential`); Read opens nothing, since a credential's value is stored
    nowhere but sealed to the persona's own key."""
    from mantle.services.dependencies import _SERVER_PREFIX
    from mantle.services.type_offers import secrets_used_by
    persona = secrets_used_by(_AUTHORIZER_CT)
    return _SERVER_PREFIX + persona if persona else ""


def ask_for_read(db: Database, persona: str, resource: str, operator: str, name: str) -> None:
    """A persona's own Read on a credential, which its release to the persona takes; it opens
    nothing. A grant to a persona is made by an Admin in their Origin session, so a seed asks for
    it as one grant request (`grant_requests_router`), which the operator approves. Nothing is
    asked while the persona holds that Read or a request for it waits."""
    from datetime import datetime, timezone
    import uuid

    from mantle.db.backend import create_grant
    from mantle.db.lattice_api import get_grants_for_collection
    from mantle.entities.grant import Grant

    if any(g.grantee_id == persona and g.grantee_type == Grant.GRANTEE_USER and g.can_read
           and g.state in (Grant.STATE_ACTIVE, Grant.STATE_REQUESTED)
           for g in get_grants_for_collection(db, resource)):
        return
    now = datetime.now(timezone.utc).isoformat()
    create_grant(db, Grant(
        id=str(uuid.uuid4()), resource_id=resource, grantee_type=Grant.GRANTEE_USER,
        grantee_id=persona, granted_by=operator, effect=Grant.EFFECT_ALLOW,
        state=Grant.STATE_REQUESTED, can_read=True, name=name,
        notes="Read on this credential, which its release to the persona takes; it opens "
              "nothing.", created_time=now, modified_time=now))


def _credential_content(value: str) -> str:
    """The credential artifact's body — a JSON object, matching the ``+json`` suffix.

    An object rather than the bare token so the shape can carry a second field later
    without every reader having to tell the two encodings apart. This string becomes
    ``Artifact.content``, which the write boundary encrypts; nothing else in the artifact
    holds the value.
    """
    return json.dumps({"value": value}, separators=(",", ":"))


def ensure_platform_email_sender(db: Database) -> bool:
    """Provision the platform email operator graph + write the credential values.

    Idempotent and order-agnostic — safe to run any time, regardless of what is
    already provisioned. Returns ``True`` when the work is done (or intentionally
    not needed: no/other email provider, creds absent), and ``False`` only for a
    TRANSIENT prerequisite (operator/Origin not resolvable yet, or an error), so
    the caller can self-heal by retrying until it converges.
    """
    provider = (os.getenv("EMAIL_PROVIDER", "") or "").strip().lower()
    if provider != "gmail":
        return True  # email off / other provider — nothing to provision

    client_id = (os.getenv("GMAIL_OAUTH_CLIENT_ID", "") or "").strip()
    client_secret = (os.getenv("GMAIL_OAUTH_CLIENT_SECRET", "") or "").strip()
    refresh_token = (os.getenv("GMAIL_OAUTH_REFRESH_TOKEN", "") or "").strip()
    sender = (os.getenv("PLATFORM_EMAIL_ADDRESS", "") or "").strip()
    if not (client_id and client_secret and refresh_token):
        logger.info("platform_email: GMAIL_OAUTH_* not fully configured — skipping")
        return True  # config-driven; won't change without a restart, so don't retry

    operator = _operator_id(db)
    if not operator:
        logger.info(
            "platform_email: operator not yet resolvable (Origin unreachable or "
            "operator undesignated) — will retry until it converges"
        )
        return False  # transient — Origin/operator may come up; self-heal retries

    ns = get_instance_namespace()
    op_id = derive_uuid(ns, _NS, _OPERATOR_SLUG)
    authz_id = derive_uuid(ns, _NS, _AUTHORIZER_SLUG)
    cs_id = derive_uuid(ns, _NS, _CLIENT_SECRET_SLUG)
    rt_id = derive_uuid(ns, _NS, _REFRESH_TOKEN_SLUG)
    coll_id = derive_uuid(ns, _NS, _CREDENTIALS_SLUG)
    for slug, uid in ((_OPERATOR_SLUG, op_id), (_AUTHORIZER_SLUG, authz_id),
                      (_CLIENT_SECRET_SLUG, cs_id), (_REFRESH_TOKEN_SLUG, rt_id),
                      (_CREDENTIALS_SLUG, coll_id)):
        register_id(slug, uid)

    # Every write below is made AS the operator, because the operator is the artifacts'
    # `created_by` and therefore the principal their content keys root at. Encrypting an
    # artifact's content requires the writer to hold that key, and the creator holds it for
    # the artifact it is creating (`oracle._authorize`'s create base case) — so acting as
    # anyone else here would be asking for a key nobody has yet issued a grant for. The id
    # is resolved server-side by `_operator_id`, never supplied by a caller.
    try:
        with as_operator(operator):
            _provision(db, operator, op_id, authz_id, cs_id, rt_id,
                       coll_id=coll_id, client_id=client_id, client_secret=client_secret,
                       refresh_token=refresh_token, sender=sender)
        logger.info("platform_email: provisioned email operator %s (sender=%s, owner=%s)",
                    op_id, sender or "(unset)", operator)
        return True
    except Exception:
        logger.warning("platform_email: provisioning failed (will retry)", exc_info=True)
        return False  # transient (e.g. the key oracle not yet up) — self-heal retries


def _provision(
    db: Database, operator: str, op_id: str, authz_id: str, cs_id: str, rt_id: str,
    *, client_id: str, client_secret: str, refresh_token: str, sender: str,
    coll_id: str = "",
) -> None:
    """Write the graph. Runs inside the operator's acting context (see the caller)."""
    # 0. The platform collection the credentials are members of (review 26, M1).
    if coll_id:
        _ensure_artifact(
            db, coll_id, content_type=COLLECTION_CT, name="Platform Email credentials",
            description="The platform mail sender's two credentials.",
            context={"content_type": COLLECTION_CT, "title": "Platform Email credentials"},
            content="", owner=operator,
        )
    # 1. Credential artifacts. The value is sealed to the personas that use it, for Google's token
    #    endpoint, and stored nowhere else; the admin's platform seed seals it again, so a
    #    rotated one is taken up there. `context` carries only what is safe to read without the grant.
    _ensure_artifact(
        db, cs_id, content_type=_CREDENTIAL_CT, name="Platform Email — Gmail client secret",
        description="OAuth2 client secret for the platform Gmail sender.",
        context={"content_type": _CREDENTIAL_CT, "kind": "oauth_client_secret",
                 "provider": "google", "label": "Platform Email — Gmail client secret",
                 "is_default": True, "allowed_endpoints": [_GMAIL_TOKEN_ENDPOINT]},
        content=_credential_content(client_secret), owner=operator,
    )
    _ensure_artifact(
        db, rt_id, content_type=_CREDENTIAL_CT, name="Platform Email — Gmail refresh token",
        description="OAuth2 refresh token for the platform Gmail sender.",
        context={"content_type": _CREDENTIAL_CT, "kind": "oauth_refresh_token",
                 "provider": "google", "label": "Platform Email — Gmail refresh token",
                 "is_default": True, "allowed_endpoints": [_GMAIL_TOKEN_ENDPOINT]},
        content=_credential_content(refresh_token), owner=operator,
    )

    # 1b. Each credential is a member of the platform collection, by its creation edge. A root
    #     that has none takes this one (`add_artifact_to_collection` with `origin` left to the
    #     store), so a credential first written as a root is placed here at the next start. Made
    #     before the cutover's bootstrap, which states the edge with no adder: Origin then counts
    #     the credential as the system principal's, since the system principal holds Admin on the
    #     collection (`use_verdict.system_written`). Idempotent.
    if coll_id:
        for member in (cs_id, rt_id):
            db_add_edge(db, coll_id, member)

    # 2. Authorizer — config only; references the two credential artifacts by id.
    authz_config = {
        "provider": "google",
        "client_id": client_id,
        "token_endpoint": _GMAIL_TOKEN_ENDPOINT,
        "scopes": _GMAIL_SEND_SCOPE,
        "sender_address": sender,
        "client_secret_artifact_id": cs_id,
        "refresh_token_artifact_id": rt_id,
    }
    _ensure_artifact(
        db, authz_id, content_type=_AUTHORIZER_CT, name="Platform Email Authorizer",
        description="Gmail OAuth2 client for the platform email sender.",
        context={"content_type": _AUTHORIZER_CT, "provider": "google", "sender_address": sender},
        content=json.dumps(authz_config, separators=(",", ":")),
        owner=operator,
    )

    # 3. Operator — invoke → iris:send_email, authorizer attached by edge.
    op_context = {
        "content_type": _OPERATOR_CT,
        "title": "Platform Email Sender",
        "operator": {
            "server": "iris",
            "tool": "send_email",
            "arguments": {
                "to": "$.body.params.to",
                "subject": "$.body.params.subject",
                "body_html": "$.body.params.body_html",
                "authorizer_artifact_id": "@relationship.authorizer",
            },
        },
    }
    op_existed = _ensure_artifact(
        db, op_id, content_type=_OPERATOR_CT, name="Platform Email Sender",
        description="Send outbound email via the platform Gmail account. Invoke op/invoke with {params:{to,subject,body_html}}.",
        context=op_context, content="", owner=operator,
    )

    # 4. Typed edge operator --authorizer--> authorizer (resolved by
    #    @relationship.authorizer at invoke time). Idempotent at the db layer.
    if not op_existed:
        db_add_edge(db, op_id, authz_id, "a0", origin=False, relationship="authorizer")

    # 5. Grants: invoke the operator, read the authorizer + its credentials. Read on a
    #    credential is the WHOLE authorization story — the light cone gates the artifact
    #    read and the content key alike, so there is nothing else to check.
    #    Issued to BOTH the operator (direct human sends) AND the platform
    #    system principal (webhook/background sends act AS this principal).
    #    Both are `granted_by` the operator — that provenance is what roots
    #    the system principal's authority to a person.
    from mantle.services.peer_signing import get_system_principal_id

    grantees = [operator]
    system_principal = get_system_principal_id()
    if system_principal:
        grantees.append(system_principal)
        register_id("platform-system-principal", system_principal)
    persona = persona_principal()
    if persona:
        grantees.append(persona)

    # The system principal USES the credentials and never reads them: `invoke` on the authorizer
    # and its two credentials, `read` only on the authorizer (its settings are not secret). The
    # secrets reach Iris sealed to Iris's own key (`POST /artifacts/{id}/use`), in clear only at
    # the send. 2026-10-19: it held `read` on both credentials, which handed the secrets to anyone
    # acting as it.
    # Iris's own principal holds Read on the two credentials and nothing else: the release of a
    # secret to Iris takes it, and it opens nothing. The seed asks for it (`ask_for_read`).
    def flags(grantee: str, resource: str) -> tuple[bool, bool]:
        if grantee == operator:
            return True, True
        if grantee == persona:
            return resource in (cs_id, rt_id), False
        if resource == coll_id:
            return False, False
        return resource in (op_id, authz_id), True

    # The system principal holds Admin on the credentials' collection and nothing more there: no
    # Read, so it opens neither secret (Admin releases no content key). That Admin is what makes
    # the credentials count as the system's for a seed's seal record (review 26, M1); it is also
    # an Admin that could grant, and every grant it makes is alerted at Origin.
    resources = (op_id, authz_id, cs_id, rt_id) + ((coll_id,) if coll_id else ())
    for grantee in grantees:
        for resource in resources:
            read, invoke = flags(grantee, resource)
            if grantee == persona:
                if read:
                    ask_for_read(db, persona, resource, operator, "Platform email sender")
                continue
            db_upsert_user_collection_grant(
                db, user_id=grantee, collection_id=resource, granted_by=operator,
                can_read=read, can_invoke=invoke,
                # The operator rotates the secrets (from the environment, on their platform
                # seed), so their record of the seals stands only while they may Update them
                # (review 26, M1).
                can_update=(grantee == operator),
                # ⛔ THE OPERATOR NEEDS `can_admin` OR THIS GRAPH CAN NEVER BE CHANGED.
                #
                # `grant_service.can_admin` is "A GRANT with can_admin — no creator fast-path",
                # and `effective_flags` says why: "created_by is provenance and grants no access,
                # so the creator holds exactly what their explicit grant gives, minted at
                # creation." Granting only read therefore froze the graph: measured 2026-09-11,
                # NO principal held can_admin on any of the four artifacts, so
                # `POST /grants` and `POST /grants/keys` both answered 403 — to the operator, on
                # artifacts he created. Delegating a send, or revoking one, was impossible without
                # deleting and re-provisioning.
                #
                # The refusal even names a creator path that does not exist ("Only the resource
                # creator or an admin can manage grants"), so it reads as a bug in the caller.
                #
                # ⚠ THE OPERATOR ONLY. The system principal keeps read+invoke — it performs
                # background sends, which needs neither. Whoever may widen access to a credential
                # should be the person, not the automation that uses it.
                can_admin=(grantee == operator or (resource == coll_id and bool(coll_id))),
                name="Platform email sender",
            )


def platform_mail_ids() -> dict:
    """The platform mail authorizer and its two credentials, by their derived ids; {} when the
    instance namespace is unavailable. What a `platform.credential.use` token may reach, with the platform OAuth clients."""
    ns = get_instance_namespace()
    if not ns:
        return {}
    return {"authorizer": derive_uuid(ns, _NS, _AUTHORIZER_SLUG),
            "client_secret": derive_uuid(ns, _NS, _CLIENT_SECRET_SLUG),
            "refresh_token": derive_uuid(ns, _NS, _REFRESH_TOKEN_SLUG)}
