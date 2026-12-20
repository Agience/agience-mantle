"""The platform's OAuth clients, by which a person connects a channel they already get (their mail,
their calendar, their code host) as a source.

Each client the deployment configures (``PLATFORM_OAUTH_CLIENTS``, a JSON list of
``{provider, client_id, client_secret, authorize_url, token_url, authorize_params?, revoke_url?,
revoke_request?, endpoints?}``, ``endpoints`` naming the API each kind of source reads where it is not
the provider's own) is provisioned as two artifacts, created by and granted to the platform operator:

    authorizer  (vnd.agience.authorizer+json)  provider, client_id, authorize_url, token_endpoint,
                 └─ client_secret_artifact_id   authorize_params, revoke_endpoint: its settings,
                                                not secret
    credential  (vnd.agience.credential+json)  the client secret, used only at the token URL

Both are members of the platform credentials collection. The platform system principal reads the
authorizer and invokes the credential, never reads it; Iris's own principal holds Read on the
credential, which opens nothing: the seed asks for it as a grant request, which the operator
approves (a grant to a persona is made in an Admin's Origin session). Iris has the secret released, sealed to
Iris, on a ``platform.credential.use`` delegation (``dependencies._scope_allows``), for the token
URL the credential names and nowhere else. `revoke_url` is where a person's disconnect takes
their token back, by an RFC 7009 request unless `revoke_request` describes the provider's own
(`method`, `body`, `token_field`, `client_auth`); with `client_auth` the client secret is also used
at the revoke URL. A new provider is configuration, not
code. Ids are
derived from the provider's name, so a re-run converges; the admin's platform seed seals the secret
again and records its seals at Origin, so a rotated one is taken up there.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Dict, List

from mantle.db.store import Database
from mantle.services.platform_topology import register_id
from mantle.services.seed_provisioning import platform_email as _pe
from mantle.services.seed_provisioning.loader import derive_uuid, get_instance_namespace

logger = logging.getLogger(__name__)

_FIELDS = ("provider", "client_id", "client_secret", "authorize_url", "token_url")


def configured_clients() -> List[dict]:
    """The clients the deployment configures, each with every field it needs; a malformed list or
    entry is skipped and logged, without its secret."""
    raw = (os.getenv("PLATFORM_OAUTH_CLIENTS", "") or "").strip()
    if not raw:
        return []
    try:
        listed = json.loads(raw)
    except ValueError:
        logger.warning("platform_oauth: PLATFORM_OAUTH_CLIENTS is not JSON; no client provisioned")
        return []
    out = []
    for entry in listed if isinstance(listed, list) else []:
        if not isinstance(entry, dict) or not all(str(entry.get(f) or "").strip() for f in _FIELDS):
            logger.warning("platform_oauth: a client without %s is skipped", ", ".join(_FIELDS))
            continue
        urls = [entry["authorize_url"], entry["token_url"], *(entry.get("endpoints") or {}).values()]
        if not all(str(u).startswith("https://") for u in urls) \
                or not str(entry.get("revoke_url") or "https://").startswith("https://"):
            logger.warning("platform_oauth: client %s names a URL that is not https; skipped",
                           entry.get("provider"))
            continue
        out.append(entry)
    return out


def _ids(provider: str) -> Dict[str, str]:
    ns = get_instance_namespace()
    if not ns:
        return {}
    return {"authorizer": derive_uuid(ns, _pe._NS, "platform-oauth-%s-authorizer" % provider),
            "client_secret": derive_uuid(ns, _pe._NS, "platform-oauth-%s-client-secret" % provider)}


def platform_oauth_ids() -> List[Dict[str, str]]:
    """The authorizer and client-secret ids of each configured client: what a
    ``platform.credential.use`` token may reach."""
    return [ids for ids in (_ids(c["provider"]) for c in configured_clients()) if ids]


def ensure_platform_oauth_clients(db: Database) -> bool:
    """Provision every configured client; True when done or not needed, False to retry (the
    operator not resolvable yet, or an error)."""
    clients = configured_clients()
    if not clients:
        return True
    operator = _pe._operator_id(db)
    if not operator:
        logger.info("platform_oauth: operator not yet resolvable; will retry")
        return False
    ns = get_instance_namespace()
    coll_id = derive_uuid(ns, _pe._NS, _pe._CREDENTIALS_SLUG)
    try:
        with _pe.as_operator(operator):
            for client in clients:
                _provision(db, operator, coll_id, client)
        return True
    except Exception:
        logger.warning("platform_oauth: provisioning failed (will retry)", exc_info=True)
        return False


def _provision(db: Database, operator: str, coll_id: str, client: dict) -> None:
    provider = str(client["provider"]).strip()
    ids = _ids(provider)
    authz_id, cs_id = ids["authorizer"], ids["client_secret"]
    register_id("platform-oauth-%s-authorizer" % provider, authz_id)
    register_id("platform-oauth-%s-client-secret" % provider, cs_id)
    label = "Platform OAuth client: %s" % provider
    _pe._ensure_artifact(
        db, cs_id, content_type=_pe._CREDENTIAL_CT, name="%s, secret" % label,
        description="The OAuth client secret a person's connect to %s is exchanged with." % provider,
        context={"content_type": _pe._CREDENTIAL_CT, "kind": "oauth_client_secret",
                 "provider": provider, "label": "%s, secret" % label,
                 "allowed_endpoints": [client["token_url"]] + (
                     [client["revoke_url"]] if client.get("revoke_url")
                     and (client.get("revoke_request") or {}).get("client_auth") else [])},
        content=_pe._credential_content(client["client_secret"]), owner=operator)
    _pe.db_add_edge(db, coll_id, cs_id)
    _pe._ensure_artifact(
        db, authz_id, content_type=_pe._AUTHORIZER_CT, name=label,
        description="The platform's OAuth client for %s, by which a person connects a source." % provider,
        context={"content_type": _pe._AUTHORIZER_CT, "provider": provider, "title": label},
        content=json.dumps({"provider": provider, "client_id": client["client_id"],
                            "authorize_url": client["authorize_url"],
                            "token_endpoint": client["token_url"],
                            "authorize_params": client.get("authorize_params") or {},
                            **({"revoke_endpoint": client["revoke_url"]} if client.get("revoke_url") else {}),
                            **({"revoke_request": client["revoke_request"]}
                               if isinstance(client.get("revoke_request"), dict) else {}),
                            "endpoints": client.get("endpoints") or {},
                            "client_secret_artifact_id": cs_id}, separators=(",", ":")),
        owner=operator)
    from mantle.services.peer_signing import get_system_principal_id
    system = get_system_principal_id()
    persona = _pe.persona_principal()
    for grantee in [operator] + ([system] if system else []) + ([persona] if persona else []):
        for resource in (authz_id, cs_id):
            mine = grantee == operator
            if grantee == persona:
                if resource == cs_id:
                    _pe.ask_for_read(db, persona, cs_id, operator, "Platform OAuth client")
                continue
            _pe.db_upsert_user_collection_grant(
                db, user_id=grantee, collection_id=resource, granted_by=operator,
                # The system principal reads the authorizer's settings and invokes the secret;
                # it never reads the secret.
                can_read=mine or resource == authz_id, can_invoke=True,
                can_update=mine, can_admin=mine, name="Platform OAuth client")

