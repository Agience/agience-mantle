"""The platform's OAuth clients (seed_provisioning/platform_oauth): each configured provider is an
authorizer holding the client's settings and a credential holding its secret, used only at its token
URL. The platform system principal reads the settings and invokes the secret, and never reads it, so
the secret reaches Iris sealed, on a platform.credential.use delegation, and nothing else."""
from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from mantle.services.seed_provisioning import platform_email as pe
from mantle.services.seed_provisioning import platform_oauth as po

_OPERATOR, _SYSTEM = "operator-1", "system-1"
GOOGLE = {"provider": "google", "client_id": "cid", "client_secret": "the-secret",
          "authorize_url": "https://accounts.example/auth", "token_url": "https://tokens.example/token",
          "authorize_params": {"access_type": "offline"}}


@pytest.fixture
def wired(monkeypatch):
    for mod in (pe, po):
        monkeypatch.setattr(mod, "derive_uuid", lambda ns, namespace, slug: f"id-{slug}")
        monkeypatch.setattr(mod, "get_instance_namespace", lambda: "ns")
        monkeypatch.setattr(mod, "register_id", lambda *a, **k: None)
    monkeypatch.setattr(pe, "_operator_id", lambda db: _OPERATOR)
    mocks = {name: MagicMock(return_value=None) for name in (
        "db_get_artifact", "db_create_artifact", "db_update_artifact", "db_add_edge",
        "db_upsert_user_collection_grant")}
    for name, mock in mocks.items():
        monkeypatch.setattr(pe, name, mock)
    monkeypatch.setattr("mantle.services.peer_signing.get_system_principal_id", lambda: _SYSTEM)
    return mocks


def _clients(monkeypatch, clients):
    monkeypatch.setenv("PLATFORM_OAUTH_CLIENTS", json.dumps(clients))


def test_a_client_is_its_settings_and_a_secret_used_only_at_its_token_url(monkeypatch, wired):
    _clients(monkeypatch, [GOOGLE])
    assert po.ensure_platform_oauth_clients(db=MagicMock()) is True
    made = {e.content_type: e for e in (c.args[1] for c in wired["db_create_artifact"].call_args_list)}
    secret, authz = made[pe._CREDENTIAL_CT], made[pe._AUTHORIZER_CT]
    assert json.loads(secret.content) == {"value": "the-secret"}
    assert json.loads(secret.context)["allowed_endpoints"] == [GOOGLE["token_url"]]
    settings = json.loads(authz.content)
    assert settings == {"provider": "google", "client_id": "cid", "authorize_url": GOOGLE["authorize_url"],
                        "token_endpoint": GOOGLE["token_url"], "authorize_params": {"access_type": "offline"},
                        "endpoints": {}, "client_secret_artifact_id": "id-platform-oauth-google-client-secret"}
    assert "the-secret" not in authz.content + authz.context + secret.context
    assert po.platform_oauth_ids() == [{"authorizer": "id-platform-oauth-google-authorizer",
                                        "client_secret": "id-platform-oauth-google-client-secret"}]


def test_the_system_principal_invokes_the_secret_and_never_reads_it(monkeypatch, wired):
    _clients(monkeypatch, [GOOGLE])
    po.ensure_platform_oauth_clients(db=MagicMock())
    grants = {(c.kwargs["user_id"], c.kwargs["collection_id"]): c.kwargs
              for c in wired["db_upsert_user_collection_grant"].call_args_list}
    secret, authz = "id-platform-oauth-google-client-secret", "id-platform-oauth-google-authorizer"
    assert grants[(_SYSTEM, secret)]["can_read"] is False and grants[(_SYSTEM, secret)]["can_invoke"] is True
    assert grants[(_SYSTEM, authz)]["can_read"] is True
    assert not any(g["can_admin"] or g["can_update"] for (who, _), g in grants.items() if who == _SYSTEM)
    assert grants[(_OPERATOR, secret)]["can_admin"] is True


@pytest.mark.parametrize("clients", [
    "not json",
    [{"provider": "google", "client_id": "cid"}],
    [dict(GOOGLE, token_url="http://tokens.example/token")],
    [dict(GOOGLE, revoke_url="http://tokens.example/revoke")],
    [dict(GOOGLE, endpoints={"gmail": "http://mail.example/messages"})],
])
def test_a_malformed_client_is_provisioned_as_nothing(monkeypatch, wired, clients):
    monkeypatch.setenv("PLATFORM_OAUTH_CLIENTS", clients if isinstance(clients, str) else json.dumps(clients))
    assert po.ensure_platform_oauth_clients(db=MagicMock()) is True
    wired["db_create_artifact"].assert_not_called()
    assert po.platform_oauth_ids() == []


def test_a_client_names_the_api_its_sources_read(monkeypatch, wired):
    stub = "https://127.0.0.1:8471"
    _clients(monkeypatch, [dict(GOOGLE, authorize_url=stub + "/authorize", token_url=stub + "/token",
                                endpoints={"gmail": stub + "/gmail/v1/users/me/messages"})])
    assert po.ensure_platform_oauth_clients(db=MagicMock()) is True
    made = {e.content_type: e for e in (c.args[1] for c in wired["db_create_artifact"].call_args_list)}
    settings = json.loads(made[pe._AUTHORIZER_CT].content)
    assert settings["token_endpoint"] == stub + "/token"
    assert settings["endpoints"] == {"gmail": stub + "/gmail/v1/users/me/messages"}


def test_no_client_is_provisioned_until_the_operator_is_known(monkeypatch, wired):
    _clients(monkeypatch, [GOOGLE])
    monkeypatch.setattr(pe, "_operator_id", lambda db: "")
    assert po.ensure_platform_oauth_clients(db=MagicMock()) is False
    wired["db_create_artifact"].assert_not_called()


def test_a_clients_revoke_url_is_its_setting_for_a_disconnect(monkeypatch, wired):
    _clients(monkeypatch, [dict(GOOGLE, revoke_url="https://tokens.example/revoke")])
    po.ensure_platform_oauth_clients(db=MagicMock())
    made = {e.content_type: e for e in (c.args[1] for c in wired["db_create_artifact"].call_args_list)}
    assert json.loads(made[pe._AUTHORIZER_CT].content)["revoke_endpoint"] == "https://tokens.example/revoke"
    assert json.loads(made[pe._CREDENTIAL_CT].context)["allowed_endpoints"] == [GOOGLE["token_url"]], \
        "the client secret is still used only at the token URL"


def test_a_revoke_that_authenticates_the_client_uses_its_secret_at_the_revoke_url(monkeypatch, wired):
    how = {"method": "DELETE", "body": "json", "token_field": "access_token", "client_auth": True}
    _clients(monkeypatch, [dict(GOOGLE, revoke_url="https://api.example/applications/cid/grant", revoke_request=how)])
    po.ensure_platform_oauth_clients(db=MagicMock())
    made = {e.content_type: e for e in (c.args[1] for c in wired["db_create_artifact"].call_args_list)}
    assert json.loads(made[pe._AUTHORIZER_CT].content)["revoke_request"] == how
    assert json.loads(made[pe._CREDENTIAL_CT].context)["allowed_endpoints"] == [
        GOOGLE["token_url"], "https://api.example/applications/cid/grant"]
