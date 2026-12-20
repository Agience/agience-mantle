"""The platform's own secrets (its mail sender's and its OAuth clients') are sealed to Iris, and Iris has
one released only on Origin's verdict, which needs the seals' digests recorded at Origin on a credential
that may update the secret. Startup holds no credential, so the admin's platform seed runs the operator
seeds on the admin's own request and records the seals there. A run with no credential keeps the sealed
copy Origin knows: a copy sealed again has new digests, which would leave Origin's record behind."""
from __future__ import annotations

from types import SimpleNamespace

from mantle.services import acting_principal as ap
from mantle.services.seed_provisioning import operator_seeds
from mantle.services.seed_provisioning import platform_email as pe

from .test_platform_email_provisioner import _OPERATOR, gmail_env, wired  # noqa: F401


def test_the_admins_request_runs_the_seeds_and_records_each_existing_secrets_seals(monkeypatch):
    ran, recorded = [], []
    monkeypatch.setattr(operator_seeds, "_seeds", lambda: (("mail", lambda db: ran.append("mail") or True),
                                                           ("oauth", lambda db: ran.append("oauth") or False)))
    monkeypatch.setattr(operator_seeds, "credential_ids", lambda: ["cs", "rt", "gone"])
    stored = {"cs": SimpleNamespace(persona_sealed={"iris": {"c": 1}}, credential_endpoints=["https://t"]),
              "rt": SimpleNamespace(persona_sealed={"iris": {"c": 2}}, credential_endpoints=["https://t"])}
    monkeypatch.setattr(pe, "db_get_artifact", lambda db, i: stored.get(i))
    monkeypatch.setattr("mantle.services.credential_sealing._seal_custodian", lambda: object())
    monkeypatch.setattr("mantle.services.credential_sealing.record_at_origin",
                        lambda i, sealed, endpoints: recorded.append((i, sealed, endpoints)) or i == "cs")
    left = operator_seeds.on_request(None)
    assert ran == ["mail", "oauth"]
    assert recorded == [("cs", {"iris": {"c": 1}}, ["https://t"]), ("rt", {"iris": {"c": 2}}, ["https://t"])]
    assert left == ["oauth", "seals of rt"], "an absent secret is skipped; one Origin refused is named"


def test_a_store_with_no_origin_has_no_seals_to_record(monkeypatch):
    monkeypatch.setattr("mantle.services.credential_sealing._seal_custodian", lambda: None)
    monkeypatch.setattr(pe, "db_get_artifact", lambda db, i: SimpleNamespace(persona_sealed={"iris": 1}))
    assert pe.record_seals(None, ["cs"]) == []


def _rewrite(monkeypatch, wired, *, credential):  # noqa: F811
    existing = SimpleNamespace(persona_sealed={"iris": "the copy Origin knows"}, credential_endpoints=["https://t"],
                               context=None, content="", name="", description="")
    wired.get_artifact.return_value = existing
    monkeypatch.setattr("mantle.services.workspace_service._persona_sealed",
                        lambda ct, aid, content, endpoints=None: {"iris": "a new copy"})
    token = ap.set_acting_principal(ap.ActingPrincipal(
        principal_id=_OPERATOR, principal_type="user",
        credential=ap.ForwardedCredential("the-admins") if credential else None))
    try:
        pe._ensure_artifact(None, "cs", content_type=pe._CREDENTIAL_CT, name="s", description="",
                            context={"allowed_endpoints": ["https://t"]}, content='{"value":"v"}',
                            owner=_OPERATOR)
    finally:
        ap.reset_acting_principal(token)
    return existing.persona_sealed


def test_a_run_with_no_credential_keeps_the_sealed_copy_origin_knows(monkeypatch, wired):  # noqa: F811
    assert _rewrite(monkeypatch, wired, credential=False) == {"iris": "the copy Origin knows"}


def test_the_operators_own_run_seals_the_value_again(monkeypatch, wired):  # noqa: F811
    assert _rewrite(monkeypatch, wired, credential=True) == {"iris": "a new copy"}


def test_the_ids_are_the_mail_senders_two_and_each_clients_secret(monkeypatch):
    import mantle.services.seed_provisioning.platform_oauth as po
    monkeypatch.setattr(pe, "platform_mail_ids", lambda: {"client_secret": "m-cs", "refresh_token": "m-rt",
                                                          "authorizer": "m-a"})
    monkeypatch.setattr(po, "configured_clients", lambda: [{"provider": "google"}])
    monkeypatch.setattr(po, "_ids", lambda p: {"client_secret": f"{p}-cs", "authorizer": f"{p}-a"})
    assert operator_seeds.credential_ids() == ["m-cs", "m-rt", "google-cs"]
