"""A grant can name a provider group as its grantee. A trusted issuer's token carries a
`groups` claim; each name in it, within the issuer's tenant, is a group id (`db.group_claims`), and
the token's groups are recorded until it expires. A member reaches what the group's grants allow,
by their actions, in `check_access`, in the light cone and in the key oracle. Someone the provider
removes from the group loses that at their next token, and a revoked group grant ends it at once.
"""
from __future__ import annotations

import time

import pytest
from fastapi import HTTPException

from mantle.db import group_claims
from mantle.db import lattice_api
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant
from mantle.services.dependencies import AuthContext, check_access

pytestmark = pytest.mark.usefixtures("content_keys")

TENANT = "https://idp.example.test"
ARTIFACT, CONTAINER, OWNER, MEMBER = "a-1", "col-1", "u-owner", "u-member"
ENG = group_claims.group_id(TENANT, "Engineering")


@pytest.fixture(autouse=True)
def fresh_claims():
    group_claims.clear()
    yield
    group_claims.clear()


@pytest.fixture
def store(tmp_path):
    db = lattice_api.LatticeDatabase(str(tmp_path / "groups.db"), origin="node-a")
    lattice_api.create_artifact(db, Artifact(
        id=CONTAINER, collection_id="", name="quarterly", content="", created_by=OWNER))
    lattice_api.create_artifact(db, Artifact(
        id=ARTIFACT, root_id=ARTIFACT, collection_id=CONTAINER, name="memo", content="",
        created_by=OWNER, modified_by=OWNER))
    lattice_api.add_artifact_to_collection(db, CONTAINER, ARTIFACT)
    return db


def _group_grant(store, gid="g-eng", *, read=True, update=True, state="active"):
    return lattice_api.create_grant(store, Grant(
        id=gid, resource_id=CONTAINER, grantee_type="group", grantee_id=ENG, granted_by=OWNER,
        can_read=read, can_update=update, state=state))


def _member(groups=("Engineering",), exp=None):
    group_claims.record(MEMBER, group_claims.ids_from_claim(TENANT, list(groups)),
                        exp if exp is not None else time.time() + 3600)
    return AuthContext(principal_id=MEMBER, principal_type="user", user_id=MEMBER, authority=TENANT)


def _allowed(store, auth, action, target=ARTIFACT) -> bool:
    try:
        check_access(auth, target, action, store)
        return True
    except HTTPException:
        return False


def test_a_group_id_is_its_tenant_and_name_and_a_claim_names_ids_only_within_a_tenant():
    assert group_claims.group_id(TENANT, "Engineering") == ENG
    assert group_claims.group_id("https://other.example.test", "Engineering") != ENG
    assert group_claims.ids_from_claim(TENANT, ["Engineering", " ", 7, "Engineering"]) == (ENG,)
    assert group_claims.ids_from_claim(None, ["Engineering"]) == ()
    assert group_claims.ids_from_claim(TENANT, "Engineering") == ()        # not a list of names


def test_a_record_holds_until_its_token_expires_and_the_next_token_replaces_it():
    now = time.time()
    group_claims.record(MEMBER, [ENG], now + 60)
    assert group_claims.of(MEMBER, now=now) == (ENG,)
    assert group_claims.of(MEMBER, now=now + 61) == ()
    group_claims.record(MEMBER, [ENG], now + 60)
    group_claims.record(MEMBER, [], now + 120)                              # removed at the provider
    assert group_claims.of(MEMBER, now=now) == ()
    assert group_claims.of("u-nobody") == ()


def test_a_member_reads_and_writes_by_the_group_grant_s_actions(store):
    _group_grant(store, update=True)
    auth = _member()
    assert _allowed(store, auth, "read")
    assert _allowed(store, auth, "update")
    assert not _allowed(store, auth, "delete")
    assert not _allowed(store, _outsider(), "read")


def _outsider():
    return AuthContext(principal_id="u-out", principal_type="user", user_id="u-out", authority=TENANT)


def test_someone_removed_from_the_group_loses_access_at_their_next_token(store):
    _group_grant(store)
    assert _allowed(store, _member(), "read")
    assert not _allowed(store, _member(groups=()), "read")
    assert not _allowed(store, _member(groups=("Sales",)), "read")
    assert not _allowed(store, _member(exp=time.time() - 1), "read")       # an expired token's groups


def test_a_revoked_group_grant_reaches_no_member(store):
    g = _group_grant(store)
    auth = _member()
    assert _allowed(store, auth, "read")
    g.state = "revoked"
    lattice_api.update_grant(store, g)
    assert not _allowed(store, auth, "read")


def test_the_light_cone_follows_the_group_and_its_grant(store):
    from mantle.search.mantle.lightcone import LightConeResolver

    g = _group_grant(store)
    _member()
    r = LightConeResolver(store)
    assert {CONTAINER, ARTIFACT} <= r.resolve(MEMBER, "read")
    _member(groups=())                                                      # the next token
    assert CONTAINER not in r.resolve(MEMBER, "read")
    _member()
    assert CONTAINER in r.resolve(MEMBER, "read")
    g.state = "revoked"                                                     # a held cone carries the step
    lattice_api.update_grant(store, g)
    assert CONTAINER not in r.resolve(MEMBER, "read")


def test_a_member_s_collections_and_grants_list_the_group_s(store):
    _group_grant(store)
    _member()
    from mantle.db import access
    assert CONTAINER in access.granted_resources(store, MEMBER)
    assert [g.grantee_id for g in lattice_api.get_active_grants_for_grantee(store, MEMBER)] == [ENG]
    assert [g.grantee_id for g in lattice_api.get_active_grants_for_principal_resource(
        store, MEMBER, CONTAINER)] == [ENG]


def test_a_provider_token_records_its_groups_and_the_next_one_replaces_them():
    from unittest.mock import MagicMock, patch

    from mantle.services import oidc
    from mantle.services.dependencies import resolve_auth

    v = oidc.OidcVerifier([{"issuer": TENANT, "audience": "app", "jwks": {"keys": []}}])
    claims = {"iss": TENANT, "sub": "idp-sub-1", "exp": int(time.time()) + 600, "groups": ["Engineering"]}
    with patch("mantle.services.oidc.get_oidc_verifier", return_value=v), \
            patch("mantle.services.dependencies.verify_token", return_value=claims):
        auth = resolve_auth(token="jwt-token", store_db=MagicMock())
        assert group_claims.of(auth.user_id) == (ENG,)
    with patch("mantle.services.oidc.get_oidc_verifier", return_value=v), \
            patch("mantle.services.dependencies.verify_token", return_value={**claims, "groups": []}):
        assert group_claims.of(resolve_auth(token="jwt-token", store_db=MagicMock()).user_id) == ()


async def test_a_group_grant_is_made_from_the_group_s_name_and_tenant(tmp_path, monkeypatch):
    from mantle.routers import grants_router
    from mantle.services.acting_principal import acting_as

    from .test_there_is_no_promotion_state import USER, real_node
    node = real_node(tmp_path, monkeypatch)
    monkeypatch.setattr(grants_router, "_require_admin", lambda *a, **k: None)   # admin is not under test
    lattice_api.create_grant(node, Grant(id="g-own", resource_id="W", grantee_type=Grant.GRANTEE_USER,
                                         grantee_id=USER, granted_by=USER, can_read=True))  # what it hands on
    auth = AuthContext(principal_id=USER, principal_type="user", user_id=USER)
    body = grants_router.CreateGrantRequest(resource_id="W", grantee_type="group", grantee_id="Engineering",
                                            group_authority=TENANT, can_read=True)
    with acting_as(USER, principal_type="user"):
        made = await grants_router.create_grant_endpoint(body=body, auth=auth, store_db=node)
        assert made["grantee_type"] == "group" and made["grantee_id"] == ENG
        no_tenant = grants_router.CreateGrantRequest(resource_id="W", grantee_type="group",
                                                     grantee_id="Engineering", can_read=True)
        with pytest.raises(HTTPException) as e:
            await grants_router.create_grant_endpoint(body=no_tenant, auth=auth, store_db=node)
    assert e.value.status_code == 400 and "group_authority" in e.value.detail
