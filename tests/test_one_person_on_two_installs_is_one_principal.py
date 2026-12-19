"""One person signed in on two installs is one principal (B-9155, units plan step 1): the id is
uuid5(_USER_NS, tenant + sub), where tenant is the issuer (or the namespace an operator pins for it),
never anything of the install, so two nodes that trust the same issuer, each with its own audience,
derive the same id. Mantle's own users take LOCAL_ISSUER, one constant on every node. Two nodes that
pin different namespaces for one issuer are two tenants by design, and fork the person."""
from mantle.services import oidc, principal

ISSUER = "https://idp.test/oauth2/default"
CLAIMS = {"iss": ISSUER, "sub": "00u-pat", "aud": "api://unit-a"}


def node(audience, **more):
    """A node's verifier: the issuer it trusts, with the audience it alone accepts."""
    return oidc.OidcVerifier([dict({"issuer": ISSUER, "audience": audience}, **more)])


def test_two_nodes_trusting_one_issuer_give_the_person_one_id():
    a, b = node("api://unit-a"), node("api://unit-b")
    got = a.external_user_id(CLAIMS)
    assert got and got == b.external_user_id(dict(CLAIMS, aud="api://unit-b"))
    assert got == principal.person_id("00u-pat", issuer=ISSUER), "every observer computes the same id"


def test_mantles_own_user_is_one_id_on_every_node():
    assert principal.person_id("pat") == principal.person_id("pat", issuer=principal.LOCAL_ISSUER)


def test_a_namespace_pinned_differently_on_two_nodes_forks_the_person():
    a, b = node("api://unit-a", namespace="unit-a"), node("api://unit-b", namespace="unit-b")
    assert a.external_user_id(CLAIMS) != b.external_user_id(CLAIMS), "a pinned namespace is its own tenant"
