"""The node's identity provider, read through prism's provider contract, is trusted for tokens issued
for this node's resource, and for no other audience or issuer.

A gateway in front of an MCP server asks the provider for a token whose audience is the resource the
protected resource metadata names (`MANTLE_URI`). The verifier takes the provider as one more
configured external issuer, bound to that audience, so such a token is accepted, and a token the
same provider issued for another resource, or one from another issuer, is not. The provider here is a
fake adapter kind registered through the contract, as a vendor adapter is.
"""
from __future__ import annotations

import base64
import time

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from jose import jwt

RESOURCE = "https://mantle.example.test"
ISSUER = "https://idp.example.test/oauth2/gateway"
KID = "fake-gateway-1"

_KEYS: dict = {}


def _b64u(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _key():
    if not _KEYS:
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        nums = key.public_key().public_numbers()
        _KEYS["private"] = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                             serialization.NoEncryption()).decode()
        _KEYS["jwk"] = {"kty": "RSA", "alg": "RS256", "use": "sig", "kid": KID,
                        "n": _b64u(nums.n.to_bytes((nums.n.bit_length() + 7) // 8, "big")),
                        "e": _b64u(nums.e.to_bytes((nums.e.bit_length() + 7) // 8, "big"))}
    return _KEYS


def _token(*, iss: str = ISSUER, aud: str = RESOURCE) -> str:
    now = int(time.time())
    claims = {"sub": "agent-7", "iss": iss, "aud": aud, "iat": now, "exp": now + 600}
    return jwt.encode(claims, _key()["private"], "RS256", headers={"kid": KID})


@pytest.fixture
def verifier(monkeypatch):
    """A verifier built from configuration whose identity provider is the fake gateway issuer."""
    from prism.trust.identity import IdentityProvider, ProviderError, register

    @register("fake-gateway")
    class FakeGateway(IdentityProvider):
        @classmethod
        def from_config(cls, cfg):
            if not cfg.get("org"):
                raise ProviderError("the fake gateway needs an org")
            return cls(issuer=f"{cfg['org']}/oauth2/{cfg.get('authorization_server')}",
                       jwks={"keys": [_key()["jwk"]]})

    import mantle.config as config
    from mantle.services.oidc import OidcVerifier

    monkeypatch.setattr(config, "TRUSTED_ISSUERS", [])
    monkeypatch.setenv("IDP_PROVIDER", "fake-gateway")
    monkeypatch.setenv("IDP_ORG", "idp.example.test")
    monkeypatch.setenv("IDP_AUTHORIZATION_SERVER", "gateway")
    monkeypatch.setenv("MANTLE_URI", RESOURCE)
    return OidcVerifier


def test_a_token_for_this_resource_is_accepted(verifier):
    claims = verifier().verify(_token())
    assert claims is not None and claims["sub"] == "agent-7" and claims["iss"] == ISSUER


def test_a_token_for_another_resource_is_refused(verifier):
    assert verifier().verify(_token(aud="https://other.example.test")) is None


def test_a_token_from_another_issuer_is_refused(verifier):
    """Signed with the same key, but naming another issuer: the issuer is not trusted."""
    assert verifier().verify(_token(iss="https://idp.example.test/oauth2/other")) is None


def test_a_node_with_no_declared_resource_trusts_no_token_from_the_provider(verifier, monkeypatch):
    monkeypatch.delenv("MANTLE_URI", raising=False)
    assert verifier().verify(_token()) is None
