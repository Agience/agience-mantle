"""Each trusted issuer is a provider of the shared identity contract (`prism.trust.identity`).

Mantle keeps what is policy here (which issuers it trusts, where keys may be fetched from, the
audience rules); the provider decodes the token and maps its principal. Origin and generic OIDC
tokens verify exactly as before, and a provider's block may name its own fields in place of an
issuer. No vendor library is imported anywhere in Mantle.
"""
from __future__ import annotations

import ast
import base64
import time
import uuid
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from jose import jwt
from prism.trust.identity import IdentityProvider, ProviderError, known_kinds, register
from prism.trust.identity.oidc import GenericOidcProvider, _common

from mantle.services.oidc import OidcVerifier


def _b64u(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _keypair_and_jwk(kid: str):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption()).decode()
    n = key.public_key().public_numbers()
    return pem, {"kty": "RSA", "alg": "RS256", "use": "sig", "kid": kid,
                 "n": _b64u(n.n.to_bytes((n.n.bit_length() + 7) // 8, "big")),
                 "e": _b64u(n.e.to_bytes((n.e.bit_length() + 7) // 8, "big"))}


def _token(priv, iss, aud, kid, sub="user-123", **extra):
    now = int(time.time())
    return jwt.encode({"sub": sub, "iss": iss, "aud": aud, "iat": now, "exp": now + 3600, **extra},
                      priv, "RS256", headers={"kid": kid})

SRC = Path(__file__).resolve().parents[1] / "src" / "mantle"


@register("sited")
class _SitedProvider(GenericOidcProvider):
    """A provider kind whose block names a site, from which its issuer follows."""

    @classmethod
    def from_config(cls, cfg):
        site = str(cfg.get("site") or "")
        if not site.startswith("https://"):
            raise ProviderError("a sited block needs an https site")
        return cls(**_common({**cfg, "issuer": cfg.get("issuer") or site + "/issuer"}))

    def kind_of(self, claims):
        return "agent" if claims.get("agent") else "person"


def test_a_generic_issuer_verifies_through_its_provider_and_keeps_its_user_id():
    priv, jwk = _keypair_and_jwk("k1")
    iss, aud = "https://idp.example/v2.0", "agience"
    v = OidcVerifier([{"issuer": iss, "audience": aud, "jwks": {"keys": [jwk]}, "groups_claim": "groups"}])
    claims = v.verify(_token(priv, iss, aud, "k1", sub="u1", groups=["eng"]))
    assert claims is not None and isinstance(v.provider(iss), IdentityProvider)
    assert v.provider(iss).kind == "oidc"
    who = v.principal(claims)
    assert who.groups == ("eng",) and who.kind == "person"
    # The id Mantle has always derived: uuid5 of (tenant, sub) in its fixed namespace.
    assert v.external_user_id(claims) == who.user_id == str(
        uuid.uuid5(uuid.UUID("a9c1e0de-1d9f-4e7a-8b2c-9f0e1d2c3b4a"), f"{iss}\nu1"))


def test_a_provider_block_with_no_issuer_is_trusted_under_the_issuer_it_derives():
    """A provider kind whose block names its own fields (here a test kind with a `site`) is trusted
    under the issuer its provider derives, and maps agents its own way."""
    priv, jwk = _keypair_and_jwk("k2")
    v = OidcVerifier([{"provider": "sited", "site": "https://acme.example", "audience": "api://agience",
                       "jwks": {"keys": [jwk]}}])
    iss = "https://acme.example/issuer"
    assert v.is_trusted(iss)
    claims = v.verify(_token(priv, iss, "api://agience", "k2", sub="svc", agent=True))
    assert claims is not None and v.principal(claims).kind == "agent"
    assert v.verify(_token(priv, iss, "someone-else", "k2")) is None, "the audience still binds"


def test_a_block_no_provider_can_use_is_ignored_not_trusted():
    v = OidcVerifier([{"provider": "sited", "site": "not-a-url"}, {"provider": "nope"}, {"audience": "x"}])
    assert v._env_issuers == []


def test_principal_is_none_for_an_issuer_mantle_does_not_trust_externally():
    v = OidcVerifier([])
    assert v.principal({"iss": "https://elsewhere.example", "sub": "u"}) is None


def test_no_identity_vendor_library_is_imported_in_mantle():
    """No module imports a library named after a provider adapter: the adapter is the only seam."""
    adapters = tuple(k for k in known_kinds() if k not in ("oidc", "origin", "sited"))
    for p in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                    else [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else [])
            assert not any(m.split(".")[0].startswith(adapters) for m in mods if adapters), (p, mods)
