"""A provider's token reaches Mantle only through Origin's edge exchange.

Provider tokens are checked once, at Origin (`POST /auth/token`, RFC 8693). Mantle trusts the
delegation Origin issues for them, and a provider's own token sent straight here is refused: its
issuer is no anchor of Mantle's, since a provider configured for the edge is configured at Origin.
"""
from __future__ import annotations

import base64
import time
from unittest.mock import MagicMock, patch

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from jose import jwt

from mantle.config import AUTHORITY_ISSUER
from mantle.services.dependencies import resolve_auth
from mantle.services.oidc import OidcVerifier

PERSON = "4f2b9c1e-0000-4f00-8000-0000000000b7"
ISS = "https://idp.example/oauth2/default"


def _b64u(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _provider_token() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption()).decode()
    now = int(time.time())
    return jwt.encode({"iss": ISS, "sub": "pat@idp.example", "uid": "00u1", "cid": "client-1",
                       "aud": "api://agience", "iat": now, "exp": now + 600}, pem, "RS256",
                      headers={"kid": "p1"})


def test_a_provider_token_sent_straight_to_mantle_is_refused():
    with patch("mantle.services.oidc.get_oidc_verifier", return_value=OidcVerifier([])):
        with pytest.raises(HTTPException) as refused:
            resolve_auth(token=_provider_token(), store_db=MagicMock())
    assert refused.value.status_code == 401


def test_the_delegation_origin_exchanged_it_for_acts_for_the_person():
    """The claims Origin's edge exchange signs: its issuer, Mantle's audience, the person, the
    client as the actor, the host."""
    now = int(time.time())
    delegation = {"iss": AUTHORITY_ISSUER, "aud": "mantle", "sub": PERSON,
                  "act": {"sub": "acme:client-1"}, "principal_type": "delegation",
                  "host_id": "host-1", "iat": now, "exp": now + 300, "jti": "j1"}
    with patch("mantle.services.dependencies.verify_token", return_value=delegation):
        ctx = resolve_auth(token="origin-delegation", store_db=MagicMock())
    assert ctx.user_id == ctx.principal_id == PERSON and ctx.principal_type == "user"
    assert ctx.actor == "acme:client-1" and ctx.actor_signer is None
    assert ctx.authority == AUTHORITY_ISSUER and not ctx.narrowed
