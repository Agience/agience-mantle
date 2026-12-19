"""A home node enrolled from a source node trusts that node's sign-in for the owner who enrolled
it, so the owner is the same person on both, and takes that node's grants on what it pulls from it,
verified with the source's grant public key (`mesh.upstream_trust`).

The source offers its issuer, its keys and its grant public key in the enrolment bundle; the home
node keeps them as configuration in its keys directory. A token from the source names the owner
here as the source does; a token from the source for anyone else is refused. The round with the
source verifies grants with the source's key, unless this node's own keyring covers every root.
"""
from __future__ import annotations

import base64
import json
import time

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from jose import jwt

from mantle import config
from mantle.mesh import authority, upstream_trust
from mantle.services.oidc import OidcVerifier

SOURCE = "https://source.example/"
ISS = "https://origin.source.example"
OWNER = "8d7c1f2e-0000-4000-8000-000000000001"


def _b64u(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _keypair(kid):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption()).decode()
    n = key.public_key().public_numbers()
    return pem, {"kty": "RSA", "alg": "RS256", "use": "sig", "kid": kid,
                 "n": _b64u(n.n.to_bytes((n.n.bit_length() + 7) // 8, "big")),
                 "e": _b64u(n.e.to_bytes((n.e.bit_length() + 7) // 8, "big"))}


def _token(pem, sub):
    now = int(time.time())
    return jwt.encode({"sub": sub, "iss": ISS, "iat": now, "exp": now + 600}, pem, "RS256",
                      headers={"kid": "origin-1"})


@pytest.fixture
def source(tmp_path, monkeypatch):
    """A source node's keys dir: Origin's anchor in its manifest, and its grant key."""
    pem, jwk = _keypair("origin-1")
    keys = tmp_path / "source"
    keys.mkdir()
    (keys / "authority.manifest.json").write_text(json.dumps(
        {"issuer": ISS, "trust_anchors": {"origin": {"uri": ISS, "jwks": {"keys": [jwk]}}}}))
    grant_key = Ed25519PrivateKey.generate()
    (keys / "mesh.key").write_text(grant_key.private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
        serialization.NoEncryption()).hex())
    monkeypatch.setenv("KEYS_DIR", str(keys))
    monkeypatch.setattr(config, "AUTHORITY_ISSUER", ISS)
    monkeypatch.setenv("MANTLE_MESH_AUTHORITY_KEY", str(keys / "mesh.key"))
    monkeypatch.delenv("MANTLE_MESH_AUTHORITY_PUB", raising=False)
    return pem, grant_key


def _enrol_home(tmp_path, monkeypatch, offered):
    """The home node, its own keys dir, keeping what the source offered."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("KEYS_DIR", str(home))
    monkeypatch.setattr(config, "AUTHORITY_ISSUER", "https://origin.home.example")
    monkeypatch.delenv("MANTLE_MESH_AUTHORITY_KEY", raising=False)
    upstream_trust.record(SOURCE, offered)
    return home


def test_the_source_offers_its_sign_in_and_its_grant_key(source) -> None:
    _, grant_key = source
    offered = upstream_trust.offered(OWNER)
    assert offered["issuer"] == ISS and offered["owner"] == OWNER
    assert offered["jwks"]["keys"][0]["kid"] == "origin-1"
    assert offered["authority"] == grant_key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()


def test_the_owner_signs_in_at_home_as_the_same_person_and_no_one_else_does(
        source, tmp_path, monkeypatch) -> None:
    pem, _ = source
    offered = upstream_trust.offered(OWNER)
    _enrol_home(tmp_path, monkeypatch, offered)
    verifier = OidcVerifier(trusted_issuers=[])
    claims = verifier.verify(_token(pem, OWNER))
    assert claims and claims["sub"] == OWNER, "the owner's sign-in at the source is not taken here"
    assert verifier.verify(_token(pem, "someone-else")) is None, \
        "the source's sign-in is trusted here for someone other than the owner"
    assert not verifier.is_trusted(ISS), "the owner's id would be derived from the source's, not kept"


def test_the_owner_s_token_from_the_source_is_taken_addressed_to_mantle(
        source, tmp_path, monkeypatch) -> None:
    from fastapi import HTTPException

    from mantle.services import oidc
    from mantle.services.dependencies import _validate_aud_for_principal

    _enrol_home(tmp_path, monkeypatch, upstream_trust.offered(OWNER))
    monkeypatch.setattr(oidc, "_verifier", OidcVerifier(trusted_issuers=[]))
    _validate_aud_for_principal({"iss": ISS, "sub": OWNER, "aud": "mantle"})
    with pytest.raises(HTTPException):
        _validate_aud_for_principal({"iss": ISS, "sub": OWNER, "aud": ISS})


def test_the_round_with_the_source_verifies_its_grants_with_its_key(
        source, tmp_path, monkeypatch) -> None:
    _, grant_key = source
    _enrol_home(tmp_path, monkeypatch, upstream_trust.offered(OWNER))
    ring = upstream_trust.ring_for(SOURCE.rstrip("/"), authority.keyring())
    row = authority.sign_row({"id": "g", "content_type": "application/vnd.agience.grant+json",
                              "state": "revoked"}, grant_key)
    assert authority.verifies_under(row, ring, "any-root"), "the source's grant is refused here"
    assert upstream_trust.ring_for("https://another.example", {}) == {}, \
        "a node it was not enrolled from is trusted"
    own = Ed25519PrivateKey.generate().public_key()
    assert upstream_trust.ring_for(SOURCE, {authority.ANY_ROOT: own}) == {authority.ANY_ROOT: own}
