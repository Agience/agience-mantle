"""Mantle signs each service token with its private key as parsed once per process.

Parsing an RSA key validates it, which costs far more than a signature; a token signed from the
PEM text parses it again on every call, and a write makes several such calls.
"""
import time

from mantle.services import peer_signing


def test_a_service_token_is_signed_with_the_parsed_key(monkeypatch):
    keys = []
    real = peer_signing._jwt.encode

    def encode(claims, key, **kw):
        keys.append(key)
        return real(claims, key, **kw)

    monkeypatch.setattr(peer_signing._jwt, "encode", encode)
    peer_signing.sign_service_jwt()
    peer_signing.sign_service_jwt()
    assert keys and not any(isinstance(k, (str, bytes)) for k in keys)
    assert keys[0] is keys[1]


def test_a_hundred_service_tokens_take_well_under_a_second():
    peer_signing.sign_service_jwt()
    start = time.perf_counter()
    for _ in range(100):
        token = peer_signing.sign_service_jwt()
    assert time.perf_counter() - start < 1.0
    assert peer_signing._jwt.get_unverified_header(token)["alg"] == "RS256"
