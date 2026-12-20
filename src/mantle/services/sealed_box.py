"""Seal bytes to a public key that only a holder of a symmetric key can open.

A key pair is derived from a symmetric key (HKDF, then X25519), so its public half can be handed
out while the private half exists only where the symmetric key is open. `seal` needs only the
public half: an ephemeral X25519 exchange, HKDF over the shared secret salted with both public
keys, and AES-256-GCM under the caller's associated data. A sealed box is the ephemeral public
key (32 bytes), the nonce (12) and the ciphertext.

Two uses: a collection's drop key, which lets a writer without the collection key write into it,
and a principal's custody key, to which each collection key they may read is wrapped
(architecture §61).
"""
from __future__ import annotations

import os

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

_PUB = 32
_NONCE = 12


def _raw(public: X25519PublicKey) -> bytes:
    return public.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def private_key(key: bytes, *, salt: bytes, info: bytes) -> X25519PrivateKey:
    """The key pair `key` derives under `salt` and `info`."""
    return X25519PrivateKey.from_private_bytes(
        HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=info).derive(key))


def public_key(key: bytes, *, salt: bytes, info: bytes) -> bytes:
    """The raw public half of `private_key(key, salt=salt, info=info)`."""
    return _raw(private_key(key, salt=salt, info=info).public_key())


def _box_key(shared: bytes, eph_pub: bytes, recipient_pub: bytes, label: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=eph_pub + recipient_pub,
                info=label).derive(shared)


def seal(plaintext: bytes, *, to: bytes, aad: bytes, label: bytes) -> bytes:
    """Seal `plaintext` to the raw public key `to`, bound to `aad`."""
    eph = X25519PrivateKey.generate()
    eph_pub = _raw(eph.public_key())
    shared = eph.exchange(X25519PublicKey.from_public_bytes(to))
    nonce = os.urandom(_NONCE)
    return eph_pub + nonce + AESGCM(_box_key(shared, eph_pub, to, label)).encrypt(
        nonce, plaintext, aad)


def open_box(box: bytes, *, private: X25519PrivateKey, aad: bytes, label: bytes) -> bytes:
    """Open a box `seal` made to `private`'s public half. Raises `InvalidTag` on any other."""
    eph_pub, nonce, ct = box[:_PUB], box[_PUB:_PUB + _NONCE], box[_PUB + _NONCE:]
    shared = private.exchange(X25519PublicKey.from_public_bytes(eph_pub))
    return AESGCM(_box_key(shared, eph_pub, _raw(private.public_key()), label)).decrypt(
        nonce, ct, aad)
