"""The core's seal (Pharos §24 "everything content-related is sealed", §51 "a collection's key
comes from its immutable origin root").

A node's context and body are one sealed blob: AES-256-GCM under its origin root's content key,
with the node's id as associated data, so a blob moved to another node does not open. A node's
file is sealed the same way, apart (`seal_bytes`), and held by content address (`content_ref`). A root's
key is derived (HKDF-SHA256) from the custodian's one secret, `core.key`, kept by
`mantle.key_provider` (a file, or the macOS Keychain). A change of authority never re-keys what
is written: the key follows the root, and who may be served it is `mantle.core.reach`'s answer,
asked before this module is.

`Seal` lives for one request: it reads the secret once and derives each root's key once.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

#: The custodian's secret, by name in its keys directory.
KEY_NAME = "core.key"
#: A sealed blob starts with this, so a blob from any other scheme is never misread as ours.
MAGIC = b"agc1"
_NONCE = 12
#: Added to a file blob's associated data (`Seal.seal_bytes`).
BYTES_AAD = b"/bytes"


class SealError(Exception):
    """A blob that is not ours, or does not open for its node."""


def read_secret(keys_dir: str) -> bytes:
    """The custodian's secret, through the node's key provider."""
    from mantle.key_provider import key_ref
    ref = key_ref(Path(keys_dir), KEY_NAME)
    if not ref.exists():
        raise SealError(f"no {KEY_NAME} in the node's keys")
    secret = ref.read_bytes()
    if len(secret) != 32:
        raise SealError(f"{KEY_NAME} is {len(secret)} bytes, not 32")
    return secret


def make_secret(keys_dir: str) -> None:
    """Write a new custodian secret, once; an existing one is never replaced."""
    from mantle.key_provider import write_key
    write_key(Path(keys_dir), KEY_NAME, os.urandom(32), exclusive=True)


class Seal:
    def __init__(self, secret: Callable[[], bytes]) -> None:
        self._secret_fn = secret
        self._secret: Optional[bytes] = None
        self._keys: Dict[str, AESGCM] = {}

    def _key(self, root_id: str) -> AESGCM:
        if root_id not in self._keys:
            if self._secret is None:
                try:
                    self._secret = self._secret_fn()
                except OSError as e:  # the node's key does not read: say why (B-7078)
                    raise SealError(f"{KEY_NAME} does not read: {e.strerror or e}") from e
            raw = HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
                       info=b"agience-core root " + root_id.encode()).derive(self._secret)
            self._keys[root_id] = AESGCM(raw)
        return self._keys[root_id]

    def seal(self, root_id: str, node_id: str, content: Dict[str, Any]) -> bytes:
        body = json.dumps(content, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode()
        return self._seal(root_id, node_id.encode(), body)

    def open(self, root_id: str, node_id: str, blob: bytes) -> Dict[str, Any]:
        return json.loads(self._open(root_id, node_id, node_id.encode(), blob))

    def seal_bytes(self, root_id: str, node_id: str, data: bytes) -> bytes:
        """A node's file, sealed as its context is, under associated data of its own, so a file
        blob never opens as a context blob nor the other way round."""
        return self._seal(root_id, node_id.encode() + BYTES_AAD, data)

    def open_bytes(self, root_id: str, node_id: str, blob: bytes) -> bytes:
        return self._open(root_id, node_id, node_id.encode() + BYTES_AAD, blob)

    def _seal(self, root_id: str, aad: bytes, body: bytes) -> bytes:
        nonce = os.urandom(_NONCE)
        return MAGIC + nonce + self._key(root_id).encrypt(nonce, body, aad)

    def _open(self, root_id: str, node_id: str, aad: bytes, blob: bytes) -> bytes:
        if not blob or not blob.startswith(MAGIC):
            raise SealError("not a core blob")
        nonce = blob[len(MAGIC):len(MAGIC) + _NONCE]
        key = self._key(root_id)
        try:
            return key.decrypt(nonce, blob[len(MAGIC) + _NONCE:], aad)
        except Exception as e:  # InvalidTag, or a truncated blob
            raise SealError(f"the blob does not open for {node_id!r}") from e


__all__ = ["KEY_NAME", "MAGIC", "Seal", "SealError", "make_secret", "read_secret"]
