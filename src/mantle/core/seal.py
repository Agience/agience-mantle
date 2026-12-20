"""The core's seal (Pharos §24 "everything content-related is sealed", §51 "a collection's key
comes from its immutable origin root").

A node's context and body are one sealed blob: AES-256-GCM under its origin root's content key,
with the node's id as associated data, so a blob moved to another node does not open. A node's
file is sealed the same way, apart (`seal_bytes`), and held by content address (`content_ref`). A root's
key is derived (HKDF-SHA256) from the custodian's one secret, `core.key`, kept by
`mantle.key_provider` (a file, or the macOS Keychain). A change of authority never re-keys what
is written: the key follows the root, and who may be served it is `mantle.core.reach`'s answer,
asked before this module is.

A node's record is also a version (§24, "each version names its parent"): it carries who wrote
it (`signed_by`), the digest of the version it replaces (`parent`, None for a node's first), and
an Ed25519 signature over the node's id and the record (`sig`), by the writer's key. A writer's
key is derived from the same secret as the root keys, by its principal (`Seal.signer`), so the
custodian holds it and anyone it gives the public key verifies it. A version's digest
(`digest`) is of its plaintext record, signature included, so resealing under another root
leaves it, and every version after it, unchanged.

`Seal` lives for one request: it reads the secret once and derives each root's key once.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

#: The custodian's secret, by name in its keys directory.
KEY_NAME = "core.key"
#: A blob sealed under the node's `core.key` starts with this, so a blob from any other scheme is
#: never misread as ours.
MAGIC = b"agc1"
#: A blob sealed under its root owner's own key starts with this: it opens on any node that holds a
#: custody of that person's master key.
PERSON = b"agc2"
#: A record signed with its writer's own key says so inside what the signature covers.
KEYED = "keyed"
_NONCE = 12
#: Added to a file blob's associated data (`Seal.seal_bytes`).
BYTES_AAD = b"/bytes"


#: The fields a signed record carries besides its own.
SIGNED = ("signed_by", "parent", "sig")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode()


def _statement(node_id: str, record: Dict[str, Any]) -> bytes:
    """What a version's signature covers: the node's id and the record, its signature aside."""
    return _canonical({"node": node_id, "record": {k: v for k, v in record.items() if k != "sig"}})


def digest(record: Dict[str, Any]) -> str:
    """A version's digest: SHA-256 of its plaintext record, signature included."""
    return hashlib.sha256(_canonical(record)).hexdigest()


def _segment_aad(node_id: str, seq: int) -> bytes:
    return node_id.encode() + b"/segment/" + str(seq).encode()


def _version_aad(node_id: str, version: str) -> bytes:
    return node_id.encode() + b"/version/" + version.encode()


class SealError(Exception):
    """A blob that is not ours, or does not open for its node."""


class Tampered(SealError):
    """A version whose signature does not verify, or that does not name its parent."""


#: The node's own principal: the owner of its shard root (`shard.PRINCIPAL`).
NODE_PRINCIPAL = "core"


def principal_only() -> bool:
    """Whether people's keys are in their own custody (`MANTLE_MASTER_KEY_CUSTODY=principal`), so
    nothing of theirs is sealed or indexed under the node's `core.key`."""
    return (os.getenv("MANTLE_MASTER_KEY_CUSTODY") or "").strip().lower() == "principal"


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
    """Seals and signs for one request.

    ``keyring`` is the node's custody of people's master keys (``get(principal)`` answers the
    32-byte key, or None where the node holds none: `oracle.MasterKeyStore`). ``owner`` answers a
    root's owner. With both, a root whose owner's key the node holds is sealed under a key derived
    from it, and a writer whose key it holds signs with a key derived from it, so another node
    holding a custody of the same person opens and verifies what this one wrote. Without them, or
    for a person the node holds no key of, the node's `core.key` serves, as it does for every
    blob that starts `MAGIC` and every record that is not `KEYED`.

    Under principal custody (`principal_only`) a person's root is sealed under their own key or
    not at all: with it closed, a seal raises `KeyClosed`, and only the node's own roots (owned by
    `shard.PRINCIPAL`) are sealed under `core.key`. Blobs sealed under it before still open."""

    def __init__(self, secret: Callable[[], bytes], keyring: Any = None,
                 owner: Optional[Callable[[str], Optional[str]]] = None) -> None:
        self._secret_fn = secret
        self._secret: Optional[bytes] = None
        self._keyring = keyring
        self._owner = owner
        self._masters: Dict[str, Optional[bytes]] = {}
        self._keys: Dict[str, AESGCM] = {}
        self._person_keys: Dict[str, Optional[AESGCM]] = {}
        self._signers: Dict[str, Ed25519PrivateKey] = {}
        self._person_signers: Dict[str, Ed25519PrivateKey] = {}
        self.strict = principal_only()

    def master(self, principal: Optional[str]) -> Optional[bytes]:
        """``principal``'s master key, where this node holds a custody of it."""
        if not principal or self._keyring is None:
            return None
        if principal not in self._masters:
            try:
                key = self._keyring.get(principal)
            except Exception:  # a key the custody cannot answer now: core.key serves meanwhile
                key = None
            self._masters[principal] = key if isinstance(key, bytes) and len(key) == 32 else None
        return self._masters[principal]

    def forget(self, principal: str) -> None:
        """Read ``principal``'s master key again at its next use: it has just been made."""
        self._masters.pop(principal, None)
        self._person_signers.pop(principal, None)
        self._person_keys.clear()

    @staticmethod
    def _hkdf(material: bytes, info: bytes) -> bytes:
        return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(material)

    def _person_key(self, root_id: str) -> Optional[AESGCM]:
        """The root's key under its owner's own master key, or None where the node holds none."""
        if root_id not in self._person_keys:
            owner = self._owner(root_id) if self._owner is not None else None
            master = self.master(owner)
            self._person_keys[root_id] = (
                AESGCM(self._hkdf(master, b"agience-core root " + root_id.encode()))
                if master else None)
        return self._person_keys[root_id]

    def _person_signer(self, principal: str) -> Optional[Ed25519PrivateKey]:
        if principal not in self._person_signers:
            master = self.master(principal)
            if master is None:
                return None
            self._person_signers[principal] = Ed25519PrivateKey.from_private_bytes(
                self._hkdf(master, b"agience-core signer " + principal.encode()))
        return self._person_signers[principal]

    def _derive(self, info: bytes) -> bytes:
        if self._secret is None:
            try:
                self._secret = self._secret_fn()
            except OSError as e:  # the node's key does not read: say why
                raise SealError(f"{KEY_NAME} does not read: {e.strerror or e}") from e
        return self._hkdf(self._secret, info)

    def _key(self, root_id: str) -> AESGCM:
        if root_id not in self._keys:
            self._keys[root_id] = AESGCM(self._derive(b"agience-core root " + root_id.encode()))
        return self._keys[root_id]

    def signer(self, principal: str) -> Ed25519PrivateKey:
        """``principal``'s signing key under the node's `core.key`: what a record that is not
        `KEYED` was signed with."""
        if principal not in self._signers:
            self._signers[principal] = Ed25519PrivateKey.from_private_bytes(
                self._derive(b"agience-core signer " + principal.encode()))
        return self._signers[principal]

    def public(self, principal: str, keyed: bool = False) -> Ed25519PublicKey:
        """``principal``'s verifying key: of its own master key when ``keyed``, else the
        node's."""
        if keyed:
            signer = self._person_signer(principal)
            if signer is None:
                raise Tampered(f"this node holds no key of {principal!r}'s to verify with")
            return signer.public_key()
        return self.signer(principal).public_key()

    def sign(self, node_id: str, record: Dict[str, Any], *, by: str,
             parent: Optional[str]) -> Dict[str, Any]:
        """``record`` as a version of ``node_id`` written by ``by`` after the version whose
        digest is ``parent`` (None for the node's first)."""
        out = {**{k: v for k, v in record.items() if k not in SIGNED and k != KEYED},
               "signed_by": by, "parent": parent}
        signer = self._person_signer(by)
        if signer is None:
            signer = self.signer(by)
        else:
            out[KEYED] = "person"
        out["sig"] = signer.sign(_statement(node_id, out)).hex()
        return out

    def verify(self, node_id: str, record: Dict[str, Any]) -> None:
        """Refuse a record that is not a version of ``node_id`` signed by its writer
        (`Tampered`)."""
        by, sig = record.get("signed_by"), record.get("sig")
        if not isinstance(by, str) or not by or not isinstance(sig, str):
            raise Tampered(f"a version of {node_id!r} is not signed")
        try:
            self.public(by, record.get(KEYED) == "person").verify(
                bytes.fromhex(sig), _statement(node_id, record))
        except (InvalidSignature, ValueError) as e:
            raise Tampered(f"a version of {node_id!r} does not verify as {by!r}'s") from e

    def seal(self, root_id: str, node_id: str, content: Dict[str, Any]) -> bytes:
        return self._seal(root_id, node_id.encode(), _canonical(content))

    def open(self, root_id: str, node_id: str, blob: bytes) -> Dict[str, Any]:
        return json.loads(self._open(root_id, node_id, node_id.encode(), blob))

    def open_raw(self, root_id: str, node_id: str, blob: bytes) -> bytes:
        """A node's record as the bytes it was sealed from: what a version's delta is taken on."""
        return self._open(root_id, node_id, node_id.encode(), blob)

    def seal_raw(self, root_id: str, node_id: str, data: bytes) -> bytes:
        """A node's record sealed from its bytes, as `seal` seals it from its dict."""
        return self._seal(root_id, node_id.encode(), data)

    def seal_version(self, root_id: str, node_id: str, version: str, data: bytes) -> bytes:
        """A kept version's delta, sealed under associated data naming its node and version, so
        it opens only in its own place."""
        return self._seal(root_id, _version_aad(node_id, version), data)

    def open_version(self, root_id: str, node_id: str, version: str, blob: bytes) -> bytes:
        return self._open(root_id, node_id, _version_aad(node_id, version), blob)

    def seal_bytes(self, root_id: str, node_id: str, data: bytes) -> bytes:
        """A node's file, sealed as its context is, under associated data of its own, so a file
        blob never opens as a context blob nor the other way round."""
        return self._seal(root_id, node_id.encode() + BYTES_AAD, data)

    def open_bytes(self, root_id: str, node_id: str, blob: bytes) -> bytes:
        return self._open(root_id, node_id, node_id.encode() + BYTES_AAD, blob)

    def seal_segment(self, root_id: str, node_id: str, seq: int, text: str) -> bytes:
        """A stream's segment, sealed under associated data naming its node and number, so a
        segment opens only in its own place."""
        return self._seal(root_id, _segment_aad(node_id, seq), text.encode("utf-8"))

    def open_segment(self, root_id: str, node_id: str, seq: int, blob: bytes) -> str:
        return self._open(root_id, node_id, _segment_aad(node_id, seq), blob).decode("utf-8")

    def _seal(self, root_id: str, aad: bytes, body: bytes) -> bytes:
        nonce = os.urandom(_NONCE)
        person = self._person_key(root_id)
        if person is not None:
            return PERSON + nonce + person.encrypt(nonce, body, aad)
        owner = self._owner(root_id) if self._owner is not None else None
        if self.strict and owner != NODE_PRINCIPAL:
            from mantle.search.mantle.principal_custody import KeyClosed
            raise KeyClosed("%r's records seal only under their own key, open while they are here"
                            % (owner or root_id))
        return MAGIC + nonce + self._key(root_id).encrypt(nonce, body, aad)

    @staticmethod
    def by_person(blob: Optional[bytes]) -> bool:
        """Whether ``blob`` was sealed under its root owner's own key."""
        return bool(blob) and blob.startswith(PERSON)

    def _open(self, root_id: str, node_id: str, aad: bytes, blob: bytes) -> bytes:
        if blob and blob.startswith(PERSON):
            key = self._person_key(root_id)
            if key is None:
                raise SealError(f"this node holds no key of the owner of {node_id!r}'s root")
        elif blob and blob.startswith(MAGIC):
            key = self._key(root_id)
        else:
            raise SealError("not a core blob")
        nonce = blob[len(MAGIC):len(MAGIC) + _NONCE]
        try:
            return key.decrypt(nonce, blob[len(MAGIC) + _NONCE:], aad)
        except Exception as e:  # InvalidTag, or a truncated blob
            raise SealError(f"the blob does not open for {node_id!r}") from e


__all__ = ["KEYED", "KEY_NAME", "MAGIC", "NODE_PRINCIPAL", "PERSON", "principal_only", "SIGNED", "Seal", "SealError", "Tampered", "digest",
           "make_secret", "read_secret"]
