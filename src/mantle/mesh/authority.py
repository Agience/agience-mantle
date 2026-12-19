"""Signed authority rows on the mesh.

A row that confers authority (a grant) decides what a principal may do, so a peer applies one
only when the authority of the unit whose root the row's resource lies under signed it (Pharos
design/units.md). A unit's origin holds its authority key and signs each authority row as it
publishes it; every peer holds the public key of each unit it reaches, and verifies a row against
the key of that row's unit before it applies it. A row that is unsigned, signed by another unit's
key, or changed after signing is refused.

The signature covers the row as it crosses the mesh: its JSON form, every field but the signature,
in canonical order (`prism.canonical`). A revoke is the same grant row written again with its new
state, so it is signed and verified like any grant and replaces the peer's copy in the same round.

Configuration:

* ``MANTLE_MESH_AUTHORITY_KEY`` on a unit's origin: the path of a file holding the unit's Ed25519
  private key, 32 bytes as hex.
* ``MANTLE_MESH_AUTHORITY_PUB`` on every peer: the public keys it verifies against (`keyring`),
  32 bytes as hex each. One key alone is every root's: one unit, the whole mesh. ``ROOT=KEY``
  pairs, comma separated, name each unit's key by its root's id; a ``*=KEY`` pair covers any root
  no pair names.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from prism.canonical import canonical_json

#: The field that carries the origin's signature on an authority row.
SIG = "_authority_sig"

#: The keyring entry that covers any root no other entry names.
ANY_ROOT = "*"

#: Content types that confer authority.
_AUTHORITY_TYPES = ("+grant+json", "grant+json", ".grant", "vnd.agience.grant")


def confers_authority(content_type) -> bool:
    ct = str(content_type or "").lower()
    return any(marker in ct for marker in _AUTHORITY_TYPES)


def signed_bytes(doc: Dict[str, Any]) -> bytes:
    """The bytes a signature covers: the row's JSON form without its signature, canonical."""
    body = json.loads(json.dumps({k: v for k, v in doc.items() if k != SIG}, default=str))
    return canonical_json(body)


def signing_key() -> Optional[Ed25519PrivateKey]:
    """The mesh authority key, on the node that holds it; None elsewhere."""
    path = (os.getenv("MANTLE_MESH_AUTHORITY_KEY") or "").strip()
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return Ed25519PrivateKey.from_private_bytes(bytes.fromhex(fh.read().strip()))


def keyring(raw: Optional[str] = None) -> Dict[str, Ed25519PublicKey]:
    """The authority public keys this peer verifies against, by the root of the unit each signs for
    (`ANY_ROOT` for a key that covers every root), from ``MANTLE_MESH_AUTHORITY_PUB``; empty when
    none is configured, and then every authority row is refused."""
    raw = (os.getenv("MANTLE_MESH_AUTHORITY_PUB") if raw is None else raw) or ""
    ring: Dict[str, Ed25519PublicKey] = {}
    for entry in (e.strip() for e in raw.split(",")):
        if not entry:
            continue
        root, _, key = entry.rpartition("=")
        ring[root.strip() or ANY_ROOT] = Ed25519PublicKey.from_public_bytes(bytes.fromhex(key.strip()))
    return ring


def ring_of(authority: Any) -> Dict[str, Ed25519PublicKey]:
    """``authority`` as a keyring: a keyring as it is, one public key as every root's."""
    if isinstance(authority, dict):
        return authority
    return {} if authority is None else {ANY_ROOT: authority}


def key_for(ring: Dict[str, Ed25519PublicKey], root: Optional[str]) -> Optional[Ed25519PublicKey]:
    """The key that signs for ``root``'s unit: its own entry, else the one covering any root."""
    return ring.get(root) if root and root in ring else ring.get(ANY_ROOT)


def signs_elsewhere() -> bool:
    """Whether this node takes its grants from a signer it is not: it verifies authority rows and
    holds no key to sign one. A grant made here is pending until the signer's copy arrives; a node
    with neither key is standalone, and its grants are active at once."""
    return bool((os.getenv("MANTLE_MESH_AUTHORITY_PUB") or "").strip()) and not (
        os.getenv("MANTLE_MESH_AUTHORITY_KEY") or "").strip()


def sign_row(doc: Dict[str, Any], key: Optional[Ed25519PrivateKey]) -> Dict[str, Any]:
    """``doc`` as published: an authority row signed with ``key``, any other row unchanged.

    The row is first put in its JSON form, the form a peer receives, so the bytes signed here are
    the bytes the peer verifies. An authority row with no key is published unsigned, and every peer
    refuses it."""
    if key is None or not confers_authority(doc.get("content_type")):
        return doc
    row = json.loads(json.dumps({k: v for k, v in doc.items() if k != SIG}, default=str))
    row[SIG] = key.sign(canonical_json(row)).hex()
    return row


def verifies_under(doc: Dict[str, Any], authority: Any, root: Optional[str]) -> bool:
    """Whether ``doc`` carries a valid signature by the authority of ``root``'s unit."""
    return verifies(doc, key_for(ring_of(authority), root))


def verifies(doc: Dict[str, Any], pub: Optional[Ed25519PublicKey]) -> bool:
    """Whether ``doc`` carries a valid signature by ``pub`` over its current content."""
    sig = doc.get(SIG)
    if pub is None or not isinstance(sig, str):
        return False
    try:
        pub.verify(bytes.fromhex(sig), signed_bytes(doc))
    except (InvalidSignature, ValueError):
        return False
    return True
