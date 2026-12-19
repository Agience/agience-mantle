"""What a home node trusts from the node it was enrolled from.

Its owner signs in to the home node with their sign-in on that node, so they are the same person
on both, and what they write at home is theirs there. The home node takes that node's grants on
the collections it pulls from it, verified with that node's grant-signing public key. Its own
collections, and its own sign-in for anyone else, stay its own.

Enrolment writes one entry per source node to ``upstream_trust.json`` in the keys directory
(`system.enrol_home`); the token verifier (`services.oidc`) and the upstream round
(`mesh.core_plane.dial`) read it. It is configuration the owner's enrolment writes on the node,
like the keys it takes: no row ever adds to it.

An entry is ``{"issuer", "jwks", "owner", "authority"}``: the source's sign-in issuer and its
inline keys, the person it is trusted for, and the source's grant public key (32 bytes as hex, or
empty when it signs none).
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

FILE = "upstream_trust.json"


def _path():
    from mantle import config
    return config.keys_dir() / FILE


def _source(url: str) -> str:
    return (url or "").strip().rstrip("/")


def _read() -> Dict[str, dict]:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        logger.warning("upstream trust: %s not read", FILE, exc_info=True)
        return {}
    return {k: v for k, v in data.items() if isinstance(v, dict)} if isinstance(data, dict) else {}


def entries() -> List[dict]:
    """Every source's entry."""
    return list(_read().values())


def for_source(url: str) -> Optional[dict]:
    """The entry of the source node at ``url``, or None."""
    return _read().get(_source(url))


def record(url: str, trust: Dict[str, Any]) -> None:
    """Keep ``trust`` as the entry of the source node at ``url``, replacing any before it."""
    data = _read()
    data[_source(url)] = {k: trust.get(k) for k in ("issuer", "jwks", "owner", "authority")}
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def offered(owner: str) -> Dict[str, Any]:
    """What this node gives a home node its owner enrols: its sign-in issuer and inline keys
    (Origin's, from the authority manifest), and its grant-signing public key."""
    from cryptography.hazmat.primitives import serialization

    from mantle import config
    from mantle.mesh import authority
    from mantle.services.oidc import _read_authority_manifest

    anchors = (_read_authority_manifest() or {}).get("trust_anchors") or {}
    jwks = (anchors.get("origin") or {}).get("jwks")
    key = authority.signing_key()
    pub = key.public_key() if key is not None else authority.keyring().get(authority.ANY_ROOT)
    raw = pub.public_bytes(serialization.Encoding.Raw,
                           serialization.PublicFormat.Raw).hex() if pub is not None else ""
    return {"issuer": getattr(config, "AUTHORITY_ISSUER", None) or "",
            "jwks": jwks if isinstance(jwks, dict) else None, "owner": owner, "authority": raw}


def ring_for(url: str, ring: Dict[str, Any]) -> Dict[str, Any]:
    """``ring`` with the grant public key of the source node at ``url`` covering the roots a round
    with it pulls, where ``ring`` names no key for every root itself."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    from mantle.mesh import authority

    entry = for_source(url) or {}
    if not entry.get("authority") or authority.ANY_ROOT in ring:
        return ring
    return {**ring, authority.ANY_ROOT: Ed25519PublicKey.from_public_bytes(
        bytes.fromhex(entry["authority"]))}
