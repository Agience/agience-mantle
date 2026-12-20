"""A vouch: a person's signed statement that they know another person (architecture section 59).

A vouch carries:

``voucher``   who signs it, a sign-in principal
``person``    the person artifact it is about
``how``       how the voucher knows them: ``met``, ``worked-with`` or ``through-someone``
``at``        when it was made (ISO 8601, UTC)
``sig``       the voucher's passkey assertion over everything above, as a slip's is (`mantle.slip`)

A vouch is not a grant: it widens no one's reach. It gives trust distance, read in each reader's own
graph (`trust_distance`): 1 for a person the reader vouched for, 2 for a person vouched for by one of
those, unknown beyond. It is stored as an artifact (``application/vnd.agience.vouch+json``) linked
``to`` the person, as visible as its author makes it, and its author revokes it by deleting it.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, Mapping, Optional, Set

from mantle.slip import SlipRefused, _b64url, _canonical, assertion_verifies

VOUCH_CONTENT_TYPE = "application/vnd.agience.vouch+json"
FIELDS = ("voucher", "person", "how", "at")
HOW = ("met", "worked-with", "through-someone")


def make(voucher: str, person: str, how: str, at: Optional[str] = None) -> Dict:
    """An unsigned vouch by ``voucher`` for ``person``."""
    if how not in HOW:
        raise SlipRefused(f"a vouch says how the voucher knows them: one of {', '.join(HOW)}")
    return {"voucher": voucher, "person": person, "how": how,
            "at": at or datetime.now(timezone.utc).isoformat()}


def _body(vouch: Dict) -> Dict:
    return {k: vouch.get(k) for k in FIELDS}


def challenge(vouch: Dict) -> str:
    """The WebAuthn challenge the voucher's passkey signs: the vouch body's SHA-256, base64url."""
    return _b64url(hashlib.sha256(_canonical(_body(vouch))).digest())


def attach(vouch: Dict, credential_id: str, authenticator_data: str, client_data_json: str,
           signature: str) -> Dict:
    """``vouch`` signed by the voucher's passkey ``credential_id``."""
    return {**_body(vouch), "sig": {"webauthn": {
        "credential_id": credential_id, "authenticator_data": authenticator_data,
        "client_data_json": client_data_json, "signature": signature}}}


def verify(vouch: Dict, public_key_of: Callable[[str, Optional[str]], object], rp_id: str) -> Dict:
    """``vouch`` when it reads and its voucher's passkey signed it for ``rp_id``; else `SlipRefused`.
    Nothing here reads a store or a network."""
    unknown = sorted(set(vouch) - set(FIELDS) - {"sig"})
    if unknown or vouch.get("how") not in HOW or not vouch.get("voucher") or not vouch.get("person"):
        raise SlipRefused("a vouch names its voucher, its person and how they are known, and nothing else")
    a = (vouch.get("sig") or {}).get("webauthn") if isinstance(vouch.get("sig"), dict) else None
    if not a:
        raise SlipRefused("a vouch is signed by its voucher's passkey")
    try:
        key = public_key_of(vouch["voucher"], a.get("credential_id"))
    except KeyError as e:
        raise SlipRefused(f"no public key for {vouch['voucher']!r}") from e
    assertion_verifies(a, challenge(vouch), key, rp_id, vouch["voucher"])
    return vouch


def trust_distance(reader: str, of: str, vouched: Mapping[str, Iterable[str]]) -> Optional[int]:
    """How far ``of`` is from ``reader`` in the reader's graph: 0 for the reader, 1 when the reader
    vouched for them, 2 when one the reader vouched for did, else None (unknown). ``vouched`` maps a
    voucher to the principals their vouches name, as far as the reader can read them."""
    if of == reader:
        return 0
    first: Set[str] = set(vouched.get(reader) or ())
    if of in first:
        return 1
    if any(of in set(vouched.get(friend) or ()) for friend in first if friend != reader):
        return 2
    return None
