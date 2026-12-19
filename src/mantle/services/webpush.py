"""Web push: Mantle is the one sender (Pharos design/reminders.md, 'Where it shows').

A device a person enrols holds a push subscription artifact (`SUBSCRIPTION_CT`) in their Inbox:
its context is the browser's subscription, `{endpoint, keys: {p256dh, auth}}`. A notice put in that
Inbox (a workflow notify rule, a reminder's firing) sends one push to each of them, carrying the
notice's title and the artifact it is about, never its content: the app opens the artifact signed in.

The VAPID key pair (RFC 8292) is minted by this node on first use, kept with its other secrets
(`push.private.pem`), and no other service holds it; the app subscribes with `public_key()`. The
payload is encrypted to the subscription with aes128gcm (RFC 8291, RFC 8188).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import time
from typing import Any, Callable, Iterable, Optional
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

SUBSCRIPTION_CT = "application/vnd.agience.push-subscription+json"
KEY_NAME = "push.private.pem"
TTL_SECONDS = 24 * 3600
RECORD_SIZE = 4096

#: How a push is posted: `(url, body, headers) -> status`. Tests set it; None posts with httpx.
post: Optional[Callable[[str, bytes, dict], int]] = None


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _point(public) -> bytes:
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    return public.public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)


def vapid_key(keys_dir=None):
    """This node's VAPID private key, minted and stored with its secrets the first time it is asked."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from mantle.config import keys_dir as configured
    from mantle.key_provider import key_ref, write_key
    kd = keys_dir or configured()
    ref = key_ref(kd, KEY_NAME)
    if not ref.exists():
        pem = ec.generate_private_key(ec.SECP256R1()).private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        try:
            write_key(kd, KEY_NAME, pem, exclusive=True)
        except FileExistsError:
            pass
        ref = key_ref(kd, KEY_NAME)
    return serialization.load_pem_private_key(ref.read_bytes(), password=None)


def public_key(keys_dir=None) -> str:
    """The VAPID public key a browser subscribes with (`applicationServerKey`), base64url."""
    return _b64(_point(vapid_key(keys_dir).public_key()))


def _hkdf(salt: bytes, ikm: bytes, info: bytes, length: int) -> bytes:
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    return hmac.new(prk, info + b"\x01", hashlib.sha256).digest()[:length]


def encrypt(plaintext: bytes, p256dh: str, auth: str, *, salt: Optional[bytes] = None,
            sender=None) -> bytes:
    """`plaintext` encrypted to a subscription's keys as one aes128gcm record (RFC 8291)."""
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    ua_public = _unb64(p256dh)
    sender = sender or ec.generate_private_key(ec.SECP256R1())
    as_public = _point(sender.public_key())
    ua = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), ua_public)
    shared = sender.exchange(ec.ECDH(), ua)
    ikm = _hkdf(_unb64(auth), shared, b"WebPush: info\x00" + ua_public + as_public, 32)
    salt = salt or os.urandom(16)
    cek = _hkdf(salt, ikm, b"Content-Encoding: aes128gcm\x00", 16)
    nonce = _hkdf(salt, ikm, b"Content-Encoding: nonce\x00", 12)
    sealed = AESGCM(cek).encrypt(nonce, plaintext + b"\x02", None)
    return salt + RECORD_SIZE.to_bytes(4, "big") + bytes([len(as_public)]) + as_public + sealed


def vapid_header(endpoint: str, key=None, *, now: Optional[float] = None) -> str:
    """The `Authorization` header for a push to `endpoint`: a 12-hour ES256 token for its origin,
    naming this node as the contact, and the public key it verifies with."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
    from mantle.config import MANTLE_URI
    key = key or vapid_key()
    parts = urlsplit(endpoint)
    claims = {"aud": f"{parts.scheme}://{parts.netloc}", "exp": int((now or time.time()) + 12 * 3600),
              "sub": MANTLE_URI if MANTLE_URI.startswith("https://") else "https://agience.ai"}
    signing = (_b64(json.dumps({"typ": "JWT", "alg": "ES256"}, separators=(",", ":")).encode()) + "."
               + _b64(json.dumps(claims, separators=(",", ":")).encode()))
    r, s = decode_dss_signature(key.sign(signing.encode(), ec.ECDSA(hashes.SHA256())))
    token = signing + "." + _b64(r.to_bytes(32, "big") + s.to_bytes(32, "big"))
    return f"vapid t={token}, k={_b64(_point(key.public_key()))}"


def _post(url: str, body: bytes, headers: dict) -> int:
    if post is not None:
        return post(url, body, headers)
    import httpx
    return httpx.post(url, content=body, headers=headers, timeout=10).status_code


def _subscription(doc: Any) -> Optional[dict]:
    ctx = doc.get("context") if isinstance(doc, dict) else None
    if isinstance(ctx, str):
        try:
            ctx = json.loads(ctx)
        except ValueError:
            return None
    keys = (ctx or {}).get("keys") or {}
    endpoint = str((ctx or {}).get("endpoint") or "")
    if not endpoint.startswith("https://") or not keys.get("p256dh") or not keys.get("auth"):
        return None
    return {"endpoint": endpoint, "p256dh": str(keys["p256dh"]), "auth": str(keys["auth"])}


def tell(members: Iterable[Any], title: str, about: str) -> int:
    """One push naming `title` and `about` to each push subscription among `members` (an Inbox's
    artifacts). A failed push is logged and the rest go on. Answers how many were accepted."""
    subs = [s for s in (_subscription(m) for m in members
                        if isinstance(m, dict) and m.get("content_type") == SUBSCRIPTION_CT) if s]
    if not subs:
        return 0
    payload = json.dumps({"title": title or "Untitled", "about": about}).encode()
    sent = 0
    for sub in subs:
        try:
            status = _post(sub["endpoint"], encrypt(payload, sub["p256dh"], sub["auth"]),
                           {"Authorization": vapid_header(sub["endpoint"]), "TTL": str(TTL_SECONDS),
                            "Content-Encoding": "aes128gcm", "Content-Type": "application/octet-stream",
                            "Urgency": "normal"})
        except Exception:
            logger.warning("webpush: a push to %s failed", urlsplit(sub["endpoint"]).netloc, exc_info=True)
            continue
        if 200 <= status < 300:
            sent += 1
        else:
            logger.info("webpush: %s answered %s", urlsplit(sub["endpoint"]).netloc, status)
    return sent
