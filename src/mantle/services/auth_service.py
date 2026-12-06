"""Mantle auth service — verification only.

Origin owns all token issuance, password hashing, and OAuth flows. Mantle
retains:

- `verify_token` — JWT verification against Origin's public key.
- `verify_nonce` — HMAC challenge-token validation, with `challenge_spend` naming the entry
  that makes each challenge single-use (`check_inbound_nonce` spends it).
- `OAuth2Error` constants — used by gate error paths.

Bearer-key minting and verification are NOT here: a grant key is a grant, so it
lives with the rest of the grant machinery in `services/grant_key_service.py`.
- `NONCE_TTL_SECONDS` / `JWT_ALGORITHM` / `ACCESS_TOKEN_EXPIRE_HOURS`.

Issuance helpers (`create_jwt_token`, `hash_password`, `is_person_allowed`,
etc.) live in Origin.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import secrets
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional



logger = logging.getLogger(__name__)

JWT_ALGORITHM = "RS256"
ACCESS_TOKEN_EXPIRE_HOURS = 12
NONCE_TTL_SECONDS = 1800
#: How far ahead of this node's clock a challenge's time may be: clocks drift. Past it the
#: challenge is refused, so a time in the future cannot stretch its window.
NONCE_SKEW_SECONDS = 60


# ---------------------------------------------------------------------------
# Token verification
# ---------------------------------------------------------------------------
def verify_token(token: str, expected_audience: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Verify and decode an incoming JWT.

    Mantle verifies tokens with ONE generic issuer+JWKS verifier (`services.oidc`)
    — the database depends on no trust LIBRARY, only the manifest's inline JWKS that
    it reads itself. The verifier knows, uniformly:
    - the authority manifest's service anchors (platform-service JWTs:
      `iss ∈ {origin, mantle, crystal}`),
    - the Origin issuer (user tokens + delegations: `iss == AUTHORITY_ISSUER`),
    - and any configured external OIDC IdP (Entra/Auth0/...).

    The token's `iss` selects the JWKS; signature/iss/aud/exp are checked. Per-
    principal audience + claim-chain rules live in `services.dependencies`.
    """
    from mantle.services.oidc import get_oidc_verifier

    payload = get_oidc_verifier().verify(token, expected_audience=expected_audience)
    if payload is None:
        return None
    exp = payload.get("exp")
    if exp and datetime.now(timezone.utc).timestamp() > exp:
        return None
    return payload


def _parse_nonce(token: str) -> Optional[tuple]:
    """``(signed, ts, artifact_id, key_id, sig)`` of a challenge token, or None.

    A token is ``b64("{stamp}:{artifact_id}:{key_id}:{sig}")`` with ``sig = hmac_sha256(secret,
    "{stamp}:{artifact_id}:{key_id}")``. The stamp is the issue time in epoch seconds, followed by
    ``.{random}`` so two challenges issued in the same second differ; a stamp of the time alone is
    read too."""
    try:
        padding = "=" * (-len(token) % 4)
        decoded = base64.urlsafe_b64decode(token + padding).decode("utf-8")
        signed, sig = decoded.rsplit(":", 1)
        stamp, artifact_id, key_id = signed.split(":", 2)
        ts = int(stamp.split(".", 1)[0])
    except Exception:
        return None
    return signed, ts, artifact_id, key_id, sig


def verify_nonce(
    token: str,
    key_id: str,
    artifact_id: str,
    secret: str,
    ttl_seconds: int = NONCE_TTL_SECONDS,
) -> bool:
    """Whether ``token`` is a challenge signed with ``secret`` for this key and artifact, issued
    no more than ``ttl_seconds`` ago and no more than `NONCE_SKEW_SECONDS` ahead of now. It says
    nothing of whether the challenge was used before: that is `challenge_spend`'s entry."""
    if not secret or not token:
        return False
    parsed = _parse_nonce(token)
    if parsed is None:
        return False
    signed, ts, nonce_artifact_id, nonce_key_id, sig = parsed
    if nonce_artifact_id != artifact_id or nonce_key_id != key_id:
        return False
    now = int(time.time())
    if now - ts > ttl_seconds or ts - now > NONCE_SKEW_SECONDS:
        return False
    expected_sig = hmac.new(
        secret.encode("utf-8"), signed.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return secrets.compare_digest(sig, expected_sig)


def challenge_spend(token: str, ttl_seconds: int = NONCE_TTL_SECONDS) -> Optional[tuple]:
    """``(digest, until)`` for the spent-challenge ledger: the digest of what the token signs, so
    a token re-encoded with or without padding is the same challenge, and the time its window
    closes, after which `verify_nonce` refuses it anyway. None for a token that does not parse."""
    parsed = _parse_nonce(token)
    if parsed is None:
        return None
    signed, ts = parsed[0], parsed[1]
    return hashlib.sha256(signed.encode("utf-8")).hexdigest(), ts + ttl_seconds + NONCE_SKEW_SECONDS


# ---------------------------------------------------------------------------
# OAuth2 error constants — used by error responses in the gate paths.
# ---------------------------------------------------------------------------
class OAuth2Error:
    INVALID_REQUEST = "invalid_request"
    UNAUTHORIZED_CLIENT = "unauthorized_client"
    ACCESS_DENIED = "access_denied"
    UNSUPPORTED_RESPONSE_TYPE = "unsupported_response_type"
    INVALID_SCOPE = "invalid_scope"
    SERVER_ERROR = "server_error"
    TEMPORARILY_UNAVAILABLE = "temporarily_unavailable"
    INVALID_CLIENT = "invalid_client"
    INVALID_GRANT = "invalid_grant"
    UNSUPPORTED_GRANT_TYPE = "unsupported_grant_type"
