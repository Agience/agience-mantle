"""OracleService — in-process key custodian for MANTLE encrypted search.

Holds per-principal 256-bit master keys in memory, loaded lazily from
Fernet-wrapped storage on first access. Derives per-cell AES-256-GCM keys via
HKDF on demand — cell keys are never persisted.

The **principal** is the collection's immutable origin root (see
``search.mantle.principal``), NOT an "owner" / ``created_by``. Agience has no
owners — access is by grant — so the master-key root is the stable creation-lineage
root, which the index and query paths resolve identically (same key both ends).

Key derivation hierarchy:

    Principal master key (256 bits, Fernet-wrapped at rest)
      └─ HKDF-Extract+Expand(IKM=master, salt=fixed,
                             info=collection_id ‖ 0x00 ‖ cluster_id, len=32)
      → cell key (256-bit AES-GCM)

One cell per ``(principal_id, collection_id, cluster_id)`` where ``cluster_id`` is
the routing anchor (canonical plan §5.1: the AnchorSet IS the partition). There
is one path — every cell is anchor-routed; there is no flat / unpartitioned key.

Determinism: re-derivation always produces the same cell key for the same
(master_key, collection_id, cluster_id) tuple, which is essential for query-path
decryption.

See `.dev/features/mantle-mvp.md` § Layer 2a.
"""

from __future__ import annotations

import enum
import logging
import os
import threading
import time
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Callable, Optional, Protocol

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

# The authenticated caller, and the base class for refusals. `services` has an empty
# __init__ and this module imports nothing back, so there is no cycle.
from mantle.services.acting_principal import KeyCustodyDenied, require_acting_principal

# The refusals this module RAISES, defined next door rather than here. One class object per
# name either way; the difference is that `sse/narrowing.py` can catch them without importing the
# custody implementation. See `custody.py` for why that direction matters. Re-exported below,
# so `from ..oracle import MasterKeyMissing` keeps resolving to the same object it always did.
from .custody import MasterKeyMissing, MasterKeyUnavailable

if TYPE_CHECKING:  # pragma: no cover
    from mantle.db.store import Database

    from .key_provider import KeyProvider

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Crypto parameters
# ---------------------------------------------------------------------------

_MASTER_KEY_BYTES = 32          # 256-bit master keys
_CELL_KEY_BYTES = 32            # 256-bit AES-GCM cell keys
_SSE_KEY_BYTES = 32             # 256-bit per-principal SSE key (MANTLE-SSE)

# Fixed HKDF salt — versioned so a future v2 derivation scheme can coexist
# with v1-encrypted cells during a migration. Cell keys derived under
# different salts are independent.
_HKDF_SALT_V1 = b"agience-mantle-cell-key-v1"

# HKDF info string for the per-principal SSE key (MANTLE-SSE encrypted lexical).
# Distinct from cell-key derivation so the two key trees stay
# cryptographically independent — same master, different info, different key.
_HKDF_SSE_INFO = b"sse"

# A collection's SSE key, from its collection key: a salt of its own.
_HKDF_SALT_COLLECTION_SSE = b"agience-mantle-collection-sse-key-v1"


# ---------------------------------------------------------------------------
# Master key storage
# ---------------------------------------------------------------------------

class MasterKeyStore(Protocol):
    """Persistence boundary for principal master keys.

    The OracleService is agnostic to where keys live — the lattice, KMS,
    or a Shamir share quorum. Each backend implements ``get`` and ``put``.
    """

    def get(self, principal_id: str) -> bytes | None:
        """Return the unwrapped 256-bit master key for ``principal_id``, or None."""

    def put(self, principal_id: str, master_key: bytes) -> None:
        """Persist the master key for ``principal_id``. Implementations are
        responsible for at-rest encryption (Fernet wrapping, KMS, etc.)."""


class FernetMasterKeyStore:
    """Default master key store: Fernet-wraps each key with the platform
    encryption key, persists the wrapped token in a backing dict (production
    uses `LatticeMasterKeyStore`; tests use this with plain dicts).

    The MVP single-node implementation lives in process — there's no separate
    oracle node. Keys are unwrapped on read and never paged out.
    """

    def __init__(self, fernet: Fernet, persist: Mapping[str, str] | None = None) -> None:
        self._fernet = fernet
        # Persistence is delegated to caller-provided dict-like; production
        # uses LatticeMasterKeyStore, tests use plain dicts.
        self._persist: dict[str, str] = dict(persist or {})

    def get(self, principal_id: str) -> bytes | None:
        token = self._persist.get(principal_id)
        if not token:
            return None
        try:
            return self._fernet.decrypt(token.encode())
        except Exception as exc:
            logger.error("Failed to unwrap master key for %s: %s", principal_id, exc)
            return None

    def put(self, principal_id: str, master_key: bytes) -> None:
        token = self._fernet.encrypt(master_key).decode()
        self._persist[principal_id] = token

    @property
    def storage(self) -> dict[str, str]:
        """Read-only view of the wrapped storage. Intended for tests / inspection."""
        return dict(self._persist)



#: The framed master-key payload: ``MK1:`` ‖ len(principal)(2, big-endian) ‖ principal ‖ DEK.
#:
#: The wrap names who the key is for. The KEK wrap protects the DEK's confidentiality and
#: integrity and nothing else — `Fernet.encrypt` takes no associated data, `kms.encrypt` is called
#: with no `EncryptionContext`, and Vault's `context` is unused — so the only thing tying a
#: wrapped key to its principal was the document id it happened to be stored under, which is a
#: plaintext, mutable database field.
#:
#: That made keys relocatable: copy the `token` out of `master-key:alice` into
#: `master-key:mallory`, and the unwrap succeeds — nothing in the ciphertext disagrees. Mallory then
#: receives Alice's master key through the self-custody base case (a principal may always fetch its
#: own key), and derives Alice's content key, SSE key and every cell key offline, with the grant
#: ledger never consulted.
#:
#: Framing the principal INSIDE the authenticated plaintext fixes that for all three custody models
#: at once, without changing the `KeyProvider` interface: every provider already authenticates the
#: bytes it wraps, so a moved token now decrypts to a payload that names the wrong principal, and
#: the equality check below rejects it.
_MK_MAGIC = b"MK1:"

#: Counts unframed (pre-binding) master keys still being read, so the fallback below has a
#: measurable end. Counted only on SUCCESS — "un-migrated keys really out there", not failures.
legacy_unbound_master_keys: int = 0


def _frame_master_key(principal_id: str, dek: bytes) -> bytes:
    pid = principal_id.encode("utf-8")
    if len(pid) > 0xFFFF:
        raise ValueError("principal id too long to frame")
    return _MK_MAGIC + len(pid).to_bytes(2, "big") + pid + dek


def _unframe_master_key(principal_id: str, raw: bytes) -> bytes:
    """Return the DEK, or raise if the payload names a different principal.

    An unframed payload is a key written before the binding existed. Those are returned unchanged
    and counted — breaking every existing install to close a database-write-access attack would be
    the wrong trade, and re-wrapping happens on the next `put`.
    """
    global legacy_unbound_master_keys
    if not raw.startswith(_MK_MAGIC):
        legacy_unbound_master_keys += 1
        return raw
    pid_len = int.from_bytes(raw[4:6], "big")
    bound_to = raw[6:6 + pid_len].decode("utf-8", "replace")
    if bound_to != principal_id:
        raise MasterKeyUnavailable(
            f"the wrapped master key stored for {principal_id!r} is bound to {bound_to!r} — "
            f"refusing to unwrap a key that was minted for a different principal"
        )
    return raw[6 + pid_len:]


#: The content type of a ``master-key:<principal>`` row that holds one Shamir share of the key
#: rather than the whole key (`threshold_custody.ThresholdMasterKeyStore`). Defined here, beside
#: the whole-key type, because `LatticeMasterKeyStore` must recognise it to refuse it.
SHARE_CONTENT_TYPE = "application/vnd.agience.master-key-share+json"


class LatticeMasterKeyStore:
    """The durable master key store over the standalone lattice — the production backend.

    Envelope contract: only wrapped DEKs touch storage — KEK custody stays with the KeyProvider
    (local file | KMS | Vault) — persisted as a typed plane in the one store, ids namespaced so
    a principal id can never collide with an artifact id.
    Refusing to serve is recoverable; overwriting the only copy of the key is not.

    A row holding a share of a split key (:data:`SHARE_CONTENT_TYPE`) is refused, not read as
    absent: absent would let the oracle mint a fresh key over the share, and the key it is a share
    of would be gone wherever the other shares are. `mantle.system.split_master_keys --combine`
    turns split keys back into this store's form."""

    CONTENT_TYPE = "application/vnd.agience.master-key+json"

    def __init__(self, key_provider: "KeyProvider", db_factory: Callable[[], object]) -> None:
        self._kek = key_provider
        self._db_factory = db_factory
        #: Wrapped tokens this store's KEK could not unwrap, by principal: the same token under the
        #: same KEK fails the same way, so a bulk pass over rows keyed to one principal pays for
        #: that failure once, not once per row. A rewrapped key is a new token and is tried again.
        self._unwrap_failed: dict[str, tuple[str, str]] = {}

    @staticmethod
    def _id(principal_id: str) -> str:
        return "master-key:" + principal_id

    def get(self, principal_id: str) -> bytes | None:
        try:
            doc = self._db_factory().artifacts.get_artifact(self._id(principal_id))
        except Exception as exc:
            logger.error("Master key read failed for %s: %s", principal_id, exc)
            raise MasterKeyUnavailable(
                f"could not read the master key for {principal_id!r}; refusing to continue, "
                f"because generating a replacement would overwrite it: {exc}"
            ) from exc
        if doc is not None and doc.get("content_type") == SHARE_CONTENT_TYPE:
            raise MasterKeyUnavailable(
                f"the master key for {principal_id!r} is held as threshold shares; select "
                f"MANTLE_MASTER_KEY_CUSTODY=threshold, or combine it back with "
                f"`python -m mantle.system.split_master_keys --combine`. Refusing to mint over it.")
        if doc is not None and doc.get("content_type") != self.CONTENT_TYPE:
            doc = None                       # id-scoping: never read a non-key doc as a key
        token = (doc or {}).get("token")
        if not token:
            return None                      # genuinely absent — first use, safe to generate
        failed = self._unwrap_failed.get(principal_id)
        if failed is not None and failed[0] == token:
            raise MasterKeyUnavailable(failed[1])
        try:
            return _unframe_master_key(principal_id, self._kek.unwrap(token))
        except MasterKeyUnavailable:
            raise                            # already precise: the key names another principal
        except Exception as exc:
            logger.error("Failed to unwrap master key for %s: %s", principal_id, exc)
            why = (f"a wrapped master key EXISTS for {principal_id!r} but could not be unwrapped "
                   f"(wrong KEK / rotated provider?); refusing to overwrite it with a new key: {exc}")
            self._unwrap_failed[principal_id] = (token, why)
            raise MasterKeyUnavailable(why) from exc

    def put(self, principal_id: str, master_key: bytes) -> None:
        token = self._kek.wrap(_frame_master_key(principal_id, master_key))
        self._db_factory().artifacts.put_artifact({
            "id": self._id(principal_id),
            "content_type": self.CONTENT_TYPE,
            "token": token,
        })


# ---------------------------------------------------------------------------
# Authorization — key issuance is coupled to the grant check
# ---------------------------------------------------------------------------
#
# Canonical plan §5.3 ("Now (single node)"): key/anchor-position issuance is coupled
# to the grant check so the trust boundary matches the target. Every key-issuing call
# is verified inside issuance, where no call site can route around it — access is a
# property of key custody, not a permission check somewhere up the call stack.
#
# The property rests on two legs, and it holds only while both stand:
#
#   1. Who is asking is authenticated, not asserted — `requester_id` must equal the
#      acting principal resolved at the request boundary (`services.acting_principal`).
#   2. Whether they may is decided by the grant ledger, inside issuance, on every
#      arm and every call, cached or not.
#
# Leg 1 is load-bearing: if `requester_id` ever comes from data rather than from the
# caller — a document field, a collection's lineage root, a queue payload — the check
# silently becomes an identity comparison again, whatever leg 2 does.


#: Actions that may bring a principal's master key into existence. Drawn from
#: CRUDEASIO (see ``entities.grant``); everything else — notably ``read`` — may only
#: use a key that already exists.
#:
#: An allow-list, not a deny-list: an action nobody thought about must fail to create
#: rather than silently qualify. A new verb that genuinely needs to mint has to be
#: added here deliberately.
_WRITE_ACTIONS = frozenset({"create", "update", "delete", "add", "share", "invoke", "admin"})


class GrantDenied(KeyCustodyDenied):
    """The requester holds no grant reaching the requested context — no key is issued.

    Deliberately an exception rather than a ``None`` return: a caller that gets no
    key must fail, not silently continue with a degraded/absent key and report
    "no results". This is the same lesson as :class:`MasterKeyUnavailable`.
    """


class KeyPurpose(str, enum.Enum):
    """Why a key is being requested. Narrows the check — it can never skip one.

    ``requester_id`` is bound to the authenticated acting principal
    (:mod:`services.acting_principal`), so a caller cannot name a requester it is
    not, and both arms run the grant verifier. ``SELF`` is therefore strictly
    narrower than ``GRANT``, never wider — selecting it can only add a constraint.
    """

    #: The requester is a third party and must hold a grant reaching the context.
    #: Verified against the grant ledger via the light cone. This is the query path.
    GRANT = "grant"

    #: The requester additionally asserts it is the context principal. Verified by
    #: identity equality against the authenticated caller, *and* by the same grant
    #: check ``GRANT`` runs.
    #:
    SELF = "self"


@dataclass(frozen=True)
class KeyRequest:
    """Who is asking for a key, and under what authority.

    Required — there is no default and no "anonymous" construction. An optional
    requester would let a call site that simply didn't pass one silently go
    unauthenticated, and nobody would notice; a required argument makes an
    unauthenticated key request a ``TypeError`` at the call site instead.
    """

    requester_id: str
    purpose: KeyPurpose
    requester_type: str = "user"
    action: str = "read"
    #: The `created_by` of the document whose key is being minted — set only by the encrypt path.
    #:
    #: The creator holds the key of the thing it is creating. A self-rooted (top-level) artifact
    #: keys to its own id, and at the instant it is written no grant can yet reach that id — the id
    #: was minted microseconds earlier. Rooting such artifacts at `created_by` instead would let the
    #: first write succeed while leaving the artifact permanently unshareable: a grantee's grant
    #: resolves to `(artifact_id, artifact_id)` while the key asks about the creator, so
    #: `/grants/my-access` would say allowed while the read still 404'd.
    #:
    #: Honoured on the minting path only. On a read this would let anyone who can name themselves
    #: as the creator obtain a key; `may_create` is what confines it to the moment of creation.
    creator_id: Optional[str] = None
    #: May this request bring a key into being that does not exist yet?
    #:
    #: Separate from `action`, because they answer different questions. `action` says which right
    #: the requester must hold; this says whether the call is entitled to mint. They coincide for
    #: every write, but the encrypt path demands `read` — holding a content key is the ability to
    #: read it, and demanding `update` would reject a legitimate *create* — so it needs `may_create`
    #: to be able to create the very key it is about to encrypt with.
    #:
    #: Defaults to False so the read protection below is what a caller gets by not thinking about
    #: it — the same allow-list reasoning `_WRITE_ACTIONS` states.
    may_create: bool = False
    #: The artifact whose content this key opens, on a read. Keys are derived per owner and checked
    #: per collection, so a grant on one card, short of its collection, passed `check_access` and
    #: was refused the key: the card answered 404 to the person it was shared with. Named, a grant
    #: reaching the artifact is enough for the key that opens it, by the same upward walk
    #: `check_access` makes. The key stays in Mantle, which decrypts this artifact for this request.
    artifact_id: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.requester_id:
            raise ValueError("KeyRequest.requester_id is required")
        if not isinstance(self.purpose, KeyPurpose):
            raise ValueError("KeyRequest.purpose must be a KeyPurpose")


class GrantVerifier(Protocol):
    """Decides whether ``requester_id`` may obtain keys for a context.

    Kept a protocol so the single-node in-process verifier can later be replaced by
    the distributed one (signed hash-chained ledger, independently checked by each
    Shamir peer) without touching the oracle.
    """

    def authorized(
        self,
        *,
        requester_id: str,
        requester_type: str,
        principal_id: str,
        collection_id: Optional[str],
        action: str,
    ) -> bool:
        """True iff the requester holds a grant reaching ``(principal_id, collection_id)``."""


def _seconds_until(expires_at: Optional[str], now: datetime) -> Optional[float]:
    """Seconds from *now* until an ISO-8601 ``expires_at``, or ``None`` if there isn't one.

    Tolerates a trailing ``Z`` and a naive timestamp (read as UTC, which is what every
    writer in this codebase produces). An unparseable value returns ``0.0`` — a grant
    whose expiry cannot be read must not be memoized on the strength of it.
    """
    if not expires_at:
        return None
    raw = str(expires_at).strip()
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return (parsed - now).total_seconds()


#: The grants read inside one `one_read()` scope, keyed by (verifier, requester, type).
_ONE_READ: ContextVar[Optional[dict]] = ContextVar("mantle_one_read_grants", default=None)


@contextmanager
def one_read():
    """Read each requester's grants once for the length of one request.

    A page of N encrypted artifacts asks the oracle for 2N keys, and each ask re-reads the
    requester's grants when the TTL memo is off (`ttl_s <= 0`) or was just cleared by a write.
    Inside this scope the first read is held and the rest reuse it. The scope ends with the
    request, so a revocation takes effect on the next request whatever the TTL; `invalidate`
    clears the scope too. Nested scopes share the outer one."""
    if _ONE_READ.get() is not None:
        yield
        return
    token = _ONE_READ.set({})
    try:
        yield
    finally:
        _ONE_READ.reset(token)


class LightConeGrantVerifier:
    """Grant verification via the existing :class:`LightConeResolver`.

    Deliberately does NOT reimplement grant resolution. It calls
    ``resolve_authorized_contexts`` — the exact function the query path already
    uses to decide which contexts a principal may search — so the key the oracle
    issues and the contexts the search may touch are decided by one piece of code.
    Two implementations would be two chances to disagree, and the disagreement
    would be silent.
    ``requester_type`` reaches the lookup.

    Results are memoized per ``(requester, type, action)`` for ``ttl_s`` seconds.
    Without it a single query re-walks the whole light cone once per cell. The TTL
    is short and bounds post-revocation validity in the same way the target
    design's signed key TTL will; it is a cache of an authorization decision, so it
    is deliberately much shorter-lived than the master-key cache.

    Two properties of the memo are load-bearing and neither is optional:

    * ``ttl_s <= 0`` means **no memo at all** — nothing is stored and every call
      re-reads the ledger. That is the honest configuration for a deployment where
      :meth:`invalidate` cannot reach every process holding one (see
      ``wiring._verifier_ttl_s``), not a degenerate case to be rounded up to a
      small positive number.
    * An entry may not outlive the grants it was derived from. The store filters
      expired grants at read; the memo would not, so its deadline is clamped to the
      earliest ``expires_at`` among the requester's grants (:meth:`_memo_ttl`).
      Expiry is revocation that arrives on a clock, and a cache that ignores it is
      stale in the direction that grants access.

    ``clock`` is the monotonic time source, injectable so a test can advance a TTL
    without sleeping through it — the production arithmetic still runs for real.
    """

    def __init__(self, db, *, resolver=None, ttl_s: float = 30.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._db = db
        self._resolver = resolver
        self._ttl_s = float(ttl_s)
        self._clock = clock
        self._lock = threading.RLock()
        self._cache: dict[tuple[str, str, str], tuple[float, frozenset]] = {}

    def _contexts(self, requester_id: str, requester_type: str, action: str) -> frozenset:
        ck = (requester_id, requester_type, action)
        now = self._clock()
        if self._ttl_s > 0:
            with self._lock:
                hit = self._cache.get(ck)
                if hit is not None and hit[0] > now:
                    return hit[1]

        from .lightcone import LightConeResolver, resolve_authorized_contexts

        resolver = self._resolver or LightConeResolver(self._db)
        pairs = frozenset(
            resolve_authorized_contexts(
                self._db, requester_id, lightcone=resolver, action=action,
                principal_type=requester_type,
            )
        )
        ttl = self._memo_ttl(resolver, requester_id, requester_type)
        if ttl > 0:
            with self._lock:
                self._cache[ck] = (now + ttl, pairs)
        return pairs

    def _memo_ttl(self, resolver, requester_id: str, requester_type: str) -> float:
        """How long this entry may be held: ``ttl_s``, capped by the next grant expiry.

        The cap is what stops an entry warmed one second before a grant's ``expires_at``
        from answering with reach the ledger has already withdrawn. It reads the
        requester's SEED grants — the same set step 1 of the light cone starts from, for
        the same principal kind, via the resolver that just ran — rather than restating
        the "which grants does this principal hold" rule, which for a grant key means
        walking a bundle and would be a second copy free to disagree with the first.

        Costs one grant lookup, on the memo MISS only, on a path that has just walked the
        whole light cone. Grants without an ``expires_at`` — the common case — cap
        nothing, so the common case pays only that lookup.

        Falls back to the full TTL when the seed set cannot be read: the TTL is still a
        bound, and shortening it on a failed read would turn a store hiccup into an
        un-memoized authorization hot path.
        """
        ttl = self._ttl_s
        if ttl <= 0:
            return ttl

        # A resolver that does not expose its seed grants is a test double or a future
        # implementation; the plain TTL still bounds it.
        seed_grants = getattr(resolver, "_grants_for", None)
        if seed_grants is None:
            return ttl
        try:
            now = datetime.now(timezone.utc)
            for grant in seed_grants(requester_id, requester_type) or ():
                remaining = _seconds_until(getattr(grant, "expires_at", None), now)
                if remaining is not None and remaining < ttl:
                    ttl = max(remaining, 0.0)
        except Exception:  # noqa: BLE001 — store reads can raise broadly
            logger.debug("grant-expiry clamp: seed grant read failed", exc_info=True)
            return self._ttl_s
        return ttl

    def has_grants(self, resource_id: str) -> bool:
        """Does any grant (any kind, any state) name `resource_id`?"""
        try:
            from mantle.db import lattice_api as _la
            return bool(_la._grant_docs_by(self._db, "resource_id", str(resource_id)))
        except Exception:  # noqa: BLE001 — cannot tell: say yes, the safe answer
            return True

    def authorized(
        self,
        *,
        requester_id: str,
        requester_type: str,
        principal_id: str,
        collection_id: Optional[str],
        action: str,
        artifact_id: Optional[str] = None,
    ) -> bool:
        # BASE CASE: a principal has custody of its own key. The light cone below resolves pairs
        # whose principal is a collection's origin root — and a user's first collections are
        # themselves self-rooted, so no pair ever carries the user as principal. Without this base
        # case, a principal could never obtain the key that encrypts its own content: a brand-new
        # principal could not write a first top-level artifact on any store, because the check would
        # be asking someone to be granted access to themselves.
        #
        # This is not a bypass. `_authorize` has already bound `requester_id` to the authenticated
        # acting principal and rejects any request naming someone else ("a caller may only request
        # keys as itself"), so reaching this line means the caller IS `principal_id`. It therefore
        # widens nothing: it cannot yield another principal's key. What it removes is a
        # circularity, not a check.
        #
        # Checked before the collection scope, and the position is what makes it reachable. Below
        # `if collection_id: return (principal, collection) in pairs` it is unreachable the moment a
        # caller names a scope, and the C10 repair names one on
        # every content write (`content_service.put_bytes_encrypted` now passes `collection_id`).
        # The effect was exactly the failure the paragraph above predicts: a first
        # `create_artifact` on a virgin store answered `ContentEncryptionError: content encryption
        # unavailable`, reproduced 2026-08-17 by following the README quickstart on a clean install.
        #
        # C10 is right and stays. It bound the AAD to the scope, which decides which BLOB opens —
        # a different question from whose key this is. The scope still narrows every request for
        # SOMEONE ELSE'S key, which is what C10's finding was about ("reach any one collection under
        # an owner, get the key to all of them"). A master key is per-principal by construction, so
        # on your OWN key there is nothing for a collection to narrow: refusing it there denies a
        # caller a key they already hold, and denies it in a way no grant can repair.
        if requester_id == principal_id:
            return True

        # ── one collection, walked rather than enumerated ────────────────────────────────────
        # The question is "may this requester reach THIS collection", and answering it does not
        # require the requester's whole light cone. Enumerating means materialising every
        # descendant of every grant — `list_origin_descendants` holds them all in a set — and that
        # does not survive a corpus: `stage.0.lexicon` has 1,841,335 members, so `edges_of` raises
        # `EdgesTruncated` at its cap and the cone cannot be computed at all. One large grant then
        # denied keys for every OTHER collection the requester held, because the failure was in
        # computing the answer rather than in the answer.
        #
        # `origin_chain` walks the other way: the collection, its root, then each origin ancestor,
        # stopping at the first edge whose propagate mask does not carry the action. It is the same
        # traversal `check_access` performs for an artifact and the same attenuation
        # `list_origin_descendants` applies going down, in one implementation — which is the point.
        # Two readers of one question is how they came to disagree at scale.
        #
        # It is not wider than the cone. A collection is authorized here only when the requester
        # holds a grant on it or on an ancestor that still conducts the action, which is exactly
        # what descending from those grants would have reached.
        if collection_id:
            if self._reaches(requester_id, requester_type, collection_id, action):
                return True
            # A grant on the artifact alone (`KeyRequest.artifact_id`): its chain runs through the
            # collection, so this reaches no further than `check_access` on the artifact does.
            return bool(artifact_id) and self._reaches(requester_id, requester_type, artifact_id, action)

        # Principal-scoped key (e.g. the SSE key, which spans a principal's whole corpus):
        # authorized iff the requester reaches at least one collection under that principal.
        # Scoping below the principal is not possible for a key derived per-principal by
        # construction.
        #
        # Enumerating answered this by building every `(cell_principal, collection)` pair the
        # requester reaches and asking whether any names this principal — and that is the same
        # materialisation that raises on a 1.8-million-member collection. The SSE key IS
        # principal-scoped, so an index write took exactly this branch: the collection case could
        # be fixed and indexing would still fail.
        #
        # It has an exact answer that enumerates nothing. A cell principal is a collection's ORIGIN
        # ROOT, and `principal.resolve_cell_principal` states the property this turns on: it is
        # "stable and single-valued for the collection's whole sub-tree". So every collection
        # reachable THROUGH a granted resource shares that resource's root, and
        #
        #     any(p == principal_id for p, _ in pairs)   ==   any(root_of(r) == principal_id
        #                                                        for r in granted resources)
        #
        # which is `O(grants x depth)` walks up instead of one walk down over everything below.
        return self._roots_include(requester_id, requester_type, principal_id, action)

    def _roots_include(self, requester_id: str, requester_type: str,
                       principal_id: str, action: str) -> bool:
        """Does any resource this requester holds sit under `principal_id`'s origin root?

        A set membership over :meth:`_granted_roots`, which is where the walking happens and where
        it is memoized. `principal_id` is only ever COMPARED to the result of that walk — it does
        not steer it — which is what makes the walk shareable across every principal asked about.
        """
        return str(principal_id) in self._granted_roots(requester_id, requester_type, action)

    def _granted_roots(self, requester_id: str, requester_type: str, action: str) -> frozenset:
        """The origin roots of every resource this requester may `action`, memoized.

        The memo is why this is a method rather than a walk inside `_roots_include`. Measured on
        71/home: walking `_root_of(resource)` for every granted resource on every call, where the
        holder has 7,268 of the store's 7,388 grants and the SSE narrowing path asks the question
        once per principal whose index it might open — 51 principals in that index — ran 103,111 SQL
        statements to return zero hits, of which the walk was 11.51s of a 13.93s `cProfile`, via
        61,698 `_root_of` and 95,761 `get_origin_parent` calls.

        `_grants` is memoized and the walk over its results is memoized here: the roots are a fact
        about the requester's grants, so the 51 questions share one answer instead of each paying
        for it.

        `tests/test_granted_roots_is_memoized.py` counts the walks, rather than trusting this
        paragraph that the memo is reached.

        The memo shares `_grants`'s own cache, key shape, lock, clock and `_memo_ttl` — the TTL
        capped by the requester's earliest grant expiry — so how long a revoked grant keeps working
        is a property of the grant cache rather than of this method. `invalidate` clears it for
        free: it is the same dict, and this key carries `requester_id` first, which is what
        `invalidate(requester_id)` filters on. A cache of its own, with a lifetime of its own, would
        change post-revocation validity, which is a policy change wearing a refactor's clothes.

        `ttl_s <= 0` means no memo: the walk runs per call.
        """
        from mantle.entities.grant import mask_of

        # ── the memo is optional, and `ttl_s <= 0` says so ──────────────────────────────────────
        # `_roots_include` used to need only `_grants` and `_root_of`, and tests build a verifier
        # with `LightConeGrantVerifier.__new__` and stub exactly those two seams — see
        # `test_a_virgin_store_takes_its_first_write.py`. Such an object has no `_cache`, `_clock`,
        # `_lock` or `_ttl_s` at all, and reading one unguarded turned a seam-level test into an
        # AttributeError. Absent infrastructure is read as `ttl_s = 0`, which this class ALREADY
        # defines as "no memo at all — nothing is stored and every call recomputes". So the fallback
        # is the documented configuration rather than a new branch invented to keep a test quiet.
        ttl_s = getattr(self, "_ttl_s", 0.0)
        ck = (requester_id, requester_type, "\x00roots:" + str(action))
        now = self._clock() if ttl_s > 0 else 0.0
        if ttl_s > 0:
            with self._lock:
                hit = self._cache.get(ck)
                if hit is not None and hit[0] > now:
                    return hit[1]

        allow, deny = [], set()
        for g in self._grants(requester_id, requester_type):
            rid = getattr(g, "resource_id", None)
            if not rid:
                continue
            m = mask_of(g)
            if m.is_deny and m.carries(action):
                deny.add(str(rid))
            elif m.allows(action):
                allow.append(str(rid))

        roots = set()
        for resource in allow:
            if resource in deny:
                continue
            try:
                roots.add(str(self._root_of(resource)))
            except Exception:  # noqa: BLE001 — an unreadable chain under-reaches, fail closed
                continue
        result = frozenset(roots)

        # The TTL is computed the way `_grants` computes it, from the same resolver, so the two
        # entries expire together rather than drifting apart.
        if ttl_s > 0:
            from .lightcone import LightConeResolver
            resolver = self._resolver or LightConeResolver(self._db)
            ttl = self._memo_ttl(resolver, requester_id, requester_type)
            if ttl > 0:
                with self._lock:
                    self._cache[ck] = (now + ttl, result)
        return result

    def _root_of(self, artifact_id: str) -> str:
        """The top of an artifact's origin chain — its cell principal. A seam, for the same reason
        `_chain` is one: a test describes a containment shape without reaching into the store."""
        from mantle.db.backend import get_origin_root

        return str(get_origin_root(self._db, artifact_id))

    def _reaches(self, requester_id: str, requester_type: str,
                 collection_id: str, action: str) -> bool:
        """Does a grant this requester holds sit on `collection_id`, or above it and still conduct?

        Deny is checked at every level before allow, matching `check_access`: a deny nearer the
        artifact refuses, and nothing further up re-allows it.

        The grant set comes from `_grants` below, which is memoized on the same key and TTL the
        pair cache used — so revocation is bounded exactly as it was, and `invalidate` still clears
        it.
        """
        allow, deny = self._split(requester_id, requester_type, action)
        if not allow:
            return False

        try:
            for resource in self._chain(str(collection_id), action, cut=deny.__contains__):
                if resource in deny:
                    if resource == str(collection_id):
                        return False
                    continue                  # a deny above cuts the paths through it only
                if resource in allow:
                    return True
        except Exception:  # noqa: BLE001 — a malformed or unreadable chain authorizes nothing,
            return False   # which is the fail-closed direction
        return False

    def _split(self, requester_id: str, requester_type: str, action: str):
        """`(allow, deny)`: the resources the requester's grants allow and deny for `action`, from
        `_grants`. Inside a `one_read()` scope it is worked out once per action."""
        from mantle.entities.grant import mask_of

        scope = _ONE_READ.get()
        sk = (id(self), requester_id, requester_type, action)
        if scope is not None and sk in scope:
            return scope[sk]
        allow, deny = set(), set()
        for g in self._grants(requester_id, requester_type):
            rid = getattr(g, "resource_id", None)
            if not rid:
                continue
            m = mask_of(g)
            if m.is_deny and m.carries(action):
                deny.add(str(rid))
            elif m.allows(action):
                allow.add(str(rid))
        split = (frozenset(allow), frozenset(deny))
        if scope is not None:
            scope[sk] = split
        return split

    def reaches_each(self, requester_id: str, requester_type: str, collection_id: str,
                     actions) -> dict:
        """`_reaches` for several actions at once: `{action: bool}`, each decided exactly as
        `_reaches` decides it.

        The grants are read per node of the light cone, not per requester: the cost is the nodes
        the walk visits, not every grant the requester holds. A writer who has made a thousand
        artifacts holds a thousand owner grants, and reading them all on each create made a
        create's cost grow with the writer's history (B-768). Each node's grants are read once
        for all the actions asked.
        """
        from mantle.entities.grant import mask_of

        held = {}

        def on(rid):
            if rid not in held:
                held[rid] = [mask_of(g) for g in self._grants_on(requester_id, requester_type, rid)]
            return held[rid]

        target = str(collection_id)
        out = {}
        for action in actions:
            def denies(rid, action=action):
                return any(m.is_deny and m.carries(action) for m in on(rid))

            def allows(rid, action=action):
                return any(not (m.is_deny and m.carries(action)) and m.allows(action)
                           for m in on(rid))

            out[action] = False
            try:
                for resource in self._chain(target, action, cut=denies):
                    if denies(resource):
                        if resource == target:
                            break
                        continue              # a deny above cuts the paths through it only
                    if allows(resource):
                        out[action] = True
                        break
            except Exception:  # noqa: BLE001 — a malformed or unreadable chain authorizes nothing
                out[action] = False
        return out

    def _grants_on(self, requester_id: str, requester_type: str, resource_id: str):
        """The requester's grants on one resource.

        A pair seek on the ledger when nothing is memoized: a user, service or agent holds its
        grants under its own id. A grant key's grants come from its bundle, and a verifier that
        memoizes (`ttl_s > 0`) or was handed a resolver reads its memoized set, so revocation is
        bounded as `_grants` bounds it.
        """
        if self._ttl_s > 0 or self._resolver is not None or requester_type == "grant_key":
            return [g for g in self._grants(requester_id, requester_type)
                    if str(getattr(g, "resource_id", None) or "") == resource_id]
        from mantle.db.backend import get_active_grants_for_principal_resource
        from .lightcone import ledger_grantee_type

        kind = ledger_grantee_type(requester_type)
        return [g for g in get_active_grants_for_principal_resource(self._db, requester_id, resource_id)
                if getattr(g, "grantee_type", None) == kind]

    def _denied(self, requester_id: str, requester_type: str, collection_id: str,
                action: str) -> bool:
        """Does a live deny this requester holds sit on `collection_id` or anywhere up its creation
        chain, whatever each edge on the way conducts (review 17, M2: Origin's `Reach.denies`)? A
        malformed chain counts as denied (fail closed)."""
        deny = self._split(requester_id, requester_type, action)[1]
        if not deny:
            return False
        try:
            return any(r in deny for r in self._creation_chain(str(collection_id)))
        except Exception:  # noqa: BLE001
            return True

    def _creation_chain(self, node_id: str):
        """`node_id`, its root, and every node up its creation edges to the top, whatever each
        edge conducts: where a deny holds against it."""
        from mantle.db import lattice_api as la

        seen = set()
        first = str(node_id)
        yield first
        seen.add(first)
        doc = self._db.artifacts.get_artifact(first) if hasattr(self._db, "artifacts") else None
        cur = str((doc or {}).get("root_id") or first)
        if cur not in seen:
            yield cur
            seen.add(cur)
        while True:
            if len(seen) > la.ORIGIN_WALK_CEILING:
                raise RuntimeError(f"the creation chain from {node_id!r} does not end")
            parent = la.get_origin_parent(self._db, cur)
            if not parent or not parent[0] or str(parent[0]) in seen:
                return
            cur = str(parent[0])
            seen.add(cur)
            yield cur

    def _chain(self, collection_id: str, action: str, cut=None):
        """Where a grant could sit to reach `collection_id` under `action`, nearest first.

        One method for one external dependency, so a test can describe a containment shape without
        reaching past this object into the store. Production reads `lattice_api.light_cone`, the
        same walk `check_access` performs for an artifact: every `contains` edge by its mask,
        each path cut at a node `cut` is true of (BUG-074).
        """
        from mantle.db.backend import light_cone

        return light_cone(self._db, collection_id, action, cut=cut)

    def _grants(self, requester_id: str, requester_type: str):
        """The requester's grants, memoized on `(requester, type)` for the same TTL the resolved
        pairs used.

        The memo exists because the enumerating path re-walked the whole light cone once per cell.
        A walk does not need it for speed — it is a handful of edges — but it is kept because the
        TTL is what BOUNDS POST-REVOCATION VALIDITY, and dropping it would silently change when a
        revoked grant stops working. That is a policy change, not a refactor, so the memo stays and
        `invalidate` still clears it.
        """
        ck = (requester_id, requester_type, "\x00grants")
        scope = _ONE_READ.get()
        sk = (id(self), requester_id, requester_type)
        if scope is not None and sk in scope:
            return scope[sk]
        now = self._clock()
        if self._ttl_s > 0:
            with self._lock:
                hit = self._cache.get(ck)
                if hit is not None and hit[0] > now:
                    if scope is not None:
                        scope[sk] = hit[1]
                    return hit[1]

        from .lightcone import LightConeResolver

        resolver = self._resolver or LightConeResolver(self._db)
        grants = tuple(resolver._grants_for(requester_id, requester_type) or ())
        if scope is not None:
            scope[sk] = grants
        ttl = self._memo_ttl(resolver, requester_id, requester_type)
        if ttl > 0:
            with self._lock:
                self._cache[ck] = (now + ttl, grants)
        return grants

    def invalidate(self, requester_id: Optional[str] = None) -> None:
        """Drop memoized authorization decisions (grant change / revocation).

        Clears THIS verifier's memo, which is this process's. A deployment with more
        than one worker holds one memo per worker and this call reaches exactly one of
        them; ``wiring._verifier_ttl_s`` is where that fact is accounted for. The grants an
        open `one_read()` scope holds are dropped as well.
        """
        scope = _ONE_READ.get()
        if scope is not None:
            for k in [k for k in scope if k[0] == id(self) and requester_id in (None, k[1])]:
                scope.pop(k, None)
        with self._lock:
            if requester_id is None:
                self._cache.clear()
            else:
                for k in [k for k in self._cache if k[0] == requester_id]:
                    self._cache.pop(k, None)


# ---------------------------------------------------------------------------
# OracleService
# ---------------------------------------------------------------------------

#: A collection key's id in the key store and at Origin: `ck:<collection id>`.
from prism.trust.ledger import COLLECTION_KEY_PREFIX  # noqa: E402  (shared, review 17)


def _owner_bound(principal_id: str, collection_id: str) -> str:
    """The derivation label binding a collection's cell keys to its owner, length-prefixed so
    the two cannot be re-partitioned."""
    return f"{len(principal_id.encode('utf-8'))}:{principal_id}:{collection_id}"


def collection_key_id(collection_id: str) -> str:
    return COLLECTION_KEY_PREFIX + str(collection_id)


#: The longest a combined key is held in the process cache before the store (under threshold
#: custody, Origin) is asked again. Revocation reaches a warm key within this time, so it is the
#: canon's verdict memo TTL (architecture §51: thirty seconds bounds post-revocation validity):
#: a cache of key material is key-equivalent and holds no longer than the verdict that gates it.
MASTER_KEY_CACHE_TTL_MAX = 30.0

#: Operator setting for the cache lifetime, in seconds, clamped to `[0, MASTER_KEY_CACHE_TTL_MAX]`.
MASTER_KEY_CACHE_TTL_SETTING = "MANTLE_MASTER_KEY_CACHE_TTL"


def master_key_cache_ttl() -> float:
    raw = (os.getenv(MASTER_KEY_CACHE_TTL_SETTING) or "").strip()
    try:
        ttl = float(raw) if raw else MASTER_KEY_CACHE_TTL_MAX
    except ValueError:
        raise ValueError(f"{MASTER_KEY_CACHE_TTL_SETTING} must be a number of seconds, "
                         f"got {raw!r}") from None
    return max(0.0, min(ttl, MASTER_KEY_CACHE_TTL_MAX))


class OracleService:
    """Single-node, in-process key custodian. MVP implementation.

    Every key-issuing method takes a required :class:`KeyRequest` and verifies it
    before any key material is read, derived or returned. See the module's
    "Authorization" section for why the check lives here and not at the call site.
    """

    def __init__(
        self,
        store: MasterKeyStore,
        *,
        grant_verifier: Optional[GrantVerifier] = None,
        cache_ttl_s: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._store = store
        self._verifier = grant_verifier
        self._lock = threading.RLock()
        # Unwrapped master keys, each held for at most `cache_ttl_s` seconds
        # (`MASTER_KEY_CACHE_TTL_MAX` at most) and then read from the store again: under threshold
        # custody that read asks Origin, which applies its replica's grants at that moment, so a
        # revoked grant stops opening a warm key within the TTL. `principal -> (deadline, key)`.
        ttl = master_key_cache_ttl() if cache_ttl_s is None else float(cache_ttl_s)
        self._cache_ttl = max(0.0, min(ttl, MASTER_KEY_CACHE_TTL_MAX))
        self._clock = clock
        self._cache: dict[str, tuple[float, bytes]] = {}

    def _cached(self, principal_id: str) -> Optional[bytes]:
        hit = self._cache.get(principal_id)
        if hit is None:
            return None
        if hit[0] <= self._clock():
            self._cache.pop(principal_id, None)
            return None
        return hit[1]

    def forget_cache(self) -> None:
        """Drop every cached key: the next use asks the store, and its requester's verdict, again
        (a person's sign-in bound moved, review 12, M7)."""
        self._cache.clear()

    def _remember(self, principal_id: str, key: bytes) -> None:
        if self._cache_ttl > 0:
            self._cache[principal_id] = (self._clock() + self._cache_ttl, key)

    # ------------------------------------------------------------------
    # Authorization
    # ------------------------------------------------------------------

    def _no_grant_yet(self, collection_id: str) -> bool:
        """No grant of any kind names `collection_id` yet. A verifier that cannot say answers
        no, so the create base case then does not apply (fail closed)."""
        check = getattr(self._verifier, "has_grants", None)
        if check is None:
            return False
        try:
            return not check(collection_id)
        except Exception:  # noqa: BLE001 — cannot tell: no base case
            return False

    # ------------------------------------------------------------------
    # The Add seal: the public half a writer holding Add (and not Read) seals to
    # ------------------------------------------------------------------
    #
    # Not an authority object (John, 2026-11-03: "It's not a drop key. It's a grant with Add
    # rights and nothing else."). What lets a sender write without reading is their Add grant at
    # Origin. The public half they seal to is this store's own key material: derived from the
    # collection key when a reader opens the collection, cached here, and re-checked on every
    # Read open. Origin never stores, co-signs or serves it. The content type and the row id keep
    # their old crypto name, which the stored rows carry.

    ADD_SEAL_CONTENT_TYPE = "application/vnd.agience.add-seal+json"
    #: The row an earlier Mantle wrote: never trusted (it carries no binding), dropped when a
    #: reader's open writes the bound one.
    _LEGACY_SEAL_ROW = "drop-key:"

    def _drop_db(self):
        factory = getattr(self._store, "_db_factory", None)
        return factory() if factory is not None else None

    @staticmethod
    def _seal_mac(collection_key: bytes, collection_id: str, public: bytes) -> str:
        """The Add seal's binding (review 17, M1): a MAC over the collection and its public half,
        under a key derived from the collection key, so a row only a holder of that key could
        have written."""
        import base64 as _b64
        import hashlib as _hashlib
        import hmac as _hmac

        k = _hmac.new(collection_key, b"mantle-add-seal-mac-v1", _hashlib.sha256).digest()
        tag = _hmac.new(k, b"add-seal\0" + str(collection_id).encode("utf-8") + b"\0" + public,
                        _hashlib.sha256).digest()
        return _b64.b64encode(tag).decode("ascii")

    def _seal_row(self, collection_id: str) -> Optional[dict]:
        db = self._drop_db()
        if db is None:
            return None
        doc = db.artifacts.get_artifact(f"add-seal:{collection_id}")
        ctx = (doc or {}).get("context") or {}
        if isinstance(ctx, str):
            import json as _json
            try:
                ctx = _json.loads(ctx)
            except ValueError:
                ctx = {}
        return ctx if isinstance(ctx, dict) and ctx.get("public") else None

    def _key_for_seal(self, collection_id: str) -> Optional[bytes]:
        """The collection key this node holds without anyone's credential: in its key cache after
        a reader's open, or in a store that keeps keys locally. None under threshold custody when
        no reader has opened the collection since this process started."""
        kid = collection_key_id(collection_id)
        ck = self._cached(kid)
        if ck is None and not hasattr(self._store, "verdict"):
            try:
                ck = self._store.get(kid)
            except Exception:  # noqa: BLE001 — none to check against
                ck = None
        return ck

    def add_seal_public(self, collection_id: str) -> Optional[bytes]:
        """The public half an Add-only write seals to, or None: no seal yet, or one this node
        cannot verify as bound to the collection key (review 17). Either way the write is refused
        until a reader opens the collection (John, 2026-11-03)."""
        import base64 as _b64
        import hmac as _hmac

        row = self._seal_row(collection_id)
        if row is None:
            return None
        try:
            public = _b64.b64decode(row["public"])
        except (ValueError, TypeError):
            return None
        ck = self._key_for_seal(collection_id)
        if ck is None:
            # No reader has opened the collection lately (a timer firing hours after its arm): the
            # seal is trusted on Mantle's own signature, made when a reader's open wrote the row
            # (John, 2026-11-12). Writing to the store alone cannot forge one.
            return public if self._seal_signed(collection_id, public, row) else None
        from mantle.services.content_crypto import drop_public_key
        bound = (public == drop_public_key(ck) and _hmac.compare_digest(
            str(row.get("mac") or ""), self._seal_mac(ck, collection_id, public)))
        if not bound:
            logger.error("ALARM: the Add seal of collection %s is not bound to its collection key; "
                         "no write is sealed to it until a reader opens the collection",
                         collection_id)
            return None
        return public

    def verdict(self, principal_id: str, collection_id: Optional[str],
                request: "KeyRequest") -> None:
        """The store's verdict for this requester on this collection's key (or the principal's),
        as a key open asks it: Origin's under threshold custody, memoized 30 s; nothing locally.
        A cached cell is served only after it (review 17, M2)."""
        key_id = collection_key_id(collection_id) if collection_id else principal_id
        self._requester_verdict(key_id, collection_id, request)

    def _requester_verdict(self, key_id: str, collection_id: Optional[str],
                           request: "KeyRequest") -> None:
        """A cached key is shared; a verdict is not. The store says whether this requester may
        have it (under threshold custody Origin decides, memoized at most 30 s per requester)."""
        verdict = getattr(self._store, "verdict", None)
        if verdict is not None:
            verdict(key_id, collection_id=collection_id, artifact_id=request.artifact_id)

    @staticmethod
    def _seal_signed_bytes(collection_id: str, public: bytes) -> bytes:
        return b"add-seal-sig-v1\0" + str(collection_id).encode("utf-8") + b"\0" + public

    def _sign_seal(self, collection_id: str, public: bytes) -> str:
        from mantle.services.peer_signing import sign_bytes
        try:
            return sign_bytes(self._seal_signed_bytes(collection_id, public))
        except Exception:  # noqa: BLE001 — no key here: the seal keeps its MAC binding only
            logger.warning("the Add seal of %s is not signed: Mantle's key is unavailable",
                           collection_id)
            return ""

    def _seal_signed(self, collection_id: str, public: bytes, row: dict) -> bool:
        """Whether the seal row carries Mantle's signature over `public`. A seal verified once is
        not verified again in this process: `_check_drop_key` asks on every collection-key open."""
        from mantle.services.peer_signing import verify_bytes
        sig = row.get("sig")
        if not sig:
            return False
        seen = (str(collection_id), bytes(public), str(sig))
        verified = self.__dict__.setdefault("_verified_seals", set())
        if seen in verified:
            return True
        if not verify_bytes(self._seal_signed_bytes(collection_id, public), sig):
            return False
        verified.add(seen)
        return True

    def _check_drop_key(self, collection_id: str, collection_key: bytes) -> None:
        """On every Read open of a collection key: this store's cached Add seal is the one the key
        derives. Missing, it is cached now; a mismatch is an ALARM and is repaired, since a writer
        would otherwise seal to someone else."""
        import base64 as _b64

        from mantle.services.content_crypto import drop_public_key

        derived = drop_public_key(collection_key)
        mac = self._seal_mac(collection_key, collection_id, derived)
        row = self._seal_row(collection_id) or {}
        if (row.get("public") == _b64.b64encode(derived).decode("ascii") and row.get("mac") == mac
                and self._seal_signed(collection_id, derived, row)):
            return
        if row:
            logger.error("ALARM: the Add seal of collection %s is not the one its key derives, "
                         "bound to it; it is repaired here, and anything sealed to it since cannot "
                         "be opened by the collection's readers", collection_id)
        db = self._drop_db()
        if db is not None:
            db.artifacts.put_artifact({
                "id": f"add-seal:{collection_id}", "state": "live",
                "content_type": self.ADD_SEAL_CONTENT_TYPE,
                "context": {"public": _b64.b64encode(derived).decode("ascii"), "mac": mac,
                            "sig": self._sign_seal(collection_id, derived),
                            "collection_id": collection_id}})
            if db.artifacts.get_artifact(self._LEGACY_SEAL_ROW + collection_id) is not None:
                db.artifacts.delete_artifact(self._LEGACY_SEAL_ROW + collection_id)

    def _authorize(
        self, principal_id: str, collection_id: Optional[str], request: KeyRequest
    ) -> None:
        """Raise :class:`GrantDenied` unless ``request`` may obtain this key.

        Runs before the master-key cache is consulted, before the store is read,
        and before any derivation — so there is no ordering under which key
        material is produced for an unverified requester.
        """
        if not isinstance(request, KeyRequest):
            raise TypeError(
                "a KeyRequest is required to obtain key material; key issuance is "
                "coupled to the grant check and there is no unauthenticated path"
            )

        #
        # This is the load-bearing line: binding `requester_id` to the acting principal means a
        # caller can only ever ask as itself; naming someone else is a denial. Comparing
        # `requester_id == principal_id` on its own would compare two caller-supplied values — an
        # identity dressed as a check — so the comparison only means something once `requester_id`
        # is bound to an authenticated identity here. `require_acting_principal` raises when nothing
        # is in scope, so an unauthenticated path gets no key instead of an unchecked one.
        actor = require_acting_principal()
        if request.requester_id != actor.principal_id:
            raise GrantDenied(
                f"requester_id {request.requester_id!r} is not the authenticated "
                f"acting principal {actor.principal_id!r}; a caller may only request "
                f"keys as itself"
            )

        # SELF narrows; it does not skip. Falls through to the grant check
        # below rather than returning, so this arm is strictly stronger than a plain grant check.
        if request.purpose is KeyPurpose.SELF and request.requester_id != principal_id:
            raise GrantDenied(
                f"self-issuance requires requester == principal, but "
                f"{request.requester_id!r} != {principal_id!r}"
            )

        if self._verifier is None:
            # Fail closed. An oracle with no way to check grants cannot establish
            # that the requester has one, and "we could not check, so we allowed
            # it" is the fail-open shape this guards against.
            raise GrantDenied(
                f"no grant verifier is wired into this oracle; refusing to issue a "
                f"key for principal {principal_id!r} to {request.requester_id!r}"
            )

        # The create base case — the creator of an artifact holds that artifact's key at the
        # moment it creates it. Three conditions, and every one is load-bearing:
        #
        #   · `may_create`         — minting only. A read never takes this branch.
        #   · requester == creator — `requester_id` was bound to the authenticated acting principal
        #                            above ("a caller may only request keys as itself"), and
        #                            `creator_id` comes off the stored doc, never off the request
        #                            body. So this compares two server-side facts.
        #   · principal == collection — confines it to a self-rooted artifact keying to itself. A
        #                            collection's key has principal != collection and cannot be
        #                            obtained this way.
        #
        # It widens nothing that a grant would not: one statement later the creator receives an
        # owner grant on this same artifact; this authorizes the instant between, which is the only
        # instant in which no grant can exist yet.
        # And only while no grant on the collection exists yet: that instant is the whole of the
        # case. Once any grant does, the key goes by Read like every other (architecture §51:
        # no action but Read releases a content key), so a writer who holds Add or Create on an
        # existing collection is never given its key, here or at Origin; they write a drop.
        if (
            request.may_create
            and request.creator_id
            and request.requester_id == request.creator_id
            and collection_id
            and collection_id == principal_id
            and self._no_grant_yet(collection_id)
        ):
            return

        # `artifact_id` only when named, so a verifier that has no artifact-scoped answer is asked
        # exactly the question it was always asked.
        scoped = {"artifact_id": request.artifact_id} if request.artifact_id else {}
        # Key material goes by Read alone (architecture §51, CRUDEASIO): holding any other
        # action, Create, Update, Delete, Evict, Invoke, Add, Share or Admin, releases no key,
        # whatever action the request names. `request.action` still says whether a request may
        # mint (`_WRITE_ACTIONS`); it never widens who is given the key.
        # A deny on the collection, or above it, holds against every path to its key, a member's
        # Read included (review 11, M3): Origin's `may_release` holds the same.
        denied = getattr(self._verifier, "_denied", None)
        if (collection_id and principal_id != request.requester_id and denied is not None
                and denied(request.requester_id, request.requester_type, collection_id, "read")):
            raise GrantDenied(
                f"{request.requester_id!r} is denied 'read' on collection {collection_id!r}, "
                f"which holds against every path to its key")
        if not self._verifier.authorized(
            requester_id=request.requester_id,
            requester_type=request.requester_type,
            principal_id=principal_id,
            collection_id=collection_id,
            action="read",
            **scoped,
        ):
            raise GrantDenied(
                f"{request.requester_id!r} holds no 'read' grant reaching "
                f"principal {principal_id!r} / collection {collection_id!r}"
            )

    def authorize(
        self, principal_id: str, collection_id: Optional[str], request: KeyRequest
    ) -> None:
        """Run the authorization check without deriving or returning key material.

        For callers that hold a plaintext cache and must decide whether to serve it.
        A cache of decrypted data is a key-equivalent: serving from it without a
        check grants exactly what handing over the key would, so it needs the same
        gate — but calling a key-deriving method just to re-authorize would pay for
        an HKDF on every cache hit, and a caller wanting to avoid that cost is
        precisely how a cache ends up being read before the oracle.

        So the check is available on its own. Raises :class:`GrantDenied` /
        :class:`NoActingPrincipal` exactly as the issuing methods do; returns
        ``None`` when authorized.

        See ``engine._load_cell``, whose plaintext cell cache is gated by this.
        """
        self._authorize(principal_id, collection_id, request)

    # ------------------------------------------------------------------
    # Master key lifecycle
    # ------------------------------------------------------------------

    def get_or_create_master_key(
        self,
        principal_id: str,
        request: KeyRequest,
        *,
        collection_id: Optional[str] = None,
    ) -> bytes:
        """Return the principal's master key, generating + persisting on first call.

        ``request`` is required and is verified before any key material is touched;
        see :meth:`_authorize`. ``collection_id`` narrows the grant check to one
        context when the caller has one (cell keys do; the per-principal SSE key
        does not).

        Raises :class:`GrantDenied` when the requester holds no grant reaching the
        context, and :class:`MasterKeyMissing` when no key exists and this request is
        not entitled to create one. Thread-safe: concurrent first-access calls won't
        generate duplicate keys for the same principal.

        Minting is refused on a read for two reasons:

        1. *Mint-ahead.* Allowing any caller to name a principal that does not exist
           yet, cause a key to be generated and persisted, and keep the bytes would
           make every artifact later written under that principal readable by
           whoever pre-seeded it. Authenticating the requester (see
           :meth:`_authorize`) already makes this hard, since no grant can reach a
           principal that does not exist; refusing to create on a read closes it
           outright rather than relying on that.
        2. *A read that mints would be a silent data-loss detector.* If a
           principal's key is missing because the store lost it, minting a fresh one
           on read would return a valid key that decrypts nothing — surfacing as "no
           results" rather than "the key is gone". That is the same failure
           :class:`MasterKeyUnavailable` exists to prevent, arriving by a different
           door.
        """
        if not principal_id:
            raise ValueError("principal_id is required")

        self._authorize(principal_id, collection_id, request)

        # A store that needs the caller's own credential to open a key (threshold custody) says
        # whether this caller has one, before a cached key is served to it.
        check_caller = getattr(self._store, "check_caller", None)
        if check_caller is not None:
            check_caller()

        # Fast path: already cached, and not past its time-to-live, for this requester only once
        # their own verdict holds (under threshold custody, Origin's decision, memoized 30 s).
        cached = self._cached(principal_id)
        if cached is not None:
            self._requester_verdict(principal_id, collection_id, request)
            return cached

        with self._lock:
            # Double-check after acquiring the lock: still only on this requester's own verdict
            # (review 12, M6).
            cached = self._cached(principal_id)
            if cached is not None:
                self._requester_verdict(principal_id, collection_id, request)
                return cached

            # A store that asks a custodian to release the key (threshold custody) is told what it
            # is wanted for, so the custodian's own reach check is asked the same question.
            get_scoped = getattr(self._store, "get_scoped", None)
            if get_scoped is not None:
                existing = get_scoped(principal_id, collection_id=collection_id,
                                      artifact_id=request.artifact_id)
            else:
                existing = self._store.get(principal_id)
            if existing is not None:
                if len(existing) != _MASTER_KEY_BYTES:
                    raise RuntimeError(
                        f"Master key for {principal_id} is {len(existing)} bytes, "
                        f"expected {_MASTER_KEY_BYTES}"
                    )
                self._remember(principal_id, existing)
                return existing

            # No key exists. Only a write — or a caller that explicitly says it is entitled to
            # create one — may bring it into being. `may_create` exists because the encrypt path
            # demands `read` for sound authorization reasons yet must still mint on first write;
            # see the field's own note on KeyRequest.
            if request.action not in _WRITE_ACTIONS and not request.may_create:
                raise MasterKeyMissing(
                    f"no master key exists for principal {principal_id!r} and "
                    f"action {request.action!r} does not create one; refusing to mint "
                    f"a key on a read (a fresh key would decrypt nothing and report "
                    f"'no results' instead of surfacing a missing key)"
                )

            # First write by this principal — generate. The key principal and its origin root are
            # journaled first (`db.reach_journal`): an authority that refuses it refuses the key.
            from datetime import datetime, timezone

            from mantle.db import reach_journal

            # The creation the store is recording for this new id: who made it, and when. Origin
            # registers a root for an id it has not seen only with it.
            with reach_journal.proof(created_by=str(request.creator_id or request.requester_id),
                                     created_at=datetime.now(timezone.utc).isoformat()):
                root = reach_journal.root_entry(principal_id)
                receipt = reach_journal.submit(root)
            master_key = os.urandom(_MASTER_KEY_BYTES)
            self._store.put(principal_id, master_key)
            reach_journal.confirm_submitted(root, receipt, self._drop_db())  # its key is stored
            self._remember(principal_id, master_key)
            logger.info("Generated new MANTLE master key for principal=%s", principal_id)
            return master_key

    # ------------------------------------------------------------------
    # Collection keys
    # ------------------------------------------------------------------

    def get_or_create_collection_key(self, principal_id: str, collection_id: str,
                                     request: KeyRequest) -> bytes:
        """The collection's own random content key, minted on its first write.

        Checked exactly as a master key for that collection is (`_authorize`, collection-scoped),
        held in the same store under its own id (`collection_key_id`), split two-of-three under
        threshold custody like a master key, and cached under its own id for the same
        `MASTER_KEY_CACHE_TTL_MAX`. Under threshold custody Origin releases its share only to a
        caller whose own walk reaches this collection for `read`; the master key it no longer
        opens content for is released to the principal alone.
        """
        if not principal_id or not collection_id:
            raise ValueError("principal_id and collection_id are required")
        self._authorize(principal_id, collection_id, request)
        check_caller = getattr(self._store, "check_caller", None)
        if check_caller is not None:
            check_caller()
        key_id = collection_key_id(collection_id)
        cached = self._cached(key_id)
        if cached is not None:
            self._requester_verdict(key_id, collection_id, request)
            self._check_drop_key(collection_id, cached)
            return cached
        with self._lock:
            cached = self._cached(key_id)
            if cached is not None:
                self._requester_verdict(key_id, collection_id, request)       # review 12, M6
                return cached
            get_scoped = getattr(self._store, "get_scoped", None)
            existing = (get_scoped(key_id, collection_id=collection_id,
                                   artifact_id=request.artifact_id)
                        if get_scoped is not None else self._store.get(key_id))
            if existing is not None:
                if len(existing) != _MASTER_KEY_BYTES:
                    raise RuntimeError(f"collection key {key_id} is {len(existing)} bytes")
                self._remember(key_id, existing)
                self._check_drop_key(collection_id, existing)
                return existing
            if request.action not in _WRITE_ACTIONS and not request.may_create:
                raise MasterKeyMissing(
                    f"no key exists for collection {collection_id!r} and a read does not mint "
                    f"one")
            key = os.urandom(_MASTER_KEY_BYTES)
            self._store.put(key_id, key)
            self._remember(key_id, key)
            self._check_drop_key(collection_id, key)
            logger.info("Generated a collection key for collection=%s (principal=%s)",
                        collection_id, principal_id)
            return key

    # ------------------------------------------------------------------
    # Cell key derivation
    # ------------------------------------------------------------------

    def derive_cell_key(
        self, principal_id: str, collection_id: str, cluster_id: str, request: KeyRequest
    ) -> bytes:
        """HKDF(collection_key, info=collection_id ‖ 0x00 ‖ cluster_id) → 256-bit AES key.

        Keyed under the collection's own key (`get_or_create_collection_key`), not the master
        key: a caller who reaches the collection for read opens its cells and no sibling's, and
        under threshold custody Origin releases the collection key's share on exactly that
        reach. ``request`` is checked against ``(principal_id, collection_id)``.

        ``cluster_id`` is the routing anchor of the cell (one cell per ``(principal, collection,
        anchor)``). Deterministic; cell keys are never persisted.
        """
        if not principal_id or not collection_id:
            raise ValueError("principal_id and collection_id are required")
        ck = self.get_or_create_collection_key(principal_id, collection_id, request)
        # The owner is bound in too: one collection id under two principals (which ids make
        # impossible in practice) still derives two keys.
        return self._derive(ck, _owner_bound(principal_id, collection_id), cluster_id)

    def derive_legacy_cell_key(self, principal_id: str, collection_id: str, cluster_id: str,
                               request: KeyRequest) -> bytes:
        """The cell key as it was derived before collections had keys, from the master key.
        Read by the cutover pass alone, which re-encrypts each cell under `derive_cell_key`."""
        master_key = self.get_or_create_master_key(principal_id, request,
                                                   collection_id=collection_id)
        return self._derive(master_key, collection_id, cluster_id)

    # ------------------------------------------------------------------
    # SSE key derivation (MANTLE-SSE encrypted lexical)
    # ------------------------------------------------------------------

    def derive_sse_key(self, principal_id: str, request: KeyRequest, *,
                       collection_id: Optional[str] = None) -> bytes:
        """HKDF(collection_key, info='sse') → 256-bit SSE key for one collection.

        Postings are keyed per collection: an artifact's blind tokens, posting entries and
        manifest are all derived from its collection's SSE key, so a query opens only the
        collections whose keys the caller reaches and finds nothing in the others (their tokens
        are different). ``request`` is checked against ``(principal_id, collection_id)``.
        """
        if not principal_id:
            raise ValueError("principal_id is required")
        if not collection_id:
            # The principal-wide key postings had before collections had keys. Every index path
            # names its collection; this form is for reading what predates that.
            return self.derive_legacy_sse_key(principal_id, request)
        ck = self.get_or_create_collection_key(principal_id, collection_id, request)
        return HKDF(algorithm=hashes.SHA256(), length=_SSE_KEY_BYTES,
                    salt=_HKDF_SALT_COLLECTION_SSE,
                    info=_HKDF_SSE_INFO + b"\x00" + principal_id.encode("utf-8")).derive(ck)

    def derive_legacy_sse_key(self, principal_id: str, request: KeyRequest) -> bytes:
        """The principal-wide SSE key postings were written under before collections had keys,
        from the master key. Read by the cutover pass alone, to remove those postings."""
        master_key = self.get_or_create_master_key(principal_id, request)
        return HKDF(algorithm=hashes.SHA256(), length=_SSE_KEY_BYTES, salt=_HKDF_SALT_V1,
                    info=_HKDF_SSE_INFO).derive(master_key)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _derive(master_key: bytes, collection_id: str, cluster_id: str) -> bytes:
        """Run the HKDF-SHA256 derivation for one cell.

        Info = ``collection_id ‖ 0x00 ‖ cluster_id`` — one formula, binding the
        key to exactly one ``(master_key, collection_id, cluster_id)`` tuple.
        ``cluster_id`` is always a real routing anchor; there is no anchor-less
        key.
        """
        info = collection_id.encode("utf-8") + b"\x00" + cluster_id.encode("utf-8")
        hkdf = HKDF(
            algorithm=hashes.SHA256(),
            length=_CELL_KEY_BYTES,
            salt=_HKDF_SALT_V1,
            info=info,
        )
        return hkdf.derive(master_key)

    # ------------------------------------------------------------------
    # Cache management (mainly for tests + admin reload)
    # ------------------------------------------------------------------

    def evict(self, principal_id: str | None = None) -> None:
        """Drop cached master keys. Pass ``principal_id`` to evict one principal;
        omit to clear the whole cache."""
        with self._lock:
            if principal_id is None:
                self._cache.clear()
            else:
                self._cache.pop(principal_id, None)
