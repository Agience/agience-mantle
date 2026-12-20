"""Per-principal content envelope encryption.

Artifact content bytes are encrypted with a per-principal AES-256-GCM key derived
from the principal's MANTLE master key — the same KEK-wrapped per-principal key that
already protects the encrypted search index (``search/mantle/oracle.py``). No new key
system: content, search cells, and secrets all hang off one custody hierarchy, so a
compromised object store yields only ciphertext and no keys.

Wire format (versioned, self-describing):

    b"MEC1"  ‖  nonce(12)  ‖  AES-256-GCM(ciphertext ‖ tag)
    │ magic     │ random       │ AAD — see below

Associated data binds the ciphertext to its *slot*, not just its owner:

    scoped  (collection_id known)   AAD = b"mec1-aad-v2:<len>:<principal>:<scope>"
    legacy  (no collection_id)      AAD = principal_id

The scoped form closes the gap where a blob moved between two collections under
the same origin-root principal still authenticated. ``<len>`` is the byte length
of ``principal_id``, so the two fields cannot be re-partitioned by a principal id
that happens to contain the separator.

**Dual-read, mandatory** (see ``db/content_cache.py``'s
``legacy_key_for_collection`` — same house pattern): decrypt tries the scoped AAD
first and falls back to the legacy owner-only AAD. What that rescues is ciphertext
written under the OWNER-ONLY binding, which carries no scope and therefore opens in
any — including such a blob whose artifact has since moved collection. Writes always
use the new binding. Until a re-encrypt migration has run and the fallback is removed,
the scoped binding is *recorded* for the legacy corpus, not yet *enforced* on it;
:data:`legacy_aad_reads` counts how much corpus is still on the old form.

**A scoped blob does not travel.** ``MEC1`` records the nonce and nothing else, so a
blob written for ``(principal, col-A)`` presented under ``col-B`` has no old scope to
recover: the scoped AAD misses and the legacy AAD misses too, and the read raises
``InvalidTag``. That is the binding doing its job rather than a gap in it — "this
ciphertext authenticates only in the slot it was written for" is the whole property,
and it cannot hold while also opening in a slot it was not written for. Storing the
write scope inside the blob would make the AAD self-supplied and authenticate
everything. Moving content between collections is therefore a RE-ENCRYPT, on the write
path, under the new scope; the artifact API exposes no move today (``update_artifact``
rejects a target whose ``collection_id`` is not the workspace it was addressed
through), so nothing performs one.

**Backward compatible**: a blob WITHOUT the ``MEC1`` magic is treated as legacy
plaintext and returned as-is on decrypt — existing content stays readable and is
re-encrypted on its next write. No migration required. Callers that KNOW a blob
must be encrypted (the artifact path has a ``content_encrypted`` flag) should
pass ``require_encrypted=True`` to refuse that downgrade.

Storage-agnostic: this module knows nothing about S3/the lattice. The content layer calls
``encrypt_content`` before a write and ``decrypt_content`` after a read; where the
ciphertext lives is the storage layer's concern (and invisible to API callers).
"""
from __future__ import annotations

import logging
import os
import contextlib
import contextvars
from typing import Callable, Iterator, Optional

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from mantle.services import sealed_box

logger = logging.getLogger(__name__)

_MAGIC = b"MEC1"                                   # Mantle Encrypted Content, v1
#: Content keyed under its collection's own key (`oracle.get_or_create_collection_key`), not the
#: principal's master key. Same layout as MEC1 and the same scoped AAD.
_MAGIC_COLLECTION = b"MEC3"
#: Content keyed under a later version of its collection's key (one a grant that ended started,
#: architecture §61): `MEC4 ‖ version (u32, big-endian) ‖ nonce ‖ ct`. MEC3 is version 1.
_MAGIC_VERSIONED = b"MEC4"
#: A drop: content written by a caller who holds Add (or Create) and not Read on the collection
#: (architecture §51, CRUDEASIO: no action but Read releases a content key). Sealed to the
#: collection's public drop key, `MED1 ‖ ephemeral X25519 public(32) ‖ nonce(12) ‖ ct`, with the
#: principal, collection and artifact bound in the AAD. Only a holder of the collection key (whose
#: derivation the drop key's private half is) opens it; a reader re-keys it under the collection
#: key the first time it reads it.
_MAGIC_DROP = b"MED1"
_DROP_SALT = b"mantle-drop-key-v1"
_HKDF_SALT_COLLECTION = b"agience-mantle-collection-content-key-v1"
_NONCE_LEN = 12
_HKDF_SALT = b"agience-mantle-content-key-v1"      # versioned, distinct from cell/sse salts
_HKDF_INFO = b"content"

#: Prefix for the scoped (owner + collection) AAD form. Versioned so a v3 binding can
#: coexist with v2 ciphertext during a migration, exactly as `_HKDF_SALT` does for keys.
_AAD_V2_PREFIX = b"mec1-aad-v2:"

#: How many reads have fallen back to the legacy owner-only AAD. The one number an
#: operator needs before removing the fallback: while it climbs, un-migrated ciphertext
#: still exists and dropping the fallback would orphan it.
#: A plain int — increments are single bytecode ops under the GIL and this is a metric,
#: not a control. Reset it to sample a window.
legacy_aad_reads: int = 0

# principal_id -> 32-byte master key. Injectable so the crypto is unit-testable
# without the oracle/DB, and so the content layer can pass a cached-oracle provider.
MasterKeyProvider = Callable[[str], bytes]
#: `(principal_id, collection_id) -> collection key`, version 1; asked for a later version as
#: `(principal_id, collection_id, version)`.
CollectionKeyProvider = Callable[..., bytes]


#: The right a content key is demanded under. `read` everywhere but one place: a credential released
#: for USE (`POST /artifacts/{id}/use`) is decrypted for a persona acting for someone who holds
#: `invoke` on it and not `read`, so a shared key can be used without being readable. The oracle
#: checks whichever right is named here against the light cone, as it checks `read`.
_KEY_ACTION: contextvars.ContextVar[str] = contextvars.ContextVar("mantle_content_key_action", default="read")


#: The artifact whose content is being opened, while it is (`KeyRequest.artifact_id`): a grant on
#: that artifact alone is enough for its key. Set by `doc_boundary.decrypt_artifact_content`.
_KEY_ARTIFACT: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("mantle_content_key_artifact", default=None)


@contextlib.contextmanager
def content_key_artifact(artifact_id: Optional[str]) -> Iterator[None]:
    """Name the artifact being decrypted for the duration."""
    token = _KEY_ARTIFACT.set(artifact_id or None)
    try:
        yield
    finally:
        _KEY_ARTIFACT.reset(token)


#: The principal that mints a new collection's key, while it does, as `(principal_id,
#: collection_id)`. A platform collection's `created_by` is the platform user, which no caller is,
#: so the seed names who is creating it. Only the first key of that one collection is affected:
#: `KeyRequest.creator_id` is consulted on the minting path alone, before any grant names it.
_KEY_CREATOR: contextvars.ContextVar[Optional[tuple]] = contextvars.ContextVar("mantle_content_key_creator", default=None)


@contextlib.contextmanager
def collection_key_minted_by(principal_id: str, collection_id: str) -> Iterator[None]:
    """Name *principal_id* as the creator of *collection_id*'s key for the duration."""
    token = _KEY_CREATOR.set((principal_id, collection_id) if principal_id and collection_id else None)
    try:
        yield
    finally:
        _KEY_CREATOR.reset(token)


@contextlib.contextmanager
def content_key_action(action: str) -> Iterator[None]:
    """Demand content keys under `action` for the duration. Only the use route widens this."""
    token = _KEY_ACTION.set(action)
    try:
        yield
    finally:
        _KEY_ACTION.reset(token)


def _within_reach(artifact: Optional[str], reach: tuple) -> bool:
    """Is `artifact` (or its root) one of `reach`, or held under one along edges that conduct a
    read? Diamond's answer (`diamond.Reach`), the one access decides a job's reach by. A walk
    that cannot be answered is no."""
    if not artifact:
        return False
    ids = {str(r) for r in reach if r}
    if str(artifact) in ids:
        return True
    from mantle.db import backend
    from mantle.search.mantle.diamond import Reach
    try:
        db = backend.store_handle()
        doc = db.artifacts.get_artifact(str(artifact)) or {}
        targets = {str(artifact), str(doc.get("root_id") or artifact)}
        return bool(Reach(db, sorted(ids), "read").of(targets))
    except Exception:  # noqa: BLE001 — an unanswerable walk opens nothing
        logger.warning("job reach walk failed for %s", artifact, exc_info=True)
        return False


def _refuse_ember(actor, *, may_create: bool = False) -> None:
    """A narrowed delegation opens no person's key (review 10; review 11 for the
    personas): on one, no content key, master or collection, is asked for, whatever the person's
    grants. An Ember write then goes to the collection's drop key (`encrypt_content`), and a read
    is refused.

    One exception: a job delegation reads the key of an artifact
    its job grant lists (`ActingPrincipal.job_reach`), or of one held under a listed artifact along
    its origin edges, as access decides it (`dependencies.within_job_reach`), and only to decrypt.
    Origin decides the release on the same rule (`share_credentials.bind_to_job_reach`). Its
    writes still go to the drop key."""
    source = _narrowed_refusal(actor, may_create=may_create)
    if source:
        from mantle.services.acting_principal import KeyCustodyDenied
        logger.warning("a narrowed delegation was refused a content key (%s)", source)
        raise KeyCustodyDenied("a narrowed delegation opens no key: it writes to a drop key and "
                               "reads verdicts only (%s)" % source)


def _narrowed_refusal(actor, *, may_create: bool = False) -> str:
    """Why `_refuse_ember` refuses *actor* a key, named so one refused read says which narrowed
    token it was; empty when it does not refuse."""
    reach = getattr(actor, "job_reach", ()) or ()
    if reach and not may_create and _within_reach(_KEY_ARTIFACT.get(), reach):
        return ""
    narrowed = getattr(actor, "narrowed", None)
    if not narrowed:
        return ""
    return "audience %s, actor %s, scope %r, %s, artifact %s" % (
        narrowed, getattr(actor, "actor", None) or "-", getattr(actor, "scope", None),
        "reach of %d" % len(reach) if reach else "no job reach", _KEY_ARTIFACT.get() or "-")


def refuse_a_narrowed_read() -> None:
    """Refuse a body read the key providers would refuse, before its bytes are fetched.

    A narrowed delegation outside its job reach opens no key (`_refuse_ember`), and the providers
    say so only after the body was read from the content tier, once for each key candidate. On a
    list that is a store read per candidate per row, every one refused. The rule is the providers'
    own, asked once for the artifact named by `content_key_artifact`. With no acting principal it
    refuses nothing here: the providers refuse that themselves.

    The refusal is the rule working, not a fault: a persona listing or checking access to
    artifacts reads each one without its body, so it is logged at debug, once, with no traceback."""
    from mantle.services.acting_principal import KeyCustodyDenied, current_acting_principal
    actor = current_acting_principal()
    source = _narrowed_refusal(actor) if actor is not None else ""
    if source:
        logger.debug("a narrowed delegation reads no body (%s)", source)
        raise KeyCustodyDenied("a narrowed delegation opens no key: it writes to a drop key and "
                               "reads verdicts only (%s)" % source)


def _default_master_key(principal_id: str, collection_id: Optional[str] = None,
                        *, may_create: bool = False, creator_id: Optional[str] = None) -> bytes:
    """The content master key for ``principal_id``, checked against the grant ledger.

    The acting principal is threaded from the routers down through the db layer
    (:mod:`services.acting_principal`), so this asks *does THIS caller hold a grant
    reaching this content?* and content-key issuance is grant-gated rather than resting
    entirely on ``check_access`` at the router.

    ``GRANT``, not ``SELF``: a reader is NOT required to be the artifact's ``created_by``.
    Shared content is the normal case, so the light cone has to decide, exactly as it
    does on the search path. ``collection_id`` narrows that decision to the artifact's
    own context when the caller knows it; without it the check is principal-scoped
    (the requester must reach at least one collection under the owner).

    ``action="read"``: holding a content key IS the ability to read content, so read
    is the accurate right to demand — and demanding ``update`` on the encrypt path
    would wrongly reject a legitimate *create*, whose grant carries ``create`` rather
    than ``update``. Write authorization remains ``check_access``'s job at the router,
    where the verb is known exactly.
    """
    # _build_oracle() returns a process-cached OracleService (or None pre-setup),
    # so this does NOT rebuild the oracle or lose the master-key cache per call.
    from mantle.search.mantle.oracle import KeyPurpose, KeyRequest
    from mantle.search.mantle.wiring import _build_oracle

    from mantle.services.acting_principal import require_acting_principal

    oracle = _build_oracle()
    if oracle is None:
        raise RuntimeError("key oracle unavailable — cannot encrypt/decrypt content")

    actor = require_acting_principal()
    _refuse_ember(actor, may_create=may_create)
    return oracle.get_or_create_master_key(
        principal_id,
        KeyRequest(
            requester_id=actor.principal_id, purpose=KeyPurpose.GRANT,
            requester_type=actor.principal_type, action=_KEY_ACTION.get(),
            # Encrypt mints, decrypt does not: `action` stays "read" for the reason above; this
            # carries the other half. Minting on decrypt would hand back a fresh key that
            # decrypts nothing and reports "no results" instead of surfacing a missing key.
            may_create=may_create,
            # Only ever non-None on the encrypt path — see `KeyRequest.creator_id`.
            creator_id=creator_id,
            # Only on a decrypt: never widens what may be minted.
            artifact_id=None if may_create else _KEY_ARTIFACT.get(),
        ),
        collection_id=collection_id,
    )


def _provider_for(collection_id: Optional[str], *, may_create: bool = False,
                  creator_id: Optional[str] = None) -> MasterKeyProvider:
    """Bind ``collection_id`` into the default provider.

    Keeps :data:`MasterKeyProvider` a one-argument ``(principal_id) -> bytes``
    callable so injected test//cache providers keep working unchanged, while still
    letting the real one narrow its grant check to a specific collection.
    """
    def _provider(principal_id: str) -> bytes:
        return _default_master_key(principal_id, collection_id, may_create=may_create,
                                   creator_id=creator_id)

    return _provider


def _default_collection_key(principal_id: str, collection_id: str, *, may_create: bool = False,
                            creator_id: Optional[str] = None, version: Optional[int] = None):
    """A version of the collection's own content key, the newest unless `version` names one, and
    which: `(key, version)`. Checked against the grant ledger as the master key is; under
    threshold custody Origin releases its share only to a caller whose walk reaches that
    collection."""
    from mantle.search.mantle.oracle import KeyPurpose, KeyRequest
    from mantle.search.mantle.wiring import _build_oracle
    from mantle.services.acting_principal import require_acting_principal

    oracle = _build_oracle()
    if oracle is None:
        raise RuntimeError("key oracle unavailable — cannot encrypt/decrypt content")
    actor = require_acting_principal()
    _refuse_ember(actor, may_create=may_create)
    return oracle.collection_key(
        principal_id, collection_id,
        KeyRequest(requester_id=actor.principal_id, purpose=KeyPurpose.GRANT,
                   requester_type=actor.principal_type, action=_KEY_ACTION.get(),
                   may_create=may_create, creator_id=creator_id,
                   artifact_id=None if may_create else _KEY_ARTIFACT.get()), version=version)


def _versioned_key(principal_id: str, collection_id: str, version: int,
                   provider: Optional[CollectionKeyProvider]) -> bytes:
    if provider is None:
        return _default_collection_key(principal_id, collection_id, version=version)[0]
    return provider(principal_id, collection_id, *(() if version == 1 else (version,)))


def _collection_content_key(collection_key: bytes) -> bytes:
    hkdf = HKDF(algorithm=hashes.SHA256(), length=32, salt=_HKDF_SALT_COLLECTION,
                info=_HKDF_INFO)
    return hkdf.derive(collection_key)


def _content_key(principal_id: str, provider: MasterKeyProvider) -> bytes:
    master_key = provider(principal_id)
    hkdf = HKDF(algorithm=hashes.SHA256(), length=32, salt=_HKDF_SALT, info=_HKDF_INFO)
    return hkdf.derive(master_key)


def _legacy_aad(principal_id: str) -> bytes:
    """The v1 binding: the owner and nothing else. Decrypt-only — never written now."""
    return principal_id.encode("utf-8")


def _scoped_aad(principal_id: str, collection_id: str) -> bytes:
    """The v2 binding: owner AND the content's scope (collection / origin root).

    Length-prefixed on ``principal_id`` so the two fields are unambiguous: without
    it a principal id containing the separator could be re-partitioned to forge a
    different (owner, scope) pair that encodes to the same bytes.
    """
    return _AAD_V2_PREFIX + (
        f"{len(principal_id.encode('utf-8'))}:{principal_id}:{collection_id}"
    ).encode("utf-8")


def is_encrypted(blob: bytes) -> bool:
    """True if *blob* is Mantle-encrypted content (MEC1, MEC3 or MEC4 under a collection key, or a
    MED1 drop)."""
    return isinstance(blob, (bytes, bytearray)) and bytes(blob[:4]) in (
        _MAGIC, _MAGIC_COLLECTION, _MAGIC_VERSIONED, _MAGIC_DROP)


def is_drop(blob: bytes) -> bool:
    """True if *blob* is a drop, sealed to its collection's public drop key (MED1)."""
    return isinstance(blob, (bytes, bytearray)) and bytes(blob[:4]) == _MAGIC_DROP


_DROP_INFO = b"collection drop key"
_DROP_LABEL = b"mantle drop content"


def drop_private_key(collection_key: bytes):
    """The collection's drop key pair, derived from its collection key: only a holder of the
    collection key holds the private half."""
    return sealed_box.private_key(collection_key, salt=_DROP_SALT, info=_DROP_INFO)


def drop_public_key(collection_key: bytes) -> bytes:
    return sealed_box.public_key(collection_key, salt=_DROP_SALT, info=_DROP_INFO)


def _drop_aad(principal_id: str, collection_id: str, artifact_id: str) -> bytes:
    parts = [principal_id, collection_id, artifact_id]
    return b"mantle-drop-v1|" + "|".join(f"{len(p.encode())}:{p}" for p in parts).encode()


def encrypt_drop(principal_id: str, plaintext: bytes, *, collection_id: str, artifact_id: str,
                 public_key: bytes) -> bytes:
    """Seal *plaintext* to a collection's public drop key: no collection key is needed or
    obtained, so a writer holding Add (or Create) and not Read writes without one."""
    if not (principal_id and collection_id and artifact_id):
        raise ValueError("a drop is bound to its principal, collection and artifact")
    return _MAGIC_DROP + sealed_box.seal(
        plaintext, to=public_key, aad=_drop_aad(principal_id, collection_id, artifact_id),
        label=_DROP_LABEL)


def _decrypt_drop(principal_id: str, blob: bytes, collection_id: str, artifact_id: str,
                  collection_key: bytes) -> bytes:
    return sealed_box.open_box(
        blob[len(_MAGIC_DROP):], private=drop_private_key(collection_key),
        aad=_drop_aad(principal_id, collection_id, artifact_id), label=_DROP_LABEL)


def _drop_public_for(collection_id: str) -> Optional[bytes]:
    from mantle.search.mantle.wiring import _build_oracle

    oracle = _build_oracle()
    get = getattr(oracle, "add_seal_public", None) if oracle is not None else None
    return get(collection_id) if get is not None else None


def is_collection_keyed(blob: bytes) -> bool:
    """True if *blob* is keyed under a version of its collection's own key (MEC3, MEC4)."""
    return isinstance(blob, (bytes, bytearray)) and bytes(blob[:4]) in (
        _MAGIC_COLLECTION, _MAGIC_VERSIONED)


def encrypt_content(
    principal_id: str,
    plaintext: bytes,
    *,
    collection_id: Optional[str] = None,
    creator_id: Optional[str] = None,
    master_key_provider: Optional[MasterKeyProvider] = None,
    collection_key_provider: Optional[CollectionKeyProvider] = None,
) -> bytes:
    """Encrypt *plaintext* for *principal_id*. Returns ``MEC3‖nonce‖ct`` under the collection's
    own key when ``collection_id`` is known (``MEC4‖version‖nonce‖ct`` under a later version of
    it), else ``MEC1‖nonce‖ct`` under the master key.

    An injected ``master_key_provider`` alone keeps the master-keyed form (callers that hold a
    master key directly); ``collection_key_provider`` supplies the collection key.

    ``collection_id`` narrows the grant check to the artifact's own context; omitting
    it falls back to a principal-scoped check. Requires an acting principal in scope
    (see :func:`_default_master_key`) unless a ``master_key_provider`` is injected.

    When ``collection_id`` is supplied it is ALSO bound into the AEAD associated data,
    so the blob authenticates only in the scope it was written for. Omitting it writes
    the owner-only binding — unchanged from before, and still readable either way.
    """
    if not principal_id:
        raise ValueError("principal_id is required to encrypt content")
    if isinstance(plaintext, str):
        plaintext = plaintext.encode("utf-8")
    minting = _KEY_CREATOR.get()
    if minting is not None and collection_id and minting[1] == collection_id:
        creator_id = minting[0]
    if collection_id and (collection_key_provider is not None or master_key_provider is None):
        # The collection's own key: every collection's content is keyed under its own. A writer
        # who may not read the collection (Add or Create alone) is given no key: their content
        # is sealed to the collection's public drop key instead.
        version = 1
        if collection_key_provider is not None:
            ck = collection_key_provider(principal_id, collection_id)
        else:
            from mantle.services.acting_principal import KeyCustodyDenied
            try:
                ck, version = _default_collection_key(principal_id, collection_id,
                                                      may_create=True, creator_id=creator_id)
            except KeyCustodyDenied:
                public = _drop_public_for(collection_id)
                artifact = _KEY_ARTIFACT.get()
                if not artifact:
                    raise
                if public is None:
                    from mantle.services.acting_principal import AddSealPending
                    raise AddSealPending(
                        f"the collection {collection_id} has no Add seal yet, so nothing can be "
                        f"added to it: try again later, once one of its readers has opened it")
                return encrypt_drop(principal_id, plaintext, collection_id=collection_id,
                                    artifact_id=artifact, public_key=public)
        nonce = os.urandom(_NONCE_LEN)
        ct = AESGCM(_collection_content_key(ck)).encrypt(
            nonce, plaintext, _scoped_aad(principal_id, collection_id))
        if version == 1:
            return _MAGIC_COLLECTION + nonce + ct
        return _MAGIC_VERSIONED + version.to_bytes(4, "big") + nonce + ct
    key = _content_key(
        principal_id,
        master_key_provider or _provider_for(collection_id, may_create=True, creator_id=creator_id),
    )
    nonce = os.urandom(_NONCE_LEN)
    # AAD binds the ciphertext to its owner AND (when known) its collection scope:
    # a blob re-homed under another principal — or moved between two collections of
    # the SAME origin-root principal — won't authenticate under the new binding.
    aad = _scoped_aad(principal_id, collection_id) if collection_id else _legacy_aad(principal_id)
    ct = AESGCM(key).encrypt(nonce, plaintext, aad)
    return _MAGIC + nonce + ct


def decrypt_content(
    principal_id: str,
    blob: bytes,
    *,
    collection_id: Optional[str] = None,
    require_encrypted: bool = False,
    master_key_provider: Optional[MasterKeyProvider] = None,
    collection_key_provider: Optional[CollectionKeyProvider] = None,
) -> bytes:
    """Decrypt a Mantle-encrypted *blob* for *principal_id*.

    A MEC3 blob opens under its collection's own key, for its own collection only, and a MEC4
    blob under the version of it the blob names. A drop opens under whichever version of the key
    sealed it, tried newest first. A MEC1 blob
    (written under the master key before collections had keys) opens as below.

    Legacy plaintext (no MEC1 magic) is returned unchanged (backward compatible) —
    unless ``require_encrypted=True``, which makes that path a hard error. Pass it
    from any caller that independently KNOWS the blob is encrypted (the artifact path
    has a ``content_encrypted`` flag); otherwise the magic-check is an unauthenticated
    downgrade an attacker with store-write access could use to substitute chosen
    plaintext for authenticated ciphertext.

    **Dual-read.** With a ``collection_id`` the scoped AAD is tried first, then the
    legacy owner-only AAD. That second attempt is what keeps ciphertext written under
    the owner-only binding readable, whatever scope it is presented under. It is
    decrypt-only: writes always use the scoped binding.

    It does NOT make a scoped blob portable. One written for another collection misses
    both bindings and raises — see the module docstring; content changes collection by
    being re-encrypted, not by being read somewhere else.

    Raises ``cryptography.exceptions.InvalidTag`` if neither binding authenticates,
    and ``GrantDenied`` / ``NoActingPrincipal`` if the caller may not hold this key.
    """
    if not is_encrypted(blob):
        if require_encrypted:
            raise ValueError(
                "blob is not Mantle-encrypted (no MEC1 magic) but the caller asserted it "
                "must be — refusing to return unauthenticated bytes as content"
            )
        return bytes(blob)
    if not principal_id:
        raise ValueError("principal_id is required to decrypt content")
    if is_drop(blob):
        artifact = _KEY_ARTIFACT.get()
        if not collection_id or not artifact:
            raise ValueError("a drop opens only in its own collection, for its own artifact")
        if collection_key_provider is not None:
            ck, newest = collection_key_provider(principal_id, collection_id), 1
        else:
            ck, newest = _default_collection_key(principal_id, collection_id)
        for version in range(newest, 0, -1):
            try:
                if version != newest:
                    ck = _versioned_key(principal_id, collection_id, version,
                                        collection_key_provider)
                return _decrypt_drop(principal_id, blob, collection_id, artifact, ck)
            except Exception:  # noqa: BLE001 — sealed under another version, or one not held
                if version == 1:
                    raise
    if is_collection_keyed(blob):
        if not collection_id:
            raise ValueError("a collection-keyed blob opens only in its own collection")
        version, at = ((1, 4) if bytes(blob[:4]) == _MAGIC_COLLECTION
                       else (int.from_bytes(blob[4:8], "big"), 8))
        ck = _versioned_key(principal_id, collection_id, version, collection_key_provider)
        return AESGCM(_collection_content_key(ck)).decrypt(
            blob[at:at + _NONCE_LEN], blob[at + _NONCE_LEN:],
            _scoped_aad(principal_id, collection_id))
    key = _content_key(
        principal_id, master_key_provider or _provider_for(collection_id)
    )
    nonce = blob[4:4 + _NONCE_LEN]
    ct = blob[4 + _NONCE_LEN:]
    global legacy_aad_reads
    aead = AESGCM(key)
    if not collection_id:
        return aead.decrypt(nonce, ct, _legacy_aad(principal_id))
    try:
        return aead.decrypt(nonce, ct, _scoped_aad(principal_id, collection_id))
    except InvalidTag:
        pass                           # fall through to the legacy owner-only binding
    plain = aead.decrypt(nonce, ct, _legacy_aad(principal_id))
    # Counted only on SUCCESS, so the number means "un-migrated ciphertext that is
    # really out there" and not "decrypt failures", which would make it useless as the
    # signal for when the fallback can be dropped.
    legacy_aad_reads += 1
    logger.debug(
        "content blob for principal %s opened only under the LEGACY owner-only AAD "
        "(collection %r) — it predates the scoped binding. Re-encrypt it to migrate.",
        principal_id, collection_id,
    )
    return plain


def mint_own_key(artifact_id: str) -> None:
    """Mint the key of an artifact that is its own seal boundary, as the principal creating it,
    before any grant names it (the oracle's create base case), with its Add seal. The create's
    write seals to that Add seal unless the writer reaches the artifact for read; its first
    reader re-keys it."""
    from mantle.services.acting_principal import require_acting_principal
    creator = require_acting_principal().principal_id
    _default_collection_key(artifact_id, artifact_id, may_create=True, creator_id=creator)


#: The content types that hold other artifacts, and so have a key of their own.
_HOLDER_TYPES = ("application/vnd.agience.collection+json", "application/vnd.agience.workspace+json")


def mint_holder_key(entity) -> None:
    """At a collection's creation, its creator mints the collection's own key, which also writes
    its signed Add seal (`oracle._check_drop_key`). Without it the key is minted only at the first
    write of content into the collection, and a writer holding Add alone (a timer recording its
    run) could never be that first write (71/test, 2026-11-12). Non-fatal: a creator that may open
    no key (a narrowed delegation) mints nothing, and the first reader's open makes the seal."""
    if getattr(entity, "content_type", None) not in _HOLDER_TYPES:
        return
    cid = str(getattr(entity, "id", "") or "")
    if not cid:
        return
    creator = getattr(entity, "created_by", None)

    def mint() -> None:
        try:
            _default_collection_key(cid, cid, may_create=True, creator_id=creator)
        except Exception:  # noqa: BLE001 — see the docstring
            logger.debug("collection %s: its key is minted at its first read instead", cid,
                         exc_info=True)

    # As the creator, after the request: the create runs under the custody lock, and a mint inside
    # it waits that lock's 30 s timeout (71/test, 2026-11-12: a new workspace took 30 s to open). A
    # mint beside the request competes for the lock with the request's next writes, which then
    # fail (the seed, the same day). So a request queues it, and its end starts it.
    import contextvars
    ctx = contextvars.copy_context()
    queue = _MINT_QUEUE.get()
    if queue is not None:
        queue.append((cid, ctx, mint))
    else:
        _start_mint(cid, ctx, mint)


#: The mints a request queued, started when it ends (`deferred_mints`). None outside a request.
_MINT_QUEUE: "contextvars.ContextVar[Optional[list]]" = contextvars.ContextVar("mint_queue", default=None)


def _start_mint(cid: str, ctx, mint) -> None:
    import threading
    t = threading.Thread(target=ctx.run, args=(mint,), daemon=True, name=f"mint-key-{cid[:8]}")
    _MINTING.append(t)
    t.start()


def mint_queue_begin():
    """Open a request's mint queue. Returns the token and the queue for `mint_queue_flush`."""
    queue: list = []
    return _MINT_QUEUE.set(queue), queue


def mint_queue_flush(token, queue: list) -> None:
    """Close a request's mint queue and start what it queued, now that the request has let go of
    the custody lock."""
    _MINT_QUEUE.reset(token)
    for cid, ctx, mint in queue:
        _start_mint(cid, ctx, mint)


#: The background mints started by `mint_holder_key`, for `wait_minted`.
_MINTING: list = []


def wait_minted(timeout: float = 60.0) -> None:
    """Wait for the background mints started so far (tests, and a caller that needs the seal)."""
    while _MINTING:
        _MINTING.pop().join(timeout)
