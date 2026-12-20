"""The artifact persistence boundary — content envelope crypto + the change-event chokepoint.

One implementation, shared by every store adapter (`db.store`, `db.lattice_api`), so no adapter
can fork the security behavior: same MEC1 wire format, same origin-root key principal, same
fail-closed rules. Store-agnostic on purpose — everything here operates on plain doc dicts /
entities and knows nothing about where they are persisted.

The load-bearing docstrings below (why the principal is the origin root, why a failed encrypt
fails the write, why a failed decrypt never returns ciphertext) are the contract every adapter
relies on. Read them before touching anything.
"""
from __future__ import annotations

import json
import logging

from mantle.services.bootstrap_types import TYPE_DEFINITION_CONTENT_TYPE

# Module level, not inside the try blocks that use it: an `except KeyCustodyDenied`
# with a lazily-imported name would raise NameError at the worst possible moment.
try:                                        # plain path first — the canonical import inside the
    from mantle.services.acting_principal import KeyCustodyDenied    # mantle service (matches db.store,
except ImportError:                          # and what the test suite patches)
    from mantle.services.acting_principal import KeyCustodyDenied
from mantle.db.backoff import Backoff
from mantle.db.seq import StoreBusy

#: What a seal or an open raises that is not a sealing failure, and so goes to the caller as it is:
#: a key the caller may not hold, and a store whose write lock was held too long (retry after it).
NOT_A_SEAL_FAILURE = (KeyCustodyDenied, StoreBusy)

logger = logging.getLogger(__name__)


class ContentEncryptionError(RuntimeError):
    """Raised when artifact content cannot be encrypted for storage."""


class ContentDecryptionError(RuntimeError):
    """Raised when stored artifact content cannot be decrypted for a read."""


#: Document field recording which principal the content key was derived from.
#:
#: Written at encrypt time so the read path does not have to re-resolve it (the
#: converters have no db handle). Safe to store and to trust: the collection's
#: origin root is immutable, and the value is also the GCM AAD, so a blob whose
#: recorded root is edited fails to authenticate rather than decrypting under the
#: attacker's choice.
CONTENT_KEY_PRINCIPAL = "content_key_principal"
#: The collection a member's content is keyed under: its creation parent, stamped once.
CONTENT_KEY_SCOPE = "content_key_scope"

#: Sealing is the default and structure is the named exception ("everything related
#: to content is encrypted; a grant is the ability to decrypt"). Every context key an artifact carries
#: is sealed on the way into the store, under the same key as the body (`context.sealed`), and restored
#: on every authorized read, except the keys below, which the store reads before any key is issued or
#: writes itself. The top-level fields a writer supplies (`SEALED_DOC_FIELDS`) are sealed with them.
#: Readers and reasons are measured in `_scratch/CURRENT/MANTLE-SEAL-EVERYTHING.md` ("Reader inventory").
STRUCTURAL_CONTEXT_KEYS = frozenset({
    # The issuer and type loaders select by it before authentication
    # (`lattice_api.list_live_artifacts_by_context_content_type`), and it is the event filter.
    "content_type",
    # Read to hydrate the body from the CAS before the body's decrypt (`_decrypt_body`), and by the
    # mirror drain, which runs with no person's key.
    "content_key", "content_cas_ref",
    # Card-key bindings: an authorization decision reads their grant key ids
    # (`workspace_service.resolve_card_key`).
    "stream", "inbound",
    # Upload bookkeeping the server writes as bytes arrive; it is not what the writer said.
    "upload", "processing", "storage",
})

#: Top-level fields a writer supplies: content, sealed with the context.
SEALED_DOC_FIELDS = ("name", "description")

#: Sealed even on a readable type: a title is part of the content of every artifact (`*/*`).
#: "Title is really just part of content".
CONTENT_FIELDS = ("title",)
SEALED = "sealed"

#: The payload format is `{"v": 2, "context": {...}, "doc": {...}}`. A blob without `v` is the
#: title-only format (`{"title": ...}`) sealed before 2026-10-29, and still opens.
_PAYLOAD_VERSION = 2


def _content_type_of(doc: dict, ctx: dict) -> str:
    return str(ctx.get("content_type") or doc.get("content_type") or "").split(";", 1)[0].strip().lower()


#: What the platform seeds (`seed_provisioning/platform_operators.py`, `platform: true`): its
#: operators, the Search a Chat runs when it links none, and the Roles a share or invite offers
#: (`services.role_presets`).
PLATFORM_OPERATOR_TYPE = "application/vnd.agience.operator+json"
PLATFORM_SEARCH_TYPE = "application/vnd.agience.search+json"
PLATFORM_ROLE_TYPE = "application/vnd.agience.role+json"
_PLATFORM_DEFINITION_TYPES = frozenset({PLATFORM_OPERATOR_TYPE, PLATFORM_SEARCH_TYPE, PLATFORM_ROLE_TYPE})


def is_credential_type(content_type: "str | None") -> bool:
    """Whether ``content_type`` is a credential's, whose secret exists only sealed to the personas
    that use it (``persona_sealed``): its body is stored nowhere and read by no one, its owner
    included."""
    from mantle.services.bootstrap_types import CREDENTIAL_CONTENT_TYPE
    return str(content_type or "").split(";", 1)[0].strip().lower() == CREDENTIAL_CONTENT_TYPE


def is_credential(doc: dict) -> bool:
    """Whether ``doc`` is a credential (:func:`is_credential_type`)."""
    ctx, _ = _context_dict(doc)
    return is_credential_type(_content_type_of(doc, ctx or {}))


def content_address(doc: dict, ctx: dict) -> tuple:
    """Where ``doc``'s stored bytes are: ``(content_key, content_cas_ref)`` from its context ``ctx``.
    A credential has none, whatever an earlier write left in its context, so no byte path serves
    or overwrites its secret."""
    if is_credential(doc):
        return None, None
    return ctx.get("content_key"), ctx.get("content_cas_ref")


def _is_platform_operator(doc: dict, ctx: dict) -> bool:
    return _content_type_of(doc, ctx) in _PLATFORM_DEFINITION_TYPES and ctx.get("platform") is True


def _readable(doc: dict, ctx: dict) -> bool:
    """Whether `doc`'s context is platform configuration kept in the open, its title alone sealed:
    a type whose definition says `"readable_context": true` (read before any person's key is
    issued: issuers at token verification, anchors and crosswalks at recall routing, subscriptions
    by the delivery paths), a type definition itself (read at boot, before any other definition is
    known), and the operators the platform seeds (their
    input form and wiring are the platform's public definition, and a node holding none of the
    keys they were sealed under, staging, could not show a single input field), and a persona
    tool's operator definition (`services.operator_definitions`). A person's own
    operator is not one: its wiring may name a private server, and stays sealed. An artifact whose
    type declares what it does on create is configuration too: Mantle reads it inside the create
    of another artifact, under no key of its own (`services.on_create`). So is one whose type
    issues a token: Mantle reads it before it knows who the bearer is (`services.artifact_tokens`),
    and it holds the token's hash, never the token."""
    from mantle.services import type_offers
    ct = _content_type_of(doc, ctx)
    from mantle.services.operator_definitions import OPERATOR_DEFINITION_CONTENT_TYPE
    if ct in (TYPE_DEFINITION_CONTENT_TYPE, OPERATOR_DEFINITION_CONTENT_TYPE) or \
            _is_platform_operator(doc, ctx):
        return True
    return (type_offers.readable_context(ct) or type_offers.on_create_does(ct) is not None
            or type_offers.token_rule(ct) is not None)


def sealable_keys(doc: dict, ctx: dict) -> list:
    """The context keys of `doc` that are sealed: every one but the structural and, on a type queued
    by its workflow, the fields the store reads on every write: its state field and the fields its
    queue orders and filters by (`services.workflow.open_fields`); on a readable type the title
    alone."""
    if _readable(doc, ctx):
        return [k for k in CONTENT_FIELDS if k in ctx]
    from mantle.services.workflow import open_fields
    kept = open_fields(_content_type_of(doc, ctx))
    return [k for k in ctx if k not in STRUCTURAL_CONTEXT_KEYS and k != SEALED and k not in kept]


def sealable_doc_fields(doc: dict, ctx: dict) -> list:
    """The writer-supplied top-level fields of `doc` that are sealed: none on a readable type, whose
    name and description are configuration like the rest of it."""
    if _readable(doc, ctx):
        return []
    return [k for k in SEALED_DOC_FIELDS if doc.get(k)]


#: Sealed, but not what a new version is cut for: what the server records about the bytes and the
#: mint (`services/mint_context.py`). They follow the body, and a new body already cuts a version
#: through `content_ref`; counting them as well made every completed upload fork its artifact.
UNVERSIONED_SEALED_KEYS = frozenset({
    "content_sha256", "content_bytes", "size", "addressing",
    "minted", "minted_by", "placement", "provenance",
})


def sealed_view(doc: dict) -> dict:
    """What `doc` would seal, in plaintext: its sealable context keys and its writer-supplied
    top-level fields."""
    ctx, _ = _context_dict(doc)
    ctx = ctx or {}
    return {"context": {k: ctx[k] for k in sealable_keys(doc, ctx)},
            "doc": {k: doc.get(k) for k in sealable_doc_fields(doc, ctx)}}


def versioned_view(doc: dict) -> dict:
    """What a new version is cut for (`lattice_api._content_changed`): the sealed view without the
    server's bookkeeping (`UNVERSIONED_SEALED_KEYS`)."""
    view = sealed_view(doc)
    view["context"] = {k: v for k, v in view["context"].items() if k not in UNVERSIONED_SEALED_KEYS}
    return view


def _context_dict(doc: dict):
    """(context as a dict, whether it was stored as a JSON string)."""
    raw = doc.get("context")
    if isinstance(raw, dict):
        return dict(raw), False
    if not raw:
        return {}, isinstance(raw, str)
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return None, True
    return (parsed, True) if isinstance(parsed, dict) else (None, True)


def _put_context(doc: dict, ctx: dict, as_string: bool) -> None:
    doc["context"] = json.dumps(ctx) if as_string else ctx


def _open(principal, blob_b64, doc: dict) -> dict:
    import base64

    from mantle.services import content_crypto
    # The row is named to the key oracle, as `decrypt_artifact_content` names it, so a grant on the
    # row alone opens its sealed fields on every path that reads them, not only a full read. A
    # member's profile is keyed to the People directory, which members hold no grant on; their
    # grant is on their own card. 2026-10-30, on the release candidate: the seal pass could not
    # read back a single member profile as its member.
    with content_crypto.content_key_artifact(doc.get("root_id") or doc.get("id")):
        # A narrowed delegation opens no key: asked first, as the body read asks it, so a listed
        # row's sealed fields are refused once at debug rather than warned per key candidate.
        content_crypto.refuse_a_narrowed_read()
        plain = content_crypto.decrypt_content(
            principal or content_key_principal(doc), base64.b64decode(blob_b64 or ""),
            collection_id=content_key_scope(doc), require_encrypted=True)
    payload = json.loads(plain.decode("utf-8"))
    if isinstance(payload, dict) and payload.get("v") == _PAYLOAD_VERSION:
        return {"context": payload.get("context") or {}, "doc": payload.get("doc") or {}}
    return {"context": payload if isinstance(payload, dict) else {}, "doc": {}}   # title-only format


def seal_content_fields(doc: dict) -> None:
    """Move the context's sealable keys and the writer-supplied top-level fields into
    `context.sealed`, encrypted under the body's key.

    A context that already carries a blob (a reader that could not open it, then saved) is merged:
    what was sealed stays, and what this write sets replaces it. A write that sets content on a row
    whose seal it cannot open is refused rather than allowed to overwrite the seal."""
    ctx, as_string = _context_dict(doc)
    if ctx is None:
        return
    fields = {k: ctx.pop(k) for k in sealable_keys(doc, ctx)}
    top = {k: doc.pop(k) for k in sealable_doc_fields(doc, ctx)}
    if not fields and not top:
        return
    import base64

    from mantle.services import content_crypto
    prior = ctx.get(SEALED)
    if prior:
        try:
            opened = _open(prior.get("p"), prior.get("blob"), doc)
        except NOT_A_SEAL_FAILURE:
            raise
        except Exception as exc:
            raise ContentEncryptionError(
                "this row's sealed fields cannot be opened by this writer; refusing to overwrite them") from exc
        if _readable(doc, ctx):
            # A row sealed before its type was readable: what is no longer sealed moves into the
            # open beside what this write sets, rather than being sealed a second time.
            for k, v in opened["context"].items():
                if k in CONTENT_FIELDS:
                    fields.setdefault(k, v)
                else:
                    ctx.setdefault(k, v)
            for k, v in opened["doc"].items():
                if not doc.get(k):
                    doc[k] = v
        else:
            fields = {**opened["context"], **fields}
            top = {**opened["doc"], **top}
    principal = content_key_principal(doc)
    payload = {"v": _PAYLOAD_VERSION, "context": fields, "doc": top}
    try:
        # Named to the key oracle as a read is: a writer given no key (a timer's job delegation,
        # an Add-only writer) seals to the collection's drop key for this row, rather than being
        # refused for want of a row to name (a timer's run was never recorded).
        with content_crypto.content_key_artifact(doc.get("root_id") or doc.get("id")):
            blob = content_crypto.encrypt_content(
                principal, json.dumps(payload).encode("utf-8"),
                collection_id=content_key_scope(doc), creator_id=doc.get("created_by"))
    except NOT_A_SEAL_FAILURE:
        raise
    except Exception as exc:
        logger.error("context field encryption failed (id=%s) — refusing to store plaintext",
                     doc.get("_key") or doc.get("id"), exc_info=True)
        raise ContentEncryptionError("context field encryption unavailable; refusing to persist plaintext") from exc
    ctx[SEALED] = {"p": principal, "blob": base64.b64encode(blob).decode("ascii")}
    _put_context(doc, ctx, as_string)


def unseal_content_fields(raw: dict) -> None:
    """Restore the sealed fields (`_unseal`), and give a platform operator or Search whose title
    this node cannot open the title of its definition in the platform's catalog."""
    _unseal(raw)
    ctx, as_string = _context_dict(raw)
    if ctx and not ctx.get("title") and _is_platform_operator(raw, ctx):
        from mantle.services.seed_provisioning.platform_operators import catalog_title
        title = catalog_title(str(raw.get("_key") or raw.get("id") or ""))
        if title:
            ctx["title"] = title
            _put_context(raw, ctx, as_string)


def _unseal(raw: dict) -> None:
    """Restore the sealed context keys and top-level fields for an authorized reader.

    Fails soft: a reader the key oracle will not serve (a background path with no acting
    principal, a row keyed elsewhere) gets the context without the fields and never an error — a
    missing title is visible, a failed read of a workspace is an outage. The sealed blob stays in
    that reader's context, so a save of what it read writes the fields back as they were sealed
    (`seal_content_fields` merges into a blob it can open and refuses one it cannot). 2026-10-29:
    the blob was taken out before the decrypt, and a background reader that then saved the row
    erased the sealed fields for good. A blob reveals nothing to a reader the oracle will not serve,
    and the feed and `_artifact_body` drop it."""
    ctx, as_string = _context_dict(raw)
    if not ctx or SEALED not in ctx:
        return
    sealed = ctx.get(SEALED) or {}
    try:
        opened = _open(sealed.get("p"), sealed.get("blob"), raw)
    except Exception:  # noqa: BLE001 — see the docstring
        logger.debug("context fields of %s stay sealed for this reader",
                     raw.get("_key") or raw.get("id"), exc_info=True)
        return
    ctx.pop(SEALED, None)
    for k, v in opened["context"].items():
        ctx.setdefault(k, v)
    for k, v in opened["doc"].items():
        if not raw.get(k):
            raw[k] = v
    _put_context(raw, ctx, as_string)


#: Document field carrying the collection's immutable origin root.
#:
#: Matches the vocabulary the lattice store already uses
#: (``db/content_cache.collection_key``), which takes ``origin_root`` as a
#: supplied value rather than resolving it. Same contract here.
ORIGIN_ROOT = "origin_root"


def content_key_principal(doc: dict) -> str:
    """The principal the content key roots at: the collection's origin root.

    ``db/content_cache.collection_key`` already sets the contract — it takes
    ``origin_root`` as a value and refuses an empty one. This matches it, so the two
    stores derive content keys the same way and neither needs a graph walk.

    Rooting at the origin root rather than ``created_by`` keeps ``created_by`` as pure
    provenance, correctable without touching a key: ``created_by`` is not part of the
    HKDF root or the AAD, so correcting it can never make a stored blob simultaneously
    underivable and unauthenticatable.

    A blob with no ``origin_root``/``content_key_principal`` field stays keyed to
    ``created_by`` — see ``scripts/migrate_encrypt_content``, which re-keys it onto
    the origin root.
    """
    origin_root = doc.get(ORIGIN_ROOT) or doc.get(CONTENT_KEY_PRINCIPAL)

    # A top-level artifact's `origin_root` is its own id (`lattice_api._stamp_origin_root`:
    # "top-level artifact IS the root"), so it is self-rooted. That is safe because
    # `KeyRequest.creator_id` (minting path only) lets the creator hold the key of the
    # artifact it is creating — key custody and the light cone's grant on
    # `(artifact_id, artifact_id)` then answer the same question. Per artifact, the key is
    # exactly as wide as the grant it came from, rather than one key per creator spanning
    # every top-level artifact they own.
    #
    # `decrypt_artifact_content` reads the per-doc `CONTENT_KEY_PRINCIPAL` stamped at write
    # time and never calls this function, so a blob already written under `created_by` keeps
    # that value and stays readable — only new writes take the origin-root path.
    if origin_root:
        return origin_root

    legacy = doc.get("created_by")
    if not legacy:
        # Neither root available: a missing key principal is a failed write.
        raise ContentEncryptionError(
            "no content key principal: the artifact carries neither "
            f"{ORIGIN_ROOT!r} nor 'created_by', so there is nothing stable to key "
            "its content to"
        )
    return legacy


def content_key_scope(doc: dict) -> str:
    """The collection the content-key grant check narrows to.

    One reader, used by both the encrypt and decrypt paths — they must agree. The scope decides
    which branch of `LightConeGrantVerifier.authorized` answers, and a blob written under one scope
    and read under another is a blob nobody can open.

    A member of a collection scopes to that collection, which is what makes sharing a collection
    reach its members' keys. A top-level artifact is its own scope: the light cone resolves a grant
    on it to `(artifact_id, artifact_id)`, so naming the artifact is what lets a grantee's own grant
    reach the key.

    The collection is the creation parent, stamped on the row when it is created
    (`CONTENT_KEY_SCOPE`), because reach follows the creation edge: a move is secondary
    containment, so the content stays under the key of the collection it was made in, and readers
    of the move target do not open it unless they reach the artifact. A row written before the
    stamp falls back to `collection_id`, the collection it was created in for every row a move has
    not touched.

    Server-derived, never caller-supplied — every value comes off the stored doc, so a caller
    cannot nominate the scope its key is checked against.
    """
    stamped = doc.get(CONTENT_KEY_SCOPE)
    if stamped:
        return stamped
    coll = doc.get("collection_id")
    if coll:
        return coll
    origin_root = doc.get(ORIGIN_ROOT) or doc.get(CONTENT_KEY_PRINCIPAL)
    if origin_root and origin_root == doc.get("id"):
        return origin_root
    return ""


def encrypt_artifact_content(doc: dict) -> None:
    """Envelope-encrypt an artifact doc's inline ``content`` in place.

    Keyed on the collection's origin root — see :func:`content_key_principal`, NOT
    on ``created_by``.

    Storage sees only ciphertext; the in-memory entity (used for indexing + API
    output) is untouched because the doc converters build a fresh dict. Idempotent
    via the ``content_encrypted`` flag.

    Failing the write is the correct trade: content encryption is a security
    control, and skipping it when it is unavailable would be a fail-open shape
    this codebase does not accept.
    """
    seal_content_fields(doc)
    if is_credential(doc):
        doc["content"], doc["content_encrypted"] = "", False
        return
    content = doc.get("content")

    # Addressed content never enters the document. The bytes are already in the CAS at
    # `cas/<sha256 of the plaintext>`, envelope-encrypted for their owner by
    # `content_service.put_bytes_encrypted`, so the row carries the ADDRESS and nothing else.
    # `decrypt_artifact_content` hydrates the body back on read, which is why indexing, recall
    # previews and `GET /artifacts/{id}` never had to learn where it lives. Measured on 71/dev
    # before this: 7.2 MB of 7.9 MB of doc bytes were artifact content; a 9,800-character body
    # now leaves a 981-byte row.
    if doc.get("content_ref"):
        doc["content"] = ""
        doc["content_encrypted"] = False
        return

    # Everything below is for rows written before the content tier, whose bytes exist nowhere else.
    # Clearing an unaddressed body here would destroy the only copy, and encrypting it is the
    # protection it has. The write path cannot reach this — `_store_content_in_s3` addresses every
    # body it stores — so it is a read-modify-write of existing data rather than a second way to put
    # content into the lattice.
    if not content or doc.get("content_encrypted"):
        return
    try:
        import base64
        try:
            from mantle.services import content_crypto
        except ImportError:
            from mantle.services import content_crypto
        principal = content_key_principal(doc)
        raw = content if isinstance(content, (bytes, bytearray)) else str(content).encode("utf-8")
        blob = content_crypto.encrypt_content(
            principal, raw,
            collection_id=content_key_scope(doc),
            # The encrypt path only: `decrypt_artifact_content` below does not pass
            # this, because on a read it would let anyone naming themselves the creator obtain a key.
            creator_id=doc.get("created_by"),
        )
        doc["content"] = base64.b64encode(blob).decode("ascii")
        doc["content_encrypted"] = True
        doc[CONTENT_KEY_PRINCIPAL] = principal
    except NOT_A_SEAL_FAILURE:
        raise
    except Exception as exc:
        logger.error(
            "artifact content encryption failed (id=%s) — refusing to store plaintext",
            doc.get("_key") or doc.get("id"),
            exc_info=True,
        )
        raise ContentEncryptionError(
            "content encryption unavailable; refusing to persist plaintext"
        ) from exc

def unseal_artifact_fields(raw: dict) -> None:
    """Restore an artifact doc's sealed fields for this reader, and leave its body as stored: what a
    list asked for without bodies opens (`GET /artifacts/visible?bodies=false`)."""
    from mantle.services.content_crypto import content_key_artifact
    with content_key_artifact(raw.get("root_id") or raw.get("id")):
        unseal_content_fields(raw)


def decrypt_artifact_content(raw: dict, *, strict: bool = True) -> None:
    # The artifact is named to the key oracle, so a grant on it alone opens it (`KeyRequest`).
    from mantle.services.content_crypto import content_key_artifact
    with content_key_artifact(raw.get("root_id") or raw.get("id")):
        unseal_content_fields(raw)
        if is_credential(raw):
            raw["content"], raw["content_encrypted"] = "", False
            return
        _decrypt_body(raw, strict=strict)
    if raw.get("content") and not raw.get("content_encrypted"):
        # A body opened for this request's reader: a receipt when that is someone else's
        # content, read through a grant (`read_receipts`).
        from mantle.db import read_receipts
        read_receipts.note(raw)


def _denied(exc: BaseException):
    """The key-custody denial behind ``exc`` (itself, or what it was raised from), else None."""
    seen = 0
    while exc is not None and seen < 8:
        if isinstance(exc, KeyCustodyDenied):
            return exc
        exc, seen = exc.__cause__ or exc.__context__, seen + 1
    return None


#: Bodies no candidate key opened, by (content ref, candidates): each is tried again after its wait.
_unopened = Backoff()


def _decrypt_body(raw: dict, *, strict: bool = True) -> None:
    """Decrypt an artifact doc's inline ``content`` in place if flagged.

    A failed decrypt must never leave ``content`` holding ciphertext with the
    ``content_encrypted`` flag cleared: a caller that then saves the entity back would have
    ``encrypt_artifact_content`` see unflagged content and encrypt the ciphertext a second
    time, making the original plaintext unrecoverable. Two guards close this: ``Artifact``
    models ``content_encrypted`` so the flag survives a round trip through ``from_dict``,
    and this function never hands ciphertext back as content.

    ``strict=True`` (single-artifact reads) raises, so the caller gets an error
    instead of ciphertext dressed as plaintext. ``strict=False`` (list/stream
    paths, where one bad row must not fail the whole page) drops the content and
    keeps the flag set, so the row is visibly incomplete rather than silently wrong.

    Nor does it hand back *unauthenticated* bytes: the decrypt is made with
    ``require_encrypted=True``, so a flagged doc whose blob carries no MEC1 magic is an
    error rather than a passthrough — see the comment at the call below.
    """
    # The bytes come from the CAS. `encrypt_artifact_content` keeps addressed content out of the
    # document, so a row with a `content_ref` carries no body and this is where it comes back.
    # Hydrating at the boundary rather than at each call site is what keeps indexing, previews and
    # `GET /artifacts/{id}` reading `artifact.content` without learning where it lives.
    #
    # The read is authorized, not merely addressed: `get_bytes_decrypted` demands the envelope
    # this artifact's own write sealed, and `FileContentCache` verifies the bytes against the
    # address on the way out. A ref edited to name another object yields an error, not bytes.
    ref = raw.get("content_ref")
    if ref and not (raw.get("content") or ""):
        # ── the WRITE keys on the collection; the READ must try that too ────────────────────
        # `encrypt_artifact_content` seals under `content_key_principal` — "the collection's
        # origin root ... NOT on `created_by`" — while this read asked for
        # `CONTENT_KEY_PRINCIPAL or created_by`. The two agree only when `origin_root` is stamped.
        #
        # Measured 2026-08-25 on 71/home: the 310,003 bulk-ingested Wikipedia artifacts carry
        # `collection_id` and NO `origin_root`, so the read asked for `created_by` (`54eaa8aa`,
        # ember-source) and the envelope had been sealed under `stage.1.grammar`. Every body failed
        # to hydrate, and the error read `GrantDenied` — a grant on `created_by` was minted to
        # chase it and changed nothing, because that principal has no master key at all. Opening
        # the same blob under the collection returned 16,116 bytes on the first try.
        #
        # Ordered candidates rather than one guess: the stamped principal is authoritative when it
        # is there, the collection scope is what the writer actually used, and `created_by` stays
        # last for the rows `content_key_principal` describes as keyed to `created_by`. A wrong
        # candidate raises and the next is tried; none of them can
        # return the wrong plaintext, because AES-GCM authenticates.
        scope = content_key_scope(raw)
        candidates = []
        for candidate in (raw.get(CONTENT_KEY_PRINCIPAL), scope, raw.get("created_by")):
            if candidate and candidate not in candidates:
                candidates.append(candidate)
        from mantle.services.content_crypto import refuse_a_narrowed_read
        try:
            refuse_a_narrowed_read()
        except KeyCustodyDenied as exc:
            # A narrowed delegation reads the artifact without its body: the refusal already
            # logged its source at debug, so it is no failure to warn about here.
            if strict:
                raise ContentDecryptionError(
                    f"artifact content is addressed at {ref} but this reader opens no key"
                ) from exc
            raw["content"] = ""
            return
        # A body no candidate opened is not tried again at once: every read of it would fail the
        # same way, and the Board's reads met 33 such bodies about four times a second on prod,
        # each with a traceback (B-9192). It is tried again after its wait, so a key that arrives
        # opens it then.
        unopened = (ref, tuple(candidates))
        held = _unopened.waiting(unopened)
        if held is not None:
            if strict:
                raise ContentDecryptionError(
                    f"artifact content is addressed at {ref} but could not be read: {held}")
            raw["content"] = ""
            return
        try:
            from mantle.services.content_service import get_bytes_decrypted
            context = raw.get("context")
            if isinstance(context, str):
                try:
                    context = json.loads(context)
                except (TypeError, ValueError):
                    context = {}
            content_key = (context or {}).get("content_key") if isinstance(context, dict) else None
            first = None
            for principal in candidates:
                try:
                    # `probing=True`: a miss here is EXPECTED — that is what an ordered
                    # candidate list means. Without it every read of a body whose first
                    # candidate misses logged an ERROR with a traceback, so a node with zero
                    # actual failures still emitted one error per read (744 in a day here).
                    # The real failure is still reported: the FIRST candidate's is re-raised
                    # below, since the first is the authoritative one (the stamped principal,
                    # else the scope the writer used); a later candidate's miss says only that
                    # it was the wrong owner. The WARNING under it names the artifact.
                    raw["content"] = get_bytes_decrypted(
                        content_key or "", principal, cas_ref=ref, collection_id=scope,
                        probing=True,
                    ).decode("utf-8")
                    first = None
                    break
                except Exception as attempt:  # noqa: BLE001 — try the next candidate
                    first = first or attempt
            if first is not None:
                raise first
            _unopened.cleared(unopened)
        except Exception as exc:
            # An unreadable body is not an empty one. `strict` carries the same meaning it does
            # below: a single-artifact read raises rather than hand back a document that looks
            # like it has no content, and a list page drops the body so the row is visibly
            # incomplete instead of silently wrong.
            if _denied(exc):
                # A body this reader holds no grant to open is a miss, not a fault: one line, no
                # traceback. A listing pays for it on every call, so a traceback per body per
                # candidate was most of a busy node's log and CPU (B-9063).
                logger.info("content not opened for this reader (id=%s): %s",
                            raw.get("_key") or raw.get("id"), _denied(exc))
            elif _unopened.failed(unopened, f"{type(exc).__name__}: {exc}"):
                logger.warning("content hydration failed for %s from %s; tried again after a "
                               "wait, up to every %.0f s", raw.get("_key") or raw.get("id"), ref,
                               _unopened.most, exc_info=True)
            if strict:
                raise ContentDecryptionError(
                    f"artifact content is addressed at {ref} but could not be read: {exc}"
                ) from exc
            raw["content"] = ""
        return

    if not raw.get("content_encrypted"):
        return

    # Which principal this blob was keyed under. New blobs record it explicitly;
    # a blob with no such field is keyed under `created_by`, so fall back to that.
    #
    principal = raw.get(CONTENT_KEY_PRINCIPAL) or raw.get("created_by")
    try:
        import base64
        try:
            from mantle.services import content_crypto
        except ImportError:
            from mantle.services import content_crypto
        blob = base64.b64decode(raw.get("content") or "")
        raw["content"] = content_crypto.decrypt_content(
            principal, blob, collection_id=content_key_scope(raw),
            # `require_encrypted=True` because this branch is only reached when the doc
            # ITSELF asserts `content_encrypted`. Without it, `decrypt_content`'s
            # "no MEC1 magic → return the bytes unchanged" compatibility path would be an
            # unauthenticated downgrade *here*: an attacker with store-write access could
            # replace authenticated ciphertext with chosen plaintext and have it served
            # as artifact content, with no tag to fail. That compatibility path is
            # legitimate for `content_service.get_bytes_decrypted` — S3 objects predating
            # envelope encryption genuinely carry no flag and no magic — but this caller
            # has already been told the blob is encrypted, so a blob that isn't means
            # tampering or corruption, and either way it must fail rather than be served.
            require_encrypted=True,
        ).decode("utf-8")
        raw["content_encrypted"] = False
    except NOT_A_SEAL_FAILURE as exc:
        # A key this reader may not hold goes to a strict caller as it is; on a list, the row
        # drops its content like any other it cannot open. A busy store is retried, never dropped.
        if strict or not isinstance(exc, KeyCustodyDenied):
            raise
        logger.warning("artifact content not opened for this reader (id=%s): %s",
                       raw.get("_key") or raw.get("id"), exc)
        raw["content"] = None
        raw["content_encrypted"] = True
    except Exception as exc:
        logger.error("failed to decrypt artifact content (id=%s)",
                     raw.get("_key") or raw.get("id"), exc_info=True)
        if strict:
            raise ContentDecryptionError(
                f"artifact {raw.get('_key') or raw.get('id')} content could not be decrypted"
            ) from exc
        # Non-strict: never surface ciphertext as content, and leave
        # content_encrypted set so a write-back cannot double-encrypt.
        raw["content"] = None
        raw["content_encrypted"] = True


#: The lifecycle event names the change feed is defined over.
#:
#: Enumerated here, at the boundary that emits two of the three, because the set is the contract a
#: subscriber filters on and `tests/test_change_feed_is_complete_by_construction.py` checks the
#: tree against. A fourth name arriving without appearing here means a subscriber cannot know to
#: ask for it.
CREATED = "artifact.created"
UPDATED = "artifact.updated"
DELETED = "artifact.deleted"
CHANGE_EVENTS = (CREATED, UPDATED, DELETED)


def _row_place(conn, artifact_id) -> tuple:
    """The `(_origin, _seq)` the artifact's row holds, read in the write that announces it (or
    once it committed), so its event carries its place on the durable feed (`row_feed`); (None,
    None) when it cannot be read."""
    if conn is None or not artifact_id:
        return None, None
    try:
        cx = conn.conn() if hasattr(conn, "conn") else conn.read()
        row = cx.execute("SELECT _origin, _seq FROM vertex WHERE id = ?",
                         (str(artifact_id),)).fetchone()
    except Exception:
        return None, None
    if row is None or row[0] is None or row[1] is None:
        return None, None
    return str(row[0]), int(row[1])


def emit_artifact_change(entity, event_name: str, *, conn=None) -> None:
    """Emit a change event for an artifact write.

    Given `conn`, called inside the write it announces: the event's log row commits with that
    write, so the log's order is the commit order, and the mesh nudge and the delivery follow the
    commit. Without it, called once the write has committed.

    Every artifact create and update goes through the store adapter's create/update functions, so
    emitting HERE makes those two complete by construction — "everything is an artifact, and
    deserves an event". No such write is silent, including raw ones (the Person card, provisioning,
    seeds).

    **Deletes are emitted one layer up**, by the services: a delete arrives at this boundary as an
    id, after the doc it names is already gone,
    so the container the event has to be addressed to is no longer readable from anything this
    function is given. The service holds that context and emits there
    (`workspace_service._emit_event`, `collection_service._emit`). The consequence is that delete
    coverage is discipline where create/update coverage is construction, which is exactly why the
    guard test enumerates the delete sites rather than trusting them.

    Best-effort: a failed emit never breaks the write. The write is the fact; the event is the
    announcement of it, and an announcement that cannot be made must not undo what it was
    announcing.

    **The announcement carries no body.** `encrypt_artifact_content` above encrypts a fresh doc
    dict, so the entity handed to this function still holds its plaintext `content` — encrypting
    for storage does nothing for the copy that leaves through here. The descriptor is built with
    `event_bus.redacted_artifact`, which is the same rule `event_bus.publish_event` enforces at
    the seam; applying it here as well means the plaintext never leaves this function, so no
    future emit path can reach the bus with it still attached. A subscriber that needs the bytes
    reads them back through `decrypt_artifact_content`, where custody is checked.
    """
    def nudge() -> None:
        try:
            from mantle.mesh import rounds
            rounds.nudge()      # the mesh's next sync round starts now, not on its timer
        except Exception:
            logger.debug("mesh nudge failed (%s)", event_name, exc_info=True)

    if conn is not None:
        conn.after_commit(nudge)
    else:
        nudge()
    try:
        from mantle.events import event_bus
        d = entity.to_dict() if hasattr(entity, "to_dict") else dict(entity)
        container = d.get("collection_id") or d.get("root_id") or d.get("id") or ""
        # Read from the plaintext before redaction: a type's subscriber paths may name sealed
        # context, and the descriptor that leaves carries only the ids they resolve to.
        from mantle.services.type_offers import default_subscribers
        origin, seq = _row_place(conn, d.get("id"))
        event_bus.emit_artifact_event_sync(
            container, event_name, {"artifact": event_bus.redacted_artifact(d)},
            actor_id=d.get("modified_by") or d.get("created_by"),
            subscribers=default_subscribers(d, event_name),
            conn=conn, origin=origin, seq=seq,
        )
    except Exception:
        logger.debug("artifact event emit failed (%s)", event_name, exc_info=True)


__all__ = [
    "ContentEncryptionError", "ContentDecryptionError",
    "CONTENT_KEY_PRINCIPAL", "CONTENT_KEY_SCOPE", "ORIGIN_ROOT",
    "CREATED", "UPDATED", "DELETED", "CHANGE_EVENTS",
    "content_key_principal", "content_key_scope", "encrypt_artifact_content", "decrypt_artifact_content",
    "emit_artifact_change",
]
