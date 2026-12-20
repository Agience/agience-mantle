"""Mantle's data layer over the lattice — the store itself, not a surface over one.

Mantle is the standalone database: one SQLite file plus FS-CAS content, opened in-process, with
no external DB process.

Two behaviours are deliberately deferred: `_emit_artifact_change` (the change-event wire the
stream router reads) and per-principal inline content encryption — the lattice keys content on
the collection origin-root (`FileContentCache`, P9.3), and reconciling the two is §6d gap 4.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Type, TypeVar

#: Module logger. `query_documents(unreadable="skip")` is the only user: a skipped document is a
#: fact the store noticed and the caller may not repeat, so it is said once here as well.
_log = logging.getLogger(__name__)

#: The one attenuation operator's column form. Safe to import at module scope from the data
#: layer: `mantle.attenuation` is stdlib-only and imports nothing else in `mantle` — that
#: dependency floor exists precisely so the enforcement points below the service layer can
#: reach it. Aliased with a leading underscore so it does not join this module's public
#: surface (`__all__`).
from mantle.attenuation import propagates as _propagates

#: Where the store lives when nobody says — `<BASE_DIR>/.data/mantle-lattice.db`, absolute.
#: `mantle.config` is stdlib-only and imports nothing else in `mantle`, the same floor
#: `mantle.attenuation` sits on, so the embeddable surface can reach it. Re-exported (not
#: re-spelled) because `db/backend.py` needs the same answer: one constant, two readers.
from mantle.config import DEFAULT_LATTICE_PATH  # noqa: F401  (re-export for db.backend)

try:                                    # both path styles, like the rest of the lattice package
    from mantle.db import open_lattice
except ImportError:                     # mantle dir itself on the path
    from mantle.db import open_lattice

#: The one reading of a doc that carries no `state` — see `db/constants.STATE_WHEN_ABSENT`. The
#: lineage predicates below match on it rather than on `doc.get("state")` so a stateless doc is
#: resolved the same way here, in the entity layer, and in the index segment map.
from mantle.db.constants import state_of

#: Raised by `graph.edges_of` when more edges exist than it was allowed to return. Imported by
#: NAME rather than caught as `Exception`, because several readers below deliberately absorb a
#: failed edge read (an unreadable row withholds reach — fail-closed) and truncation is the one
#: failure where absorbing it produces a WRONG answer rather than a conservative one. Every
#: `except Exception` around an `edges_of` call in this module re-raises this first.
from mantle.db.edge import EdgesTruncated
from mantle.db import reach_journal as _journal
# Stdlib-only module (it says so), so importing it here adds no cycle. Needed as an
# `except` clause, which cannot be satisfied by a lazy in-function import.
from mantle.services.acting_principal import KeyCustodyDenied as _KeyCustodyDenied

try:
    from mantle.entities.artifact import Artifact as ArtifactEntity
except ImportError:
    from mantle.entities.artifact import Artifact as ArtifactEntity

try:                                    # the SHARED persistence boundary (crypto + change events)
    from mantle.db import doc_boundary as _boundary
except ImportError:
    from mantle.db import doc_boundary as _boundary

T = TypeVar("T")

# ─────────────────────────────────────────────────────────────────────────────
# Ordering keys — ported verbatim from db.store (pure math; no store in them).
# ─────────────────────────────────────────────────────────────────────────────
_ALPH = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def after_key(a: Optional[str]) -> str:
    """Return a key strictly greater than *a* (or 'U' if None)."""
    if not a:
        return "U"
    last = _ALPH.find(a[-1])
    if last == -1 or last == len(_ALPH) - 1:
        return a + "U"
    return a[:-1] + _ALPH[last + 1]


def mid_key(a: Optional[str], b: Optional[str]) -> str:
    """Return a key strictly between (a, b); `None` is the open end on either side.

    Keys are base-62 fractions read digit by digit, so a midpoint always exists unless `b` is
    `a` followed only by zeros; then the key after `a` is returned."""
    if a is None and b is None:
        return "U"
    lo = a or ""
    if b is not None and b <= lo:
        return after_key(a)

    def between(x: str, y: Optional[str]) -> str:
        if y is not None:
            n = 0
            while n < len(y) and (x[n] if n < len(x) else "0") == y[n]:
                n += 1
            if n == len(y):
                return after_key(x or None)
            if n:
                return y[:n] + between(x[n:], y[n:])
        dx = _ALPH.find(x[0]) if x else 0
        dy = _ALPH.find(y[0]) if y is not None else len(_ALPH)
        if dy - dx > 1:
            return _ALPH[(dx + dy) // 2]
        if y is not None and len(y) > 1:
            return y[0]
        return _ALPH[dx] + between(x[1:], None)

    return between(lo, b)


# ─────────────────────────────────────────────────────────────────────────────
# The standalone db handle
# ─────────────────────────────────────────────────────────────────────────────
class LatticeDatabase:
    """The `db` the routers pass around — Mantle's OWN store, opened in-process.

    One SQLite file (artifacts + graph, single `LatticeConn`, one proper-time sequence) + FS-CAS
    content beside it. No server, no external process — this handle IS the standalone database."""

    def __init__(self, path: str, *, origin: str, leaves: int = None):
        kwargs = {"origin": origin}
        if leaves is not None:
            kwargs["leaves"] = leaves
        L = open_lattice(path, **kwargs)
        self.artifacts = L.artifacts
        self.graph = L.graph
        self.conn = L.db
        self.origin = L.origin

    def close(self) -> None:
        """Closes the store's connections in every thread that opened one."""
        self.conn.close()


def refuse_default_under_pytest(explicit: bool) -> None:
    """Under pytest, the node's default store is never opened (review 23): it is the developer's
    real one, under `<repo>/.data/`. A test names its store, with `MANTLE_LATTICE_PATH` or a path,
    and a test that names none is refused here rather than reaching it by accident, whether or not
    it runs under this repo's pytest config."""
    import sys
    if not explicit and "pytest" in sys.modules:
        raise RuntimeError(
            "refusing to open the default store under pytest: set MANTLE_LATTICE_PATH, or pass a "
            "path, to a store of the test's own")


def open_database(path: Optional[str] = None, *, origin: Optional[str] = None) -> LatticeDatabase:
    """Open (or create) standalone Mantle's database. Env-configurable, zero external processes.

    The startup log always names the resolved, absolute database path alongside the encryption
    key, nonce secret, issuer, and URIs it already logs — the path that decides what this node
    actually serves is as visible at boot as everything else that matters.
    """
    refuse_default_under_pytest(bool(path or os.getenv("MANTLE_LATTICE_PATH")))
    raw = path or os.getenv("MANTLE_LATTICE_PATH", str(DEFAULT_LATTICE_PATH))
    resolved = os.path.abspath(os.path.expanduser(str(raw)))
    origin = origin or os.getenv("MANTLE_ORIGIN") or os.getenv("EMBER_NODE_ID") or "mantle"

    if raw == str(DEFAULT_LATTICE_PATH):
        # The default names a directory nobody has necessarily created yet — `.data/` is runtime
        # state, not a checked-in directory. SQLite will not create it, and the failure is an
        # opaque "unable to open database file". A caller who supplied a path gets no such
        # courtesy: a typo there should surface as a missing directory, not become one.
        os.makedirs(os.path.dirname(resolved), exist_ok=True)

    exists = os.path.exists(resolved)
    size = os.path.getsize(resolved) if exists else 0
    logging.getLogger("mantle.db").info(
        "lattice store: %s (%s, %.1f MB) origin=%s  [MANTLE_LATTICE_PATH=%s]",
        resolved, "existing" if exists else "NEW — will be created",
        size / 1048576.0, origin, os.getenv("MANTLE_LATTICE_PATH") or "<unset, using default>")
    # Only when the DEFAULT is what opened — a caller that passed `path` said which store it
    # meant, and an env var it never consulted is not news.
    if not path and not os.getenv("MANTLE_LATTICE_PATH"):
        logging.getLogger("mantle.db").warning(
            "MANTLE_LATTICE_PATH is unset — falling back to the install-root default %s. It does "
            "not follow the working directory, so it is the same store from wherever this node is "
            "started; if it is not the store you meant, this node will come up healthy and serve "
            "an empty universe.", resolved)
    return LatticeDatabase(resolved, origin=origin)


# ─────────────────────────────────────────────────────────────────────────────
# doc ↔ entity mapping (the lattice keeps `id` directly — no `_key` indirection)
# ─────────────────────────────────────────────────────────────────────────────
def _strip_nones(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_nones(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_strip_nones(v) for v in obj if v is not None]
    return obj


#: A grant's fields sealed under the node's key (`db/node_seal`).
GRANT_SEALED_FIELDS = ("target_entity", "name", "notes")
#: Under principal custody, a grant's fields sealed to its grantor and grantee instead
#: (`principal_custody.seal_to`), kept in the doc under `PRINCIPAL_SEALED`.
PRINCIPAL_SEALED_FIELDS = ("name", "notes")
PRINCIPAL_SEALED = "principal_sealed"


def to_lattice_doc(entity: Any) -> Dict[str, Any]:
    """Entity → lattice doc. Mirrors `to_store_doc` minus the `_key` rename. Artifact content is
    envelope-encrypted at this boundary via the shared `db.doc_boundary` implementation — same
    MEC1 wire format and origin-root key principal as the store path, so the security posture is
    independent of which store is in use."""
    ent_type = getattr(entity, "PREFIX", None)
    if hasattr(entity, "to_dict") and callable(entity.to_dict):
        doc = entity.to_dict()
    elif isinstance(entity, dict):
        doc = dict(entity)
    else:
        doc = {k: v for k, v in entity.__dict__.items() if not k.startswith("_")}
    if not ent_type:
        raise ValueError("to_lattice_doc: unable to resolve entity type (PREFIX)")
    doc = _strip_nones(doc)
    doc["_type"] = ent_type
    if ent_type == "Artifact":
        _boundary.encrypt_artifact_content(doc)
    elif ent_type == "Grant":
        # An invite's address, and a grant's name and notes, under the node's key
        # (`db/node_seal`): read for a claimant who holds no grant yet, written by paths with no
        # person's key. 2026-10-30: all three were plain text in the store.
        from mantle.db import node_seal
        kept = getattr(entity, "_node_sealed", None)
        if kept:
            # Read but not opened on this node (`from_lattice_doc`): written back as it was, and a
            # write that sets a sealed field is refused rather than allowed to overwrite it.
            doc[node_seal.SEALED] = kept
        # The authority ledger carries an invite's target as a digest (`reach_journal`), taken
        # here while the address is still in hand: the stored field is sealed below.
        from mantle.db import reach_journal
        if doc.get("grantee_type") == "invite" and doc.get("target_entity"):
            doc["target_digest"] = reach_journal.target_digest(doc.get("target_entity_type"),
                                                               doc.get("target_entity"))
        elif doc.get("grantee_type") == "invite" and getattr(entity, "target_digest", None):
            # An invite applied from Origin's ledger carries its target as the digest alone (no
            # address ever reaches Mantle): kept as Origin stated it (review 19).
            doc["target_digest"] = entity.target_digest
        _seal_to_principals(doc, getattr(entity, "_principal_sealed", None))
        node_seal.seal_fields(doc, GRANT_SEALED_FIELDS)
    return doc


def _seal_to_principals(doc: dict, kept: Optional[dict]) -> None:
    """Under principal custody, seal a grant's name and notes to its grantor and grantee, each
    with a custody key; an invite's are read by a claimant on no grant, and a party with no key
    could not read them, so those stay for the node's seal. With no name or notes in hand, the
    boxes read but not opened (`kept`) are written back as they were."""
    from mantle.search.mantle import principal_custody
    held = principal_custody.store()
    if held is None or doc.get("grantee_type") == "invite":
        return
    plain = {k: doc[k] for k in PRINCIPAL_SEALED_FIELDS if doc.get(k) not in (None, "")}
    boxes = (held.seal_to(str(doc.get("id")), plain, (doc.get("granted_by"), doc.get("grantee_id")))
             if plain else kept)
    if boxes:
        for k in plain:
            doc.pop(k)
        doc[PRINCIPAL_SEALED] = boxes


# Lattice-internal columns that must never leak into an entity.
_LATTICE_INTERNAL = ("_origin", "_seq", "_rev", "_fp", "_type")


def from_lattice_doc(raw: Optional[Dict[str, Any]], cls: Type[T], *, strict: bool = True) -> Optional[T]:
    if not raw:
        return None
    doc = {k: v for k, v in raw.items() if k not in _LATTICE_INTERNAL}
    # Single read chokepoint — every artifact read funnels through here, so all callers see
    # plaintext (or a loud failure; never ciphertext dressed as content).
    if getattr(cls, "PREFIX", None) == "Artifact":
        _boundary.decrypt_artifact_content(doc, strict=strict)
    elif getattr(cls, "PREFIX", None) == "Grant":
        from mantle.db import node_seal
        node_seal.unseal_fields(doc)
        kept = doc.pop(node_seal.SEALED, None)        # present only when it would not open here
        boxes = doc.pop(PRINCIPAL_SEALED, None)
        if boxes:
            from mantle.search.mantle import principal_custody
            held = principal_custody.store()
            opened = held.open_sealed(str(doc.get("id")), boxes) if held is not None else None
            doc.update(opened or {})
        entity = cls.from_dict(doc)
        if kept:
            entity._node_sealed = kept
        if boxes and not opened:
            entity._principal_sealed = boxes          # written back as it was (`to_lattice_doc`)
        return entity
    return cls.from_dict(doc)


# ─────────────────────────────────────────────────────────────────────────────
# Artifact CRUD — same names + `db`-first signatures as db.store
# ─────────────────────────────────────────────────────────────────────────────
def _stamp_origin_root(db: LatticeDatabase, entity: ArtifactEntity) -> None:
    """Stamp `origin_root` by inheriting it from the parent collection (store-identical), falling
    back to a one-time lineage walk for a legacy parent. A top-level artifact is its own root."""
    if getattr(entity, "origin_root", None):
        return
    collection_id = getattr(entity, "collection_id", None)
    if not collection_id:
        entity.origin_root = getattr(entity, "id", None)     # top-level artifact IS the root
        return
    try:
        parent = db.artifacts.get_artifact(collection_id)
        inherited = (parent or {}).get("origin_root")
        if inherited:
            entity.origin_root = inherited
            return
        entity.origin_root = get_origin_root(db, collection_id)   # legacy parent: walk once
    except Exception:
        pass                                   # unstamped is VISIBLE; never guess a principal


def cosigned_write(db: LatticeDatabase, fn: Callable[[], T]) -> T:
    """`fn`, which makes all its writes in one write transaction it opens, co-signed as one store
    call (`seq.cosigned`): a change to reach it makes is asked of Origin with no lock held, and if
    what it depends on changed meanwhile `fn` is run again, so it must make the same writes each
    time it runs. Inside a caller's own write it joins that transaction and runs once."""
    from mantle.db import seq as _seq
    conn = db.conn
    return _seq.cosigned(lambda _args: conn)(fn)()


def _announce(db: LatticeDatabase, entity: Any, event_name: str, body: Callable[[], T]) -> T:
    """`body`'s writes and the event that announces them (`doc_boundary.emit_artifact_change`) in
    one write transaction: the event's log row commits with the writes, so the log's order is the
    order writes commit in, and the event is delivered once they commit. A transaction that rolls
    back announces nothing.

    The transaction is co-signed as one store call (`cosigned_write`), so `body` must make the
    same writes each time it runs."""
    conn = getattr(db, "conn", None)
    if not hasattr(conn, "before_commit"):
        result = body()
        _boundary.emit_artifact_change(entity, event_name)
        return result

    def write() -> T:
        with conn.write():
            result = body()
            _boundary.emit_artifact_change(entity, event_name, conn=conn)
        return result

    return cosigned_write(db, write)


def _zoned(db: LatticeDatabase, entity: ArtifactEntity) -> None:
    """The grants the sharing zones covering a new artifact owe it (`services.zones`)."""
    from mantle.services import zones
    if entity.content_type in (_GRANT_CT, zones.ZONE):
        return
    zones.apply_on_create(db, to_lattice_doc(entity), creator=str(entity.created_by or ""))


def _zone_writer(db: LatticeDatabase, entity: ArtifactEntity) -> None:
    """A sharing zone is written only by a caller who could make its grants (`zones.require_writer`)."""
    from mantle.services import zones
    if entity.content_type == zones.ZONE:
        zones.require_writer(db, to_lattice_doc(entity))


def create_artifact(db: LatticeDatabase, entity: ArtifactEntity, *,
                    own_key: bool = False) -> ArtifactEntity:
    """Write a new artifact. A type with `on_create` field rules takes its values from the
    artifacts its collection is edged to, in the same transaction as the write
    (`services.on_create`). A type that declares its fields refuses a create they refuse
    (`on_create.guard_types`). The create is announced once it commits.

    ``own_key`` makes the artifact its own seal boundary: its content is keyed under its own key,
    not its collection's, so a reach to it opens that key and no other in its collection. Only
    the server sets it (`services.on_create` for the part it makes)."""
    from mantle.core import generation
    from mantle.services import on_create, workflow
    if generation.stated():
        entity.generation = generation.stated()
    on_create.strip_stamps(db, entity)
    flow = workflow.check_create(entity, db)
    _zone_writer(db, entity)
    rules = on_create.rules_for(entity)
    _stamp_origin_root(db, entity)
    # The content key follows the creation parent, fixed now: a later move does not re-key.
    # Never taken from the caller: the collection it is created in, or itself with `own_key`.
    entity.content_key_scope = (str(entity.id) if own_key
                                else getattr(entity, "collection_id", None) or None)
    if own_key:
        from mantle.services.content_crypto import mint_own_key
        mint_own_key(str(entity.id))
    if rules:
        def put() -> None:
            after_put = on_create.apply_on_create(db, entity, rules)
            on_create.guard_types(db, entity)
            db.artifacts.put_artifact(to_lattice_doc(entity))
            workflow.after_create(db, entity, flow)
            _zoned(db, entity)
            for step in after_put:
                step()
        _announce(db, entity, _boundary.CREATED, put)
    else:
        on_create.guard_types(db, entity)

        def put_plain() -> None:
            db.artifacts.put_artifact(to_lattice_doc(entity))
            workflow.after_create(db, entity, flow)
            _zoned(db, entity)
        _announce(db, entity, _boundary.CREATED, put_plain)
    from mantle.services.content_crypto import mint_holder_key
    mint_holder_key(entity)        # a collection's own key and Add seal, from its creation
    return entity


def get_artifact(db: LatticeDatabase, artifact_id: str, *, strict: bool = True) -> Optional[ArtifactEntity]:
    """Fetch a single artifact version by its id (version id). A drop (`content_dropped`) that
    this caller can read is re-keyed under its collection key, as this caller, the first time,
    and then indexed as this caller (`_rekey_drop`)."""
    raw = db.artifacts.get_artifact(artifact_id)
    entity = from_lattice_doc(raw, ArtifactEntity, strict=strict)
    if raw and raw.get("content_dropped") and entity is not None and not _REKEYING.get():
        _rekey_drop(db, raw, entity)
    return entity


import contextvars as _contextvars  # noqa: E402

_REKEYING: _contextvars.ContextVar[bool] = _contextvars.ContextVar("lattice_rekeying_drop",
                                                                   default=False)


def _rekey_drop(db: LatticeDatabase, raw: dict, entity: Any) -> None:
    """The reader who just opened a drop re-keys it under the collection key, and indexes it as
    themselves. Failing here leaves the drop as it was, for the next reader."""
    token = _REKEYING.set(True)
    try:
        from mantle.system import rekey_collections as rk

        outcome = rk.rekey_one(db, raw, rk.Cas.default(), as_caller=True)
        if outcome != "rekeyed":
            return
        try:
            from mantle.search.ingest.pipeline_unified import enqueue_index_artifact
            from mantle.services.acting_principal import current_acting_principal

            reader = current_acting_principal()
            enqueue_index_artifact(entity, entity.collection_id,
                                   tenant_id=reader.principal_id if reader else None)
        except Exception:  # noqa: BLE001 — indexing is retried as any other
            _log.warning("a re-keyed drop %s was not queued for indexing", raw.get("id"),
                           exc_info=True)
    except Exception:  # noqa: BLE001 — the drop stays a drop
        _log.warning("drop %s not re-keyed on read", raw.get("id"), exc_info=True)
    finally:
        _REKEYING.reset(token)


#: NOT `Optional`. The annotation said this could
#: return `None` and the body never could: one `return entity`, no error path. **Eight guards
#: across three files were written against that promise and not one of them could fire.**
#:
#: The guards were individually reasonable; the defect was one level down. A signature that
#: advertises a failure mode the body cannot produce does not make callers safer — it makes them
#: write dead code that reads as error handling.
#:
#: And it did not even cover the real failure: if `put_artifact` ever returned without
#: persisting, `is None` would not have caught it either. The only failure that reaches a client
#: is `put_artifact` RAISING, which propagates past every one of those guards.
def _content_changed(db: LatticeDatabase, entity: ArtifactEntity) -> bool:
    """Does writing `entity` change its artifact's CONTENT — the body, or anything the store seals
    (`doc_boundary.versioned_view`: every context key but the structural and the server's
    bookkeeping, and the writer-supplied top-level fields)? A progress update or a completed
    upload's digest cuts no version; a new description or tag does.
    Compared in plaintext, as this reader opens the stored version: a sealed field cannot be compared
    sealed. A prior version this reader cannot open is left to the store's own `content_ref` rule.
    Inside `on_create.reading_prior` it is the version the write's guards read."""
    from mantle.services.on_create import opened_prior
    _, before = opened_prior(db, entity.id)
    if before is None:
        return False
    after = entity.to_dict()
    if (before.get("content_ref") or None) != (after.get("content_ref") or None):
        return True
    if not after.get("content_ref") and (before.get("content") or "") != (after.get("content") or ""):
        return True

    return _boundary.versioned_view(before) != _boundary.versioned_view(after)


class VersionMismatch(Exception):
    """An `If-Match` precondition that does not hold: the artifact is not at the version named.
    `current` is its version tag now, or None when it is absent."""

    def __init__(self, current: Optional[str]):
        super().__init__("the artifact is not at the version named")
        self.current = current


def version_tag(db: LatticeDatabase, artifact_id: str) -> Optional[str]:
    """The artifact's version as a strong entity tag, or None when it is absent.

    Every authored write gives the row a new `(_origin, _seq)`, so the tag moves exactly when the
    row is rewritten. It is a digest of that pair, quoted, so it names a version and says nothing
    about the node that wrote it. A change to the artifact's edges alone does not move it."""
    v = db.artifacts.version_of(artifact_id)
    if v is None:
        return None
    raw = "%s:%s" % (v[0] or "", v[1] if v[1] is not None else "")
    return '"%s"' % hashlib.blake2b(raw.encode("utf-8"), digest_size=12).hexdigest()


def _version_in(tag: str) -> str:
    """The version a listed tag names, as `version_tag` writes it.

    A compressing proxy rewrites the tag of the response it encodes: it weakens it (`W/"v"`) or
    appends the coding (`"v-gzip"`), and passes `If-Match` back unchanged. Mantle issues only
    strong hex digests, which hold no `-`, so either form names version `v`."""
    if tag.startswith("W/"):
        tag = tag[2:]
    inner = tag.strip('"').split("-", 1)[0]
    return '"%s"' % inner


def tag_matches(header: str, current: Optional[str]) -> bool:
    """Whether an `If-Match` header holds for `current` (RFC 9110 13.1.1): `*` holds for any
    artifact that exists, else one of the listed tags names its version. A tag a proxy weakened
    or suffixed with its coding names the version it was read at (`_version_in`), so a write
    through a compressing proxy holds exactly when the same write sent direct would."""
    if current is None:
        return False
    tags = [t.strip() for t in str(header).split(",") if t.strip()]
    return "*" in tags or any(_version_in(t) == current for t in tags)


@contextmanager
def if_match(db: LatticeDatabase, artifact_id: str, header: Optional[str]):
    """One write transaction in which the artifact is at the version `header` names.

    The check and every write made inside the block commit together under the store's write lock,
    so of two writers holding the same tag exactly one gets through; the other gets
    `VersionMismatch` and nothing it did is written.

    `header=None` checks nothing and opens no transaction: the writes inside run as they would
    outside the block, each store call its own outermost write, so a call that changes reach is
    co-signed by Origin with no lock held."""
    if header is None:
        yield
        return
    with db.conn.write():
        current = version_tag(db, artifact_id)
        if not tag_matches(header, current):
            raise VersionMismatch(current)
        yield


def update_artifact(db: LatticeDatabase, entity: ArtifactEntity) -> ArtifactEntity:
    """Write `entity` over its live version. When its content changes — the body or the title — the
    version it replaces is kept, archived, and the live one names it as its `parent_id`; every other
    change (lifecycle, placement, description, bindings) is written in place. Fields a type sets
    on create keep their value, and its `on_update` stamps are written (`on_create.guard_update`).
    A type with a workflow moves its state only by a transition whose guard holds, a move arms the
    `stays` rules of the state it enters, each write arms its `due` rules, and a move into a state
    that closes runs its rules once the write commits (`services.workflow`).

    The transition is checked inside the write that makes it, under the store's write lock, so it
    is decided on the state the write replaces: of two writers moving one item from the same state,
    the second is checked against what the first committed, and refused when no transition leads
    from there. A co-signed write run again (`cosigned_write`) checks again. A new version keeps
    the generation its write stated, or none; a write in place keeps the version's unless it
    states one (`core.generation.writing`)."""
    from mantle.core import generation
    from mantle.services import on_create, workflow
    _zone_writer(db, entity)

    def put() -> None:
        # The version this write replaces is read and opened once, here inside the write, and
        # every guard and the version decision see that one.
        with on_create.reading_prior():
            on_create.guard_update(db, entity)
            flow, move = workflow.check_write(db, entity)
            on_create.guard_types(db, entity, update=True)
            new_version = _content_changed(db, entity)
        if new_version or generation.stated():
            # A new version carries only what its own write stated (`core.generation.writing`).
            entity.generation = generation.stated()
        db.artifacts.put_artifact(to_lattice_doc(entity), new_version=new_version)
        workflow.after_write(db, entity, flow, move)
    _announce(db, entity, _boundary.UPDATED, put)
    from mantle.services import zones
    if entity.content_type == zones.ZONE:           # a zone changed: what it owes now (section 60)
        zones.reapply(db, to_lattice_doc(entity), by=str(entity.modified_by or entity.created_by or ""))
    return entity


def delete_artifact(db: LatticeDatabase, artifact_id: str) -> bool:
    """Hard-delete a single artifact version document."""
    try:
        db.artifacts.delete_artifact(artifact_id)
        return True
    except _journal.ReachChangeRefused:
        raise                   # refused by the authority ledger: not written, and said so
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# BRICK 2 — lineage heads / version history / children (same names + signatures as db.store)
#
# Ordering note: db.store sorted versions by `created_time DESC` — a CLAIM stamped by the writer.
# The lattice orders a lineage by `(_origin, _seq)` (proper time, gap-free, globally unique), which
# is what `versions_of` returns oldest-first. "Newest" here = last in proper time — the honest
# ordering, same intent as the store sort without trusting the writer's clock.
#
# Containment note: store modeled containment as an edge with `relationship == null`. On the
# lattice every edge carries a label; containment IS the label `_CONTAINS`. The collections brick
# writes them; children reads count them.
# ─────────────────────────────────────────────────────────────────────────────
_CONTAINS = "contains"


def _versions(db: LatticeDatabase, root_id: str):
    """A lineage's docs, oldest → newest in proper time."""
    return db.artifacts.versions_of(root_id) or []


def get_latest_live_artifact(db: LatticeDatabase, root_id: str,
                             collection_id: Optional[str] = None, *,
                             strict: bool = True) -> Optional[ArtifactEntity]:
    """Newest live version for *root_id* (optionally restricted to a collection).

    Live is every state but `archived` — `state_of` reads a legacy `committed` or `draft` row as
    live — so a lineage holding an older draft beside a newer committed row, or the reverse,
    resolves to whichever was written last."""
    for doc in db.artifacts.lineage_newest_first(root_id):
        if state_of(doc) == "archived":
            continue
        if collection_id and doc.get("collection_id") != collection_id:
            continue
        return from_lattice_doc(doc, ArtifactEntity, strict=strict)
    return None


def _current_in(docs: list, collection_id: str) -> Optional[Dict[str, Any]]:
    """The current doc for one collection out of an ALREADY-FETCHED lineage: the newest
    non-archived version in that collection.

    Split out from `get_current_in_collection` so a caller asking the same question of several
    collections pays for the lineage once. Same predicate, same proper-time ordering."""
    for doc in reversed(docs):                                   # newest first in proper time
        if state_of(doc) != "archived" and doc.get("collection_id") == collection_id:
            return doc
    return None


def get_current_in_collection(db: LatticeDatabase, collection_id: str,
                              root_id: str) -> Optional[ArtifactEntity]:
    """The *current* artifact for (collection, root): the newest non-archived version in this
    collection. The lineage is walked newest first and stops at the first match, so a current
    version at the head costs one doc."""
    for doc in db.artifacts.lineage_newest_first(root_id):
        if state_of(doc) != "archived" and doc.get("collection_id") == collection_id:
            return from_lattice_doc(doc, ArtifactEntity)
    return None


def get_current_in_any_collection(db: LatticeDatabase, root_id: str,
                                  collection_ids) -> Optional[ArtifactEntity]:
    """The current artifact for `root_id` in the FIRST of `collection_ids` that holds one.

    Collapses the collection axis: asking collection by collection re-reads the whole lineage once
    per collection — O(collections) round trips for an answer that depends on one lineage. The
    lineage is fetched once here and matched against the candidate collections in memory, in the
    order given, so the answer is the one the collection-at-a-time loop produced.

    The root axis is `get_current_in_any_collection_many`'s to collapse; this is the one-root
    form and stays the right call for a caller that holds one root. Only the root's live versions
    in those collections are walked, so a lineage edited 200 times parses one doc."""
    found = get_current_in_any_collection_many(db, [root_id], collection_ids)
    return found.get(str(root_id))


def _first_by_order(collection_ids: list):
    """A `newest_of_many` pick over versions already narrowed to live ones in `collection_ids`:
    the newest in the first of them that holds one. It stops at once on a version in the first."""
    rank = {str(c): i for i, c in enumerate(collection_ids)}

    def pick(docs):
        best = None
        for doc in docs:
            r = rank.get(str(doc.get("collection_id")))
            if r is None:
                continue
            if r == 0:
                return doc
            if best is None or r < best[0]:
                best = (r, doc)
        return best[1] if best else None
    return pick


def _versions_many(db: LatticeDatabase, root_ids) -> Dict[str, list]:
    """Each distinct root's lineage docs, oldest → newest in proper time, in ONE store read.

    The plural of `_versions`. Roots with no versions are absent from the mapping, so a caller
    reads a miss the same way `_versions` reads `[]`."""
    return db.artifacts.versions_of_many(root_ids) or {}


def get_current_in_collection_many(db: LatticeDatabase, collection_id: str,
                                   root_ids) -> Dict[str, ArtifactEntity]:
    """`{root_id: current artifact}` for each named root as seen from ONE collection — the newest
    non-archived version there.

    The plural of `get_current_in_collection`, and the same predicate in the same
    proper-time order. Each root's newest live version in the collection is one row of one
    chunked read (`ArtifactStore.newest_of_many`), however long its lineage, so a caller holding a
    page of roots parses one doc per root.

    Roots are deduplicated. A root with no version in this collection is absent from the
    mapping — the same answer the singular form gives as `None`."""
    found = db.artifacts.newest_of_many(root_ids, live=True, collections=[collection_id])
    return {root_id: from_lattice_doc(doc, ArtifactEntity) for root_id, doc in found.items()}


def get_current_in_any_collection_many(db: LatticeDatabase, root_ids,
                                       collection_ids) -> Dict[str, ArtifactEntity]:
    """`{root_id: current artifact}` for each named root in the FIRST of `collection_ids` that
    holds one — "where can this caller see each of these roots", answered for the whole set.

    The batch primitive behind `collection_service.get_collection_artifacts_batch_global`, which
    keeps its `*_batch` name precisely because this exists: the siblings dropped that name while
    the store published no multi-root lineage read and a per-root round trip was the floor, and
    `ArtifactStore.versions_of_many` is what lifted it.

    Both axes collapse here. Each root's live versions in the candidate collections are walked
    newest first from one chunked read (`ArtifactStore.newest_of_many`), so a page of R roots over
    C accessible collections costs `ceil(R / IN_CHUNK)` statements rather than R x C, and a root
    whose newest live version is in the first collection parses one doc. Order within
    `collection_ids` still decides which collection wins, so a root visible through more than one
    resolves exactly as the root-at-a-time loop resolved it.

    Roots are deduplicated, and a root visible through none of the candidates is absent."""
    ids = list(dict.fromkeys(str(c) for c in (collection_ids or [])))
    if not ids:
        return {}
    found = db.artifacts.newest_of_many(root_ids, _first_by_order(ids), live=True, collections=ids)
    return {root_id: from_lattice_doc(doc, ArtifactEntity) for root_id, doc in found.items()}


def list_version_history(db: LatticeDatabase, root_id: str) -> list:
    """All live versions for a root_id, newest first (proper-time order)."""
    return [from_lattice_doc(doc, ArtifactEntity)
            for doc in reversed(_versions(db, root_id)) if state_of(doc) != "archived"]


def count_children(db: LatticeDatabase, root_id: str) -> int:
    """Count outbound containment edges from an artifact (as a container).

    Exact or it raises: `edges_of` propagates `EdgesTruncated` rather than silently capping at
    1000 and returning that count for every container larger than it — a count that would be
    wrong in a way no caller could detect, the kind of "measurement I cannot justify" this store's
    discipline refuses.
    """
    return len(db.graph.edges_of(root_id, label=_CONTAINS, direction="out"))


def has_children(db: LatticeDatabase, root_id: str) -> bool:
    """Whether an artifact has any containment children.

    "I could not ask" is not "no". A read that cannot run is an error, not a negative answer.

    `partial_ok=True` because one row answers the question: this is the deliberate bounded peek
    `edges_of` keeps the flag for, not an accidental truncation.
    """
    return bool(db.graph.edges_of(root_id, label=_CONTAINS, direction="out", limit=1,
                                  partial_ok=True))


# ─────────────────────────────────────────────────────────────────────────────
# BRICK 3 — collections (Group 2): container CRUD, membership edges, order keys
#
# "A container IS an artifact" (`entities/collection.py`: `Collection = Artifact`) — container docs
# live in the same store, discriminated by content_type, so the collection CRUD is the artifact CRUD.
#
# Membership = an edge collection → root. Relation mapping (lattice-native): **the LABEL is the
# relation kind** — containment is the label `contains` (what store expressed as
# `relationship == null`), and a typed relationship (e.g. "operator") is its own label. The lattice
# edge carries `order_key` / `is_origin` / `propagate` first-class; membership resolution walks the
# root's lineage in proper time exactly like brick 2.
# ─────────────────────────────────────────────────────────────────────────────
CollectionEntity = ArtifactEntity          # container-as-artifact — one entity, one store


def create_collection(db: LatticeDatabase, entity: Any) -> Any:
    """A container create is an artifact create — same chokepoint, same change event
    ("everything is an artifact, and deserves an event")."""
    _announce(db, entity, _boundary.CREATED,
              lambda: db.artifacts.put_artifact(to_lattice_doc(entity)))
    from mantle.services.content_crypto import mint_holder_key
    mint_holder_key(entity)        # a collection's own key and Add seal, from its creation
    return entity


def get_collection_by_id(db: LatticeDatabase, id: str, *, strict: bool = True) -> Optional[Any]:
    """The collection by id, or None. `strict=False` drops a body that will not open here instead of
    raising, for a read that needs only the header (a delete)."""
    return from_lattice_doc(db.artifacts.get_artifact(id), CollectionEntity, strict=strict)


#: NOT `Optional`, same shape as `update_artifact` above: one
#: `return entity`, no error path, and callers testing it wrote dead guards.
def update_collection(db: LatticeDatabase, entity: Any) -> Any:
    """A container update is an artifact update — same chokepoint as `create_collection`.

    A rename or a description edit is the change a live tree is most likely to be showing
    stale, so it announces itself exactly like any other artifact write. A change of its title is
    a change of its content, and keeps the version it replaces (`update_artifact`)."""
    _announce(db, entity, _boundary.UPDATED,
              lambda: db.artifacts.put_artifact(to_lattice_doc(entity),
                                                new_version=_content_changed(db, entity)))
    return entity


def delete_collection(db: LatticeDatabase, id: str) -> bool:
    try:
        db.artifacts.delete_artifact(id)
        return True
    except _journal.ReachChangeRefused:
        raise                   # refused by the authority ledger: not written, and said so
    except Exception:
        return False


def _eprop(edge: Dict[str, Any], key: str) -> Any:
    """Edge attribute, column-first then props — robust to which side of the row it landed on."""
    v = edge.get(key)
    if v is None:
        v = (edge.get("props") or {}).get(key)
    return v


# The lattice `propagate` column is TEXT; the API convention is a list of action names (or None =
# unrestricted, [] = nothing propagates). Serialize at the boundary. A non-JSON string (e.g. the
# substrate's compact `"r"` on ember creation edges) passes through untouched.
def _ser_propagate(mask: Any) -> Any:
    return json.dumps(mask) if isinstance(mask, (list, tuple)) else mask


def _prop_mask(edge: Dict[str, Any]) -> Any:
    v = _eprop(edge, "propagate")
    if isinstance(v, str) and v.startswith("["):
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def _indexed(db: LatticeDatabase, name: str):
    """The edge store's indexed read `name`, or None where the graph is not the lattice store."""
    from mantle.db.edge import LatticeGraphStore
    graph = getattr(db, "graph", None)
    return getattr(graph, name) if isinstance(graph, LatticeGraphStore) else None


def _membership_edges(db: LatticeDatabase, collection_id: str) -> list:
    """Every outbound edge from a container is a membership (any label — the label is the relation)."""
    return db.graph.edges_of(collection_id, direction="out") or []


def get_last_order_key(db: LatticeDatabase, collection_id: str) -> Optional[str]:
    """The maximum `order_key` currently used in this collection."""
    indexed = _indexed(db, "max_order_key")
    if indexed is not None:
        return indexed(collection_id)
    keys = [k for k in (_eprop(e, "order_key") for e in _membership_edges(db, collection_id)) if k]
    return max(keys) if keys else None


def key_before(db: LatticeDatabase, collection_id: str, before_root_id: Optional[str]) -> str:
    """An `order_key` that places a member just before `before_root_id` in this collection.

    No `before_root_id`, or one that is not a member, places it at the end."""
    indexed = _indexed(db, "max_order_key")
    if indexed is not None:
        # Two indexed reads, not a sort of every member.
        if before_root_id:
            for e in _edges_between(db, collection_id, before_root_id):
                key = _eprop(e, "order_key")
                if key:
                    return mid_key(indexed(collection_id, below=key), key)
        return after_key(indexed(collection_id))
    pairs = sorted(
        ((_eprop(e, "order_key") or "", str(e.get("dst") or ""))
         for e in _membership_edges(db, collection_id)))
    for index, (key, dst) in enumerate(pairs):
        if before_root_id and dst == before_root_id and key:
            prev = pairs[index - 1][0] if index > 0 else None
            return mid_key(prev or None, key)
    return after_key(max((k for k, _ in pairs if k), default=None))


def order_fingerprint(db: LatticeDatabase, collection_id: str) -> int:
    """A version for this container's current child order — derived, never stored.

    Derived, not a counter: ordering lives in the edges' `order_key`, so the edges are the
    version — a counter beside them would be a second source of truth to keep in step. This reads
    the one that already exists.

    A hardcoded literal here would repeat what cost this surface a real guarantee: an
    `order_version` that is accepted but read nowhere, answered with a constant, lets two clients
    reordering the same container both succeed — the second silently discarding the first's
    arrangement — while a client echoing the constant back believes it is protected. A field that
    advertises a guarantee it does not keep is worse than not offering one.

    The fingerprint covers the sequence of member roots, not their `order_key` values: two states
    with the same members in the same order are the same state, however the keys are spelled, so a
    no-op reorder does not invalidate anyone's token. Adding or removing a child does change it —
    correctly, because a position echoed back across a membership change is stale.
    """
    pairs = sorted(
        ((_eprop(e, "order_key") or "", str(e.get("dst") or ""))
         for e in _membership_edges(db, collection_id)))
    payload = "\n".join(dst for _key, dst in pairs)
    # Six bytes: ~2.8e14 values, far inside JSON's safe integer range, and wide enough that a
    # collision — which would mean a MISSED conflict — is not a practical concern.
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:6], "big")


#: Edge labels the store walks or writes itself; they stay readable. Every other label is a name a
#: person gave a link, stored as a keyed token (`node_seal.keyed_token`) with the name sealed in the
#: edge's props for display (`label_sealed`), and a token per dotted prefix (`label_prefixes`) so
#: `remove_links` and the `links` filter still match `step1` against `step1.collection_id`.
#: 2026-10-30: a link's name was plain text in `edge.label` and in its `counter.name`.
_SYSTEM_LABELS = frozenset({_CONTAINS, "context", "authorizer", "link"})


def _label_token(name: str) -> str:
    from mantle.db import node_seal
    return node_seal.keyed_token("edge-label", name)


def _stored_label(relationship: Optional[str]) -> str:
    if not relationship or relationship in _SYSTEM_LABELS:
        return relationship or _CONTAINS
    return _label_token(relationship)


def _label_props(relationship: Optional[str]) -> dict:
    if not relationship or relationship in _SYSTEM_LABELS:
        return {}
    from mantle.db import node_seal
    parts = relationship.split(".")
    return {"label_sealed": node_seal.seal_value(relationship),
            "label_prefixes": [_label_token(".".join(parts[:i])) for i in range(1, len(parts))]}


def _shown_label(e: dict) -> Optional[str]:
    """The name a person gave the link, or None for containment."""
    label = e.get("label")
    if label == _CONTAINS:
        return None
    from mantle.db import node_seal
    if not node_seal.is_token(label or ""):
        return label
    sealed = _eprop(e, "label_sealed")
    try:
        return node_seal.open_value(sealed) if sealed else label
    except Exception:  # noqa: BLE001 — sealed under another node's key; the name is not ours to show
        return label        # the token: still a named link, never mistaken for containment


def add_artifact_to_collection(db: LatticeDatabase, collection_id: str, root_id: str,
                               order_key: Optional[str] = None, *,
                               origin: Optional[bool] = None,
                               propagate: Optional[list] = None,
                               relationship: Optional[str] = None) -> bool:
    """Upsert the membership edge collection → root. No `order_key` → placed at the end.
    `origin` marks the creation edge (grants propagate through it); `relationship=None` is
    containment (`contains`), else the relationship IS the edge label.

    `origin=None` (the default) never makes a second creation edge, nor demotes the one there
    is: an existing edge keeps what it is, and a new one is the creation edge only for a root
    that has none yet. Linking an artifact somewhere else is secondary containment."""
    if order_key is None:
        order_key = after_key(get_last_order_key(db, collection_id))
    if origin is None:
        existing = _find_membership(db, collection_id, root_id)
        if existing is not None:
            origin = bool(_eprop(existing, "is_origin"))
        else:
            # A typed link keeps the default it always had; containment is the creation edge
            # only for a root that has none.
            origin = relationship is not None or get_origin_parent(db, root_id) is None
    from mantle.services import on_create
    on_create.guard_edge(db, collection_id, root_id, relationship)    # a refusal is raised, not False
    try:
        db.graph.add_edge(collection_id, root_id, _stored_label(relationship),
                          {"order_key": order_key, "is_origin": bool(origin),
                           "propagate": _ser_propagate(propagate), "root_id": root_id,
                           **_label_props(relationship)})
        return True
    except _journal.ReachChangeRefused:
        raise                   # refused by the authority ledger: not written, and said so
    except Exception:
        return False


def _edges_between(db: LatticeDatabase, collection_id: str, root_id: str) -> list:
    """The edges from a container to one member: an indexed read where the store has one, else
    the container's whole edge list, filtered."""
    between = _indexed(db, "edges_between")
    if between is not None:
        return between(collection_id, root_id) or []
    return [e for e in _membership_edges(db, collection_id) if e.get("dst") == root_id]


def _find_membership(db: LatticeDatabase, collection_id: str, root_id: str) -> Optional[Dict[str, Any]]:
    for e in _edges_between(db, collection_id, root_id):
        if e.get("dst") == root_id:
            return e
    return None


def remove_artifact_from_collection(db: LatticeDatabase, collection_id: str, root_id: str) -> bool:
    """Delete the membership edge for (collection, root). Idempotent."""
    e = _find_membership(db, collection_id, root_id)
    if e is None:
        return True
    try:
        db.graph.delete_edge(collection_id, root_id, e.get("label"))
        return True
    except _journal.ReachChangeRefused:
        raise                   # refused by the authority ledger: not written, and said so
    except Exception:
        return False


def remove_artifacts_from_collection(db: LatticeDatabase, collection_id: str,
                                     root_ids: Iterable[str]) -> int:
    """Delete the membership edges for (collection, each root) in one write, moving the reach
    generation by one step (`LatticeGraphStore.delete_members`). Idempotent: a root that is not a
    member is skipped. Returns how many edges went. Refused by the authority ledger, nothing is
    written and `ReachChangeRefused` is raised."""
    by_label: Dict[str, List[str]] = {}
    for root_id in dict.fromkeys(root_ids):
        e = _find_membership(db, collection_id, root_id)
        if e is not None:
            by_label.setdefault(e.get("label"), []).append(root_id)
    return sum(db.graph.delete_members(collection_id, roots, label)
               for label, roots in by_label.items())


def remove_links(db: LatticeDatabase, artifact_id: str, relationship: str) -> int:
    """Delete `artifact_id`'s typed links named `relationship` or one of its `relationship.`
    sub-names. Only links: a containment edge is never touched, and nothing linked is archived —
    a link is not a home. Returns how many were removed."""
    if not relationship or relationship == _CONTAINS:
        return 0
    removed = 0
    token = _label_token(relationship)
    for e in _membership_edges(db, artifact_id):
        label = e.get("label") or ""
        if label == _CONTAINS:
            continue
        named = (label == relationship or label.startswith(relationship + ".")          # plain, as stored before
                 or label == token or token in (_eprop(e, "label_prefixes") or []))
        if not named:
            continue
        db.graph.delete_edge(artifact_id, e.get("dst"), label)
        removed += 1
    return removed


def set_edge_order_key(db: LatticeDatabase, collection_id: str, root_id: str,
                       new_order_key: str) -> bool:
    """Update the order_key on a single membership edge (upsert by (src,dst,label) preserves the
    rest of the edge's attributes)."""
    e = _find_membership(db, collection_id, root_id)
    if e is None:
        return False
    props = dict(e.get("props") or {})
    props.update({"order_key": new_order_key,
                  "is_origin": _eprop(e, "is_origin"),
                  "propagate": _eprop(e, "propagate")})
    try:
        db.graph.add_edge(collection_id, root_id, e.get("label"), props)
        return True
    except _journal.ReachChangeRefused:
        raise                   # refused by the authority ledger: not written, and said so
    except Exception:
        return False


def set_edge_propagate(db: LatticeDatabase, collection_id: str, root_id: str,
                       propagate: Optional[list]) -> bool:
    """Restate the mask on a single membership edge; its order, kind and other attributes stay."""
    e = _find_membership(db, collection_id, root_id)
    if e is None:
        return False
    props = dict(e.get("props") or {})
    props.update({"order_key": _eprop(e, "order_key"),
                  "is_origin": _eprop(e, "is_origin"),
                  "propagate": _ser_propagate(propagate)})
    try:
        db.graph.add_edge(collection_id, root_id, e.get("label"), props)
        return True
    except _journal.ReachChangeRefused:
        raise                   # refused by the authority ledger: not written, and said so
    except Exception:
        return False


def reorder_collection_artifacts(db: LatticeDatabase, collection_id: str,
                                 ordered_root_ids: list) -> int:
    """Assign monotonically increasing order_keys along the given sequence. Returns edges updated."""
    prev: Optional[str] = None
    updated = 0
    for rid in ordered_root_ids or []:
        key = after_key(prev)
        if set_edge_order_key(db, collection_id, rid, key):
            updated += 1
        prev = key
    return updated


def move_members_before(db: LatticeDatabase, collection_id: str, root_ids: list,
                        before_root_id: Optional[str]) -> int:
    """Move members, in the order given, to sit just before `before_root_id` (or last when it is
    None). Each one is placed with `key_before`, so the next lands between it and the target and
    the group keeps its order. No other member's key changes. Returns edges updated; a
    `before_root_id` that is not a member places nothing."""
    if before_root_id is not None and _find_membership(db, collection_id, before_root_id) is None:
        return 0
    updated = 0
    for rid in root_ids or []:
        if set_edge_order_key(db, collection_id, rid, key_before(db, collection_id, before_root_id)):
            updated += 1
    return updated


def list_collection_artifacts(db: LatticeDatabase, collection_id: str, *,
                              include_archived: bool = False) -> list:
    """Resolve a collection's contents via the membership edges: for each edge, the CURRENT version
    of its root — the newest non-archived version in this collection, else the newest non-archived
    version anywhere (a cross-collection link), else, with `include_archived`, the newest version
    in this collection, else the newest anywhere (an archived artifact linked in from elsewhere). Each dict carries `order_key` / `origin` / `propagate` / `relationship`
    from the edge; sorted by order_key."""
    return list(iter_collection_artifacts(db, collection_id, include_archived=include_archived))


#: Lineages read per store statement while walking a container's members.
MEMBER_CHUNK = 100


#: The key a member carries its walk position under when `iter_collection_artifacts` is asked
#: for positions. The caller removes it before the member is shown.
WALK_POSITION = "_walk_position"


class MemberWalk:
    """A container's members in walk order, read as far as they are asked for.

    Iterated, it reads `MEMBER_CHUNK` edges and their lineages per step. `take(n)` reads only the
    edges the next `n` members need (more only where an edge is filtered out or has no member to
    show), so a caller that knows its page size reads no lineage past it. Built by
    `iter_collection_artifacts`."""

    def __init__(self, db: LatticeDatabase, collection_id: str, *, include_archived: bool,
                 relationship: Optional[Callable[[Optional[str]], bool]], decrypt: bool,
                 after: Optional[Tuple[Optional[str], str]], positions: bool) -> None:
        self._db, self._cid = db, collection_id
        self._include_archived, self._relationship = include_archived, relationship
        self._decrypt, self._positions = decrypt, positions
        self._cursor = after
        self._done = False
        self._buffer: List[Dict[str, Any]] = []
        self._seek = _indexed(db, "members_after")
        self._sorted: Optional[list] = None

    def _edges(self, n: int) -> list:
        """The next `n` edges after the cursor, each with its `position`."""
        if self._seek is not None:
            return self._seek(self._cid, self._cursor, n)
        if self._sorted is None:          # a graph with no order index: sort once, then slice
            def rank(p):
                return (p[0] is None, p[0] or "", p[1])
            edges = []
            for e in _membership_edges(self._db, self._cid):
                e["position"] = (_eprop(e, "order_key"), str(e.get("dst") or "").encode().hex())
                edges.append(e)
            edges.sort(key=lambda e: rank(e["position"]))
            if self._cursor is not None:
                edges = [e for e in edges if rank(e["position"]) > rank(self._cursor)]
            self._sorted = edges
        part, self._sorted = self._sorted[:n], self._sorted[n:]
        return part

    def _read(self, n: int) -> List[Dict[str, Any]]:
        """Up to `n` more members, reading until `n` are found or the container ends."""
        out: List[Dict[str, Any]] = []
        while len(out) < n and not self._done:
            part = self._edges(n - len(out))
            if not part:
                self._done = True
                break
            self._cursor = part[-1]["position"]
            part = [e for e in part
                    if self._relationship is None or self._relationship(_shown_label(e))]
            if not part:
                continue
            chosen = self._db.artifacts.newest_of_many(
                [e.get("dst") for e in part], _member_pick(self._cid, self._include_archived))
            for e in part:
                root = e.get("dst")
                d = _member_doc(e, chosen.get(str(root)) if root else None,
                                self._include_archived)
                if d is None:
                    continue
                if self._decrypt:
                    decrypt_listed(d)
                if self._positions:
                    d[WALK_POSITION] = e["position"]
                out.append(d)
        return out

    def take(self, n: int) -> List[Dict[str, Any]]:
        """The next `n` members (fewer only at the end)."""
        n = max(0, int(n))
        got, self._buffer = self._buffer[:n], self._buffer[n:]
        if len(got) < n:
            got += self._read(n - len(got))
        return got

    def __iter__(self) -> "MemberWalk":
        return self

    def __next__(self) -> Dict[str, Any]:
        if not self._buffer:
            self._buffer = self._read(MEMBER_CHUNK)
            if not self._buffer:
                raise StopIteration
        return self._buffer.pop(0)


def iter_collection_artifacts(db: LatticeDatabase, collection_id: str, *,
                              include_archived: bool = False,
                              relationship: Optional[Callable[[Optional[str]], bool]] = None,
                              decrypt: bool = True,
                              after: Optional[Tuple[Optional[str], str]] = None,
                              positions: bool = False) -> MemberWalk:
    """`list_collection_artifacts` one member at a time, in order_key order (the members with no
    order_key last, ties by edge key).

    The edges come from the container's order index (`LatticeGraphStore.members_after`) as the
    walk reaches them, and each step's lineages in one statement, so a caller that stops after
    one page pays for that page and nothing before it (`MemberWalk`). `after` starts the walk past
    a position, and with `positions` each member carries its own under `WALK_POSITION`: the
    position of the member a page ended on resumes the walk there. `relationship` filters on the
    edge's shown label before any lineage is read. With `decrypt=False` the content stays sealed
    and the caller opens the rows it keeps with `decrypt_listed`."""
    return MemberWalk(db, collection_id, include_archived=include_archived,
                      relationship=relationship, decrypt=decrypt, after=after,
                      positions=positions)


def decrypt_listed(d: Dict[str, Any]) -> None:
    """Open a listed member's content in place. Non-strict on the list path: one undecryptable
    row must not fail the page. Its content drops (visibly incomplete), never ciphertext dressed
    as content."""
    _boundary.decrypt_artifact_content(d, strict=False)


def _member_pick(collection_id: str, include_archived: bool):
    """The member version out of a lineage walked newest first: the newest non-archived version
    in this collection, else the newest live version anywhere, else (with `include_archived`) the
    newest version in this collection, else the newest. The walk stops at the first match, so a
    member whose newest version is live here costs one parsed doc."""
    def pick(docs):
        live = here = first = None
        for v in docs:
            first = first or v
            archived = state_of(v) == "archived"
            inside = v.get("collection_id") == collection_id
            if inside and not archived:
                return v
            if live is None and not archived:
                live = v
            if here is None and inside:
                here = v
        if live is not None:
            return live
        return (here or first) if include_archived else None
    return pick


def _member_doc(e: dict, chosen: Optional[Dict[str, Any]],
                include_archived: bool) -> Optional[Dict[str, Any]]:
    if chosen is None:
        return None
    if not include_archived and state_of(chosen) == "archived":
        return None
    d = {k: v for k, v in chosen.items() if k not in _LATTICE_INTERNAL}
    d["order_key"] = _eprop(e, "order_key")
    d["origin"] = bool(_eprop(e, "is_origin"))
    d["propagate"] = _prop_mask(e)
    d["relationship"] = _shown_label(e)
    return d


_UNLISTED_LABELS = frozenset({_CONTAINS, "context"})


def _names_link(e: dict, name: Optional[str], token: Optional[str]) -> bool:
    """Whether edge `e` is a link named `name` or one of its `name.` sub-names. `None` or `*`
    names every link. Tokens are compared, so no name is unsealed to filter."""
    if not name or name == "*":
        return True
    label = e.get("label") or ""
    return (label == name or label.startswith(name + ".")           # a system label, stored plain
            or label == token or token in (_eprop(e, "label_prefixes") or []))


def list_links(db: LatticeDatabase, artifact_id: str, *, direction: str = "both",
               relationship: Optional[str] = None, include_archived: bool = False) -> list:
    """The typed links at `artifact_id`: `out` the links it holds, `in` the links that point at it,
    `both` the two. Each item is the artifact at the other end with `relationship` (the link's
    name) and `direction`. Containment and `context` edges are walked by the store, not named by
    a person, and are not listed.

    The other end is its current live version: for `out` the one `list_collection_artifacts`
    resolves, for `in` the lineage's newest version when that is not archived (an artifact in
    Trash is archived). `include_archived` keeps archived ends, for the Archived view.

    Rows are ordered by (direction, relationship token, other-end id), so pages are stable.
    Exact or it raises: `EdgesTruncated` propagates rather than return a clipped list. Nothing
    here authorizes; the caller filters by read. Bodies stay sealed: the caller opens the rows it
    shows (`decrypt_listed`), once it knows the page."""
    if direction not in ("in", "out", "both"):
        raise ValueError(f"direction must be in, out or both, not {direction!r}")
    token = _label_token(relationship) if relationship and relationship != "*" else None
    sides = ("in", "out") if direction == "both" else (direction,)
    picked = []
    for side in sides:
        for e in db.graph.edges_of(artifact_id, direction=side) or []:
            if e.get("label") in _UNLISTED_LABELS or not _names_link(e, relationship, token):
                continue
            picked.append((side, e, e.get("dst") if side == "out" else e.get("src")))
    lineages = _versions_many(db, {other for _s, _e, other in picked})
    out = []
    for side, e, other in picked:
        versions = lineages.get(other) or []
        if not versions:
            continue
        if side == "out":
            live = [v for v in versions if state_of(v) != "archived"]
            chosen = (_current_in(versions, artifact_id) or (live[-1] if live else None)
                      or (versions[-1] if include_archived else None))
        else:
            chosen = versions[-1]
        d = _member_doc(e, chosen, include_archived)
        if d is None:
            continue
        d["direction"] = side
        out.append((side, e.get("label") or "", str(other), d))
    out.sort(key=lambda r: r[:3])
    return [r[3] for r in out]


def out_links_many(db: LatticeDatabase, ids) -> dict:
    """The typed links each of `ids` holds, as `{id: [(relationship, other end's root id)]}`, in
    (relationship token, other end) order. One edge walk per id and no read of the other ends, so
    a page of artifacts can carry its links in one call. Nothing here authorizes; the caller
    filters the other ends by read."""
    out = {}
    for i in dict.fromkeys(str(x) for x in ids):
        picked = sorted(((e.get("label") or "", str(e.get("dst")), _shown_label(e))
                         for e in db.graph.edges_of(i, direction="out") or []
                         if e.get("label") not in _UNLISTED_LABELS and e.get("dst")),
                        key=lambda r: r[:2])
        out[i] = [(name, dst) for _t, dst, name in picked]
    return out


def count_other_containers_for_root(db: LatticeDatabase, root_id: str,
                                    excluding_collection_id: str) -> int:
    """How many other containers still hold this root — the shared-not-owned check run before a
    destroy. Only `contains` edges hold a root; a typed link to it is not a home."""
    edges = db.graph.edges_of(root_id, label=_CONTAINS, direction="in") or []
    return sum(1 for e in edges if e.get("src") != excluding_collection_id)


# ─────────────────────────────────────────────────────────────────────────────
# BRICK 5 — origin lineage & the propagation light-cone (the rest of Group 3)
#
# The origin chain is the creation lineage: `is_origin` + containment edges, immutable after
# creation. `get_origin_root` is the encrypted-search PRINCIPAL (the master-key root — stable under
# grant churn); `list_cone_descendants` is the grant light-cone: BFS down origin containment,
# pruned by each edge's `propagate` action mask. Plus the artifact lifecycle utilities that ride
# these edges (archive / batch-commit / delete-by-root / remove-edges).
# ─────────────────────────────────────────────────────────────────────────────
from mantle.entities.relation import observed_relation


def get_edge(db: LatticeDatabase, collection_id: str, root_id: str) -> Optional[Dict[str, Any]]:
    """The raw membership edge (store-shaped keys), or None."""
    e = _find_membership(db, collection_id, root_id)
    if e is None:
        return None
    rel = _shown_label(e)
    return {
        "root_id": root_id,
        "order_key": _eprop(e, "order_key"),
        "origin": bool(_eprop(e, "is_origin")),
        "propagate": _prop_mask(e),
        "relationship": rel,
        "relation": observed_relation(origin=bool(_eprop(e, "is_origin")), relationship=rel),
    }


def add_artifacts_to_collection_batch(db: LatticeDatabase, collection_id: str,
                                      root_id_order_pairs: list, *,
                                      origin: bool = True,
                                      propagate: Optional[list] = None) -> bool:
    """Batch upsert of membership edges; pairs are (root_id, order_key)."""
    ok_all = True
    for rid, order_key in (root_id_order_pairs or []):
        if not add_artifact_to_collection(db, collection_id, rid, order_key,
                                          origin=origin, propagate=propagate):
            ok_all = False
    return ok_all


def remove_all_edges_for_root(db: LatticeDatabase, root_id: str) -> int:
    """Delete every edge pointing AT this root. Returns count."""
    removed = 0
    try:
        for e in (db.graph.edges_of(root_id, direction="in") or []):
            if db.graph.delete_edge(e.get("src"), root_id, e.get("label")):
                removed += 1
    except EdgesTruncated:
        # "Delete EVERY edge pointing at this root" cannot be answered from a clipped list, and
        # reporting the count it managed would read as completion. `graph.delete_edges_touching`
        # is the uncapped form if a caller needs one.
        raise
    except _journal.ReachChangeRefused:
        raise                   # refused by the authority ledger: not written, and said so
    except Exception:
        return removed
    return removed


def get_origin_parent(db: LatticeDatabase, root_id: str):
    """``(parent_id, propagate_mask)`` via the creation edge, or None (already a root).

    `None` means "this is a root", which is an authority statement — a root is its own encrypted
    -search principal. A truncated read falling through to `None` would promote an artifact out of
    its parent's key scope, so truncation is raised rather than absorbed with the unreadable-row
    case below.
    """
    try:
        for e in (db.graph.edges_of(root_id, label=_CONTAINS, direction="in") or []):
            if _eprop(e, "is_origin"):
                return (e.get("src"), _prop_mask(e))
    except EdgesTruncated:
        raise
    except Exception:
        pass
    return None


def get_origin_root(db: LatticeDatabase, artifact_id: str) -> str:
    """Walk the immutable origin chain to the top-most ancestor — the stable principal id."""
    current = artifact_id
    visited = {current}
    while True:
        parent = get_origin_parent(db, current)
        if not parent:
            return current
        parent_id = parent[0]
        if not parent_id or parent_id in visited:
            return current
        visited.add(parent_id)
        current = parent_id


def get_origin_roots_many(db: LatticeDatabase, artifact_ids) -> Dict[str, str]:
    """`get_origin_root` for many artifacts: `{id: root}`, walking every chain a level at a time
    with one batched edge read per level (`_frontier_edges`), not one read per node. Each step is
    `get_origin_parent`'s: the creation edge in, a truncated read raised. A node the batched read
    did not answer is read on its own."""
    ids = list(dict.fromkeys(str(a) for a in artifact_ids if a))
    at = {a: a for a in ids}                    # each artifact's walk, at its current node
    seen = {a: {a} for a in ids}
    roots: Dict[str, str] = {}
    while at:
        frontier = list(dict.fromkeys(at.values()))
        level = _frontier_edges(db, frontier, "in")
        parent: Dict[str, Optional[str]] = {}
        for node in frontier:
            if node in level:
                parent[node] = next((e.get("src") for e in level[node] if _eprop(e, "is_origin")),
                                    None)
            else:
                p = get_origin_parent(db, node)
                parent[node] = p[0] if p else None
        moving = {}
        for a, node in at.items():
            up = parent.get(node)
            if not up or up in seen[a]:
                roots[a] = node
            else:
                seen[a].add(up)
                moving[a] = up
        at = moving
    return roots


#: How far an origin chain may run before the lattice is declared malformed. A containment chain is
#: a few levels deep in practice; a number this size is reached only by a cycle the edge writer
#: should have made impossible.
ORIGIN_WALK_CEILING = 10_000


def origin_chain(db: LatticeDatabase, artifact_id: str, action: str,
                 *, root_id: Optional[str] = None, ceiling: int = ORIGIN_WALK_CEILING):
    """The resources a grant could sit on to reach `artifact_id` under `action`, nearest first.

    Yields the artifact, then its root, then each origin ancestor — and STOPS at the first edge
    whose propagate mask does not carry `action`.

    That mask is the attenuation, and it is why this is a walk rather than a lookup. A grant does
    not reach an artifact because it names an ancestor; it reaches it because every edge on the
    path between them carries the action. `list_cone_descendants` prunes the subtree behind such
    an edge on the way DOWN; this stops at the same edge on the way UP, through the same
    `attenuation.propagates` operator, so the two directions cannot disagree about which edges
    conduct.

    It answers WHERE to look, not whether the answer is yes: a caller supplies its own notion of
    "does this principal hold a grant on this resource", because that differs between a user (a
    ledger lookup) and a grant key (a bundle already resolved and masked at authentication). One
    walk, two grant sources.

        for resource in origin_chain(db, artifact_id, "read"):
            g = my_grants_on(resource)
            if g is not None:
                return g

    A chain that does not terminate raises rather than returning what it managed to collect: a
    truncated authorization answer is not a smaller one, it is a different one.
    """
    seen = set()
    first = str(artifact_id)
    yield first
    seen.add(first)

    # `root_id` is a parameter because every caller already holds the document — re-reading it here
    # would put a second store read on an authorization path that runs per artifact. The fallback
    # exists for a caller that has only an id.
    cursor = str(root_id) if root_id else None
    if cursor is None:
        try:
            doc = db.artifacts.get_artifact(first)
        except Exception:  # noqa: BLE001 — store reads raise broadly; an unreadable doc has no chain
            doc = None
        cursor = str((doc or {}).get("root_id") or first)
    if cursor not in seen:
        yield cursor
        seen.add(cursor)

    while True:
        if len(seen) > ceiling:
            raise OriginChainUnterminated(
                "origin chain from %r did not terminate within %d hops; the lattice is malformed"
                % (artifact_id, ceiling))
        parent = get_origin_parent(db, cursor)
        if parent is None:
            return
        parent_id, mask = parent
        if not parent_id or str(parent_id) in seen:
            return
        if not _propagates(mask, action):
            return                      # attenuated: nothing above this edge reaches through it
        parent_id = str(parent_id)
        yield parent_id
        seen.add(parent_id)
        cursor = parent_id


class OriginChainUnterminated(RuntimeError):
    """An origin chain ran past its ceiling. Raised rather than truncated, because a partial chain
    would answer a narrower authorization question than the one that was asked."""


def light_cone(db: LatticeDatabase, artifact_id: str, action: str, *,
               root_id: Optional[str] = None, cut=None, ceiling: int = ORIGIN_WALK_CEILING,
               edge_memo: Optional[dict] = None):
    """Every resource a grant could sit on to reach `artifact_id` under `action`, nearest first.

    Yields the artifact, its root, then every node above it along `contains` edges, whether the
    creation edge or any other, breadth-first. Each edge conducts only when its `propagate` mask
    carries the action: no mask propagates, a list narrows, and an empty list blocks. The same
    `attenuation.propagates` operator is applied to every edge, so the walk reads only the stored
    mask, never the kind of edge. A node `cut(node)` is true of (a deny) is yielded but not walked
    past: it cuts the paths through it, and every other path still stands. A walk that does not
    terminate within `ceiling` nodes raises, as `origin_chain` does.

    `edge_memo` caches each node's inbound `contains` edges for one request, so the walks of one
    page share the reads of the container and its ancestors. It caches the edges, never a verdict:
    every mask is still tested against this walk's action.
    """
    first = str(artifact_id)
    seen = {first}
    yield first
    start = str(root_id) if root_id else None
    if start is None:
        try:
            doc = db.artifacts.get_artifact(first)
        except Exception:  # noqa: BLE001 — store reads raise broadly; an unreadable doc has no cone
            doc = None
        start = str((doc or {}).get("root_id") or first)
    frontier = [first]
    if start not in seen:
        seen.add(start)
        yield start
        frontier = [start]
    while frontier:
        nxt = []
        for node in frontier:
            if cut is not None and cut(node):
                continue
            if edge_memo is not None and node in edge_memo:
                edges = edge_memo[node]
            else:
                try:
                    edges = db.graph.edges_of(node, label=_CONTAINS, direction="in") or []
                except EdgesTruncated:
                    raise
                except Exception:  # noqa: BLE001 — an unreadable edge set under-reaches: fail-closed
                    edges = []
                if edge_memo is not None:
                    edge_memo[node] = edges
            for e in edges:
                src = e.get("src")
                if not src or not _propagates(_prop_mask(e), action):
                    continue
                src = str(src)
                if src in seen:
                    continue
                seen.add(src)
                if len(seen) > ceiling:
                    raise OriginChainUnterminated(
                        "the light cone above %r did not close within %d nodes; the lattice is "
                        "malformed" % (artifact_id, ceiling))
                yield src
                nxt.append(src)
        frontier = nxt


def denied_from_above(db: LatticeDatabase, artifact_id: str, action: str, denies: set, *,
                      root_id: Optional[str] = None, ceiling: int = ORIGIN_WALK_CEILING,
                      edge_memo: Optional[dict] = None) -> bool:
    """The one deny rule at `artifact_id`, asked from the artifact up: a deny on one of `denies`
    reaches it when it sits on the artifact, its root, up the creation chain whatever each
    creation edge conducts, or up any `contains` edge that carries `action`. It is
    `diamond.Reach(deny=True)` walked from the other end, as `prism.trust.reach.Reach.denied_at`
    walks it, so its cost is the artifact's ancestors, never the deny's descendants. A walk that
    does not close within `ceiling` nodes answers True: a malformed walk refuses."""
    if not denies:
        return False
    first = str(artifact_id)
    seen, frontier = {first}, [first]
    if root_id and str(root_id) not in seen:
        seen.add(str(root_id))
        frontier.append(str(root_id))
    while frontier:
        nxt = []
        for node in frontier:
            if node in denies:
                return True
            if edge_memo is not None and node in edge_memo:
                edges = edge_memo[node]
            else:
                try:
                    edges = db.graph.edges_of(node, label=_CONTAINS, direction="in") or []
                except Exception:  # noqa: BLE001 — an unreadable edge set: refuse
                    return True
                if edge_memo is not None:
                    edge_memo[node] = edges
            for e in edges:
                src = e.get("src")
                if not src or not (_eprop(e, "is_origin")
                                   or _propagates(_prop_mask(e), action)):
                    continue
                src = str(src)
                if src in seen:
                    continue
                seen.add(src)
                if len(seen) > ceiling:
                    return True
                nxt.append(src)
        frontier = nxt
    return False


def _frontier_edges(db: LatticeDatabase, frontier: list, direction: str = "out") -> Dict[str, list]:
    """The containment edges out of (or into) a whole BFS frontier in one batched read, keyed by
    node. Empty when the graph store has no batched read or the batched read fails for a reason
    other than truncation; the caller then reads those nodes one at a time."""
    many = getattr(db.graph, "edges_of_many", None)
    if many is None:
        return {}
    try:
        return many(frontier, label=_CONTAINS, direction=direction)
    except EdgesTruncated:
        raise
    except Exception:
        return {}


def cone_neighbours(db: LatticeDatabase, nodes: list, action: str, *,
                    direction: str = "out", deny: bool = False,
                    edge_memo: Optional[Dict[str, dict]] = None) -> Dict[str, List[str]]:
    """One level of the light cone around *nodes*: for each node, the nodes one `contains` edge
    away, the creation edge or a link, whose `propagate` mask carries *action*. `out` gives the
    members a grant on the node reaches; `in` gives the containers whose grant reaches the node.

    `deny` is the deny side's step, which also crosses every creation edge whatever it conducts: a
    deny holds against everything created under the node it sits on, and through a link only as
    far as the link conducts. A link conducts only what its writer could share (the add-to-container
    route writes it blocked unless the writer holds Share on the source), so following links widens
    no one's reach past what they could already be given. Context edges (`edge.CONTEXT_LABEL`) are
    another label and are never read here.

    One batched read for the level, the same edge rule as `list_cone_descendants`, and the same
    failure rules: a truncated read raises, any other unreadable edge set reads as no edges, which
    under-reaches.

    `edge_memo` keeps each node's edges for one request, by direction (`{"in": {node: edges},
    "out": {...}}`), so the cones of one request for different actions share the reads. It keeps
    the edges, never a verdict: every mask is still tested against this call's action."""
    end = "dst" if direction == "out" else "src"
    memo = edge_memo.setdefault(direction, {}) if edge_memo is not None else None
    todo = [n for n in nodes if memo is None or n not in memo]
    level = _frontier_edges(db, todo, direction) if todo else {}
    out: Dict[str, List[str]] = {}
    for node in nodes:
        if memo is not None and node in memo:
            edges = memo[node]
        else:
            try:
                edges = level[node] if node in level else (
                    db.graph.edges_of(node, label=_CONTAINS, direction=direction) or [])
            except EdgesTruncated:
                raise
            except Exception:
                edges = []
            if memo is not None:
                memo[node] = edges
        near = []
        for e in edges:
            if not (_propagates(_prop_mask(e), action) or (deny and _eprop(e, "is_origin"))):
                continue
            other = e.get(end)
            if other:
                near.append(str(other))
        out[node] = near
    return out


def list_cone_descendants(db: LatticeDatabase, root_ids: list, action: str, *,
                          deny: bool = False) -> set:
    """The propagation light-cone: every id reachable from *root_ids* via `contains` edges, the
    creation edge or a link, whose `propagate` mask allows *action* (None mask = unrestricted);
    with `deny`, also across every creation edge whatever it conducts (`cone_neighbours`). BFS,
    globally-unique vertices, seeds excluded.

    The per-edge prune is `attenuation.propagates` rather than a local membership test. Spelled
    inline as `mask is not None and action not in mask` it would be one rule written twice, here and
    in `services.dependencies.check_access`, which is the shape the attenuation module exists to
    stop. `propagates` decodes the column through `Mask` and asks `allows`, and the decoder is
    proved bit-for-bit equal to that expression across every
    known column shape × every action in `tests/test_attenuation_algebra.py`
    (`test_the_decoder_reproduces_the_lattice_column_on_every_known_shape`), so no live edge
    changes meaning: NULL still propagates everything, `'[]'` and the compact `"r"` form still
    propagate nothing.

    One deliberate difference, in the fail-closed direction: an *unknown* action name propagates
    nothing, because `Mask.allows` answers False for any verb outside CRUDEASIO. A NULL mask
    would instead pass everything, since `action not in None` never runs — the `is not None`
    check short-circuits first. Both in-tree callers already reject unknown actions before
    reaching here (`lightcone.resolve` returns the empty set, `check_access` raises 400), so this
    only closes a hole for a future caller that does not."""
    if not root_ids:
        return set()
    seen = set(root_ids)
    frontier = list(root_ids)
    out: set = set()
    while True:
        nxt = []
        # `cone_neighbours` raises a truncated read rather than swallowing it. This walk is the
        # light cone: `lightcone.resolve` seeds from it and hands the result to `OracleService` to
        # derive content keys. Dropping an unreadable edge row under-reaches, which is fail-closed;
        # a truncated read means "there are more members and I did not look at them", and going
        # on past it gives an authorization answer different from the one the graph supports.
        # Nothing above this can tell that from a small container, so it has to travel.
        for node, near in cone_neighbours(db, frontier, action, deny=deny).items():
            for dst in near:
                if dst in seen:
                    continue
                seen.add(dst)
                out.add(dst)
                nxt.append(dst)
        if not nxt:
            break
        frontier = nxt
    return out


def get_relationship_target(db: LatticeDatabase, from_root_id: str,
                            relationship: str) -> Optional[str]:
    """The root_id behind the first outbound edge with this typed relationship label.

    "First" is now a defined thing: `edges_of` orders by `edge_key`, which is
    `blake2b(src ‖ dst ‖ label)` and therefore identical on every node. Before that ordering this
    function returned whichever row SQLite visited first, so a node could disagree with its peer
    about a typed relationship's target while both held the same edges.
    """
    try:
        # The stored label (a token for a name a person gave), then the plain name an edge written
        # before names were tokenized still carries.
        for label in dict.fromkeys((_stored_label(relationship), relationship)):
            for e in (db.graph.edges_of(from_root_id, label=label, direction="out") or []):
                return e.get("dst")
    except EdgesTruncated:
        raise
    except Exception:
        pass
    return None


def _feed_doc(raw: Dict[str, Any], **overrides: Any) -> Dict[str, Any]:
    """A stored doc reshaped into the descriptor the change feed carries.

    The body never rides the feed, whichever side the doc came from. A doc read back out of the
    store carries `content` as ciphertext (`to_lattice_doc` envelope-encrypts on the way in), so
    forwarding it verbatim hands every subscriber a blob it holds no key for; an entity from a
    write path carries the plaintext instead, because `to_lattice_doc` encrypts a fresh dict and
    leaves the entity's own `content` untouched. Neither belongs on a wire that fans out to every
    selected subscriber and, for a core write's event, into an un-ACL'd `kept_event` row.

    `event_bus.redacted_artifact` holds the rule and `event_bus.publish_event` enforces it at the
    seam, so this is a local spelling of one decision rather than a second copy of it. The
    identity, container and state are what a subscriber acts on; a reader with custody fetches
    the content through the read chokepoint that decrypts it.
    """
    from mantle.events.event_bus import redacted_artifact
    d = redacted_artifact(raw)
    d.update(overrides)
    return d


def delete_artifacts_by_root(db: LatticeDatabase, root_id: str) -> list:
    """Hard-delete every version (live and archived) with this root. Returns ids."""
    deleted = []
    for v in _versions(db, root_id):
        vid = v.get("id")
        if not vid:
            continue
        try:
            db.artifacts.delete_artifact(vid)
            deleted.append(vid)
        except _journal.ReachChangeRefused:
            raise                   # refused by the authority ledger: not written, and said so
        except Exception:
            continue
    return deleted


def erase_versions(db: LatticeDatabase, version_ids, *,
                   tomb_at: Optional[Tuple[str, int]] = None) -> Tuple[int, int]:
    """Hard-delete these version rows and every edge touching each. Returns `(rows, edges)`.

    The row half of the per-artifact erase (`services/artifact_erasure.erase_artifact`), which
    reports both counts. Silent on the feed like every delete here: its callers announce it.
    ``tomb_at`` is a peer's delete applied here (`vertex.delete_artifact`)."""
    rows = edges = 0
    for vid in version_ids:
        if not vid:
            continue
        n = db.artifacts.delete_artifact(vid, tomb_at=tomb_at) if tomb_at else db.artifacts.delete_artifact(vid)
        rows += 1
        edges += n if isinstance(n, int) and not isinstance(n, bool) else 0
    return rows, edges


def archive_artifact(db: LatticeDatabase, user_id: str, artifact_id: str) -> bool:
    """Soft delete: mark archived, gated on the user reaching the parent collection for delete (a
    grant on it or above it, `grant_service.user_has_any_action`).

    Announced as `artifact.deleted`, not `artifact.updated`: every container read filters
    archived versions out (`_current_in`, `list_collection_artifacts`), so from a subscriber's
    side the artifact has left the container, and a delete is the verb it must act on to stop
    showing it. The container is readable here — it is on the doc being archived — so unlike a
    hard delete this one can be announced at the write.

    The descriptor states `modified_by` as the archiving user so the event carries the right
    actor. It describes the act, not the stored doc: the doc's own provenance is untouched."""
    raw = db.artifacts.get_artifact(artifact_id)
    if raw is None:
        return False
    parent_id = raw.get("collection_id")
    if not parent_id:
        return False
    from mantle.services.grant_service import user_has_any_action
    if not user_has_any_action(db, user_id, parent_id, "delete"):
        return False
    raw["state"] = "archived"
    _announce(db, _feed_doc(raw, modified_by=user_id), _boundary.DELETED,
              lambda: db.artifacts.put_artifact(raw))
    from mantle.services import zones
    if raw.get("content_type") == zones.ZONE:
        zones.dropped(db, str(raw.get("root_id") or artifact_id), by=user_id)
    return True


# ─────────────────────────────────────────────────────────────────────────────
# BRICK 4 — grants (Group 4): the CRUDEASIO authorization plane
#
# Everything is an artifact — a grant included. Where the store scoped grants by putting them in
# their own collection (COLLECTION_GRANTS), the lattice instead discriminates by a stamped
# `content_type = _GRANT_CT` on the doc (`Grant.from_dict` ignores unknown keys, so it never leaks
# into the entity), and the grant's lifecycle `state` (active / revoked / pending_accept) lives in
# `doc` beside it.
#
# The narrowing predicate is the grantee or the resource, never the content type: every grant
# shares one `ct`, so `ct` alone selects the whole authorization plane. `_grant_docs_by` is the
# read shape for a question about one principal or one resource, and `state` / expiry are then
# applied to that small set. `_grant_docs` — the whole plane — is for the two questions that
# genuinely range over all of it.
#
# Expiry: store compared `expires_at > DATE_ISO8601(DATE_NOW)` as strings. `_unexpired` parses
# both sides when it can (tolerating 'Z' vs '+00:00' — the string compare misorders those) and
# falls back to the string compare only when parsing fails.
# ─────────────────────────────────────────────────────────────────────────────
try:
    from mantle.entities.grant import Grant as GrantEntity, mask_of as _mask_of
except ImportError:
    from mantle.entities.grant import Grant as GrantEntity, mask_of as _mask_of

_GRANT_CT = "application/vnd.agience.grant+json"


def _doc_mask(d: Dict[str, Any]):
    """A raw grant DOCUMENT's authority as the one attenuation `Mask` — bits AND effect.

    The lattice reads grants as dicts and never as entities on the hot paths, so the natural
    spelling here was `d.get("can_read")` — half the question. A `deny`-effect grant carries
    the bits naming what it denies, so the bare `.get` answers True for it and the grant reads
    as authorizing. That is, in the encoding the entity-side detectors cannot see.

    `SimpleNamespace` rather than handing the mapping straight to `mask_of`: `grant_is_allow`
    is `getattr`-duck-typed, and a dict would present as having no `effect` at all — closed,
    but wrong in a way that would deny every grant in the store. The namespace makes the doc
    look exactly like the entity to the predicates, so no part of the effect vocabulary or the
    flag set is restated here. `Grant.from_dict` is deliberately not used: its `can_read=True`
    default would WIDEN a doc that is missing the column, which is the wrong direction for a
    decoder feeding an authorization decision.
    """
    from types import SimpleNamespace
    return _mask_of(SimpleNamespace(**d))


class GrantWithoutGrantee(ValueError):
    """A grant names no grantee: it reaches no one, and Origin refuses it as malformed."""


def _to_grant_doc(entity: Any) -> Dict[str, Any]:
    # Every grant names its grantee: a person, an invite's token hash, a grant key, a bundle, a
    # principal. 2026-11-09: two grants with an empty grantee were found when Origin's ledger was
    # seeded, written by a direct grant whose request named none.
    if not str(getattr(entity, "grantee_id", "") or "").strip():
        raise GrantWithoutGrantee(f"grant {getattr(entity, 'id', '')!r} names no grantee")
    d = to_lattice_doc(entity)
    d["content_type"] = _GRANT_CT          # the collection-scoping discriminator, doc-side only
    return d


def _grant_docs(db: LatticeDatabase, *, state: Optional[str] = None):
    """EVERY grant in the store, optionally narrowed to one lifecycle state.

    The whole-plane read. `ix_v_ct` narrows it to the grant bucket and no further — all grants
    share one content type — so its cost is the number of grants in the store, not the number
    the caller is actually asking about. That is the right shape for the two questions that
    genuinely range over the whole authorization plane (`access.gated_collections`,
    `access.gated_owner_map`) and the wrong shape for "what does this principal hold", which is
    `_grant_docs_by`."""
    return db.artifacts.list_artifacts(content_type=_GRANT_CT, state=state)


#: No `LIMIT`: a grant read that silently truncated could not tell a principal with no grant on a
#: resource from one whose grant fell off the end of a page.
_ALL_ROWS = 1 << 62


def _grant_docs_by(db: LatticeDatabase, field: str, value: Any) -> list:
    """Grant docs whose `doc.<field>` equals `value` — an index seek, not a scan.

    `field` is `grantee_id`, `resource_id` or `via_zone`, each backed by a partial expression
    index (`schema.ix_v_grantee` / `ix_v_resource` / `ix_v_via_zone`). This is what makes an authorization cost
    O(this principal's grants) instead of O(every active grant on the platform), which matters
    because the light-cone resolver runs it on nearly every authenticated request.

    Returns docs in ANY lifecycle state, filtered by nothing but the field — `list_by_doc_field`
    applies no `state` predicate, so each caller states its own (`== "active"`, or
    `!= "archived"` for the admin view) and the answer stays identical to the whole-plane read
    it replaces. Expiry likewise stays with the caller: `expires_at` is a comparison against now,
    not an equality, so no index can serve it."""
    if not value:
        return []
    try:
        return db.artifacts.list_by_doc_field(
            content_type=_GRANT_CT, field=field, value=value, limit=_ALL_ROWS)
    except (AttributeError, ValueError):
        pass                              # a store without the seek — fall through to the scan
    return [d for d in db.artifacts.list_artifacts(content_type=_GRANT_CT,
                                                   include_archived=True)
            if d.get(field) == value]


def _unexpired(doc: Dict[str, Any]) -> bool:
    """Is this grant's expiry still ahead? Read as a time, the way Origin reads it (review 18):
    stripped, `Z` as UTC, naive as UTC. An expiry that does not parse is already past: never
    compared as text."""
    exp = doc.get("expires_at")
    if not exp:
        return True
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    try:
        e = datetime.fromisoformat(str(exp).strip().replace("Z", "+00:00"))
    except (ValueError, AttributeError, TypeError):
        return False
    if e.tzinfo is None:
        e = e.replace(tzinfo=timezone.utc)
    return e > now


def create_grant(db: LatticeDatabase, entity: Any) -> Any:
    db.artifacts.put_artifact(_to_grant_doc(entity))
    return entity


def get_grant_by_id(db: LatticeDatabase, grant_id: str) -> Optional[Any]:
    raw = db.artifacts.get_artifact(grant_id)
    if raw is None or raw.get("content_type") != _GRANT_CT:   # preserve store's collection scoping
        return None
    return from_lattice_doc(raw, GrantEntity)


#: NOT `Optional`, same shape as `update_artifact` above: one
#: `return entity`, no error path, and callers testing it wrote dead guards.
def update_grant(db: LatticeDatabase, entity: Any) -> Any:
    db.artifacts.put_artifact(_to_grant_doc(entity))
    return entity


def _group_docs(db: LatticeDatabase, grantee_id: str, resource_id: Optional[str] = None) -> list:
    """The group grant docs of the groups the principal's token stated (`group_claims.of`), on
    `resource_id` when given; [] for a principal with none recorded."""
    from mantle.db import group_claims
    groups = set(group_claims.of(grantee_id))
    if not groups:
        return []
    docs = (_grant_docs_by(db, "resource_id", resource_id) if resource_id
            else [d for gid in groups for d in _grant_docs_by(db, "grantee_id", gid)])
    return [d for d in docs if d.get("grantee_type") == "group" and d.get("grantee_id") in groups]


def get_active_grants_for_principal_resource(db: LatticeDatabase, grantee_id: str,
                                             resource_id: str) -> list:
    """The direct grants one principal holds on one resource, for grant management (issue,
    revoke, provision): the grants on the resource, by its index, kept for this principal. Access
    is never decided from it: that is the diamond resolver's (`search/mantle/lightcone.py`).

    An invite is no principal's grant until it is claimed, whatever its grantee id says (the
    claim token's hash, which no principal id matches): the light-cone verifier reads only
    principal grants, and so does this. The group grants of the groups the principal's token
    stated count as its own (`group_claims`)."""
    if not grantee_id or not resource_id:
        return []
    docs = [d for d in _grant_docs_by(db, "resource_id", resource_id)
            if d.get("grantee_id") == grantee_id] + _group_docs(db, grantee_id, resource_id)
    return [from_lattice_doc(d, GrantEntity) for d in docs
            if d.get("state") == "active"
            and d.get("resource_id") == resource_id
            and d.get("grantee_type") != "invite"
            and _unexpired(d)]


def get_active_grants_for_grantee(db: LatticeDatabase, grantee_id: str,
                                  grantee_type: str = "user") -> list:
    """The active grants a grantee holds; a user principal's include the group grants of the
    groups its token stated (`group_claims`)."""
    docs = [d for d in _grant_docs_by(db, "grantee_id", grantee_id) if d.get("grantee_type") == grantee_type]
    if grantee_type == "user":
        docs += _group_docs(db, grantee_id)
    return [from_lattice_doc(d, GrantEntity) for d in docs
            if d.get("state") == "active"
            and _unexpired(d)]


def _reach_rows(db: LatticeDatabase, grantee_id: str, grantee_type: str) -> list:
    return db.artifacts.db.read().execute(
        "SELECT grant_id, resource_id, effect, flags, expires_at FROM grant_reach "
        "WHERE grantee_id = ? AND state = 'active' AND grantee_type = ?",
        (str(grantee_id), str(grantee_type))).fetchall()


class ReachGrant:
    """A grant as its reach row gives it: the fields "what may this principal reach" reads (its id,
    resource, effect, expiry and kind) and its authority as one `Mask` (`mask`), which
    `entities.grant.mask_of` returns as is. Built from `grant_reach` without parsing the doc."""

    __slots__ = ("id", "resource_id", "effect", "expires_at", "grantee_type", "mask")

    def __init__(self, id, resource_id, effect, expires_at, grantee_type, mask):
        self.id, self.resource_id, self.effect = id, resource_id, effect
        self.expires_at, self.grantee_type, self.mask = expires_at, grantee_type, mask

    def __repr__(self) -> str:                                    # pragma: no cover - debugging
        return "ReachGrant(%r on %r, %r)" % (self.id, self.resource_id, self.mask)


def active_reach_grants(db: LatticeDatabase, grantee_id: str,
                        grantee_type: str = "user") -> list:
    """The active, unexpired grants a grantee holds, a user's including the group grants of the
    groups its token stated, as :class:`ReachGrant`: what `get_active_grants_for_grantee` answers,
    read from `grant_reach` rather than by parsing every grant doc. An account holding tens of
    thousands of grants reads them in a fraction of a second this way, against seconds for the
    docs."""
    try:
        rows = [(r, grantee_type) for r in _reach_rows(db, grantee_id, grantee_type)]
        if grantee_type == "user":
            from mantle.db import group_claims
            for gid in group_claims.of(grantee_id):
                rows.extend((r, "group") for r in _reach_rows(db, gid, "group"))
    except sqlite3.OperationalError:
        # No `grant_reach` in this store (an embedded genesis store): the grants by their docs.
        return get_active_grants_for_grantee(db, grantee_id=grantee_id, grantee_type=grantee_type)
    return _reach_grants(rows)


def _reach_grants(rows) -> list:
    """`[((grant_id, resource_id, effect, flags, expires_at), grantee_type)]` as unexpired
    :class:`ReachGrant`."""
    from mantle.attenuation import _ALLOW_BIT, Mask
    out = []
    for (grant_id, resource_id, effect, flags, expires_at), gtype in rows:
        if expires_at and not _unexpired({"expires_at": expires_at}):
            continue
        # As `Grant` normalizes it: an empty or absent effect is an allow.
        norm = str(effect or "").strip().lower() or "allow"
        mask = Mask(int(flags) | (_ALLOW_BIT if norm == "allow" else 0))
        out.append(ReachGrant(grant_id, resource_id or "", norm, expires_at, gtype, mask))
    return out


def reach_grants_by_id(db: LatticeDatabase, grant_ids, grantee_id: str,
                       grantee_type: str = "user") -> Optional[list]:
    """Of the grants `grant_ids`, those :func:`active_reach_grants` would answer for this grantee
    now (active, unexpired, held by it or, for a user, by one of its groups), read by the reach
    index's key: what a few written grants change of a grantee's held grants, without reading the
    rest. None when the store has no `grant_reach`."""
    ids = sorted({str(i) for i in grant_ids if i})
    from mantle.db import group_claims
    who = {(str(grantee_id), grantee_type)}
    if grantee_type == "user":
        who |= {(str(gid), "group") for gid in group_claims.of(grantee_id)}
    rows = []
    try:
        con = db.artifacts.db.read()
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            for r in con.execute(
                    "SELECT grant_id, resource_id, effect, flags, expires_at, grantee_id, grantee_type "
                    "FROM grant_reach WHERE grant_id IN (%s) AND state = 'active'"
                    % ",".join("?" * len(part)), part).fetchall():
                if (str(r[5]), str(r[6])) in who:
                    rows.append((tuple(r[:5]), str(r[6])))
    except (sqlite3.OperationalError, AttributeError):
        return None
    return _reach_grants(rows)


def active_reach_grants_on(db: LatticeDatabase, grantee_id: str, resource_ids,
                           grantee_type: str = "user") -> Optional[list]:
    """:func:`active_reach_grants` kept to those on `resource_ids`, read by the reach index on
    `(resource_id, grantee_id)`: the diamond resolver's seeds for a few targets, whose cost follows
    the nodes above them, not every grant the grantee holds. None when the store has no
    `grant_reach`."""
    ids = sorted({str(r) for r in resource_ids if r})
    from mantle.db import group_claims
    who = [(str(grantee_id), grantee_type)]
    if grantee_type == "user":
        who += [(str(gid), "group") for gid in group_claims.of(grantee_id)]
    rows = []
    try:
        con = db.artifacts.db.read()
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            marks = ",".join("?" * len(part))
            for gid, gtype in who:
                rows.extend((r, gtype) for r in con.execute(
                    "SELECT grant_id, resource_id, effect, flags, expires_at FROM grant_reach "
                    "WHERE resource_id IN (%s) AND grantee_id = ? AND state = 'active' "
                    "AND grantee_type = ?" % marks, (*part, gid, gtype)).fetchall())
    except (sqlite3.OperationalError, AttributeError):
        return None
    return _reach_grants(rows)


def active_holders_on(db: LatticeDatabase, resource_id: str) -> list:
    """`[(grantee_id, ReachGrant)]` for every active, unexpired grant on `resource_id`, any grantee,
    read by the reach index on `resource_id`: the resolver's answer to who holds a grant on one
    resource. A store with no `grant_reach` (an embedded genesis store) reads the grant docs."""
    try:
        rows = db.artifacts.db.read().execute(
            "SELECT grantee_id, grant_id, resource_id, effect, flags, expires_at, grantee_type "
            "FROM grant_reach WHERE resource_id = ? AND state = 'active'",
            (str(resource_id),)).fetchall()
    except (sqlite3.OperationalError, AttributeError):
        from mantle.entities.grant import mask_of
        out = []
        for g in get_grants_for_collection(db, resource_id):
            if getattr(g, "state", "active") != "active" or not _unexpired(
                    {"expires_at": getattr(g, "expires_at", None)}):
                continue
            effect = str(getattr(g, "effect", "") or "").strip().lower() or "allow"
            out.append((str(g.grantee_id or ""), ReachGrant(
                g.id, str(resource_id), effect, getattr(g, "expires_at", None),
                getattr(g, "grantee_type", "") or "", mask_of(g))))
        return out
    # `_reach_grants` drops an expired grant, so each row is read on its own to keep its grantee.
    return [(str(r[0] or ""), g) for r in rows
            for g in _reach_grants([((r[1], r[2], r[3], r[4], r[5]), r[6])])]


def contains_ancestors(db: LatticeDatabase, nodes, cap: int) -> Optional[set]:
    """*nodes* and every node above them by any `contains` edge, a creation edge or a link,
    whatever it conducts: where a grant could sit to reach them. None when the walk passes `cap`
    nodes, an edge set is truncated, or the store has no batched edge read."""
    seen = {str(n) for n in nodes if n}
    front = sorted(seen)
    while front:
        if getattr(db.graph, "edges_of_many", None) is None:
            return None
        try:
            edges = db.graph.edges_of_many(front, label=_CONTAINS, direction="in")
        except Exception:  # noqa: BLE001 — truncated or unreadable: the caller reads every seed
            return None
        nxt = []
        for n in front:
            for e in edges.get(n, ()) or ():
                src = e.get("src")
                if src and src not in seen:
                    seen.add(src)
                    nxt.append(src)
        if len(seen) > cap:
            return None
        front = nxt
    return seen


def active_reach(db: LatticeDatabase, grantee_id: str, grantee_type: str = "user") -> list:
    """`[(resource_id, Mask, grant_id)]` of :func:`active_reach_grants`."""
    return [(g.resource_id, g.mask, g.id) for g in active_reach_grants(db, grantee_id, grantee_type)]


def get_grants_for_grantee(db: LatticeDatabase, grantee_id: str, grantee_type: str = "user") -> list:
    """ALL grants naming a grantee, any state but archived (the admin view, as
    `get_grants_for_collection` is for a resource)."""
    return [from_lattice_doc(d, GrantEntity)
            for d in _grant_docs_by(db, "grantee_id", grantee_id)
            if d.get("grantee_type") == grantee_type and state_of(d) != "archived"]


def get_grants_for_collection(db: LatticeDatabase, collection_id: str) -> list:
    """ALL grants on a resource, any state (the admin/share management view).

    Head-only: `!= "archived"` is what the whole-plane read applied through
    `list_artifacts`, restated here because the seek carries no state predicate of its own."""
    return [from_lattice_doc(d, GrantEntity)
            for d in _grant_docs_by(db, "resource_id", collection_id)
            if state_of(d) != "archived"]


def get_requested_grants(db: LatticeDatabase) -> list:
    """Every grant still `requested`, oldest first: the requests waiting for an answer. Reach
    decides nothing here; who may answer one is asked of each by its caller."""
    docs = sorted(_grant_docs(db, state="requested"), key=lambda d: str(d.get("created_time") or ""))
    return [from_lattice_doc(d, GrantEntity) for d in docs]


def upsert_user_collection_grant(db: LatticeDatabase, *, user_id: str, collection_id: str,
                                 granted_by: str,
                                 can_create: bool = False, can_read: bool = True,
                                 can_update: bool = False, can_delete: bool = False,
                                 can_evict: bool = False, can_invoke: bool = False,
                                 can_add: bool = False, can_share: bool = False,
                                 can_admin: bool = False,
                                 name: Optional[str] = None, create: bool = True):
    """Upsert a user→artifact grant. Returns ``(grant, changed)``: the active user grant has its
    flags updated in place, else one is minted. With ``create=False`` none is minted, and
    ``(None, False)`` says there was no grant to change."""
    import uuid as _uuid

    existing = get_active_grants_for_principal_resource(
        db, grantee_id=user_id, resource_id=collection_id)
    user_grant = next((g for g in existing if g.grantee_type == "user"), None)
    new_flags = dict(
        can_create=can_create, can_read=can_read, can_update=can_update,
        can_delete=can_delete, can_evict=can_evict, can_invoke=can_invoke,
        can_add=can_add, can_share=can_share, can_admin=can_admin,
    )
    if user_grant is not None:
        # The release candidate (`AGIENCE_PLANE=rc`) runs on a copy of production's store under a
        # key of its own, so every name production sealed reads as none there and a difference
        # cannot be told: on that plane alone the name stays sealed as it is and only the rights
        # converge (2026-11-09: `platform_operators` stopped the release candidate). Anywhere else
        # a seal that will not open is a fault (a corrupt row, a rotation gone wrong), and the
        # write still fails on it (`to_lattice_doc` refuses to overwrite what it cannot open).
        unopened = getattr(user_grant, "_node_sealed", None) is not None
        on_copy = (os.getenv("AGIENCE_PLANE") or "").strip().lower() == "rc"
        settable = name is not None and not (unopened and on_copy)
        changed = any(getattr(user_grant, k) != v for k, v in new_flags.items())
        if settable:
            changed = changed or (user_grant.name != name)
        if not changed:
            return user_grant, False
        for k, v in new_flags.items():
            setattr(user_grant, k, v)
        if settable:
            user_grant.name = name
        #: NO `or user_grant` FALLBACK. `update_grant` has one
        #: `return entity` and `GrantEntity` defines neither `__bool__` nor `__len__`, so the
        #: right-hand side was never evaluated. It read as "use the stored copy if the write
        #: gave nothing back", which is a sentence about a failure mode this function does not
        #: have — and the two sides were the same object anyway.
        update_grant(db, user_grant)
        return user_grant, True
    if not create:
        return None, False
    from mantle.services.seed_plan import grant_id as _planned_id
    grant = GrantEntity(
        id=_planned_id(collection_id, "user", user_id) or str(_uuid.uuid4()),
        resource_id=collection_id,
        grantee_type="user",
        grantee_id=user_id,
        granted_by=granted_by,
        name=name,
        **new_flags,
    )
    create_grant(db, grant)
    return grant, True


def get_active_grants_by_key(db: LatticeDatabase, token: str) -> list:
    """Grant-key auth: hash the presented token, match `grantee_type == "grant_key"`.

    This finds only the ROOT grant. A bundle root carries no `resource_id` of its own,
    so a caller that stops here sees an empty-handed key; expanding the members and
    applying the root's ceiling is `grant_key_service.resolve`, which is what the auth
    path actually uses. This stays as the storage-layer primitive underneath it.
    """
    from mantle.services.grant_key_service import hash_token
    return get_active_grants_for_grantee(
        db, grantee_id=hash_token(token), grantee_type="grant_key")


def get_active_grant_key_grants_for_collection(db: LatticeDatabase, collection_id: str) -> list:
    return [from_lattice_doc(d, GrantEntity)
            for d in _grant_docs_by(db, "resource_id", collection_id)
            if d.get("state") == "active"
            and d.get("grantee_type") == "grant_key"
            and _unexpired(d)]


def get_collections_by_owner_and_type(db: LatticeDatabase, owner_id: str,
                                      content_type: str) -> list:
    return get_containers_for_user(db, owner_id, content_type)


def get_containers_for_user(db: LatticeDatabase, user_id: str,
                            content_type: Optional[str] = None) -> list:
    """The containers the user's read grants sit on that its light cone holds
    (`access.granted_resources`), optionally of one content_type. A container is typed, so a
    resource with no content_type is not one."""
    from mantle.db.access import granted_resources
    out = []
    for cid in granted_resources(db, user_id):
        raw = db.artifacts.get_artifact(cid)
        if raw is None:
            continue
        ct = raw.get("content_type")
        if ct is None or ct == _GRANT_CT:
            continue
        if content_type is not None and ct != content_type:
            continue
        out.append(from_lattice_doc(raw, CollectionEntity))
    return out


def _put_typed(db: LatticeDatabase, entity: Any, ct: str) -> Any:
    d = to_lattice_doc(entity)
    d["content_type"] = ct
    db.artifacts.put_artifact(d)
    return entity


def _typed_docs(db: LatticeDatabase, ct: str):
    return db.artifacts.list_artifacts(content_type=ct)


def _get_typed(db: LatticeDatabase, id: str, ct: str, cls: Type[T]) -> Optional[T]:
    raw = db.artifacts.get_artifact(id)
    if raw is None or raw.get("content_type") != ct:
        return None
    return from_lattice_doc(raw, cls)


# ── WHERE-index materialization bookkeeping ──────────────────────────────────
# A membership set: "this artifact version has been sent for WHERE indexing". Namespaced ids —
# the marker for artifact X must not collide with X itself in the shared id space.
_MATERIALIZED_CT = "application/vnd.agience.materialized-marker+json"


def is_materialized(db: LatticeDatabase, artifact_id: str) -> bool:
    raw = db.artifacts.get_artifact("materialized:" + artifact_id)
    return raw is not None and raw.get("content_type") == _MATERIALIZED_CT


def mark_materialized(db: LatticeDatabase, artifact_id: str) -> None:
    """Idempotent (upsert) — called by the index JOB, after the work.

    Called after the work, not at enqueue time: a marker written at enqueue time would say work
    was queued while its reader treats it as work done. Called from
    `pipeline_unified._mark_indexed`.

    Best-effort by design: the marker is an optimisation, and failing to write one costs a
    re-index, not correctness. It is not best-effort silently: the reader
    (`services/workspace_service.py:1164`) treats a missing marker as "not yet indexed", which is
    the safe direction, and a present one as "skip" — so a silent write failure is survivable, but
    a silent write is not diagnosable, which is why a write failure is logged at debug with the
    artifact id and the exception type. The swallow itself is kept deliberately, because raising
    here would fail an ingest over a cache entry.
    """
    from datetime import datetime, timezone
    try:
        db.artifacts.put_artifact({
            "id": "materialized:" + artifact_id,
            "content_type": _MATERIALIZED_CT,
            "at": datetime.now(timezone.utc).isoformat(),
        })
    except Exception as exc:  # noqa: BLE001 — see the docstring: survivable, but not silent
        _log.debug("mark_materialized(%s) did not write: %s: %s",
                   artifact_id, type(exc).__name__, exc)


# ── from-import compat: the handful of names routers/services import directly ─
_WORKSPACE_CT = "application/vnd.agience.workspace+json"

#: store collection-name compat — `query_documents` routes each to its typed plane.
COLLECTION_GRANTS = "grants"
COLLECTION_ARTIFACTS = "artifacts"
_COLLECTION_TO_CT = {COLLECTION_GRANTS: _GRANT_CT}

#: The typed side-planes that share the vertex table. An "artifacts" query must NOT see them —
#: in store they were separate collections, and that scoping is part of the contract.
_SIDE_PLANE_CTS = frozenset({
    _GRANT_CT, _MATERIALIZED_CT,
    # Retired planes. Nothing writes these, but a lattice provisioned by an older version may
    # still hold their rows, and scoping is about what a query may SEE — dropping the name here
    # would surface those rows in `artifacts` results. Commits are among them: an artifact's
    # changes are its versions.
    "application/vnd.agience.commit+json",
    "application/vnd.agience.commit-item+json",
    "application/vnd.agience.api-key+json",
    "application/vnd.agience.server-credential+json",
    "application/vnd.agience.server-jwk+json",
})

# The stream router imports the decrypt hook under this name; ONE boundary either way.
_decrypt_artifact_content = _boundary.decrypt_artifact_content


def _is_missing_acting_principal(exc: BaseException) -> bool:
    """Is this decryption failure really "nobody is acting", rather than "the bytes will not open"?

    Walks `__cause__`/`__context__` because the boundary wraps the original. Matched on the
    exception TYPE, not on message text: a message is prose and changes, and a scan that silently
    skipped every document because a rename broke a substring match is exactly the failure this
    guard exists to prevent.
    """
    try:
        from mantle.services.acting_principal import NoActingPrincipal
    except Exception:
        return False
    seen = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, NoActingPrincipal):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _is_key_custody_denial(exc: BaseException) -> bool:
    """Is this a REFUSAL to issue key material, rather than bytes that will not open?

    `KeyCustodyDenied` is the base every refusal subclasses, chosen over listing `GrantDenied` by
    hand for the reason its own docstring gives: "any new refusal type is caught by the first
    clause automatically, without a hand-listed tuple that a new subclass could silently fall
    through into". Matched on TYPE and walked through `__cause__`/`__context__`, like
    `_is_missing_acting_principal`, because the boundary wraps the original.

    A denial is NOT damage. `propagate='[]'` on a `contains` edge is `attenuation`'s absorbing
    deny — a deliberate statement that no authority crosses that edge — and an artifact behind one
    is not broken, it is simply not this caller's to read.
    """
    try:
        from mantle.services.acting_principal import KeyCustodyDenied
    except Exception:
        return False
    seen = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, KeyCustodyDenied):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def iter_documents(db: LatticeDatabase, cls: Type[T], collection_name: str,
                   filters: dict, *, unreadable: str = "raise",
                   skipped_out: Optional[list] = None,
                   denied: str = "raise",
                   denied_out: Optional[list] = None):
    """Equality-filtered scan of one typed plane (store's generic AQL helper).
    `artifacts` = every doc NOT in a typed side-plane (store's collection scoping preserved).

    `unreadable` decides what a document that cannot be hydrated does to the scan:

      * ``"raise"`` (default) — it ends the scan. A read that returns a short list because one
        document was unreadable is worse than no read: the caller cannot tell a filtered result
        from a truncated one, so every ordinary caller keeps this.
      * ``"skip"`` — it is left out and the scan continues. This is for maintenance passes, whose
        job is to do what can be done to the rest, and only where the caller reports what it
        skipped. `search.init_search` is the case it exists for: without it, a single artifact whose
        content was written under a key the node does not hold raises out of this loop and blocks
        the rebuild of every other document.

    `skipped_out`, when given, receives one `(id, reason)` per skipped document. An explicit
    collector rather than an attribute on the returned list: a list cannot carry one, and a caller
    that must report what it could not read should have to ask for that, not discover it.

    Skipping is opt-in and per call rather than a property of the store, because "carry on without
    it" is a statement about what the CALLER is doing, and a store cannot know that.

    `denied` is the same shape for a DIFFERENT thing, and the two are kept apart on purpose:

      * ``unreadable`` — the bytes will not open. Damage.
      * ``denied`` — key custody was REFUSED. The caller may not read this document, which is a
        real and correct answer rather than a fault. `propagate='[]'` on a `contains` edge is
        `attenuation`'s absorbing deny; an artifact behind one is working exactly as configured.

    Folding a denial into ``unreadable`` would file a deliberate authorization decision as
    corruption, and would report a store that is behaving correctly as a damaged one.

      * ``"raise"`` (default) — a denial ends the scan. `KeyCustodyDenied`'s own docstring states
        the rule this keeps: **"not authorized" must not become "no results"**. Every ordinary
        caller keeps this, so no read can quietly narrow to what the caller happens to be allowed.
      * ``"omit"`` — the document is left out and the scan continues, for a maintenance pass whose
        job is to act on what it MAY read. Indexing a document you may not read is not a thing
        that should happen, so for those callers omission is the correct behaviour rather than a
        concession. `denied_out` receives one `(id, reason)` per omitted document.

    A pass that is denied EVERYTHING still raises, even under ``"omit"``: that is a
    misprovisioned run, not a store with a few deny edges in it, and returning an empty list
    would report "nothing to do" for "I was allowed to see nothing".
    """
    if unreadable not in ("raise", "skip"):
        raise ValueError("query_documents: unreadable must be 'raise' or 'skip', got %r"
                         % (unreadable,))
    if denied not in ("raise", "omit"):
        raise ValueError("query_documents: denied must be 'raise' or 'omit', got %r" % (denied,))
    if collection_name == COLLECTION_ARTIFACTS:
        docs = (d for d in db.artifacts.list_artifacts()
                if d.get("content_type") not in _SIDE_PLANE_CTS)
    else:
        ct = _COLLECTION_TO_CT.get(collection_name)
        if ct is None:
            raise ValueError("query_documents: unmapped collection %r on the lattice"
                             % (collection_name,))
        docs = _typed_docs(db, ct)
    skipped: list = []
    refused: list = []
    considered = 0
    for d in docs:
        if not all(d.get(k) == v for k, v in (filters or {}).items()):
            continue
        considered += 1
        if unreadable == "raise" and denied == "raise":
            yield from_lattice_doc(d, cls)
            continue
        _id = str(d.get("id") or d.get("_key") or "?")   # off the RAW doc: hydration is what failed
        try:
            hydrated = from_lattice_doc(d, cls)
        # A refusal needs its OWN clause: `GrantDenied` is `KeyCustodyDenied` -> `PermissionError`
        # and is NOT a `ContentDecryptionError`, so it reaches here unwrapped and the clause below
        # never sees it. Measured on 71/home — one `GrantDenied` escaping this loop ended a
        # 2,165,867-artifact rebuild. `NoActingPrincipal` subclasses the same base, so the
        # fails-for-every-document case is re-raised here exactly as it is below.
        except _KeyCustodyDenied as exc:
            if denied == "raise" or _is_missing_acting_principal(exc):
                raise
            refused.append((_id, "%s: %s" % (type(exc).__name__, exc)))
        except _boundary.ContentDecryptionError as exc:
            # The boundary also WRAPS a refusal in some paths, so the same question is asked again
            # on the chain. A deny is not damage: it is `attenuation`'s absorbing deny doing its
            # job, and filing it under `unreadable` would report a correctly-configured store as a
            # corrupted one.
            if _is_key_custody_denial(exc) and not _is_missing_acting_principal(exc):
                if denied == "raise":
                    raise
                refused.append((_id, "%s: %s" % (type(exc).__name__, exc)))
                continue
            # Narrow by design. `ContentDecryptionError` covers two different things, and only one
            # of them is a document worth skipping:
            #
            #   * the content does not decrypt with the keys this node holds — data, and the case
            #     this mode exists for;
            #   * the CALLER has no acting principal, so no key material could be issued at all
            #     (`acting_principal.NoActingPrincipal`, surfaced through the same boundary).
            #
            # The second is a misconfigured run, not a damaged store, and it fails for EVERY
            # document. Skipping it would rebuild an index from whatever happened to be readable
            # and report that as complete — measured here, 142 healthy artifacts read as unreadable
            # from a script that simply had no principal in scope. So that case is re-raised: a run
            # that cannot read anything must say so, not quietly produce a smaller index.
            if unreadable == "raise" or _is_missing_acting_principal(exc):
                raise
            skipped.append((_id, "%s: %s" % (type(exc).__name__, exc)))
        else:
            yield hydrated
    if skipped:
        if skipped_out is not None:
            skipped_out.extend(skipped)
        _log.warning("query_documents(%s): %d document(s) could not be hydrated and were skipped; "
                     "first is %s (%s)", collection_name, len(skipped), skipped[0][0], skipped[0][1])
    if refused:
        # Denied EVERYTHING is a misprovisioned run, not a store with a few deny edges in it.
        # Returning [] there would report "nothing to do" for "I was allowed to see nothing" —
        # the same failure the `NoActingPrincipal` guard above exists to prevent, one layer out.
        if considered and len(refused) == considered:
            raise PermissionError(
                "query_documents(%s): key custody was refused for ALL %d document(s), so this "
                "caller may read none of them. Returning an empty result would report 'nothing to "
                "do' for 'I was allowed to see nothing'. First: %s (%s)"
                % (collection_name, considered, refused[0][0], refused[0][1]))
        if denied_out is not None:
            denied_out.extend(refused)
        _log.warning("query_documents(%s): %d of %d document(s) refused key custody and were "
                     "omitted — these are deny decisions, not damage; first is %s (%s)",
                     collection_name, len(refused), considered, refused[0][0], refused[0][1])



def query_documents(db: LatticeDatabase, cls: Type[T], collection_name: str,
                    filters: dict, *, unreadable: str = "raise",
                    skipped_out: Optional[list] = None,
                    denied: str = "raise",
                    denied_out: Optional[list] = None) -> list:
    """:func:`iter_documents`, materialised. The list form every ordinary caller wants.

    A scan of the artifacts plane hydrates every document, which means DECRYPTING every
    document, so the list is far larger than the rows it came from. Measured on 71/home: the
    materialised form of 2,165,743 artifacts drove a reindex past 16 GB of working set and into
    the pagefile before it had written a single index entry. A caller walking the whole plane
    should iterate:func:`iter_documents` in bounded chunks and let each chunk fall out of scope;
    this wrapper is for the bounded reads — one collection, one filter — where the whole result
    is the point and it is small.
    """
    return list(iter_documents(db, cls, collection_name, filters,
                               unreadable=unreadable, skipped_out=skipped_out,
                               denied=denied, denied_out=denied_out))


def get_collections_by_owner_id(db: LatticeDatabase, owner_id: str) -> list:
    return get_containers_for_user(db, owner_id)


def get_artifacts_by_creator_id(db: LatticeDatabase, creator_id: str) -> list:
    """Non-archived artifacts by `created_by` (the person-card / owner-memory lookups)."""
    return [from_lattice_doc(d, ArtifactEntity)
            for d in db.artifacts.list_artifacts(created_by=creator_id)
            if d.get("content_type") not in _SIDE_PLANE_CTS]


def _collection_ids_for_root(db: LatticeDatabase, root_id: str,
                             is_workspace: Dict[str, bool]) -> list:
    """`get_collection_ids_for_root` with the workspace verdict carried in from outside.

    Deciding whether a container is a workspace costs one artifact read, and the same handful of
    containers recur across every root in a batch — so the verdict is memoized by the caller and
    the read happens once per container rather than once per (root, container) pair."""
    out: list = []
    try:
        for e in (db.graph.edges_of(root_id, direction="in") or []):
            cid = e.get("src")
            if not cid or cid in out:
                continue
            verdict = is_workspace.get(cid)
            if verdict is None:
                col = db.artifacts.get_artifact(cid)
                verdict = col is not None and col.get("content_type") == _WORKSPACE_CT
                is_workspace[cid] = verdict
            if verdict:
                continue
            out.append(cid)
    except EdgesTruncated:
        # "Every collection holding an edge to this root" is what the sharing checks and the
        # collection breadcrumbs read; a clipped list here quietly turns a shared artifact into an
        # unshared one.
        raise
    except Exception:
        return out
    return out


def get_collection_ids_for_root(db: LatticeDatabase, root_id: str) -> list:
    """Every collection (excluding workspaces) holding an edge to this root."""
    return _collection_ids_for_root(db, root_id, {})


def batch_get_collection_ids_for_roots(db: LatticeDatabase, root_ids: list) -> Dict[str, list]:
    """`{root_id -> collection ids}` for many roots, sharing one workspace-verdict cache.

    Still one edge read per root — containment is indexed per root and there is no cross-root
    edge query — but the container reads behind the workspace filter collapse to one per
    distinct container across the whole batch."""
    is_workspace: Dict[str, bool] = {}
    return {r: _collection_ids_for_root(db, r, is_workspace) for r in (root_ids or [])}


def batch_get_container_ids_for_roots(db: LatticeDatabase, root_ids: list) -> Dict[str, list]:
    """`{root_id -> every container holding it}`, workspaces included.

    A workspace is a collection is an artifact, so this is the whole answer to "where is this
    artifact": `batch_get_collection_ids_for_roots` leaves workspaces out for the sharing checks
    that read it. Raises `EdgesTruncated` rather than return a clipped list."""
    out: Dict[str, list] = {}
    for root in root_ids or []:
        seen: list = []
        for e in (db.graph.edges_of(root, direction="in") or []):
            cid = e.get("src")
            if cid and cid not in seen:
                seen.append(cid)
        out[root] = seen
    return out


def list_live_artifacts_by_context_content_type(db: LatticeDatabase, content_type: str, *,
                                                created_by: Optional[str] = None) -> list:
    """Live artifacts whose ``context.content_type`` matches (trust-config loads).
    `created_by` narrows to one principal — the trust boundary: a label alone never confers
    trust, only provenance does.

    The query first narrows by the indexed `content_type` column (`ix_v_ct`), then confirms the
    match against `context.content_type`, which stays authoritative: `content_type` narrows,
    context decides. The caller already writes the value it searches for into the artifact's own
    `content_type` (issuers, at `services/issuers.py`), so the
    narrowing is exact rather than a heuristic. A row whose `content_type` and
    `context.content_type` disagree is a writer bug, and is excluded rather than silently
    included."""
    out = []
    for d in db.artifacts.list_artifacts(state="live", created_by=created_by,
                                         content_type=content_type):
        ctx = d.get("context")
        if isinstance(ctx, str):
            try:
                ctx = json.loads(ctx)
            except ValueError:
                ctx = {}
        if isinstance(ctx, dict) and ctx.get("content_type") == content_type:
            out.append(from_lattice_doc(d, ArtifactEntity))
    return out


def spend_challenge(db: LatticeDatabase, digest: str, until: float) -> bool:
    """Mark the inbound challenge with this digest used, kept until ``until`` (epoch seconds).
    Answers True the first time a digest is spent and False every time after, decided in one
    write, so two requests racing with the same challenge cannot both pass. Rows whose window has
    closed are dropped in the same write."""
    import time as _time
    with db.artifacts.db.write() as cur:
        cur.execute("DELETE FROM spent_challenge WHERE until < ?", (_time.time(),))
        cur.execute("INSERT OR IGNORE INTO spent_challenge(digest, until) VALUES(?, ?)",
                    (digest, float(until)))
        return (cur.rowcount or 0) == 1


__all__ = [
    "LatticeDatabase", "open_database",
    "after_key", "mid_key",
    "to_lattice_doc", "from_lattice_doc",
    "create_artifact", "get_artifact", "update_artifact", "delete_artifact",
    "get_latest_live_artifact", "get_current_in_collection",
    "get_current_in_any_collection",
    "get_current_in_collection_many", "get_current_in_any_collection_many",
    "list_version_history",
    "count_children", "has_children",
    "CollectionEntity",
    "create_collection", "get_collection_by_id", "update_collection", "delete_collection",
    "get_last_order_key", "add_artifact_to_collection", "remove_artifact_from_collection",
    "remove_artifacts_from_collection",
    "spend_challenge",
    "origin_chain", "OriginChainUnterminated", "ORIGIN_WALK_CEILING",
    "set_edge_order_key", "reorder_collection_artifacts", "move_members_before",
    "list_collection_artifacts",
    "iter_collection_artifacts", "MemberWalk", "WALK_POSITION", "decrypt_listed",
    "count_other_containers_for_root",
    "GrantEntity",
    "create_grant", "get_grant_by_id", "update_grant",
    "get_active_grants_for_principal_resource", "get_active_grants_for_grantee",
    "get_grants_for_collection", "active_holders_on",
    "upsert_user_collection_grant", "get_active_grants_by_key",
    "get_active_grant_key_grants_for_collection", "get_containers_for_user",
    "get_edge", "add_artifacts_to_collection_batch", "remove_all_edges_for_root",
    "get_origin_parent", "get_origin_root", "list_cone_descendants",
    "get_relationship_target",
    "delete_artifacts_by_root", "archive_artifact",
    "get_collections_by_owner_and_type", "is_materialized", "mark_materialized",
]


def typed_method(artifacts, name):
    """The typed lattice-store method `name`, or None on a store that does not have it.

    Absence means "this store predates the typed rewrite" — it never means "the answer is empty".
    Every caller must therefore fall back to a path that can FAIL, never to a default."""
    fn = getattr(artifacts, name, None)
    return fn if callable(fn) else None
