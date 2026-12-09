"""The store backend — one import point for the routers/services.

The lattice is the store: one SQLite file + FS-CAS content, opened in-process, zero external DB
processes. This module delegates every attribute to `db.lattice_api`; the envelope crypto +
change-event chokepoint lives in `db.doc_boundary`.
"""
from __future__ import annotations

from mantle.db import lattice_api as _impl

_HANDLE = None                            # lattice mode: one store handle per process


def store_handle():
    """The process-wide lattice handle (opened once; SQLite schema created on open)."""
    global _HANDLE
    if _HANDLE is None:
        _HANDLE = _impl.open_database()    # MANTLE_LATTICE_PATH / MANTLE_ORIGIN env
    return _HANDLE


def init_store():
    """Startup store initialization — the boot chokepoint. Opens the process handle;
    there is nothing else to create (the schema rides the open)."""
    return store_handle()


_CONTENT = None                           # the tiered content handle, opened once per process


def store_dirs():
    """`(<lattice file>, <store root>, <service keys dir>)` as this node resolves them.

    The lattice default comes from `lattice_api`, which takes it from `config`, so the content tier
    and the store it belongs to cannot point at two different directories. The keys directory is
    `KEYS_DIR`, else `<store root>/keys`.
    """
    import os
    from pathlib import Path

    db_path = Path(os.path.abspath(os.path.expanduser(
        os.getenv("MANTLE_LATTICE_PATH", str(_impl.DEFAULT_LATTICE_PATH)))))
    root = db_path.parent
    return db_path, root, Path(os.getenv("KEYS_DIR") or (root / "keys"))


def content_keys_dir():
    """The directory that holds `content.key`, or None when no candidate holds one.

    Every reader of the content cipher asks here (`content_handle`, the `/v2` router, the write
    path's key bootstrap), so none of them can be handed a different directory from the one the
    content tier was opened with.

    Two key directories, because they hold two kinds of key. `KEYS_DIR` is the node's service
    identity (`mantle.private.pem`, `origin.private.pem`, the nonce secret). The content cipher
    belongs with the store it encrypts, because a store moved without its key is unreadable, so its
    default is `<store>/keys`. Setting `KEYS_DIR` for the service keys must not redirect the content
    lookup: on a node whose `content.key` sits beside the lattice and whose `KEYS_DIR` holds none,
    that makes the local tier unopenable and every stored body unreachable, the object-store mirror
    included.

    So the directory is found by looking, not by preferring: `KEYS_DIR` first, then
    `<store>/keys`, and whichever holds `content.key` wins. A deployment that keeps the cipher in
    `KEYS_DIR` is served from there. The key may be a file or an entry under the key provider
    (`key_provider.key_ref`).
    """
    from mantle.key_provider import key_ref

    _db_path, root, keys_dir = store_dirs()
    for cand in (keys_dir, root / "keys"):
        if key_ref(cand, "content.key").exists():
            return cand
    return None


def content_handle():
    """The process-wide content handle — local CAS first, an S3/CDN mirror behind it when set.

    A mantle shard is a local CAS file store that can also be backed by S3, local or global;
    S3 is just a CDN. `TieredContentStore` reads a local `FileContentCache` first, consults a
    remote only on a miss and verifies it against the ref, and treats `remote=None` as a
    first-class configuration rather than a degraded one.

    Returns None when this node genuinely has no local content tier — an index-only node is a legal
    shape. Callers must treat None as "this node cannot serve content", never as "not found":
    the two are different answers and only one of them is about the request.

    The cipher is read from `content_keys_dir()`. A missing `content.key` is not a missing tier:
    `_open_lattice_content` returns None when the key is absent, which here would read as
    "index-only node" for what is actually a mis-provisioned one. The key is checked first and
    refused loudly, because a missing key is a silent partition (see `content_encryption`) and the
    whole point of this layer is that it fails where the cause is.
    """
    global _CONTENT
    if _CONTENT is not None:
        return _CONTENT

    import os

    _impl.refuse_default_under_pytest(bool(os.getenv("MANTLE_LATTICE_PATH")))
    db_path, root, keys_dir = store_dirs()
    content_keys = content_keys_dir()
    if content_keys is None:
        raise RuntimeError(
            "no content.key in %s or %s — this node cannot encrypt or read stored content. That is "
            "a PROVISIONING fault, not an empty store: reading on would treat every blob as missing "
            "and report 'no results' for content that is present and unreadable."
            % (keys_dir, root / "keys"))

    from mantle.shard.sqlite_store import _open_content_tier, _open_lattice_content
    cache = _open_lattice_content(str(root), str(content_keys), str(db_path))
    # `cred_dir` is where the S3/CDN mirror's credentials live, which is the SERVICE keys dir —
    # they are infrastructure credentials, not the store's cipher, and the two need not be
    # co-located. Passing both means neither has to move for the other to be found.
    _CONTENT = _open_content_tier(cache, str(content_keys), cred_dir=str(keys_dir))
    return _CONTENT


def get_raw_artifact(db, artifact_id: str):
    """Raw artifact doc by id (the one raw-doc read shape for call sites)."""
    return db.artifacts.get_artifact(artifact_id)


def get_raw_artifacts(db, artifact_ids):
    """Raw artifact docs by id — `{id: doc}`, the plural of `get_raw_artifact`.

    One chunked read for the whole set (see `ArtifactStore.get_many`), so a page of ids is one
    store call rather than one per id. Ids are deduplicated; ids with no row are absent from the
    mapping, so a miss stays a missing key rather than an empty doc."""
    return db.artifacts.get_many(artifact_ids)


def find_newest_by_root(db, root_id: str):
    """Newest non-archived version row for a root (proper-time order), the one doc parsed."""
    return find_newest_by_roots(db, [root_id]).get(str(root_id))


def find_newest_by_roots(db, root_ids):
    """`{root_id: newest non-archived version row}` — the plural of `find_newest_by_root`.

    One row per root of one chunked read (`ArtifactStore.newest_of_many`), however long each
    lineage. A root with no versions, and a root whose every version is archived, are both
    absent from the mapping — the same answer `find_newest_by_root` gives as `None`."""
    return db.artifacts.newest_of_many(root_ids, live=True)


def check_store_health() -> dict:
    """Health for `/status` — reads the maintained counter (no `count(*)` on any path)."""
    try:
        db = store_handle()
        return {"store": "lattice", "store_status": True,
                "vertices": db.artifacts.count()}
    except Exception as e:
        return {"store": "lattice", "store_status": False, "error": str(e)}


def __getattr__(name: str):
    """PEP 562 delegation — the full `db.lattice_api` surface, no name list to fall out of date."""
    return getattr(_impl, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_impl)))
