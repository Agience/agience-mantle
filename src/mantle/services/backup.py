"""A consistent copy of a node's store, taken while it runs, and a node restored from one.

`snapshot` writes the lattice with SQLite's `VACUUM INTO`: one read transaction, so the copy is the
store as of one moment, committed pages in the WAL included, and writers are not held. A plain copy
of the database file while the server runs can miss what is still in the WAL and opens without
complaint. `GET /system/backup` (platform admins) streams a snapshot, and
`python -m mantle.scripts.backup --to FILE` writes one on the node. The core's own store
(`mantle-core.db`, `mantle.core.router.core_path`) is a second file, sealed under `core.key`:
`GET /system/backup/core` and `python -m mantle.scripts.backup --core --to FILE` snapshot it the same
way, recording `CORE_KEY_NAMES`' check values.

The copy holds the store's rows as stored: sealed fields stay sealed, and the content blobs in
`cas/` are files the backup copies as they are. The keys are not in it. They are backed up apart,
under other custody (README, "Backing a node up"). What the copy does hold is a check value for
each key the node seals with (`KEY_NAMES`): a keyed hash that names the key without revealing it,
so a restore can tell the right keys from the wrong ones before anything is read.

`restore` puts a node back from its parts into an empty data directory: the store copy, the core's
copy, the key files, the CAS, and the search indexes, which are derived from the store but take days
to rebuild. The core's search index is in its own file, so its copy restores with its search.
The two stores are copied in separate calls, so a grant made, changed or revoked between them is
in one copy only: a restore with the core's copy brings the core's grants in line with the
store's (`core.grants.resync`), which decides every grant.
It refuses keys whose check values differ from the copy's, since a store opened under the wrong
keys reads as one with nothing in it. Each copy records which store it is (`KINDS`), so a core copy
given as the lattice, or the other way round, is refused, and each copy must pass SQLite's
`quick_check`, so a truncated or damaged download is refused too. Nothing is written until every
copy passes. `python -m mantle.scripts.restore` runs it.

A backup holds what the store held when it was taken. An erasure made after it is undone by
restoring it, so whatever keeps backups must erase from them too, or keep them no longer than an
erasure may wait.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import shutil
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

#: The keys a store's bytes are sealed under: the node's data key (sealed fields, platform
#: settings) and the content cipher (the CAS).
KEY_NAMES = ("encryption.key", "content.key")
#: The keys the core's store is sealed under: the custodian secret its nodes, versions and search
#: tokens derive from, and the content cipher its files share with the CAS.
CORE_KEY_NAMES = ("core.key", "content.key")

#: The table a snapshot records its key check values and its store's kind in. A restore reads and
#: drops it.
CHECK_TABLE = "mantle_backup"
#: The store a copy is of, by the keys it is sealed under: the lattice, or the core's own store.
KINDS = {KEY_NAMES: "lattice", CORE_KEY_NAMES: "core"}

#: The file name a restored store takes in its data directory.
STORE_NAME = "mantle-lattice.db"
#: The file name a restored core store takes beside it (`mantle.core.router.core_path`'s default).
CORE_NAME = "mantle-core.db"


class RestoreRefused(Exception):
    """A restore that would bring up a node that cannot read its own store."""


def store_path(store_db) -> Path:
    """The SQLite file `store_db` reads and writes."""
    path = getattr(getattr(store_db, "conn", None), "path", None)
    if not path:
        raise RuntimeError("this store has no SQLite file to back up")
    return Path(path)


def key_check(key: bytes, name: str) -> str:
    """The check value of the key `name`: names it, reveals nothing of it."""
    return hmac.new(key, ("agience.backup.key-check:" + name).encode("utf-8"),
                    hashlib.sha256).hexdigest()[:32]


def _key_bytes(keys_dir, name: str) -> Optional[bytes]:
    """The key `name` of the keyset in `keys_dir` (a file, or the provider's entry), or None."""
    from mantle.key_provider import key_ref
    ref = key_ref(keys_dir, name)
    try:
        data = ref.read_bytes()
    except (OSError, AttributeError, KeyError):
        return None
    return (data or b"").strip() or None


def _node_keys_dir(source: Path) -> Path:
    return Path(os.getenv("KEYS_DIR") or (source.parent / "keys"))


def key_checks(keys_dirs, names=KEY_NAMES) -> Dict[str, str]:
    """`{name: check value}` for each of `names` found in the first of `keys_dirs` holding it."""
    out: Dict[str, str] = {}
    for name in names:
        for d in keys_dirs:
            key = _key_bytes(d, name)
            if key:
                out[name] = key_check(key, name)
                break
    return out


def snapshot(source: Path, dest: Optional[Path] = None, *, keys_dirs=None,
             key_names=KEY_NAMES) -> Path:
    """Write a consistent copy of the SQLite database at `source` to `dest` (a new owner-only file
    beside `source` when None) and return its path. `dest` must not exist. The copy records the
    check value of each of `key_names` in `keys_dirs` (default the node's `KEYS_DIR`, then
    `<store>/keys`): `KEY_NAMES` for the lattice, `CORE_KEY_NAMES` for the core's store.
    A copy that fails at any step is removed before the error is raised."""
    source = Path(source)
    if dest is None:
        fd, name = tempfile.mkstemp(prefix=".backup-", suffix=".db", dir=str(source.parent))
        os.close(fd)
        os.unlink(name)                       # VACUUM INTO writes a file that does not exist yet
        dest = Path(name)
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(str(dest))
    try:
        _write_copy(source, dest, keys_dirs, key_names)
    except BaseException:
        dest.unlink(missing_ok=True)          # a failed copy leaves nothing beside the store
        raise
    return dest


def _write_copy(source: Path, dest: Path, keys_dirs, key_names=KEY_NAMES) -> None:
    c = sqlite3.connect("file:%s?mode=ro" % source.as_posix(), uri=True, timeout=30)
    try:
        c.execute("VACUUM INTO ?", (str(dest),))
    finally:
        c.close()
    if keys_dirs is None:
        keys_dirs = (_node_keys_dir(source), source.parent / "keys")
    checks = key_checks(keys_dirs, key_names)
    rows = [("taken_at", datetime.now(timezone.utc).isoformat())]
    if checks:
        rows.append(("key_checks", json.dumps(checks, sort_keys=True)))
    if tuple(key_names) in KINDS:
        rows.append(("kind", KINDS[tuple(key_names)]))
    c = sqlite3.connect(str(dest))
    try:
        with c:
            c.execute("CREATE TABLE %s (name TEXT PRIMARY KEY, value TEXT)" % CHECK_TABLE)
            c.executemany("INSERT INTO %s VALUES (?, ?)" % CHECK_TABLE, rows)
    finally:
        c.close()
    if os.name != "nt":
        os.chmod(dest, 0o600)


def _recorded(backup: Path, name: str) -> Optional[str]:
    c = sqlite3.connect("file:%s?mode=ro" % Path(backup).as_posix(), uri=True)
    try:
        if not c.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                         (CHECK_TABLE,)).fetchone():
            return None
        row = c.execute("SELECT value FROM %s WHERE name = ?" % CHECK_TABLE, (name,)).fetchone()
    finally:
        c.close()
    return row[0] if row else None


def recorded_checks(backup: Path) -> Optional[Dict[str, str]]:
    """The key check values `backup` records, or None for a copy that records none."""
    raw = _recorded(backup, "key_checks")
    return json.loads(raw) if raw else None


def recorded_kind(backup: Path) -> Optional[str]:
    """The store `backup` is a copy of (`KINDS`): the kind it records, else the one its key check
    values name (a copy taken before kinds were recorded), else None."""
    kind = _recorded(backup, "kind")
    if kind:
        return kind
    names = tuple(sorted(recorded_checks(backup) or ()))
    return next((k for keys, k in KINDS.items() if tuple(sorted(keys)) == names), None)


def check_copy(backup: Path, kind: str) -> None:
    """Refuse `backup` unless it is a whole SQLite database (`PRAGMA quick_check`) and a copy of
    the `kind` store. A copy that names no kind is taken on the operator's word."""
    try:
        c = sqlite3.connect("file:%s?mode=ro" % Path(backup).as_posix(), uri=True)
        try:
            found = [r[0] for r in c.execute("PRAGMA quick_check")]
        finally:
            c.close()
    except sqlite3.DatabaseError as e:
        raise RestoreRefused(f"{Path(backup).name} is not a whole store copy: {e}") from None
    if found != ["ok"]:
        raise RestoreRefused(f"{Path(backup).name} fails its integrity check: {'; '.join(found[:3])}")
    got = recorded_kind(backup)
    if got is not None and got != kind:
        raise RestoreRefused(f"{Path(backup).name} is a copy of the {got} store, given as the {kind}")


def check_keys(backup: Path, keys_dir: Path) -> None:
    """Refuse `keys_dir` unless it holds every key `backup` was taken under. A copy that records no
    check values cannot be checked, and is refused: restoring it is a step its operator takes on
    their own word (`restore(..., unverified=True)`)."""
    want = recorded_checks(backup)
    if not want:
        raise RestoreRefused("the backup records no key check values, so the keys cannot be checked "
                             "against it; restore it unverified only if you know they are its keys")
    for name, check in sorted(want.items()):
        key = _key_bytes(keys_dir, name)
        if key is None:
            raise RestoreRefused(f"{name} is missing from the keys; the backup was taken under one")
        if not hmac.compare_digest(key_check(key, name), check):
            raise RestoreRefused(f"{name} is not the key the backup was taken under")


def _copy_tree(src: Optional[Path], dst: Path) -> None:
    if src is None:
        dst.mkdir(parents=True, exist_ok=True)
        return
    shutil.copytree(str(src), str(dst))


def _drop_checks(store: Path) -> None:
    c = sqlite3.connect(str(store))
    try:
        with c:
            c.execute("DROP TABLE IF EXISTS %s" % CHECK_TABLE)
    finally:
        c.close()


def restore(backup: Path, keys_dir: Path, into: Path, *, cas: Optional[Path] = None,
            sse: Optional[Path] = None, cells: Optional[Path] = None,
            core: Optional[Path] = None, unverified: bool = False) -> Dict[str, str]:
    """Put a node back into `into` (absent or empty) from its parts, and return the settings that
    point a node at it (`MANTLE_LATTICE_PATH`, `KEYS_DIR`, `MANTLE_SSE_DIR`, `MANTLE_CELL_DIR`, and
    `MANTLE_CORE_PATH` with `core`, the core store's copy). The keys are checked against each copy
    first; nothing is written when they are refused."""
    backup, keys_dir, into = Path(backup), Path(keys_dir), Path(into)
    if not backup.is_file():
        raise RestoreRefused(f"no backup at {backup}")
    if core is not None and not Path(core).is_file():
        raise RestoreRefused(f"no core backup at {core}")
    if not keys_dir.is_dir():
        raise RestoreRefused(f"no keys at {keys_dir}")
    if into.exists() and any(into.iterdir()):
        raise RestoreRefused(f"{into} is not empty; a restore writes only into an empty directory")
    check_copy(backup, "lattice")
    if core is not None:
        check_copy(Path(core), "core")
    if not unverified:
        check_keys(backup, keys_dir)
        if core is not None:
            check_keys(Path(core), keys_dir)
    into.mkdir(parents=True, exist_ok=True)
    store = into / STORE_NAME
    shutil.copyfile(str(backup), str(store))
    _drop_checks(store)
    if core is not None:
        shutil.copyfile(str(core), str(into / CORE_NAME))
        _drop_checks(into / CORE_NAME)
        _resync(store, into / CORE_NAME)
    keys = into / "keys"
    shutil.copytree(str(keys_dir), str(keys))
    _copy_tree(cas, into / "cas")
    _copy_tree(sse, into / "sse")
    _copy_tree(cells, into / "cells")
    if os.name != "nt":
        os.chmod(store, 0o600)
        if core is not None:
            os.chmod(into / CORE_NAME, 0o600)
        os.chmod(keys, 0o700)
        for f in keys.iterdir():
            if f.is_file():
                os.chmod(f, 0o600)
    env = {"MANTLE_LATTICE_PATH": str(store), "KEYS_DIR": str(keys),
           "MANTLE_SSE_DIR": str(into / "sse"), "MANTLE_CELL_DIR": str(into / "cells")}
    if core is not None:
        env["MANTLE_CORE_PATH"] = str(into / CORE_NAME)
    return env


def _resync(store: Path, core: Path) -> Dict[str, int]:
    """The core copy's grants brought in line with the store copy's grants."""
    from mantle.core import grants
    from mantle.core.store import Store
    from mantle.db.lattice_api import open_database

    db, core_store = open_database(str(store)), Store(str(core))
    try:
        return grants.resync(db, core_store)
    finally:
        core_store.close()
        db.close()


def stream_once(path: Path, chunk: int = 1 << 20):
    """Open `path` and return an async iterator of its bytes that removes it when the stream ends,
    fails or is dropped. Where an open file outlives its name (not Windows) the name is removed at
    once, so the copy is gone even if the stream never starts."""
    path = Path(path)
    f = open(path, "rb")
    if os.name != "nt":
        path.unlink(missing_ok=True)

    async def _chunks():
        import anyio

        try:
            while True:
                data = await anyio.to_thread.run_sync(f.read, chunk)
                if not data:
                    return
                yield data
        finally:
            f.close()
            path.unlink(missing_ok=True)

    return _chunks()
