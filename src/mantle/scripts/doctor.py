#!/usr/bin/env python3
"""Check that a local shard is safe for real data. The `mantle-doctor` console script.

    mantle-doctor                              # the configured data directory, server on port 8081
    mantle-doctor --path ./.data/mantle-lattice.db --keys-dir ./.data/keys
    mantle-doctor --port 9000 --min-free-mb 2048

Each safety property of a shard lives where it is enforced: key files are written owner-only
(`mantle.key_files`), `mantle-serve` listens on loopback unless `--host` says otherwise, the
content key opens what the store holds, the store records its schema step (`db.schema`), and
the server refuses writes below its free-space reserve (`services.storage_room`). This command checks them together and prints one line per check:

    PASS key files: every secret in /home/me/.data/keys is owner-only
    FAIL bind: a server on port 8081 answers on 203.0.113.20, beyond this machine. Fix: ...

It exits 0 when every check passes and 1 when any fails. A check it cannot run (no server is
answering, no stored content yet) passes and says why. It only reads: it never changes a file,
never creates a store, and opens the store read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import sqlite3
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

#: The port `mantle-serve` listens on unless told otherwise.
DEFAULT_PORT = 8081

#: Stored objects tried against the content key. Any one that opens proves the key is this
#: store's; none opening proves it is not.
_SAMPLE = 64

_OTHERS = 0o077


@dataclass
class Check:
    name: str
    ok: bool
    says: str

    def line(self) -> str:
        return "%s %s: %s" % ("PASS" if self.ok else "FAIL", self.name, self.says)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


# ── key files and directories ────────────────────────────────────────────────────────────────


def check_modes(data_dir: Path, keys_dir: Path) -> Check:
    """Secret key files are 0600, and the data and keys directories 0700. Windows has no group or
    world bits, so there it passes."""
    from mantle import key_files

    if os.name == "nt":
        return Check("key files", True, "Windows keeps no group or world bits; nothing to check")
    problems, fixes = [], []
    for name, mode in key_files.exposed(keys_dir):
        problems.append("%s is %04o" % (keys_dir / name, mode))
        fixes.append("chmod 600 %s" % (keys_dir / name))
    seen = set()
    for d in (data_dir, keys_dir):
        if not d.is_dir() or d.resolve() in seen:
            continue
        seen.add(d.resolve())
        if _mode(d) & _OTHERS:
            problems.append("directory %s is %04o" % (d, _mode(d)))
            fixes.append("chmod 700 %s" % d)
    if problems:
        return Check("key files", False, "other users can read %s. Fix: %s"
                     % ("; ".join(problems), "; ".join(fixes)))
    return Check("key files", True, "every secret in %s is owner-only, and %s is 0700"
                 % (keys_dir, " and ".join(sorted({str(data_dir), str(keys_dir)}))))


# ── the running server's bind ────────────────────────────────────────────────────────────────


def _answers(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def outside_addresses() -> List[str]:
    """This machine's IPv4 addresses other than loopback: the ones another machine could reach."""
    found = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.add(info[4][0])
    except OSError:
        pass
    # The address the default route leaves from. A UDP connect sends nothing; it only picks the
    # interface, which `getaddrinfo` misses on machines whose hostname maps to loopback.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            found.add(s.getsockname()[0])
    except OSError:
        pass
    return sorted(a for a in found if not a.startswith("127.") and a != "0.0.0.0")


def check_bind(port: int, addresses: Optional[Iterable[str]] = None) -> Check:
    """A server on `port` answers only on loopback."""
    addresses = outside_addresses() if addresses is None else list(addresses)
    exposed = [a for a in addresses if _answers(a, port)]
    if exposed:
        return Check("bind", False,
                     "a server on port %d answers on %s, beyond this machine. Fix: stop it and "
                     "start it again with mantle-serve and no --host, which listens on 127.0.0.1 "
                     "only" % (port, ", ".join(exposed)))
    if not _answers("127.0.0.1", port):
        return Check("bind", True, "no server answers on port %d; nothing listens beyond this "
                     "machine" % port)
    if not addresses:
        return Check("bind", True, "the server on port %d answers on loopback; this machine has "
                     "no other address" % port)
    return Check("bind", True, "the server on port %d answers on 127.0.0.1 only" % port)


# ── the content key opens the store ──────────────────────────────────────────────────────────


def _sample_blobs(cas: Path, limit: int) -> List[Path]:
    """Up to `limit` stored objects, `<cas>/<aa>/<bb>/<sha256>`, read without walking the rest."""
    out: List[Path] = []
    if not cas.is_dir():
        return out
    for a in sorted(cas.iterdir()):
        if not a.is_dir():
            continue
        for b in sorted(a.iterdir()):
            if not b.is_dir():
                continue
            for f in b.iterdir():
                if f.is_file() and len(f.name) == 64:
                    out.append(f)
                    if len(out) >= limit:
                        return out
    return out


def _origin_roots(db_path: Path) -> List[str]:
    """Each collection's origin root, for objects written under the older per-collection keys."""
    try:
        conn = _open_ro(db_path)
    except sqlite3.Error:
        return []
    try:
        roots = set()
        for (doc,) in conn.execute(
                "SELECT doc FROM vertex WHERE ct='application/vnd.agience.collection+json'"):
            root = (json.loads(doc) or {}).get("origin_root")
            if root:
                roots.add(str(root))
        return sorted(roots)
    except (sqlite3.Error, ValueError):
        return []
    finally:
        conn.close()


def _content_key(data_dir: Path, keys_dir: Path):
    """`content.key`, looked for as the server looks for it (`db.backend.content_keys_dir`): a file,
    or an entry under the key provider (`key_provider.key_ref`); None when no candidate holds one."""
    from mantle.key_provider import key_ref

    for cand in (keys_dir, data_dir / "keys"):
        ref = key_ref(cand, "content.key")
        if ref.is_file():
            return ref
    return None


def check_keys_match(data_dir: Path, keys_dir: Path, db_path: Path) -> Check:
    """`content.key` opens the objects this store holds."""
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    from mantle.db.content_cache import collection_key, shared_content_key

    key = _content_key(data_dir, keys_dir)
    if key is None:
        return Check("keys match the store", False,
                     "no content.key in %s or %s, so nothing stored can be read. Fix: point "
                     "KEYS_DIR at the keys this data directory was written with"
                     % (keys_dir, data_dir / "keys"))
    blobs = _sample_blobs(data_dir / "cas", _SAMPLE)
    if not blobs:
        return Check("keys match the store", True,
                     "the store holds no content yet, so any key at %s fits it" % key)
    root_secret = hashlib.blake2b(key.read_bytes().strip(), digest_size=32).digest()
    ciphers = [shared_content_key(root_secret)]
    ciphers += [collection_key(root_secret, r) for r in _origin_roots(db_path)]
    for blob_path in blobs:
        blob = blob_path.read_bytes()
        aad = ("cas/" + blob_path.name).encode("utf-8")
        for cipher in ciphers:
            try:
                AESGCM(cipher).decrypt(blob[:12], blob[12:], aad)
            except (InvalidTag, ValueError):
                continue
            return Check("keys match the store", True,
                         "%s opens what %s holds" % (key, data_dir / "cas"))
    return Check("keys match the store", False,
                 "%s opens none of the %d stored objects tried: it is not the key this store was "
                 "written with. Fix: restore the content.key this data directory was written with "
                 "at %s; do not write to the store until then" % (key, len(blobs), key))


# ── the schema step ──────────────────────────────────────────────────────────────────────────


def _open_ro(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect("file:%s?mode=ro" % db_path.as_posix(), uri=True)


def check_schema(db_path: Path) -> Check:
    """The store is at the schema step this release knows."""
    from mantle.db import schema

    try:
        conn = _open_ro(db_path)
        try:
            at = schema.schema_step(conn)
            release = schema.recorded_release(conn)
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return Check("schema", False, "cannot read %s (%s). Fix: check the path and its "
                     "permissions" % (db_path, exc))
    if at > schema.SCHEMA_STEP:
        return Check("schema", False, "%s. Fix: install Mantle %s or later"
                     % (schema.StoreTooNew(at, release), release))
    if at < schema.SCHEMA_STEP:
        return Check("schema", False,
                     "the store is at schema step %d; this release (Mantle %s) needs step %d. "
                     "Fix: back up %s, then start mantle-serve once: it applies the missing steps "
                     "and records them" % (at, schema.mantle_release(), schema.SCHEMA_STEP,
                                           db_path.parent))
    return Check("schema", True, "the store is at schema step %d, the one Mantle %s knows"
                 % (at, schema.mantle_release()))


# ── free disk ────────────────────────────────────────────────────────────────────────────────


def reserve_mb() -> int:
    """The free space the server keeps: below it, it refuses writes (`storage_room`)."""
    from mantle.services import storage_room
    return storage_room.reserve_bytes() // 2**20


def check_disk(data_dir: Path, min_free_mb: Optional[int] = None) -> Check:
    """Free space under the data directory is at least the server's reserve."""
    floor = reserve_mb() if min_free_mb is None else min_free_mb
    free_mb = shutil.disk_usage(data_dir).free // 2**20
    if free_mb < floor:
        return Check("free disk", False,
                     "%d MB free under %s, below the %d MB reserve, so the server refuses writes. "
                     "Fix: free space on that disk, or move the data directory to a larger one"
                     % (free_mb, data_dir, floor))
    return Check("free disk", True, "%d MB free under %s, above the %d MB reserve"
                 % (free_mb, data_dir, floor))


# ── the command ──────────────────────────────────────────────────────────────────────────────


def run(db_path: Path, keys_dir: Path, *, port: int = DEFAULT_PORT,
        min_free_mb: Optional[int] = None) -> List[Check]:
    """Every check, in the order printed."""
    data_dir = db_path.parent
    return [
        check_modes(data_dir, keys_dir),
        check_bind(port),
        check_keys_match(data_dir, keys_dir, db_path),
        check_schema(db_path),
        check_disk(data_dir, min_free_mb),
    ]


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="mantle-doctor",
        description="Check that a local shard is safe for real data. Reads only.")
    ap.add_argument("--path", default=None,
                    help="the store (default: $MANTLE_LATTICE_PATH, else the configured default)")
    ap.add_argument("--keys-dir", default=None,
                    help="the keys directory (default: $KEYS_DIR, else <data directory>/keys)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT,
                    help="the port the server listens on (default: %(default)s)")
    ap.add_argument("--min-free-mb", type=int, default=None,
                    help="free space a shard needs, in MB (default: the server's reserve, "
                         "storage.reserve_mb or MANTLE_DISK_RESERVE_MB, else 512)")
    args = ap.parse_args(argv)

    # The `.env` is read first, as the server reads it, so the store checked is the one it opens.
    import mantle
    from mantle import config

    config.load_env(Path(mantle.__file__).resolve().parent.parent)
    db_path = Path(os.path.abspath(os.path.expanduser(
        args.path or os.getenv("MANTLE_LATTICE_PATH") or str(config.DEFAULT_LATTICE_PATH))))
    if not db_path.is_file():
        print("mantle-doctor: no store at %s. Pass --path or set MANTLE_LATTICE_PATH."
              % db_path, file=sys.stderr)
        return 2
    keys_dir = Path(os.path.abspath(os.path.expanduser(
        args.keys_dir or os.getenv("KEYS_DIR") or str(db_path.parent / "keys"))))

    checks = run(db_path, keys_dir, port=args.port, min_free_mb=args.min_free_mb)
    for c in checks:
        print(c.line())
    failed = [c for c in checks if not c.ok]
    print("%d of %d checks failed" % (len(failed), len(checks)) if failed
          else "every check passed: this shard is safe for real data")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
