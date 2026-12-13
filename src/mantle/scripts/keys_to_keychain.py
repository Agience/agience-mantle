"""Move a keyset's secret files from `KEYS_DIR` into this machine's keychain (`key_provider.native`).

    python -m mantle.scripts.keys_to_keychain --keys-dir ~/.agience/keys [--name content.key] [--keep]

Each secret file (`key_files.SECRET_NAMES`, and `content.key.<n>`) is stored in the keychain under
`MANTLE_KEYCHAIN_SERVICE` (`agience-mantle` by default), as an entry of its keyset
(`key_provider.entry_name`), read back, compared byte for byte, and only
then removed from disk; `--keep` leaves the files. `--name` moves one key, which is how a key
replaced on disk (KEYS.md) goes back into the keychain. Public files stay where they are. Run it
with the node stopped, then start the node with `MANTLE_KEY_PROVIDER=keychain`.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from mantle.key_files import is_secret
from mantle.key_provider import DEFAULT_SERVICE, SERVICE_ENV, KeyProviderError, entry_name, native


def move(keys_dir, keychain, names=None, keep=False, say=print) -> list:
    """Move each named secret (all of them when `names` is empty) into `keychain`; the names moved."""
    kd = Path(keys_dir)
    files = sorted(p for p in kd.iterdir() if p.is_file() and is_secret(p.name)) if kd.is_dir() else []
    if names:
        wanted = set(names)
        missing = wanted - {p.name for p in files}
        if missing:
            raise KeyProviderError("no %s in %s" % (", ".join(sorted(missing)), kd))
        files = [p for p in files if p.name in wanted]
    moved = []
    for p in files:
        data = p.read_bytes()
        entry = entry_name(keychain, kd, p.name)
        keychain.put(entry, data)
        keychain.forget()
        if keychain.get(entry) != data:
            raise KeyProviderError("%s read back from the Keychain differs; the file is kept" % p.name)
        if not keep:
            p.unlink()
        say("%s: in the Keychain%s" % (p.name, "" if keep else ", file removed"))
        moved.append(p.name)
    return moved


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Move a keyset's secret files into this machine's keychain.")
    ap.add_argument("--keys-dir", default=os.getenv("KEYS_DIR"), help="the keyset (default $KEYS_DIR)")
    ap.add_argument("--service", default=os.getenv(SERVICE_ENV) or DEFAULT_SERVICE,
                    help="the keychain service name (default $%s or %s)" % (SERVICE_ENV, DEFAULT_SERVICE))
    ap.add_argument("--name", action="append", default=[], help="move only this key (repeatable)")
    ap.add_argument("--keep", action="store_true", help="leave the files on disk")
    args = ap.parse_args(argv)
    if not args.keys_dir:
        ap.error("no keys directory: pass --keys-dir or set KEYS_DIR")
    try:
        moved = move(args.keys_dir, native(args.service), args.name, args.keep)
    except (KeyProviderError, OSError) as e:
        print("keys_to_keychain: %s" % e, file=sys.stderr)
        return 1
    if not moved:
        print("keys_to_keychain: no secret files in %s" % args.keys_dir, file=sys.stderr)
        return 1
    print("Start the node with MANTLE_KEY_PROVIDER=keychain%s."
          % ("" if args.service == DEFAULT_SERVICE else " MANTLE_KEYCHAIN_SERVICE=%s" % args.service))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
