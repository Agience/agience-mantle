"""Write a consistent copy of this node's store to a file, while the server runs.

    python -m mantle.scripts.backup --to /backups/mantle-lattice.db
    python -m mantle.scripts.backup --core --to /backups/mantle-core.db

The store is the one `MANTLE_LATTICE_PATH` names; with `--core`, the core's store beside it
(`MANTLE_CORE_PATH`, else `mantle-core.db`), whose copy records the check values of the core's keys. The copy is taken with `VACUUM INTO`
(`mantle.services.backup`), never by copying the database file. Back up `KEYS_DIR` and the content
tiers apart (README, "Backing a node up").
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from mantle.services.backup import CORE_KEY_NAMES, KEY_NAMES, snapshot


def main(argv=None) -> int:
    from mantle.db import lattice_api

    ap = argparse.ArgumentParser(description="Write a consistent copy of this node's store.")
    ap.add_argument("--to", required=True, help="the file to write (must not exist)")
    ap.add_argument("--store", default=os.getenv("MANTLE_LATTICE_PATH")
                    or str(lattice_api.DEFAULT_LATTICE_PATH),
                    help="the store (default $MANTLE_LATTICE_PATH)")
    ap.add_argument("--core", action="store_true", help="copy the core's store instead")
    args = ap.parse_args(argv)
    if args.core:
        from mantle.core.router import core_path
        source = Path(os.path.abspath(core_path()))
    else:
        source = Path(os.path.abspath(os.path.expanduser(args.store)))
    if not source.is_file():
        print("backup: no store at %s" % source, file=sys.stderr)
        return 1
    try:
        out = snapshot(source, Path(args.to), key_names=CORE_KEY_NAMES if args.core else KEY_NAMES)
    except (OSError, Exception) as e:  # noqa: BLE001 — one line, not a traceback
        print("backup: %s" % e, file=sys.stderr)
        return 1
    print("backup: %s (%d bytes)" % (out, out.stat().st_size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
