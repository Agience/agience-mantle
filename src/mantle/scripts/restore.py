"""Put a node back from its backup into an empty data directory.

    python -m mantle.scripts.restore --backup /backups/mantle-lattice.db --keys /custody/keys \\
        --core /backups/mantle-core.db --cas /backups/cas --sse /backups/sse --cells /backups/cells \\
        --into /data/restored

The keys are checked against the check values the backup recorded when it was taken
(`mantle.services.backup`), and a restore under keys that do not match writes nothing. It prints
the settings that start a node on the restored directory. `--unverified` restores a backup that
records no check values, on its operator's word that these are its keys.

A backup holds what the store held when it was taken: an erasure made after it is undone by
restoring it, so backups are kept and erased by the same rule as the store (README, "Backing a node
up").
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mantle.services.backup import RestoreRefused, restore


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Put a node back from its backup.")
    ap.add_argument("--backup", required=True, help="the store copy a backup wrote")
    ap.add_argument("--keys", required=True, help="the key files, from their own custody")
    ap.add_argument("--into", required=True, help="the data directory to write (absent or empty)")
    ap.add_argument("--core", help="the core store's copy (`GET /system/backup/core`)")
    ap.add_argument("--cas", help="the content blobs (`cas/`) copied with the backup")
    ap.add_argument("--sse", help="the search index directory copied with the backup")
    ap.add_argument("--cells", help="the cell index directory copied with the backup")
    ap.add_argument("--unverified", action="store_true",
                    help="restore a backup that records no key check values")
    args = ap.parse_args(argv)
    opt = lambda v: Path(v) if v else None  # noqa: E731
    try:
        env = restore(Path(args.backup), Path(args.keys), Path(args.into), cas=opt(args.cas),
                      sse=opt(args.sse), cells=opt(args.cells), core=opt(args.core),
                      unverified=args.unverified)
    except (RestoreRefused, OSError) as e:
        print("restore: %s" % e, file=sys.stderr)
        return 1
    for name, value in env.items():
        print("%s=%s" % (name, value))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
