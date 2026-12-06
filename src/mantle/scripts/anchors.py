"""Load and show a shard's AnchorSet: the `mantle-anchors` console script.

    mantle-anchors --data-dir ~/.agience/mantle load anchors.json
    mantle-anchors --data-dir ~/.agience/mantle show

The AnchorSet is what switches semantic search on. A shard nobody has seeded indexes every write
by its words only and answers recall in query-coverage order; once a set is loaded, a write that
carries a vector reaches the vector cells and a recall that carries one answers by cosine
(`ordering: "semantic"`). The set is a file the client authored (`AnchorSet.save`); this command
admits it with every anchor id verified against its own content, as `mantle.system.manage_anchors`
does, and is that module's actions as a command, run inside the node's own start (`mantle.main`'s
lifespan, as `mantle-serve` starts it), so the key material and the store are as a server has them:

    load PATH      admit the set in PATH beside any other space's (`--dry-run` verifies only)
    replace PATH   make the set in PATH its space's set, removing the one there
    show           each live set (count, model, fingerprint), or that there is none (`--space`)
    drop SPACE     stop serving a space and delete its cells

A running node reads its AnchorSet when it starts, so a set loaded beside it is not seen: while
`mantle-serve` holds the data directory, load, replace and drop exit 3. Stop the server, load,
and start it again; then reindex, so artifacts already stored reach the vector cells.

Exit 0 on success; 1 when the file or the store refuses; 2 when the keyset is missing; 3 when a
server holds the shard.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

_WRITES = ("load", "replace", "drop")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mantle-anchors", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=None,
                        help="The shard's data directory (AGIENCE_BASE_DIR); default: the "
                             "environment's, else the node's own default.")
    verbs = parser.add_subparsers(dest="verb", required=True)
    for verb, what in (("load", "admit an AnchorSet file beside any other space's"),
                       ("replace", "make an AnchorSet file its space's set")):
        p = verbs.add_parser(verb, help=what)
        p.add_argument("path", help="the AnchorSet JSON your client wrote with AnchorSet.save")
        p.add_argument("--dry-run", action="store_true", help="verify the file; write nothing")
    show = verbs.add_parser("show", help="each live AnchorSet, or that there is none")
    show.add_argument("--space", default=None, help="show only this space_id")
    drop = verbs.add_parser("drop", help="stop serving a space and delete its cells")
    drop.add_argument("space", help="the space_id to drop")
    drop.add_argument("--dry-run", action="store_true", help="report what would go; delete nothing")
    return parser


def main(argv: list | None = None) -> int:
    args = _parser().parse_args(argv)
    from mantle.scripts._shard import use_data_dir
    use_data_dir(args.data_dir)

    from mantle import config
    from mantle.services import server_lock

    if not Path(config.KEYS_DIR).is_dir():
        print("mantle-anchors: no keyset in %s: run mantle-init-keys --keys-dir %s"
              % (config.KEYS_DIR, config.KEYS_DIR), file=sys.stderr)
        return 2
    if args.verb in _WRITES and server_lock.held_elsewhere():
        print("mantle-anchors: a server holds %s, and a running node reads its AnchorSet only when "
              "it starts. Stop it, run this again, then start it." % server_lock.default_path(),
              file=sys.stderr)
        return 3

    try:
        asyncio.run(_act(args))
    except SystemExit as e:
        if isinstance(e.code, str):          # the actions answer a refusal as SystemExit(text)
            print("mantle-anchors: %s" % e.code, file=sys.stderr)
            return 1
        raise
    return 0


async def _act(args) -> None:
    from mantle import main as node
    from mantle.services.system_identity import system_acting_context
    from mantle.system import manage_anchors as ma

    dry_run = getattr(args, "dry_run", False)
    async with node.lifespan(node.app):
        with system_acting_context(scope="platform.manage-anchors"):
            if args.verb == "load":
                ma.action_load(args.path, dry_run)
            elif args.verb == "replace":
                ma.action_replace(args.path, dry_run)
            elif args.verb == "show":
                ma.action_inspect(False, args.space)
            else:
                ma.action_drop(args.space, dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
