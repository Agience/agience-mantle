"""Serve Mantle's MCP tools over stdio, as the local operator. The `mantle-mcp` console script.

    mantle-mcp --data-dir ~/.agience/mantle
    mantle-mcp --data-dir ~/.agience/mantle --label notes

A desktop MCP client starts a server as a command and talks to it on the command's stdin and stdout.
This is that command for a local shard: it starts the node in this process (`mantle.main`'s
lifespan, the same start `mantle-serve` makes) against the data directory, opens no network port,
and answers each JSON-RPC message it reads on stdin, one per line, with one line on stdout, through
the same dispatch as `POST /mcp` (`routers.mcp_router`). Notifications get no answer. Everything
else the node writes (its logs) goes to stderr, so stdout carries only the protocol.

It acts as the local operator: the user `mantle-token` mints a token for, `uuid5` of the keyset's
`instance.uuid` (`scripts.dev_mint_token.subject_id`), and `--label` names a second local identity
as it does there. Reading the keyset is already full access to the store, so a process that can
start this needs no token.

`--data-dir` is the node's `AGIENCE_BASE_DIR`: the keyset is `<data>/.data/keys` and the store
`<data>/.data/mantle-lattice.db` unless `KEYS_DIR` or `MANTLE_LATTICE_PATH` say otherwise.
`mantle-init-keys --keys-dir <data>/.data/keys` writes the keyset. One process serves a data
directory: while `mantle-serve` runs on it, this exits 3.

Exit 0 when stdin closes; 2 when the keyset is missing; 3 when a server already holds the shard.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional


def _protocol_out():
    """stdout kept for the protocol alone: file descriptor 1 is pointed at stderr, so a log
    handler, a print or a library that writes to stdout cannot put a stray line in the stream."""
    proto = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    sys.stdout.flush()
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return proto


def _request():
    from starlette.requests import Request
    return Request({"type": "http", "method": "POST", "headers": [], "path": "/mcp",
                    "query_string": b"", "client": ("stdio", 0)})


async def _answer(line: str, *, auth, store_db) -> Optional[Any]:
    """The answer to one line: a JSON-RPC response, a list of them for a batch, or None."""
    from mantle.routers import mcp_router as mcp
    try:
        msg = json.loads(line)
    except ValueError:
        return mcp._error(None, mcp.PARSE_ERROR, "invalid JSON")
    if isinstance(msg, list):
        if not msg:
            return mcp._error(None, mcp.INVALID_REQUEST, "empty batch")
        if len(msg) > mcp.MAX_BATCH:
            return mcp._error(None, mcp.INVALID_REQUEST,
                              f"batch of {len(msg)} exceeds the limit of {mcp.MAX_BATCH}")
        out = [r for r in [await mcp._dispatch(m, auth=auth, store_db=store_db, request=_request())
                           for m in msg] if r is not None]
        return out or None
    return await mcp._dispatch(msg, auth=auth, store_db=store_db, request=_request())


async def serve(stdin, out, *, label: Optional[str] = None) -> int:
    """Start the node, then answer `stdin` line by line on `out` until it closes."""
    from mantle import config, main as node
    from mantle.db import backend
    from mantle.scripts import dev_mint_token
    from mantle.services.acting_principal import (
        acting_from_auth, reset_acting_principal, set_acting_principal)
    from mantle.services.dependencies import AuthContext

    async with node.lifespan(node.app):
        sub = dev_mint_token.subject_id(Path(config.KEYS_DIR), label)
        if sub is None:
            print("mantle-mcp: no keyset in %s: run mantle-init-keys --keys-dir %s"
                  % (config.KEYS_DIR, config.KEYS_DIR), file=sys.stderr)
            return 2
        auth = AuthContext(principal_id=sub, principal_type="user", user_id=sub)
        store_db = backend.store_handle()
        loop = asyncio.get_running_loop()
        while True:
            line = await loop.run_in_executor(None, stdin.readline)
            if not line:
                return 0
            if not line.strip():
                continue
            acting = set_acting_principal(acting_from_auth(auth))  # as `resolve_auth` does
            try:
                answer = await _answer(line, auth=auth, store_db=store_db)
            finally:
                reset_acting_principal(acting)
            if answer is not None:
                out.write(json.dumps(answer, separators=(",", ":"), default=str) + "\n")
                out.flush()


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mantle-mcp",
        description="Serve Mantle's MCP tools over stdio, as the local operator, for a desktop "
                    "MCP client. Opens no network port.")
    parser.add_argument("--data-dir", default=None,
                        help="The shard's data directory (AGIENCE_BASE_DIR); default: the "
                             "environment's, else the node's own default.")
    parser.add_argument("--label", default=None,
                        help="A second local identity on the same keyset, as mantle-token --label.")
    args = parser.parse_args(argv)

    out = _protocol_out()
    from mantle.scripts._shard import use_data_dir
    use_data_dir(args.data_dir)

    from mantle import config
    from mantle.services import server_lock

    if server_lock.held_elsewhere():
        print("mantle-mcp: a server already holds %s; stop it, or point the client at its HTTP "
              "/mcp instead." % server_lock.default_path(), file=sys.stderr)
        return 3
    if not Path(config.KEYS_DIR).is_dir():
        print("mantle-mcp: no keyset in %s: run mantle-init-keys --keys-dir %s"
              % (config.KEYS_DIR, config.KEYS_DIR), file=sys.stderr)
        return 2
    return asyncio.run(serve(sys.stdin, out, label=args.label))


if __name__ == "__main__":
    raise SystemExit(main())
