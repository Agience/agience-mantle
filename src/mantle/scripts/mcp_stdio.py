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

`--url URL` serves a node that is already running instead, one this process does not start: each
message is sent to its `/mcp` as the person `mantle-login` signed in there (or `MANTLE_TOKEN`), read
again before each request.

Either way, a `search` call with no `vector` is sent with its query's vector and space
(`with_vector`), made here by the model `mantle-import` writes with (`mantle.clients.passages`), so a
search ranks by meaning: the node never embeds, and an agent cannot. Without the `embed` extra the
search goes as words only.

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


def with_vector(msg: Any, embed: Any) -> Any:
    """``msg`` (one JSON-RPC message or a batch) with each `search` call's query vector and space
    added, when ``embed`` (a `mantle.clients.passages.Embedder`) gives one and the call has none."""
    if isinstance(msg, list):
        return [with_vector(m, embed) for m in msg]
    if embed is None or not isinstance(msg, dict) or msg.get("method") != "tools/call":
        return msg
    params = msg.get("params") or {}
    args = params.get("arguments") or {}
    if params.get("name") != "search" or args.get("vector") is not None:
        return msg
    query = str(args.get("query") or "").strip()
    vector = embed.vector(query) if query else None
    if vector is None:
        return msg
    args = dict(args, vector=vector["values"], space_id=vector["space_id"])
    return dict(msg, params=dict(params, arguments=args))


async def _answer(line: str, *, auth, store_db, embed: Any = None) -> Optional[Any]:
    """The answer to one line: a JSON-RPC response, a list of them for a batch, or None."""
    from mantle.routers import mcp_router as mcp
    try:
        msg = with_vector(json.loads(line), embed)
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


class _FirstSearch:
    """The query embedder, loaded at the first search, so a start that never searches loads no
    model; words only where it cannot be had."""

    def __init__(self) -> None:
        self._embed: Any = None
        self._tried = False

    def vector(self, text: str) -> Optional[dict]:
        if not self._tried:
            from mantle.clients.passages import Embedder
            self._tried, self._embed = True, Embedder.maybe()
        return self._embed.vector(text) if self._embed is not None else None


def forward(stdin, out, send, embed: Any = None) -> int:
    """Each line of `stdin` sent to a running node (``send``, answering its JSON, or None for an
    answer with no body) with `with_vector`, and each answer written to `out`, until stdin closes."""
    for line in iter(stdin.readline, ""):
        if not line.strip():
            continue
        try:
            msg = with_vector(json.loads(line), embed)
        except ValueError:
            answer: Any = {"jsonrpc": "2.0", "id": None,
                           "error": {"code": -32700, "message": "invalid JSON"}}
        else:
            answer = send(msg)
        if answer is not None:
            out.write(json.dumps(answer, separators=(",", ":")) + "\n")
            out.flush()
    return 0


def _remote(url: str, token: Optional[str]):
    """``send`` for `forward`: one POST to ``url``'s `/mcp` per message, as the sign-in."""
    import httpx
    from mantle.scripts import login
    client = httpx.Client(base_url=url, timeout=120)

    def send(msg: Any) -> Optional[Any]:
        bearer = token or os.environ.get("MANTLE_TOKEN") or login.current_token(url)
        if not bearer:
            raise SystemExit(f"mantle-mcp: no sign-in for {url}: run mantle-login --url {url}")
        r = client.post("/mcp", json=msg, headers={"Authorization": f"Bearer {bearer}",
                                                   "Accept": "application/json"})
        return r.json() if r.content else None
    return send


async def serve(stdin, out, *, label: Optional[str] = None, embed: Any = None) -> int:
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
                answer = await _answer(line, auth=auth, store_db=store_db, embed=embed)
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
    parser.add_argument("--url", default=None,
                        help="Serve a running node at this URL, as the person mantle-login signed "
                             "in there, instead of starting one.")
    parser.add_argument("--token", default=None,
                        help="With --url: the bearer token (default: $MANTLE_TOKEN, else the "
                             "sign-in mantle-login keeps for --url).")
    args = parser.parse_args(argv)

    out = _protocol_out()
    embed = _FirstSearch()
    if args.url:
        return forward(sys.stdin, out, _remote(args.url.rstrip("/"), args.token), embed)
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
    return asyncio.run(serve(sys.stdin, out, label=args.label, embed=embed))


if __name__ == "__main__":
    raise SystemExit(main())
