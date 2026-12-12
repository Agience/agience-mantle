"""Enrol this node as the owner's home node: take the owner's keys from a source node, once.

    python -m mantle.system.enrol_home --source https://<source-node> --token-file <path>
        [--identity-file <path> --node <id>]

The token file holds the owner's own access token for the source node. This makes a fresh age
identity, asks the source for the owner's keys sealed to it (`POST /keys/home-enrol`), opens
them and writes each with this node's own master key store: whole under this node's KEK, or
split under its own custody. Without `--identity-file` the identity lives only in this process.
With it, the identity is kept in that file, private to its owner, and reused on a later run; with
`--node` as well, the source registers this node for the owner's home lane, this node records
the source as its upstream lane (which makes it the owner's home node), and it opens its lane with
that file (`MANTLE_HOME_LANE_IDENTITY`, `mesh.home_lane`). A row here holding a
different key refuses the whole bundle; a row holding the same key is left as it is, so running
it again changes nothing. See `mantle.services.home_enrol`.
"""
from __future__ import annotations

import argparse
import sys


def fetch_bundle(source: str, token: str, recipient: str, *, node: str = "",
                 timeout: float = 60.0) -> dict:
    import httpx

    body = {"recipient": recipient}
    if node:
        body["node"] = node
    resp = httpx.post(source.rstrip("/") + "/keys/home-enrol", json=body,
                      headers={"Authorization": f"Bearer {token}"}, timeout=timeout)
    if resp.status_code != 200:
        raise SystemExit(f"enrol_home: the source refused ({resp.status_code}): "
                         f"{resp.text[:300]}")
    return resp.json()


def lane_identity(path: str) -> str:
    """An age identity: read from `path` when it exists, else made (and kept at `path`, private,
    when one is named)."""
    import os

    import pyrage

    from mantle.mesh.home_lane import read_identity, write_identity

    if path and os.path.exists(path):
        return read_identity(path)
    identity = str(pyrage.x25519.Identity.generate())
    if path:
        write_identity(path, identity)
    return identity


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mantle.system.enrol_home",
                                 description="Take the owner's keys from a source node, once.")
    ap.add_argument("--source", required=True, help="the source node's base URL")
    ap.add_argument("--token-file", required=True, help="a file holding the owner's access token")
    ap.add_argument("--identity-file", default="",
                    help="keep this node's age identity here (private), for its home lane")
    ap.add_argument("--node", default="", help="this node's mesh id, to register its home lane")
    args = ap.parse_args(argv)

    import pyrage

    from prism.trust.key_manager import init_encryption_key, init_nonce_secret

    from mantle.db import backend
    from mantle.search.mantle.key_provider import build_key_provider
    from mantle.search.mantle.wiring import _master_key_store
    from mantle.services.home_enrol import EnrolRefused, import_bundle

    with open(args.token_file, encoding="utf-8") as fh:
        token = fh.read().strip()
    if not token:
        raise SystemExit("enrol_home: the token file is empty")

    init_encryption_key()
    init_nonce_secret()
    store = _master_key_store(build_key_provider(), backend.store_handle)

    if args.node and not args.identity_file:
        raise SystemExit("enrol_home: --node needs --identity-file to open the lane with")
    identity = lane_identity(args.identity_file)
    recipient = str(pyrage.x25519.Identity.from_str(identity).to_public())
    bundle = fetch_bundle(args.source, token, recipient, node=args.node)
    try:
        result = import_bundle(store, bundle, identity)
    except EnrolRefused as exc:
        print(f"enrol_home: refused: {exc}", file=sys.stderr)
        return 2
    lane = bundle.get("lane") or {}
    if args.node and lane.get("node"):
        from mantle.mesh.home_lane import register
        register(backend.store_handle(), bundle["owner"], lane["node"],
                 lane.get("recipient") or "", upstream=True)
    print(f"enrol_home: {result['written']} key(s) written, {result['unchanged']} already here")
    return 0


if __name__ == "__main__":
    sys.exit(main())
