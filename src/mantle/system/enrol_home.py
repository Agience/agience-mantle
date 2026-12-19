"""Enrol this node as the owner's home node: take the owner's keys from a source node, once.

    python -m mantle.system.enrol_home --source https://<source-node> [--token-file <path>]
        [--identity-file <path> --node <id>]

The token file holds the owner's own access token for the source node; without one, the owner's
sign-in that `mantle-login --url <source-node>` keeps is used. This makes a fresh age
identity, asks the source for the owner's keys sealed to it (`POST /keys/home-enrol`), opens
them and writes each with this node's own master key store: whole under this node's KEK, or
split under its own custody. Without `--identity-file` the identity lives only in this process.
With it, the identity is kept in that file, private to its owner, and reused on a later run; with
`--node` as well, the source registers this node for the owner's home lane, this node records
the source as its upstream lane (which makes it the owner's home node), and it opens its lane with
that file (`MANTLE_HOME_LANE_IDENTITY`, `mesh.home_lane`). The lane then goes over HTTPS to the
source on the same sign-in, so this node needs no credential for the mesh plane. A row here holding a
different key refuses the whole bundle; a row holding the same key is left as it is, so running
it again changes nothing. The owner's master key this node minted before it was enrolled is
replaced by the source's, once what was written here under it is on collection keys. See
`mantle.services.home_enrol`.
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


def source_token(source: str, token_file: str = "") -> str:
    """The owner's access token for the source: the token file's, else the kept mantle-login
    sign-in for it."""
    if token_file:
        with open(token_file, encoding="utf-8") as fh:
            token = fh.read().strip()
        if not token:
            raise SystemExit("enrol_home: the token file is empty")
        return token
    from mantle.scripts import login
    try:
        token = login.current_token(source)
    except login.LoginError as exc:
        raise SystemExit(f"enrol_home: {exc}") from None
    if not token:
        raise SystemExit(f"enrol_home: no token: pass --token-file, or sign in first with "
                         f"mantle-login --url {source}")
    return token


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mantle.system.enrol_home",
                                 description="Take the owner's keys from a source node, once.")
    ap.add_argument("--source", required=True, help="the source node's base URL")
    ap.add_argument("--token-file", default="",
                    help="a file holding the owner's access token (default: the sign-in "
                         "mantle-login keeps for --source)")
    ap.add_argument("--identity-file", default="",
                    help="keep this node's age identity here (private), for its home lane")
    ap.add_argument("--node", default="", help="this node's mesh id, to register its home lane")
    args = ap.parse_args(argv)

    import pyrage

    from prism.trust.key_manager import init_encryption_key, init_nonce_secret

    from mantle.db import backend
    from mantle.search.mantle.key_provider import build_key_provider
    from mantle.search.mantle.wiring import _master_key_store
    from mantle.services.home_enrol import EnrolRefused, import_bundle, rekey_own_writes

    token = source_token(args.source, args.token_file)

    init_encryption_key()
    init_nonce_secret()
    store = _master_key_store(build_key_provider(), backend.store_handle)

    if args.node and not args.identity_file:
        raise SystemExit("enrol_home: --node needs --identity-file to open the lane with")
    identity = lane_identity(args.identity_file)
    recipient = str(pyrage.x25519.Identity.from_str(identity).to_public())
    bundle = fetch_bundle(args.source, token, recipient, node=args.node)
    try:
        result = import_bundle(store, bundle, identity,
                               rekey=rekey_own_writes(backend.store_handle))
    except EnrolRefused as exc:
        print(f"enrol_home: refused: {exc}", file=sys.stderr)
        return 2
    lane = bundle.get("lane") or {}
    if args.node and lane.get("node"):
        from mantle.mesh.home_lane import register
        register(backend.store_handle(), bundle["owner"], lane["node"],
                 lane.get("recipient") or "", upstream=True, url=args.source)
    if args.node and bundle.get("owner") and isinstance(bundle.get("trust"), dict):
        from mantle.mesh import upstream_trust
        upstream_trust.record(args.source, {**bundle["trust"], "owner": bundle["owner"]})
    types = 0
    if bundle.get("types"):
        from mantle.services import peer_signing
        from mantle.services.home_enrol import import_types
        peer_signing.init()
        types = import_types(backend.store_handle(), bundle)
    print(f"enrol_home: {result['written']} key(s) written, {result['unchanged']} already here, "
          f"{result['replaced']} replaced, {types} type definition(s) from the source")
    return 0


if __name__ == "__main__":
    sys.exit(main())
