"""Issue a home node's owner a device credential: the sign-in for every client on the machine.

    python -m mantle.system.device_credential --out <path> [--days 90]

A device credential is the owner's own Key (the Key type's `agk_` token), made on this node's core
as the owner it was enrolled for (the owner of its upstream lane, `mesh.home_lane`). It reaches
every root the owner holds on the core, and so everything made inside them, with the actions a
Key may hold, until it expires or the Key is archived. The node checks it from the Key's stored
hash on the core, with no network call (`services.artifact_tokens`), so a client signs in, and
reads and writes over MCP, while every peer is down. Run it once the owner's workspaces are on
the core; run it again to issue a fresh one, then archive the old Key. The token is written to
`--out`, private to its owner, and shown nowhere else.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timedelta, timezone

#: The Key type, whose `agk_` token stamp makes each Key a credential.
KEY_CT = "application/vnd.agience.key+json"


class CredentialRefused(Exception):
    """No credential can be issued; the message says why."""


def owner_of(store) -> str:
    """The owner this node was enrolled for: the owner of its upstream lane."""
    from mantle.mesh.home_lane import registrations

    owners = {r["owner"] for r in registrations(store) if r.get("upstream")}
    if len(owners) != 1:
        raise CredentialRefused("this node is not enrolled as one owner's home node "
                                "(python -m mantle.system.enrol_home --node)")
    return owners.pop()


def issue(core, owner: str, *, days: int = 90, label: str = "") -> str:
    """Make the owner's device Key on `core`, in the first root they may create in, reaching every
    root they hold there, and return its token."""
    from mantle.services import on_create
    from mantle.services.dependencies import JOB_REACH_ACTIONS, AuthContext

    s = core.session(owner)
    roots = s.roots()
    home = next((r["id"] for r in roots if "create" in r["allowed_actions"]), None)
    if home is None:
        raise CredentialRefused("the owner holds nothing on this node's core yet")
    ends = (datetime.now(timezone.utc) + timedelta(days=days)).isoformat()
    title = "Device credential" + (" (%s)" % label if label else "")
    ctx = {"content_type": KEY_CT, "title": title, "collections": [r["id"] for r in roots],
           "actions": sorted(JOB_REACH_ACTIONS), "expires_at": ends}
    person = AuthContext(principal_id=owner, principal_type="user", user_id=owner)
    with on_create.creating_as(person):
        s.create(content_type=KEY_CT, context=ctx, parent=home)
        issued = on_create.issued_tokens()
    token = next(iter(issued.values()), None) if issued else None
    if not token:
        raise CredentialRefused("this node does not know the Key type, so a Key issues no token")
    return token


def write_private(path: str, token: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(token + "\n")
    if os.name == "posix":
        os.chmod(path, 0o600)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mantle.system.device_credential",
                                 description="Issue this home node's owner a device credential.")
    ap.add_argument("--out", required=True, help="the file the token is written to (private)")
    ap.add_argument("--days", type=int, default=90, help="how long the credential lasts")
    args = ap.parse_args(argv)

    from prism.trust.key_manager import init_encryption_key, init_nonce_secret
    init_encryption_key()
    init_nonce_secret()
    from mantle.core.router import open_core
    from mantle.db import backend
    from mantle.mesh.identity import node_id
    from mantle.services import type_offers

    store = backend.store_handle()
    type_offers.load_definitions(store)
    core = open_core()
    try:
        if core is None:
            raise CredentialRefused("this node has no core")
        token = issue(core, owner_of(store), days=args.days, label=node_id())
    except CredentialRefused as exc:
        print("device_credential: refused: %s" % exc, file=sys.stderr)
        return 2
    write_private(args.out, token)
    print("device_credential: written to %s; a client signs in with it as a bearer token"
          % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
