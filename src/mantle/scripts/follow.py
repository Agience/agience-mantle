"""`mantle-follow`: keep this shard's core in line with one root on another node, by events.

    mantle-follow --source https://mantle.example --root ROOT_ID --token TOKEN

The source is a node you are signed in to (``--token``, or ``MANTLE_SOURCE_TOKEN``, else the sign-in
``mantle-login`` keeps for it, read again before each request so a follow that runs for days keeps a
current token), and the root
one you reach there, such as a team's board. The command pulls that root's rows onto this node's
core (`mantle.core.peer`), then waits on the source's change mark, which answers as soon as the
source commits a write, and pulls again; a write there is found by search here within about a
second while both are online. The rows stay sealed: they open here because this node holds a
custody of their owner's master key. It runs until stopped; ``--once`` pulls once and ends.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

logger = logging.getLogger("mantle-follow")


class HttpPeer:
    """A root on another node, read over its `/core/peer` routes (`mantle.core.router`)."""

    def __init__(self, client, token: Union[str, Callable[[], Optional[str]]], root_id: str, *,
                 wait_timeout: float = 25.0) -> None:
        """``token`` is the bearer token, or a callable that answers a current one before each request."""
        self.client, self.root = client, root_id
        self.token = token if callable(token) else (lambda: token)
        self.wait_timeout = wait_timeout

    @property
    def headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.token()}"}

    def _get(self, path: str, **params) -> Dict[str, Any]:
        r = self.client.get(f"/core/peer/{self.root}/{path}", params=params, headers=self.headers,
                            timeout=self.wait_timeout + 15)
        r.raise_for_status()
        return r.json()

    def digest(self, buckets: int = 256) -> List[int]:
        return [int(m, 16) for m in self._get("digest", buckets=buckets)["buckets"]]

    def keys(self, bucket: int, buckets: int = 256) -> Dict[str, str]:
        return self._get(f"keys/{bucket}", buckets=buckets)["keys"]

    def rows(self, keys: Sequence[str]) -> List[Dict[str, Any]]:
        r = self.client.post(f"/core/peer/{self.root}/rows", json={"keys": list(keys)},
                             headers=self.headers)
        r.raise_for_status()
        return r.json()["rows"]

    def apply(self, rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
        """Send rows this node wrote under the root; the source applies those that are the
        caller's own writes and counts the rest refused."""
        r = self.client.post(f"/core/peer/{self.root}/apply", json={"rows": list(rows)},
                             headers=self.headers)
        r.raise_for_status()
        return r.json()

    def mark(self) -> int:
        return int(self._get("wait")["mark"])

    def wait(self, mark: int, timeout: float) -> int:
        return int(self._get("wait", mark=mark, timeout=min(timeout, self.wait_timeout))["mark"])


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="mantle-follow", description="Keep this shard's core in "
                                 "line with one root on another node, by events.")
    ap.add_argument("--source", required=True, help="the node to follow, as a URL")
    ap.add_argument("--root", required=True, help="the root to follow there, by id")
    ap.add_argument("--token", default=None,
                    help="your bearer token at the source (default: $MANTLE_SOURCE_TOKEN, else the "
                         "sign-in mantle-login keeps for --source)")
    ap.add_argument("--once", action="store_true", help="pull once and end")
    args = ap.parse_args(argv)
    from mantle.scripts import login

    token = args.token or os.environ.get("MANTLE_SOURCE_TOKEN")
    if not token:
        try:
            if login.current_token(args.source) is None:
                ap.error("no token: pass --token, set MANTLE_SOURCE_TOKEN, or sign in with "
                         f"mantle-login --url {args.source}")
        except login.LoginError as e:
            ap.error(str(e))
        token = lambda: login.current_token(args.source)  # noqa: E731 - read again before each request
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    from mantle.core.peer import CorePeer, follow
    from mantle.core.router import open_core
    from mantle.search.mantle import wiring

    if wiring._oracle_singleton is None:
        wiring._oracle_singleton = wiring._build_oracle()
    core = open_core()
    if core is None:
        logger.error("mantle-follow: this node has no core")
        return 1
    shard = CorePeer.of(core.store, scope=args.root, core=core)
    import httpx
    with httpx.Client(base_url=args.source) as client:
        source = HttpPeer(client, token, args.root)
        if args.once:
            logger.info("pulled: %s", shard.pull(source))
            return 0
        stop = threading.Event()
        try:
            follow(shard, source, stop, on_pull=lambda moved: logger.info("pulled: %s", moved))
        except KeyboardInterrupt:
            stop.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())
