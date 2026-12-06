"""A mesh node's identity: an explicit node id and a content key, or no mesh role at all.

A node publishes its Merkle leaves under its node id. Two boxes under one id write over each
other's leaves and fork the mesh, so the id is never derived: it is `EMBER_NODE_ID`, set by the
operator who provisions the box. A node without its content key would publish under no key, or
under a fresh one no peer can read, so the key must already be in the keys volume.
"""
from __future__ import annotations

import os
from pathlib import Path


class MeshIdentityError(RuntimeError):
    """The node has no explicit id or no content key; it may not take a mesh role."""


def node_id() -> str:
    """This node's mesh id: `EMBER_NODE_ID`, or `MeshIdentityError`."""
    nid = (os.getenv("EMBER_NODE_ID") or "").strip()
    if not nid:
        raise MeshIdentityError(
            "EMBER_NODE_ID is not set: a mesh node needs an explicit node id. "
            "Set EMBER_NODE_ID to this box's id; the mesh does not start without it.")
    return nid


def require(keys_dir) -> str:
    """Check a mesh node may boot: an explicit node id and a content key in `keys_dir`.

    Returns the node id. The key file is checked for presence only; it is not read here."""
    nid = node_id()
    from mantle.key_provider import key_ref

    if not keys_dir or not key_ref(keys_dir, "content.key").is_file():
        raise MeshIdentityError(
            "no content.key in the keys volume: a mesh node needs its content key. "
            "Mount the keys volume (EMBER_STORE_KEYS_DIR); the mesh does not start without it.")
    return nid
