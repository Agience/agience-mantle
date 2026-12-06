"""A pulled shard is accepted only for the region asked, only if newer, and only with the items its
manifest signs.

A peer asked for region R can answer with a validly signed manifest of another region X, an older
version of a region held, or a shard carrying an extra item the manifest does not list. Each is
refused at `MeshNode.import_shard`, so every path that pulls (`sync_from`, `pull_regions`, the
HTTP pull, a disk reload) gets the same checks, and an unlisted item is never kept to be served
for a cell.
"""
from __future__ import annotations

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from mantle.mesh.directory import RegionDirectory, pull_regions
from mantle.mesh.node import MeshNode, ShardVerifyError

PRIV = Ed25519PrivateKey.generate()
PUB = PRIV.public_key()


def _authored(region: str, version: int, items: dict) -> MeshNode:
    peer = MeshNode("peer")
    peer.put_shard(region, items, version=version, authority="auth", priv=PRIV)
    return peer


def test_a_shard_of_another_region_is_refused_for_the_region_asked():
    manifest, items = _authored("X", 3, {"a": b"x-a"}).get_shard("X")
    node = MeshNode("me")
    with pytest.raises(ShardVerifyError, match="not the region asked"):
        node.import_shard(manifest, items, PUB, region="R")
    assert not node.has_region("R") and not node.has_region("X")


def test_an_older_or_equal_version_does_not_replace_the_one_held():
    node = MeshNode("me")
    newer_m, newer_items = _authored("X", 5, {"a": b"new"}).get_shard("X")
    node.import_shard(newer_m, newer_items, PUB)
    for version in (4, 5):
        old_m, old_items = _authored("X", version, {"a": b"old"}).get_shard("X")
        with pytest.raises(ShardVerifyError, match="not newer"):
            node.import_shard(old_m, old_items, PUB)
    assert node.version_of("X") == 5
    assert node.get_shard("X")[1] == {"a": b"new"}


def test_an_item_the_manifest_does_not_sign_is_dropped():
    manifest, items = _authored("X", 1, {"a": b"signed"}).get_shard("X")
    items["intruder"] = b"not in the manifest"
    node = MeshNode("me")
    node.import_shard(manifest, items, PUB)
    assert node.get_shard("X")[1] == {"a": b"signed"}


def test_the_directory_pull_fails_over_past_a_wrong_region():
    """The first provider answers R with X's shard; the pull refuses it and takes R from the
    next, and X is not written."""
    good = _authored("R", 2, {"r": b"r-item"})
    liar = _authored("X", 9, {"x": b"x-item"})
    directory = RegionDirectory()
    # The liar advertises a newer R, so it is tried first.
    directory.observe("liar", _authored("R", 9, {"r": b"other"}).manifests())
    directory.observe("good", good.manifests())

    def get_shard(peer_id, region):
        return liar.get_shard("X") if peer_id == "liar" else good.get_shard(region)

    node = MeshNode("me")
    got = pull_regions(directory, ["R"], node, PUB, get_shard)
    assert got == {"R": "good"}
    assert node.get_shard("R")[1] == {"r": b"r-item"}
    assert not node.has_region("X")
