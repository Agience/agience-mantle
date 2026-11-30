"""A hash-prefix Merkle tree over a shard's entry addresses (MANTLE-MESH.md, the addressed index).

Each entry in a keyed shard has an address, the HMAC of its content under its owner's key
(`manifest.entry_address`, 64 hex digits). The tree is derived from those addresses alone: a node is
an address prefix, its children are the prefixes one hex digit longer that hold an address, and a
node holding at most one address is a leaf. The shape is the data's own: no fan-out, depth or bucket
count is chosen, since hex gives sixteen children and a prefix stops splitting once it holds one entry.

A leaf's digest hashes its address; an inner node's digest hashes its children's digits and digests
in order. Two shards holding the same entries therefore have the same root, whatever order they were
built in. Comparison starts at the root and descends only into prefixes whose digests differ, asking
the peer for one node at a time, so two converged shards exchange one digest and two shards that
differ by one entry exchange the nodes on that entry's prefix path.

An entry whose content changes gets a new address, so on the wire it is one address gone and one
address new; `changed_entries` maps both back to the entry's id through the manifests.
"""
from __future__ import annotations

import hashlib
from typing import Callable, Dict, Iterable, List, Optional, Set

#: A node as one shard serves it to a peer: its digest, and either its child digits (inner) or its
#: addresses (a leaf, at most one).
Node = Dict[str, object]
Fetch = Callable[[str], Optional[Node]]

_EMPTY = hashlib.blake2b(b"mantle.address_tree.empty", digest_size=16).hexdigest()


def _h(*parts: bytes) -> str:
    h = hashlib.blake2b(digest_size=16)
    for p in parts:
        h.update(len(p).to_bytes(4, "big"))
        h.update(p)
    return h.hexdigest()


class AddressTree:
    """The tree over one set of addresses: `node(prefix)` is what a peer is served."""

    def __init__(self, addresses: Iterable[str]):
        addrs = sorted({str(a).lower() for a in addresses if a})
        self.nodes: Dict[str, Node] = {}
        self._build("", addrs)

    def _build(self, prefix: str, addrs: List[str]) -> str:
        if len(addrs) <= 1:
            digest = _h(b"leaf", *(a.encode("ascii") for a in addrs)) if addrs else _EMPTY
            self.nodes[prefix] = {"digest": digest, "addresses": list(addrs)}
            return digest
        groups: Dict[str, List[str]] = {}
        for a in addrs:
            groups.setdefault(a[len(prefix)], []).append(a)
        kids = "".join(sorted(groups))
        digest = _h(b"node", *(k.encode("ascii") + self._build(prefix + k, groups[k]).encode("ascii")
                               for k in kids))
        self.nodes[prefix] = {"digest": digest, "kids": kids}
        return digest

    @property
    def root(self) -> str:
        return str(self.nodes[""]["digest"])

    def node(self, prefix: str) -> Optional[Node]:
        return self.nodes.get(prefix)


def _under(fetch: Fetch, prefix: str) -> Set[str]:
    n = fetch(prefix)
    if n is None:
        return set()
    if "addresses" in n:
        return set(n["addresses"])  # type: ignore[arg-type]
    out: Set[str] = set()
    for k in str(n["kids"]):
        out |= _under(fetch, prefix + k)
    return out


def diff(mine: AddressTree, fetch: Fetch) -> List[str]:
    """The addresses held by exactly one of the two shards. `fetch(prefix)` returns the peer's node
    at that prefix, or None where it holds nothing; it is asked only for prefixes on the path of a
    differing digest."""
    out: Set[str] = set()

    def walk(prefix: str) -> None:
        a, b = mine.node(prefix), fetch(prefix)
        if a is not None and b is not None and a["digest"] == b["digest"]:
            return
        if a is None or b is None or "addresses" in a or "addresses" in b:
            out.update(_under(mine.node, prefix) ^ _under(lambda p: b if p == prefix else fetch(p), prefix))
            return
        for k in sorted(set(str(a["kids"])) | set(str(b["kids"]))):
            walk(prefix + k)

    walk("")
    return sorted(out)


def of_manifest(items: Iterable[dict]) -> AddressTree:
    """The tree over a manifest's items (`ShardManifest.items`). An unkeyed item has no address and
    is not in the tree."""
    return AddressTree(si.get("address") for si in items)


def changed_entries(mine_items: Iterable[dict], theirs_items: Iterable[dict], fetch: Fetch) -> List[str]:
    """The ids of the entries that differ between two shards, found by comparing address trees:
    `fetch` is the peer's `AddressTree.node`, and the two item lists map an address back to its id."""
    mine_items, theirs_items = list(mine_items), list(theirs_items)
    by_address = {si["address"]: si["id"] for si in theirs_items + mine_items if si.get("address")}
    return sorted({by_address[a] for a in diff(of_manifest(mine_items), fetch) if a in by_address})
