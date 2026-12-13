"""A node's History, kept small (Pharos §24 "everything content-related is sealed").

An update keeps the record it replaces as a version. The node's current record stays whole in
`nodes`, so reading it costs nothing extra. A replaced record is kept one of two ways:

- whole: the node's sealed record as it was, copied, with no base;
- as a delta against the node's newest whole version (its base): the record's bytes, with what
  they share with the base's bytes taken out, compressed, and sealed under the node's root with
  the node and version as associated data, so a delta opens only in its own place.

A record is kept as a delta while its delta is at most half the size of the record kept whole;
otherwise it is kept whole and becomes the base of those after it. A read opens at most two blobs,
its base and its delta: a delta is never taken against another delta, so no read replays a chain.

The delta is the base's shared head and tail, by length, and the record's changed middle,
compressed with the base's middle as its dictionary, so an edit in one place costs about the edit,
and edits in several places cost what they do not share with the base.

A node keeps its newest `KEEP` versions (`MANTLE_CORE_VERSIONS_KEEP`, 0 for all), and the whole
ones those are taken against. Each version names its parent's digest (`Session.chain`); a prune
records the newest dropped version's digest as the node's History floor, so the chain ends there by
design, and a parent missing anywhere else is still tampering. An erase of the node drops every
row, whole or delta, and its floor.
"""
from __future__ import annotations

import json
import os
import struct
import zlib
from typing import Any, Dict, Optional, Set, Tuple

from mantle.core.seal import Seal, digest
from mantle.core.store import Node, Store

#: How many versions a node keeps; 0 keeps every one.
KEEP = int(os.environ.get("MANTLE_CORE_VERSIONS_KEEP", "1000"))
_HEAD = struct.Struct("<II")
#: zlib's largest dictionary.
_WINDOW = 32768


def delta(base: bytes, record: bytes) -> bytes:
    """``record`` as a delta against ``base``."""
    most = min(len(base), len(record))
    head = 0
    while head < most and base[head] == record[head]:
        head += 1
    tail = 0
    while tail < most - head and base[-1 - tail] == record[-1 - tail]:
        tail += 1
    z = zlib.compressobj(9, zdict=base[head:len(base) - tail][-_WINDOW:] or b"\x00")
    return _HEAD.pack(head, tail) + z.compress(record[head:len(record) - tail]) + z.flush()


def apply(base: bytes, change: bytes) -> bytes:
    """The record ``change`` was taken from, given its ``base``."""
    head, tail = _HEAD.unpack_from(change)
    z = zlib.decompressobj(zdict=base[head:len(base) - tail][-_WINDOW:] or b"\x00")
    middle = z.decompress(change[_HEAD.size:]) + z.flush()
    return base[:head] + middle + base[len(base) - tail:]


def keep(store: Store, seal: Seal, node: Node, version: str) -> None:
    """Keep ``node``'s record as ``version`` before an update replaces it."""
    whole = store.newest_whole(node.id)
    if node.sealed and whole is not None:
        base_version, base_sealed = whole
        change = delta(seal.open_raw(node.root_id, node.id, base_sealed),
                       seal.open_raw(node.root_id, node.id, node.sealed))
        if len(change) * 2 <= len(node.sealed):
            store.put_version(node, version,
                              seal.seal_version(node.root_id, node.id, version, change),
                              base=base_version)
            return
    store.put_version(node, version)


def prune(store: Store, seal: Seal, node: Node, keep: Optional[int] = None) -> Set[str]:
    """Drop the node's versions past its newest ``keep`` (`KEEP` by default), recording the newest
    dropped one's digest as where its History ends (`Store.history_floor`); the content addresses
    the dropped rows named."""
    n = KEEP if keep is None else keep
    doomed = store.versions_past(node.id, n) if n > 0 else []
    if not doomed:
        return set()
    newest = record(store, seal, node, doomed[0][0])
    store.drop_versions(node.id, [v for v, _ in doomed],
                        digest(newest[1]) if newest and newest[1] else None)
    return {ref for _, ref in doomed if ref}


def record(store: Store, seal: Seal, node: Node, version: str
           ) -> Optional[Tuple[Node, Dict[str, Any]]]:
    """``node`` as it was at ``version``: the row as a node, and its record opened."""
    row = store.version_row(node.id, version)
    if row is None:
        return None
    at, sealed, content_ref, base = row
    was = Node(node.id, node.root_id, node.content_type, node.created_at, at,
               sealed if base is None else None, content_ref)
    if not sealed:
        return was, {}
    if base is None:
        return was, seal.open(node.root_id, node.id, sealed)
    whole = store.version_row(node.id, base)
    raw = apply(seal.open_raw(node.root_id, node.id, whole[1]),
                seal.open_version(node.root_id, node.id, version, sealed))
    return was, json.loads(raw)


__all__ = ["KEEP", "apply", "delta", "keep", "prune", "record"]
