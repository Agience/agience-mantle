"""Projection on a peer: a request pulls only its routed cells, then ranks them as the origin does.

A node that does not hold the whole corpus answers a request in two steps. First it routes the
request with the same anchors and the same ``nprobe`` the engine searches with
(:func:`anchor_routing.route_query_regions`), once per context in the caller's light cone, so the
regions it names are the cells the engine will open and no others. The gossip directory names
the peers that hold each region (:meth:`directory.RegionDirectory.plan`), and
:func:`directory.pull_regions` fetches each one from its best provider, verified, into the local
:class:`node.MeshNode`. Then the ordinary :class:`MantleQueryEngine` searches over
:class:`MeshCellStore`, a read-only cell store over that node. Ranking, the light cone checks and
the beacon cut are the engine's own, so the peer ranks exactly the set the origin ranks.

The pull moves ciphertext only. Every cell key is still derived through the node's oracle when
the engine opens the cell, so a pulled cell the caller may not read stays sealed.
"""
from __future__ import annotations

from typing import AbstractSet, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .anchor_routing import CELL_SUFFIX, cell_region, route_query_regions
from .directory import GetShard, RegionDirectory, pull_regions
from .node import MeshNode


class MeshCellStore:
    """A read-only :class:`~mantle.search.mantle.stores.CellStore` over a mesh node's shards.

    A cell's shard is the region ``cell_region(principal, collection, cluster)`` and holds the
    cell's ciphertext as its one ``.cell`` item. ``secret`` blinds the region id as the write path
    did; ``legacy_read`` also reads the unblinded id, as :func:`route_query_regions` routes it.
    Writes are refused: a peer's cells come only through a verified pull.
    """

    def __init__(self, node: MeshNode, *, secret=None, legacy_read: bool = True) -> None:
        self._node = node
        self._secret = secret
        self._legacy_read = legacy_read

    def _region_ids(self, principal_id: str, collection_id: str, cluster_id: str) -> List[str]:
        ids = [cell_region(principal_id, collection_id, cluster_id, secret=self._secret)]
        if self._secret and self._legacy_read:
            ids.append(cell_region(principal_id, collection_id, cluster_id))
        return ids

    def get(self, principal_id: str, collection_id: str, cluster_id: str = "") -> Optional[bytes]:
        suffix = f"/{principal_id}/{collection_id}/{cluster_id}{CELL_SUFFIX}"
        for rid in self._region_ids(principal_id, collection_id, cluster_id):
            _manifest, items = self._node.get_shard(rid)
            if not items:
                continue
            for key, blob in items.items():
                if key.endswith(suffix) or len(items) == 1:
                    return blob
        return None

    def put(self, principal_id: str, collection_id: str, blob: bytes, cluster_id: str = "") -> None:
        raise PermissionError("a mesh cell store is read-only; cells arrive by a verified pull")

    def delete(self, principal_id: str, collection_id: str, cluster_id: str = "") -> None:
        raise PermissionError("a mesh cell store is read-only; cells arrive by a verified pull")

    def get_record(self, principal_id: str, collection_id: str, record_id: str) -> Optional[bytes]:
        """None: a pull carries cells, not records, so a reader here opens every cell."""
        return None

    def put_record(self, principal_id: str, collection_id: str, record_id: str,
                   blob: bytes) -> None:
        raise PermissionError("a mesh cell store is read-only; cells arrive by a verified pull")

    def delete_record(self, principal_id: str, collection_id: str, record_id: str) -> None:
        raise PermissionError("a mesh cell store is read-only; cells arrive by a verified pull")

    def list_cells(self, principal_id: str) -> List[str]:
        return sorted({r.split("/")[1] for r in self._node.regions()
                       if r.count("/") == 2 and r.split("/")[0] == principal_id})

    def list_clusters(self, principal_id: str, collection_id: str) -> List[str]:
        head = f"{principal_id}/{collection_id}/"
        return sorted(r[len(head):] for r in self._node.regions() if r.startswith(head))


def routed_regions(query_embedding: Sequence[float], contexts: Iterable[Tuple[str, str]], *,
                   nprobe: int, secret=None, legacy_read: bool = True,
                   space_id: Optional[str] = None) -> List[str]:
    """The regions one request names: its routed cells in each context of the light cone,
    nearest anchor first, each once. Routing reads the live AnchorSet, as the engine does."""
    from mantle.search.anchors.store import require_live_anchorset

    q = np.asarray(query_embedding, dtype=np.float32)
    q = q / float(np.linalg.norm(q))
    anchorset = require_live_anchorset(space_id)
    out: List[str] = []
    seen = set()
    for principal_id, collection_id in contexts:
        if not principal_id or not collection_id:
            continue
        for rid in route_query_regions(anchorset, q, principal_id, collection_id, nprobe=nprobe,
                                       secret=secret, legacy_read=legacy_read):
            if rid not in seen:
                seen.add(rid)
                out.append(rid)
    return out


class MeshProjection:
    """A request answered on a node that holds only part of the corpus.

    :meth:`search` takes the engine's arguments, pulls the request's routed cells from the
    peers the directory names, and returns the engine's ranked hits over them.
    """

    def __init__(self, oracle, node: MeshNode, directory: RegionDirectory, authority_pub,
                 get_shard: GetShard, *, nprobe: int = 8, secret=None,
                 legacy_read: bool = True, cut: Optional[str] = None) -> None:
        from mantle.search.mantle.engine import MantleQueryEngine

        self.node = node
        self.directory = directory
        self._authority_pub = authority_pub
        self._get_shard = get_shard
        self._nprobe = nprobe
        self._secret = secret
        self._legacy_read = legacy_read
        self.engine = MantleQueryEngine(
            oracle, MeshCellStore(node, secret=secret, legacy_read=legacy_read),
            nprobe=nprobe, cut=cut)
        self.last_pull: Dict[str, Optional[str]] = {}

    def pull(self, query_embedding: Sequence[float],
             contexts: Iterable[Tuple[str, str]], *,
             space_id: Optional[str] = None) -> Dict[str, Optional[str]]:
        """Fetch the request's routed regions, routed in the query's space; returns region -> the
        peer that served it."""
        regions = routed_regions(query_embedding, contexts, nprobe=self._nprobe,
                                 secret=self._secret, legacy_read=self._legacy_read,
                                 space_id=space_id)
        self.last_pull = pull_regions(self.directory, regions, self.node, self._authority_pub,
                                      self._get_shard)
        return self.last_pull

    def search(self, query_embedding: Sequence[float], authorized_contexts: Iterable[Tuple[str, str]],
               request, *, authorized_artifacts: Optional[AbstractSet[str]] = None,
               space_id: Optional[str] = None):
        contexts = list(authorized_contexts)
        q = np.asarray(query_embedding, dtype=np.float32)
        readable = q.ndim == 1 and q.size and float(np.linalg.norm(q)) > 0
        # A request the engine refuses, or one the cone confines to nothing, pulls nothing.
        if readable and contexts and not (authorized_artifacts is not None
                                          and not authorized_artifacts):
            self.pull(q, contexts, space_id=space_id)
        return self.engine.search(query_embedding, contexts, request,
                                  authorized_artifacts=authorized_artifacts, space_id=space_id)


__all__ = ["MeshCellStore", "MeshProjection", "routed_regions"]
