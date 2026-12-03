"""A request on the owner's node pulls only its routed regions and ranks the set the origin ranks (B-1088).

A seeded world on an origin node: six anchors, the owner's two collections and another
principal's collection, each spread over every anchor's cell, published as one signed shard per
cell. The owner's node starts empty and knows the origin only through the gossip directory. One
request, routed to two anchors, returns the same ranked hits with the same scores on both nodes;
the owner's node then holds exactly the request's routed cells in the caller's light cone, and
none of the other principal's.
"""
from __future__ import annotations

import numpy as np
import pytest
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from mantle.mesh.anchor_routing import cell_region
from mantle.mesh.directory import RegionDirectory
from mantle.mesh.node import MeshNode
from mantle.mesh.projection import MeshCellStore, MeshProjection, routed_regions
from mantle.search.mantle import MantleIndexer, MantleQueryEngine
from mantle.search.mantle.oracle import FernetMasterKeyStore
from mantle.search.mantle.stores import InMemoryCellStore
from .helpers import make_oracle, req, self_request

DIM, ANCHORS, NPROBE, PER_CELL = 32, 6, 2, 12
CONE = [("o-1", "col-A"), ("o-1", "col-B")]
OUTSIDE = ("o-2", "col-C")


@pytest.fixture(autouse=True)
def _anchors():
    from mantle.search.anchors import store
    from mantle.search.anchors.anchorset import AnchorSet
    from mantle.search.anchors.repo import InMemoryAnchorRepo

    rng = np.random.default_rng(11)
    store.set_anchor_repo(InMemoryAnchorRepo())
    aset = AnchorSet("hf:test@1.0", DIM)
    centres = rng.standard_normal((ANCHORS, DIM)).astype(np.float32)
    for i, c in enumerate(centres):
        aset.add_text("anchor-%d" % i, c / np.linalg.norm(c))
    store.save_live_anchorset(aset)
    yield centres
    store.set_anchor_repo(None)


def _origin(centres, seed):
    """The origin's cells, indexed by the engine's own indexer, and its mesh node over them."""
    rng = np.random.default_rng(seed)
    keys = FernetMasterKeyStore(Fernet(Fernet.generate_key()))
    cells = InMemoryCellStore()
    indexer = MantleIndexer(make_oracle(keys), cells)
    for principal, collection in CONE + [OUTSIDE]:
        chunks = []
        for a, centre in enumerate(centres):
            for j in range(PER_CELL):
                v = centre / np.linalg.norm(centre) + 0.35 * rng.standard_normal(DIM)
                chunks.append({"artifact_id": "%s-%s-%d-%02d" % (principal, collection, a, j),
                               "chunk_id": 0, "embedding": v.tolist()})
        indexer.index_artifact(principal, collection, chunks, self_request(principal, "update"))

    priv = Ed25519PrivateKey.generate()
    node = MeshNode("origin")
    for principal, collection in CONE + [OUTSIDE]:
        for cluster in cells.list_clusters(principal, collection):
            blob = cells.get(principal, collection, cluster)
            key = "mantle-cells/%s/%s/%s.cell" % (principal, collection, cluster)
            node.put_shard(cell_region(principal, collection, cluster), {key: blob},
                           version=1, authority="origin", priv=priv)
    return keys, cells, node, priv.public_key()


def _query(centres, seed):
    rng = np.random.default_rng(seed + 100)
    q = centres[seed % ANCHORS] + 0.5 * rng.standard_normal(DIM)
    return (q / np.linalg.norm(q)).tolist()


def _owner(keys, origin, pub, served):
    directory = RegionDirectory()
    directory.observe("origin", origin.manifests())

    def get_shard(peer_id, region_id):
        served.append(region_id)
        return origin.get_shard(region_id)

    return MeshProjection(make_oracle(keys), MeshNode("owner"), directory, pub, get_shard,
                          nprobe=NPROBE)


def _ranked(hits):
    return [(h.artifact_id, h.chunk_id, round(float(h.score), 6)) for h in hits]


@pytest.mark.parametrize("seed", range(4))
def test_one_request_ranks_the_same_set_on_the_origin_and_the_owner_node(_anchors, seed):
    keys, cells, origin, pub = _origin(_anchors, seed)
    q = _query(_anchors, seed)
    on_origin = MantleQueryEngine(make_oracle(keys), cells, nprobe=NPROBE).search(q, CONE, req())
    served = []
    owner = _owner(keys, origin, pub, served)
    on_owner = owner.search(q, CONE, req())
    assert on_origin
    assert _ranked(on_owner) == _ranked(on_origin)


@pytest.mark.parametrize("seed", range(4))
def test_the_owner_node_pulled_only_the_routed_regions_in_the_cone(_anchors, seed):
    keys, _cells, origin, pub = _origin(_anchors, seed)
    q = _query(_anchors, seed)
    served = []
    owner = _owner(keys, origin, pub, served)
    owner.search(q, CONE, req())

    routed = routed_regions(q, CONE, nprobe=NPROBE)
    assert len(routed) == NPROBE * len(CONE)
    assert owner.node.regions() == sorted(routed)
    assert sorted(served) == sorted(routed)
    assert all(peer == "origin" for peer in owner.last_pull.values())
    assert len(origin.regions()) == ANCHORS * (len(CONE) + 1) > len(owner.node.regions())
    assert not any(r.startswith("%s/%s/" % OUTSIDE) for r in owner.node.regions())


def test_a_request_the_cone_confines_to_nothing_pulls_nothing(_anchors):
    keys, _cells, origin, pub = _origin(_anchors, 0)
    served = []
    owner = _owner(keys, origin, pub, served)
    assert owner.search(_query(_anchors, 0), CONE, req(), authorized_artifacts=set()) == []
    assert owner.search(_query(_anchors, 0), [], req()) == []
    assert served == [] and owner.node.regions() == []


def test_the_mesh_cell_store_takes_no_write():
    store = MeshCellStore(MeshNode("owner"))
    with pytest.raises(PermissionError):
        store.put("o-1", "col-A", b"x", "anchor-0")
    with pytest.raises(PermissionError):
        store.delete("o-1", "col-A", "anchor-0")
    assert store.get("o-1", "col-A", "anchor-0") is None
