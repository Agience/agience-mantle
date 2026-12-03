"""Bridge Mantle's real artifacts into mesh shards (content-addressed, signed, verified).

Reads a node's visible artifacts over the Mantle API and places each one in the anchor cell its
vector routes to (``route_write_region``), the same cell a query routes to, so the mesh partition is
the search partition (MANTLE-MESH.md section 1). Each entry is addressed by its owner's key
(``entry_address``), so two nodes that pack the same collection, in any order, agree on every
region and every address, and an address-tree comparison finds exactly the entries that differ.

The writer supplies the vector: ``describe`` maps an artifact to its embedding. Mantle embeds
nothing here.

The mesh content-addresses whatever bytes it is given; this bridge packs the authorized-reader
plaintext of each artifact.
"""
from __future__ import annotations

import json
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.request import Request, urlopen

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from prism.attestation import SELF_ORIGIN
from prism.mass import provenance_of

from mantle.search.anchors.anchorset import AnchorSet

from .anchor_routing import route_write_region
from .node import MeshNode

Regions = Dict[str, Dict[str, bytes]]
Attest = Dict[str, Dict[str, dict]]


def fetch_visible(mantle_url: str, token: str) -> List[dict]:
    """GET /artifacts/visible with the operator's bearer token (light-cone filtered)."""
    req = Request(mantle_url.rstrip("/") + "/artifacts/visible",
                  headers={"authorization": "Bearer " + token})
    with urlopen(req, timeout=20) as r:
        body = json.load(r)
    #: `/artifacts/visible` returns `{items, total, has_more}` since 2026-08-25 (P-6/P-7). The
    #: bare-list form is read too, so a bridge pointed at an older node still works.
    #: This takes ONE page. `has_more` says whether there are others, and nothing here pages
    #: yet — a shard built from a truncated visible set is a partial node, not a wrong one.
    return body["items"] if isinstance(body, dict) else body


def pack_regions(artifacts: Iterable[dict], anchorset: AnchorSet,
                 describe: Callable[[dict], Sequence[float]], principal: str, collection: str, *,
                 secret: Optional[bytes] = None) -> Tuple[Regions, Attest]:
    """Place each artifact in the anchor cell its vector routes to.

    Returns ``(regions, attest)``: region id -> {artifact id -> content bytes}, and region id ->
    {artifact id -> this authority's attestation}. The region depends only on the artifact (its
    vector) and the collection, never on the order artifacts arrive in.

    What travels is what this bridge observed: it fetched these artifacts from this Mantle, so this
    authority originates them into the mesh, and the provenance label rides as the channel (how
    they were obtained, not how much to believe them).
    """
    regions: Regions = {}
    attest: Attest = {}
    for a in artifacts:
        region = route_write_region(anchorset, describe(a), principal, collection, secret=secret)
        regions.setdefault(region, {})[a["id"]] = (a.get("content") or "").encode("utf-8")
        attest.setdefault(region, {})[a["id"]] = {
            "origin": SELF_ORIGIN,
            "channel": provenance_of(a).value,
        }
    return regions, attest


def build_node_from_mantle(node_id: str, mantle_url: str, token: str,
                           authority_priv: Ed25519PrivateKey, *, anchorset: AnchorSet,
                           describe: Callable[[dict], Sequence[float]], principal: str,
                           collection: str, address_key: bytes, secret: Optional[bytes] = None,
                           authority_id: str = "mantle-authority",
                           version: int = 1) -> Tuple[MeshNode, List[dict]]:
    """Fetch a node's visible artifacts and pack them into signed shards, one per anchor cell.

    Regions come from :func:`pack_regions`. Each shard's entries are addressed with
    ``address_key`` (the owner's key), and this authority's attestation of each entry travels in
    the manifest, so a peer can compute agreement rather than inherit a number.
    """
    artifacts = fetch_visible(mantle_url, token)
    regions, attest = pack_regions(artifacts, anchorset, describe, principal, collection,
                                   secret=secret)
    node = MeshNode(node_id)
    for region, items in regions.items():
        node.put_shard(region, items, version=version, authority=authority_id,
                       priv=authority_priv, attest=attest.get(region), address_key=address_key)
    return node, artifacts
