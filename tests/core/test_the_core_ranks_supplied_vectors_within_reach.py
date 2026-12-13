"""The core keeps each node's supplied vectors sealed, one cell per space, and ranks a query
vector against its own space only, nearest first, among the nodes the person reaches: a node out
of reach is never opened or scored, and each hit names the model and dimension it was ranked by."""
from __future__ import annotations

import os

import pytest

from mantle.api.vectors import VectorIngressError
from mantle.core.seal import Seal
from mantle.core.service import Core
from mantle.core.store import Store

TEXT, IMAGE = "text-3", "image-2"


@pytest.fixture
def world(tmp_path):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    ann, bob = core.session("ann"), core.session("bob")

    def make(s, title, text, image=None):
        vectors = [{"values": text, "space_id": TEXT, "model_id": "text-model-3"}]
        if image is not None:
            vectors.append({"values": image, "space_id": IMAGE})
        return s.create(content_type="text/plain", context={"title": title}, vectors=vectors)["id"]

    ids = {"near": make(ann, "Near", [1.0, 0.0, 0.0], [0.0, 1.0]),
           "far": make(ann, "Far", [0.0, 0.0, 1.0], [1.0, 0.0]),
           "hidden": make(bob, "Bob's", [1.0, 0.0, 0.01])}
    yield core, ann, ids
    core.store.close()


def test_a_query_ranks_nearest_first_in_either_space(world):
    core, ann, ids = world
    text = ann.search(vector=[0.9, 0.1, 0.0], space_id=TEXT)
    assert [h["id"] for h in text] == [ids["near"], ids["far"]]
    assert text[0]["distance"] < text[1]["distance"]
    assert text[0]["embedding"] == {"model_id": "text-model-3", "dim": 3, "space_id": TEXT}
    image = core.session("ann").search(vector=[0.9, 0.1], space_id=IMAGE)
    assert [h["id"] for h in image] == [ids["far"], ids["near"]]
    assert image[0]["embedding"] == {"model_id": IMAGE, "dim": 2, "space_id": IMAGE}


def test_a_node_out_of_reach_is_never_scored(world, monkeypatch):
    core, ann, ids = world
    opened = []
    real = Seal.open_bytes

    def spy(self, root_id, node_id, blob):
        opened.append(node_id)
        return real(self, root_id, node_id, blob)
    monkeypatch.setattr(Seal, "open_bytes", spy)
    hits = ann.search(vector=[1.0, 0.0, 0.0], space_id=TEXT)
    assert ids["hidden"] not in [h["id"] for h in hits]
    assert not any(n.startswith(ids["hidden"]) for n in opened)
    assert opened


def test_the_store_holds_no_component_and_a_space_is_never_compared_with_another(world):
    core, ann, ids = world
    rows = core.store.connect().execute("SELECT space_id, dim, sealed FROM vectors").fetchall()
    assert {(s, d) for s, d, _ in rows} == {(TEXT, 3), (IMAGE, 2)}
    import struct
    assert not any(struct.pack("<3f", 1.0, 0.0, 0.0) in b for _, _, b in rows)
    assert ann.search(vector=[1.0, 0.0, 0.0], space_id="other") == []
    assert ann.search(vector=[1.0, 0.0], space_id=TEXT) == []     # a 2-d query meets no 3-d cell


def test_an_update_replaces_the_vector_and_a_delete_drops_it(world):
    core, ann, ids = world
    ann.update(ids["far"], vectors=[{"values": [1.0, 0.0, 0.0], "space_id": TEXT}])
    assert ann.search(vector=[1.0, 0.0, 0.0], space_id=TEXT)[0]["distance"] == 0.0
    ann.delete(ids["near"])
    assert ids["near"] not in [h["id"] for h in ann.search(vector=[1.0, 0.0], space_id=IMAGE)]
    assert core.vectors.spaces(ids["near"]) == []


def test_a_vector_with_no_space_or_no_norm_is_refused(world):
    core, ann, _ = world
    with pytest.raises(VectorIngressError):
        ann.create(content_type="text/plain", context={"title": "x"},
                   vectors=[{"values": [1.0], "space_id": ""}])
    with pytest.raises(VectorIngressError):
        ann.search(vector=[0.0, 0.0, 0.0], space_id=TEXT)
