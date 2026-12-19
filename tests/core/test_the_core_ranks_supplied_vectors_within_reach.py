"""The core keeps each node's supplied vectors sealed, one cell per part in each space, and ranks a
query vector against its own space only, nearest first, among the nodes the person reaches: a node
ranks by its nearest part and its whole (its first part) together, a node out of reach is never opened or scored, and each hit names the
model and dimension it was ranked by."""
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


def test_a_node_with_several_vectors_in_a_space_ranks_at_its_nearest(world):
    core, ann, ids = world
    parts = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.0, 0.8]]
    long = ann.create(content_type="text/plain", context={"title": "Long"},
                      vectors=[{"values": v, "space_id": TEXT} for v in parts])["id"]
    hits = ann.search(vector=[0.0, 1.0, 0.0], space_id=TEXT)
    assert [h["id"] for h in hits][:1] == [long] and hits[0]["distance"] == 0.0
    ann.update(long, vectors=[{"values": [0.0, -1.0, 0.0], "space_id": TEXT}])
    after = {h["id"]: h["distance"] for h in ann.search(vector=[0.0, 1.0, 0.0], space_id=TEXT)}
    assert after[long] == pytest.approx(2.0), "an update replaces every part"
    assert core.store.connect().execute(
        "SELECT count(*) FROM vectors WHERE node_id = ?", (long,)).fetchone()[0] == 1


def test_a_node_ranks_by_its_nearest_part_and_its_whole_together(world):
    """A file whose whole answers the question comes before one with a single close passage and a
    whole about something else: the distance is the root mean square of the two, unweighted (Pharos
    retrieval.md section 5, B-9138)."""
    import math
    core, ann, ids = world

    def file(title, whole, passage):
        return ann.create(content_type="text/plain", context={"title": title},
                          vectors=[{"values": v, "space_id": TEXT} for v in (whole, passage)])["id"]

    about = file("About it", [0.8, 0.6, 0.0], [0.8, 0.0, 0.6])
    mentions = file("Mentions it", [0.0, 0.6, 0.8], [0.95, 0.3122, 0.0])
    hits = [h for h in ann.search(vector=[1.0, 0.0, 0.0], space_id=TEXT)
            if h["id"] in (about, mentions)]
    assert [h["id"] for h in hits] == [about, mentions], "its nearest passage alone would put it first"
    near, whole = math.dist([1, 0, 0], [0.95, 0.3122, 0]), math.dist([1, 0, 0], [0, 0.6, 0.8])
    assert hits[1]["distance"] == pytest.approx(math.sqrt((near ** 2 + whole ** 2) / 2), rel=1e-6)


def test_a_store_kept_with_one_cell_per_space_opens_with_each_cell_as_its_first_part(tmp_path):
    secret = os.urandom(32)
    path = str(tmp_path / "core.db")
    core = Core(Store(path), lambda: secret)
    nid = core.session("ann").create(content_type="text/plain", context={"title": "Old"},
                                     vectors=[{"values": [1.0, 0.0, 0.0], "space_id": TEXT}])["id"]
    cx = core.store.connect()
    cx.executescript("""
        CREATE TABLE old AS SELECT node_id, space_id, root_id, model_id, dim, sealed FROM vectors;
        DROP TABLE vectors;
        CREATE TABLE vectors (node_id TEXT NOT NULL, space_id TEXT NOT NULL, root_id TEXT NOT NULL,
            model_id TEXT NOT NULL, dim INTEGER NOT NULL, sealed BLOB NOT NULL,
            PRIMARY KEY (node_id, space_id)) WITHOUT ROWID;
        INSERT INTO vectors SELECT * FROM old; DROP TABLE old;""")
    core.store.close()
    again = Core(Store(path), lambda: secret)
    hits = again.session("ann").search(vector=[1.0, 0.0, 0.0], space_id=TEXT)
    assert [(h["id"], h["distance"]) for h in hits] == [(nid, 0.0)]
    again.store.close()
