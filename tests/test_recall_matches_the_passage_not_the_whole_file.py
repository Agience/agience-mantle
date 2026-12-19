"""A long text's writer sends one vector per passage, each with its offsets (`passages`), and each
passage is indexed as a chunk of its own. Recall by a vector near one passage finds the artifact,
and the hit names the passage that matched, so a question about one part of a long file is not
averaged away by the rest of it (B-9044).
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi import HTTPException

from mantle.scripts import bench_recall as bench

SPACE = "test:passages@1"
DIM = 8


class _Space:
    space_id = SPACE


def _unit(i: int, tilt: float = 0.0) -> list:
    v = np.zeros(DIM)
    v[i] = 1.0
    v[(i + 1) % DIM] = tilt
    return list(v / np.linalg.norm(v))


@pytest.fixture
def node(tmp_path):
    from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
    from mantle.services import workspace_service as ws
    from mantle.services.acting_principal import acting_as

    patches = bench._Patches()
    b = None
    try:
        db = bench._node(tmp_path, patches)
        bench._anchors(np.asarray([_unit(i) for i in range(DIM)]), DIM, SPACE)
        b = bench._Bench(db, _Space(), reps=1, warmup=0)
        with acting_as(bench.OWNER, principal_type="user"):
            col = ws.create_container(db, bench.OWNER, content_type=WORKSPACE_CONTENT_TYPE,
                                      name="notes").id
        yield b, col
    finally:
        if b is not None:
            b.close()
        patches.undo()


def test_recall_by_a_vector_near_the_second_passage_names_that_passage(node):
    b, col = node
    first, second = "The budget is set in March.", "The pilot starts on Friday."
    text = first + "\n\n" + second
    start = text.index(second)
    made = b.create(container_id=col, content=text, content_type="text/plain",
                    context=json.dumps({"title": "plan.md"}), space_id=SPACE,
                    passages=[{"start": 0, "end": len(first), "vector": _unit(1)},
                              {"start": start, "end": len(text), "vector": _unit(5)}])
    b.create(container_id=col, content="Unrelated.", content_type="text/plain",
             context=json.dumps({"title": "other.md"}), space_id=SPACE, vector=_unit(3))

    hits = b.recall(vector=_unit(5, tilt=0.1))["hits"]
    assert hits and hits[0]["id"] == made["id"], hits
    assert hits[0]["passage"] == {"start": start, "end": len(text)}, hits[0]


@pytest.mark.parametrize("passages, why", [
    ([{"start": 0, "end": 99, "vector": _unit(1)}], "past the content"),
    ([{"start": 3, "end": 3, "vector": _unit(1)}], "no span"),
])
def test_a_passage_outside_the_content_or_with_no_span_is_refused(node, passages, why):
    b, col = node
    with pytest.raises(HTTPException) as refused:
        b.create(container_id=col, content="short", content_type="text/plain", space_id=SPACE,
                 passages=passages)
    assert refused.value.status_code == 400 and why in refused.value.detail


def test_a_write_sends_a_vector_or_passages_not_both(node):
    b, col = node
    with pytest.raises(HTTPException) as refused:
        b.create(container_id=col, content="short", content_type="text/plain", space_id=SPACE,
                 vector=_unit(1), passages=[{"start": 0, "end": 5, "vector": _unit(1)}])
    assert refused.value.status_code == 400
