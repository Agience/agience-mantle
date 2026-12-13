"""Two shards that edit one artifact while apart keep both edits. Each edit names the version it
was written over, so after catch-up each shard holds the other's edit as a fork with the same parent
as its own. A version that names both settles the fork, on the shard that writes it and on the one
that receives it. An edit made after catch-up, not apart from it, simply applies.
"""
from __future__ import annotations

import pytest

from mantle.mesh import sync

ART = "a1"


@pytest.fixture()
def node(tmp_path):
    from mantle.db import lattice_api as la

    def make(name):
        return la.open_database(str(tmp_path / ("%s.db" % name)), origin=name)

    return make


def _doc(store):
    return store.artifacts.get_artifact(ART)


def _send(src, dst):
    """Catch-up: what `src` holds of the artifact arrives at `dst`."""
    return sync._apply_artifacts(dst, [dict(_doc(src))])


def _edit(store, content):
    store.artifacts.put_artifact({**_doc(store), "content": content})
    return _doc(store)


@pytest.fixture()
def shards(node):
    a, b = node("shard-a"), node("shard-b")
    a.artifacts.put_artifact({"id": ART, "content_type": "text/plain", "state": "live",
                              "content": "draft", "created_by": "ann"})
    _send(a, b)
    assert _doc(b)["content"] == "draft"
    return a, b


def test_an_edit_made_after_catch_up_applies_on_the_other_shard(shards):
    a, b = shards
    base = _doc(a)
    edited = _edit(b, "edited on b")
    assert edited["_parent"] == [base["_origin"], base["_seq"]]
    assert _send(b, a) == 1
    assert _doc(a)["content"] == "edited on b"
    assert sync.forks_of(a, ART) == []
    assert _send(a, b) == 1, "the version b wrote, come back, is handled"
    assert _doc(b)["content"] == "edited on b" and sync.forks_of(b, ART) == []


def test_edits_made_apart_are_kept_as_a_fork_with_the_same_parent(shards):
    a, b = shards
    base = _doc(a)
    on_a, on_b = _edit(a, "edited on a"), _edit(b, "edited on b")
    parent = [base["_origin"], base["_seq"]]
    assert on_a["_parent"] == on_b["_parent"] == parent

    assert _send(b, a) == 1 and _send(a, b) == 1, "a fork is handled, so the cursor moves on"
    assert _doc(a)["content"] == "edited on a" and _doc(b)["content"] == "edited on b"
    [fork_on_a] = sync.forks_of(a, ART)
    [fork_on_b] = sync.forks_of(b, ART)
    assert (fork_on_a["content"], fork_on_a["_parent"]) == ("edited on b", parent)
    assert (fork_on_b["content"], fork_on_b["_parent"]) == ("edited on a", parent)
    _send(b, a)
    assert len(sync.forks_of(a, ART)) == 1, "the same fork arriving again is kept once"


def test_a_version_naming_both_parents_settles_the_fork_on_both_shards(shards):
    a, b = shards
    _edit(a, "edited on a")
    on_b = _edit(b, "edited on b")
    _send(b, a), _send(a, b)

    mine = _doc(a)
    settled = sync.settle_fork(a, ART, on_b["_origin"], on_b["_seq"],
                               {"content": "edited on a and b"})
    assert settled["_parent"] == [mine["_origin"], mine["_seq"]]
    assert settled["_merged"] == [on_b["_origin"], on_b["_seq"]]
    assert sync.forks_of(a, ART) == []

    assert _send(a, b) == 1
    assert _doc(b)["content"] == "edited on a and b", "the settling version descends from b's"
    assert sync.forks_of(b, ART) == [], "and settles b's fork too"
    _send(b, a)
    assert _doc(a)["content"] == "edited on a and b"

    after = _edit(b, "one more edit")
    assert "_merged" not in after, "a later edit names one parent again"
    _send(b, a)
    assert _doc(a)["content"] == "one more edit" and sync.forks_of(a, ART) == []


def test_settling_a_fork_that_is_not_there_is_refused(shards):
    a, _ = shards
    with pytest.raises(KeyError):
        sync.settle_fork(a, ART, "shard-b", 99)
