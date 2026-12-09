"""A recall with no query text and a scope reads only the scope: its collections and their members
(by edge, or by a doc's `collection_id`) are the candidates, only they are asked of the light cone
(`visible_of`) and only their docs are read, and the answer is the one the whole cone met with the scope gives
(`lightcone._enumerated_scope`, `_scope_candidates`)."""
from __future__ import annotations

import pytest

from mantle.search.mantle import lightcone

COLLECTIONS = 50
PER = 100


def _home(i: int) -> str:
    return "c-%d" % (i // PER)


ALL = {"a-%d" % i for i in range(COLLECTIONS * PER)}


class _Graph:
    def __init__(self):
        self.asked = []

    def edges_of(self, node, direction):
        self.asked.append(node)
        n = int(node[2:])
        return [{"src": node, "dst": "a-%d" % i} for i in range(n * PER, (n + 1) * PER)]


class _Listing:
    """The store's collection index: docs whose `collection_id` is the one asked."""

    def __init__(self, extra=()):
        self.extra = list(extra)

    def list_artifacts(self, *, collection_id, include_archived=False):
        return [d for d in self.extra if d["collection_id"] == collection_id]


class _Store:
    def __init__(self, extra=()):
        self.graph = _Graph()
        self.artifacts = _Listing(extra)


class _Cone:
    """A cone of every artifact but those in `hidden`; records which question it was asked."""

    def __init__(self, hidden=()):
        self.hidden = set(hidden)
        self.resolved = 0
        self.targets = []

    def resolve(self, principal_id, *, action, principal_type):
        self.resolved += 1
        return ALL - self.hidden

    def visible_of(self, principal_id, targets, action="read", *, principal_type="user"):
        targets = set(targets)
        self.targets.append(targets)
        return (ALL - self.hidden) & targets


class _ResolveOnly:
    def __init__(self, cone):
        self._cone = cone

    def resolve(self, principal_id, *, action, principal_type):
        return self._cone.resolve(principal_id, action=action, principal_type=principal_type)


@pytest.fixture
def reads(monkeypatch):
    seen = []

    def batched(_db, ids):
        ids = list(ids)
        seen.append(len(ids))
        return {i: {"id": i, "collection_id": _home(int(i[2:])), "modified_time": "2026-12-01"}
                for i in ids if i.startswith("a-")}

    monkeypatch.setattr(lightcone, "_raw_artifacts", batched)
    monkeypatch.setattr("mantle.search.mantle.principal.resolve_cell_principal",
                        lambda _db, collection_id: "p-" + collection_id)
    return seen


def test_a_scoped_recall_asks_and_reads_only_the_scope(reads):
    store, cone = _Store(), _Cone()

    scope = lightcone.resolve_authorized_scope(store, "alice", lightcone=cone, scope=["c-3"])

    assert cone.resolved == 0
    assert store.graph.asked == ["c-3"]
    assert [len(t) for t in cone.targets] == [PER + 1]
    assert reads == [PER]                          # the collection id itself is not in the cone
    assert scope.artifact_ids == frozenset("a-%d" % i for i in range(3 * PER, 4 * PER))
    assert scope.contexts == [("p-c-3", "c-3")]
    assert set(scope.updated_at) == set(scope.artifact_ids)


def test_the_answer_is_the_whole_cone_met_with_the_scope(reads):
    hidden = {"a-305", "a-399", "a-1205"}
    narrow = lightcone.resolve_authorized_scope(_Store(), "alice", lightcone=_Cone(hidden),
                                                scope=["c-3", "c-12"])
    whole = lightcone.resolve_authorized_scope(_Store(), "alice",
                                               lightcone=_ResolveOnly(_Cone(hidden)),
                                               scope=["c-3", "c-12"])
    assert narrow == whole
    assert "a-305" not in narrow.artifact_ids and "a-1205" not in narrow.artifact_ids
    assert len(narrow.artifact_ids) == 2 * PER - 3


def test_a_member_whose_home_is_elsewhere_is_not_in_the_scope(reads):
    class _Linked(_Graph):
        def edges_of(self, node, direction):
            return super().edges_of(node, direction) + [{"src": node, "dst": "a-4999"}]

    store = _Store()
    store.graph = _Linked()
    scope = lightcone.resolve_authorized_scope(store, "alice", lightcone=_Cone(), scope=["c-3"])
    assert "a-4999" not in scope.artifact_ids and len(scope.artifact_ids) == PER


def test_an_unreadable_collection_gives_nothing_from_it(reads):
    class _Broken(_Graph):
        def edges_of(self, node, direction):
            raise RuntimeError("edge read failed")

    store = _Store()
    store.graph = _Broken()
    scope = lightcone.resolve_authorized_scope(store, "alice", lightcone=_Cone(), scope=["c-3"])
    assert scope.artifact_ids == frozenset()


def test_a_doc_whose_home_is_the_scope_but_has_no_edge_is_still_in_it(monkeypatch):
    """An artifact whose edge is gone keeps its home; the whole-cone read kept it in the scope, so
    the scoped read does too, found by the store's collection index."""
    docs = {"x-1": {"id": "x-1", "root_id": "x-1", "collection_id": "c-3"}}
    monkeypatch.setattr(lightcone, "_raw_artifacts",
                        lambda _db, ids: {i: docs.get(i) or {"id": i, "collection_id": _home(int(i[2:]))}
                                          for i in ids if i in docs or i.startswith("a-")})
    monkeypatch.setattr("mantle.search.mantle.principal.resolve_cell_principal",
                        lambda _db, collection_id: "p-" + collection_id)

    class _WithX(_Cone):
        def resolve(self, principal_id, *, action, principal_type):
            return super().resolve(principal_id, action=action, principal_type=principal_type) | {"x-1"}

        def visible_of(self, principal_id, targets, action="read", *, principal_type="user"):
            return (ALL | {"x-1"}) & set(targets)

    store = _Store(extra=[docs["x-1"]])
    narrow = lightcone.resolve_authorized_scope(store, "alice", lightcone=_WithX(), scope=["c-3"])
    whole = lightcone.resolve_authorized_scope(store, "alice", lightcone=_ResolveOnly(_WithX()),
                                               scope=["c-3"])
    assert "x-1" in narrow.artifact_ids and narrow == whole
