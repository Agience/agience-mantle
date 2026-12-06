"""A filter-only listing reads its candidates' docs in one batched read, inside one grant read,
by the same loop the token-narrowed scope runs (`lightcone._scope_docs`)."""
from __future__ import annotations

from mantle.search.mantle import lightcone, request_scope

N = 5000


class _Cone:
    def resolve(self, principal_id, *, action, principal_type):
        return {"a-%d" % i for i in range(N)}


def test_a_filter_only_listing_over_5000_artifacts_makes_one_batched_read(monkeypatch):
    batches, singles, in_one_read = [], [], []

    def batched(_db, ids):
        ids = list(ids)
        batches.append(len(ids))
        in_one_read.append(request_scope._ONE_READ.get() is not None)
        return {i: {"id": i, "collection_id": "c-1", "title": "even" if int(i[2:]) % 2 == 0
                    else "odd", "modified_time": "2026-12-01T00:00:00Z"} for i in ids}

    monkeypatch.setattr(lightcone, "_raw_artifacts", batched)
    monkeypatch.setattr(lightcone, "_raw_artifact", lambda *a: singles.append(a))
    monkeypatch.setattr("mantle.search.mantle.principal.resolve_cell_principal",
                        lambda _db, collection_id: "p-" + collection_id)

    scope = lightcone.resolve_authorized_scope(
        object(), "alice", lightcone=_Cone(),
        artifact_predicate=lambda doc: doc["title"] == "even")

    assert batches == [N] and singles == [] and in_one_read == [True]
    assert len(scope.artifact_ids) == N // 2
    assert all(int(a[2:]) % 2 == 0 for a in scope.artifact_ids)
    assert set(scope.updated_at) == set(scope.artifact_ids)


def test_with_no_filter_the_listing_keeps_the_resolver_s_set(monkeypatch):
    monkeypatch.setattr(lightcone, "_raw_artifacts",
                        lambda _db, ids: {i: {"id": i, "collection_id": "c-1"} for i in ids})
    monkeypatch.setattr("mantle.search.mantle.principal.resolve_cell_principal",
                        lambda _db, collection_id: "p-" + collection_id)

    scope = lightcone.resolve_authorized_scope(object(), "alice", lightcone=_Cone())

    assert len(scope.artifact_ids) == N
