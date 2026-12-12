"""A warm-up lists the store's collections once, for every grant holder it warms.

Each holder's custody walks the store's collections, and the list is the same for every holder,
so the warm-up reads it once and hands it to each. Each holder still gets the custody contexts a
first read works out alone. The cone is resolved before custody, so custody's question of which
collections the holder reads is answered from the held cone.
"""
from __future__ import annotations

from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.search.mantle import lightcone
from mantle.services import warmup
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_there_is_no_promotion_state import USER, real_node


def _world(tmp_path, monkeypatch):
    db = real_node(tmp_path, monkeypatch)
    with acting_as(USER, principal_type="user"):
        for i in range(4):
            ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="C %d" % i)
    return db


def _alone(db, who):
    lc = lightcone.LightConeResolver(db)
    sets = lightcone._grant_sets(lc, who, "user", "read")
    return sorted(lightcone._custody_contexts(db, lc, who, "read", "user", sets=sets))


def test_the_collections_are_listed_once_for_every_holder(tmp_path, monkeypatch):
    db = _world(tmp_path, monkeypatch)
    expected = _alone(db, USER)
    assert expected, "the holder reads the collections it made"

    listed, custody, order = [], [], []
    real_list, real_custody = lightcone._collection_ids, lightcone._custody_contexts
    real_resolve = lightcone.LightConeResolver.resolve

    def counted(*a, **k):
        listed.append(1)
        return real_list(*a, **k)

    def kept(*a, **k):
        order.append("custody")
        out = real_custody(*a, **k)
        custody.append(sorted(out))
        return out

    def resolve(self, *a, **k):
        order.append("cone")
        return real_resolve(self, *a, **k)

    monkeypatch.setattr(lightcone, "_collection_ids", counted)
    monkeypatch.setattr(lightcone, "_custody_contexts", kept)
    monkeypatch.setattr(lightcone.LightConeResolver, "resolve", resolve)

    assert warmup.run(db, [USER, USER, USER], until=float("inf")) == 3
    assert len(listed) == 1
    assert custody == [expected] * 3
    assert order == ["cone", "custody"] * 3
