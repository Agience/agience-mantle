"""An update opens the version it replaces once, inside the write.

A typed artifact with a field rule and a workflow is checked by several guards on update: the ruled
fields keep their value (`on_create.guard_update`), the move is a transition (`workflow.
check_write`), the declared fields hold (`on_create.guard_types`), and whether the content changed
decides a new version. Each needs the stored version opened. They share one read and one decrypt,
made inside the write, so they decide on the same version and the key oracle is asked once.
"""
from __future__ import annotations

import json

import pytest

from mantle.db import doc_boundary
from mantle.db import lattice_api as store
from mantle.services import type_offers
from mantle.services.acting_principal import acting_as

from .test_a_number_comes_from_its_provider import PROVIDER, RULE, _create, _ctx, _numbered
from .test_a_type_s_workflow_guards_its_state import FLOW
from .test_there_is_no_promotion_state import USER, real_node

ITEM = "application/vnd.example.ruled-ticket+json"


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions({
        ITEM: {"content_type": ITEM, "fields": {"number": RULE}, "workflow": FLOW},
        PROVIDER: {"content_type": PROVIDER, "on_create": {"does": "number"}},
    })
    yield database
    type_offers.set_definitions({})


@pytest.fixture
def opens(monkeypatch):
    calls = []
    real = doc_boundary.decrypt_artifact_content

    def _spy(doc, *a, **k):
        calls.append(doc.get("id"))
        return real(doc, *a, **k)

    monkeypatch.setattr(doc_boundary, "decrypt_artifact_content", _spy)
    return calls


def _edited(db, artifact_id, title, **ctx_changes):
    with acting_as(USER, principal_type="user"):
        entity = store.get_artifact(db, artifact_id)
    ctx = entity.context
    ctx = json.loads(ctx) if isinstance(ctx, str) else dict(ctx)
    ctx.update(ctx_changes, title=title)
    entity.context = json.dumps(ctx)
    entity.content = title
    return entity


@pytest.mark.parametrize("change", [{}, {"assignee": "ana", "status": "working"}])
def test_an_update_opens_the_version_it_replaces_once(db, opens, change):
    col, _ = _numbered(db)
    item = _create(db, col, ITEM, "First").root_id
    number = _ctx(db, item)["number"]
    entity = _edited(db, item, "Second", **change)

    opens.clear()
    with acting_as(USER, principal_type="user"):
        store.update_artifact(db, entity)
    assert opens.count(item) == 1, opens

    after = _ctx(db, item)
    assert after["number"] == number, "the ruled field kept its value"
    assert after["title"] == "Second"
    assert after["status"] == change.get("status", "open")
