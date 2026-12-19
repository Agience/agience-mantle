"""A write to an artifact the current store holds keeps how its version was made (Pharos
architecture §22.1), as one to the core does: `POST` and `PATCH /artifacts` run the store's write
inside `core.generation.writing`, the version written keeps what the write stated, a read returns
it, and a later version whose write stated none carries none. A write in place (no new version)
keeps the version's own, unless it states one. A malformed value is refused with 422 and nothing
is written."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from mantle.core import generation
from mantle.db import lattice_api as store
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_a_number_comes_from_its_provider import PLAIN, _container, _create
from .test_a_number_comes_from_its_provider import db  # noqa: F401  (the fixture)
from .test_there_is_no_promotion_state import USER

MADE = {"model": "a-model", "tokens_in": 1200, "tokens_out": 340, "wall_ms": 5100, "agent": "drafter"}


def _read(database, artifact_id):
    with acting_as(USER, principal_type="user"):
        return store.get_artifact(database, artifact_id)


def _update(database, col, artifact_id, content=None, **kw):
    with acting_as(USER, principal_type="user"):
        return ws.update_artifact(database, USER, col, artifact_id, content=content, **kw)


def test_a_version_keeps_its_write_s_generation_and_a_later_one_carries_none(db):  # noqa: F811
    col = _container(db, "Drafts")
    with generation.writing(MADE):
        made = _create(db, col, PLAIN, "First draft")
    assert _read(db, made.root_id).generation == MADE, "a read returns it"

    _update(db, col, made.root_id, content="First draft")
    assert _read(db, made.root_id).generation == MADE, "a write in place keeps the version's own"

    _update(db, col, made.root_id, content="Second draft, by hand")
    later = _read(db, made.root_id)
    assert later.content == "Second draft, by hand"
    assert later.generation is None, "a new version carries only its own write's"

    again = {"model": "another-model", "effort": "high"}
    with generation.writing(again):
        _update(db, col, made.root_id, content="Third draft")
    assert _read(db, made.root_id).generation == again


def test_a_create_with_none_stated_keeps_none(db):  # noqa: F811
    col = _container(db, "Drafts")
    assert _read(db, _create(db, col, PLAIN, "By hand").root_id).generation is None


BODY = {"content": "body", "content_type": "text/markdown", "name": "n"}


def _seen():
    """A stand-in store write that records what `core.generation.writing` said around it."""
    out = []

    def write(*a, **k):
        out.append(generation.stated())
        doc = MagicMock()
        doc.to_dict.return_value = {"id": "a1"}
        return doc
    return out, write


@pytest.mark.asyncio
async def test_post_runs_the_store_write_inside_its_generation(client):
    seen, write = _seen()
    with patch("mantle.services.workspace_service.create_container", side_effect=write):
        r = await client.post("/artifacts", json={**BODY, "generation": MADE})
    assert r.status_code == 201, r.text
    assert seen == [MADE]


@pytest.mark.asyncio
@pytest.mark.parametrize("member", [False, True], ids=["top-level", "in a collection"])
async def test_patch_runs_either_store_branch_inside_its_generation(client, member):
    from mantle.routers import artifacts_router as ar
    seen, write = _seen()
    doc = {"id": "a1", "root_id": "a1", "collection_id": "c1" if member else "",
           "created_by": "user-123", "content": "old"}

    def _through(_db, _id, _if_match, service, *a, **k):
        return service(*a, **k), None

    with (patch.object(ar, "check_access", return_value=None),
          patch.object(ar, "_find_artifact", return_value=doc),
          patch.object(ar, "_write_if_match", side_effect=_through),
          patch("mantle.services.workspace_service.update_workspace", side_effect=write),
          patch("mantle.services.workspace_service.update_artifact", side_effect=write)):
        r = await client.patch("/artifacts/a1", json={"content": "new", "generation": MADE})
    assert seen == [MADE], (r.status_code, r.text)


@pytest.mark.asyncio
async def test_a_generation_with_an_unknown_field_is_refused_and_nothing_is_written(client):
    seen, write = _seen()
    with patch("mantle.services.workspace_service.create_container", side_effect=write):
        r = await client.post("/artifacts", json={**BODY, "generation": {"model": "m", "cost": 3}})
    assert r.status_code == 422, r.text
    assert seen == []
