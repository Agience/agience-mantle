"""A writer that could not open an artifact's sealed keys cannot erase them with a context update.

A narrowed delegation (a persona writing for the person) is given no content key, so its read
keeps the sealed blob and none of the keys inside it, the title among them. When it writes back
the context it read, the update keeps the stored blob, and the write's seal either merges into it
or refuses: the person's title reads back as it was. The person's own update, made from a read
that opened the blob, still replaces their keys wholesale.
"""
from __future__ import annotations

import json

import pytest

from mantle.db import lattice_api
from mantle.services import mint_context
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_a_persona_s_edit_of_a_body_is_sealed_to_the_drop import ASTRA, _document
from .test_there_is_no_promotion_state import real_node, USER


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


def _as_astra():
    return acting_as(USER, principal_type="user", actor=ASTRA, narrowed=ASTRA, scope="persona:astra",
                     source="request")


def test_a_narrowed_writer_s_context_update_leaves_the_title(db):
    box, doc = _document(db)

    with _as_astra():
        seen = json.loads(lattice_api.get_artifact(db, doc.id).context or "{}")
        assert "title" not in seen and "sealed" in seen
        update = {k: v for k, v in seen.items() if k != "sealed"}
        update["authorship"] = {"text_hash": "h"}
        try:
            ws.update_artifact(db, USER, box.id, doc.id, caller_context=json.dumps(update))
        except Exception:  # noqa: BLE001 — a refusal keeps the title too; either answer is right
            pass

    with acting_as(USER, principal_type="user"):
        assert json.loads(lattice_api.get_artifact(db, doc.id).context)["title"] == "Essay"


def test_the_update_keeps_a_blob_its_writer_could_not_open():
    stored = json.dumps({"content_type": "text/markdown", "sealed": {"p": "u", "blob": "b"}})
    merged = json.loads(mint_context.merge_caller_update(stored, json.dumps({"authorship": {"x": 1}})))
    assert merged["sealed"] == {"p": "u", "blob": "b"}
    assert merged["authorship"] == {"x": 1}


def test_the_person_s_own_update_still_removes_a_key_it_drops(db):
    box, doc = _document(db)

    with acting_as(USER, principal_type="user"):
        ws.update_artifact(db, USER, box.id, doc.id, caller_context=json.dumps({"tags": ["a"]}))
        ctx = json.loads(lattice_api.get_artifact(db, doc.id).context)

    assert ctx.get("tags") == ["a"] and "title" not in ctx
