"""The `/artifacts/visible` timing line says how the caller's light cone was read: held at the
current reach generation, carried over the reach writes since, or rebuilt from the store, and the generation it was read at. On a small
store a rebuild takes about a millisecond, so the line, not the time, tells a held cone from a
rebuilt one."""
from __future__ import annotations

import logging
import re

import pytest

from mantle.services.acting_principal import acting_as
from mantle.services import workspace_service as ws

from .test_several_types_are_listed_in_one_answer import WORKSPACE_CT, COLLECTION_CT, _visible
from .test_there_is_no_promotion_state import USER, real_node

LINE = re.compile(r"visible \S+: cone \d+ (held|carried|rebuilt) at gen (\d+|-) in ")


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


async def _read(db, caplog):
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="mantle.routers.artifacts_router"):
        await _visible(db, WORKSPACE_CT)
    got = [m.groups() for m in (LINE.search(r.getMessage()) for r in caplog.records) if m]
    assert len(got) == 1, [r.getMessage() for r in caplog.records]
    return got[0]


async def test_a_second_list_reads_the_held_cone_and_a_new_container_carries_it(db, caplog):
    with acting_as(USER, principal_type="user"):
        ws.create_container(db, USER, content_type=WORKSPACE_CT, name="Plans")
    await _read(db, caplog)
    how, gen = await _read(db, caplog)
    assert how == "held" and gen != "-"
    with acting_as(USER, principal_type="user"):
        ws.create_container(db, USER, content_type=COLLECTION_CT, name="Notes")
    how, moved = await _read(db, caplog)
    assert how == "carried" and int(moved) > int(gen)
