"""A radio channel's record is read only by those its collection grants Read.

A mesh bridge keeps a group's channel as a stream artifact in the group's collection, one segment
per message. The record is a member like any other, so grants on the collection decide who reads it:
a person with no grant, or one who may only add, cannot read it; one granted Read can.
"""
from __future__ import annotations

import os

import pytest

from mantle.attenuation import Mask
from mantle.core.service import Core, NotFound
from mantle.core.store import GrantRow, Store

COLLECTION = "application/vnd.agience.collection+json"


@pytest.fixture
def core(tmp_path):
    secret = os.urandom(32)
    made = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    yield made
    made.store.close()


def test_only_read_on_the_collection_reads_the_channel_s_record(core):
    ann = core.session("ann")
    group = ann.create(content_type=COLLECTION, context={"title": "Trail group"})["id"]
    record = ann.create(content_type="text/plain", context={"title": "Radio channel LongFast"},
                        parent=group)["id"]
    ann.append(record, "2026-12-16T20:00:00+00:00 !a1b2: water at the north trail")

    with pytest.raises(NotFound):
        core.session("bob").read(record)
    core.store.put_grant(GrantRow("g-cy", "cy", group, Mask.of(("add",)).code, "active"))
    with pytest.raises(NotFound):
        core.session("cy").read(record)
    core.store.put_grant(GrantRow("g-di", "di", group, Mask.of(("read",)).code, "active"))
    assert "north trail" in core.session("di").read(record)["content"]
