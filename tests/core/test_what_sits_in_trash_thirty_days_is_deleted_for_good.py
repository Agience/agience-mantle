"""What a person puts in Trash on the core lists when it is deleted for good, and is deleted, as
that person, once it has been there 30 days; what went in later stays."""
from __future__ import annotations

import os
import time

import pytest

from mantle.core.service import TRASH_DAYS, Core, NotFound
from mantle.core.store import Store

DAY = 86400


@pytest.fixture
def core(tmp_path):
    secret = os.urandom(32)
    c = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    yield c
    c.store.close()


def test_trash_names_the_day_each_item_goes_and_the_purge_keeps_to_it(core):
    ann = core.session("ann")
    old = ann.create(content_type="text/markdown", context={"title": "Old"})["id"]
    note = ann.create(content_type="text/markdown", context={"title": "N"}, parent=old)["id"]
    new = ann.create(content_type="text/markdown", context={"title": "New"})["id"]
    ann.trash(old)
    core.store.connect().execute("UPDATE nodes SET archived_at = archived_at - ? WHERE id = ?",
                                 ((TRASH_DAYS + 1) * DAY, old))
    ann.trash(new)
    listed = {i["id"]: i["purge_after"] for i in ann.trashed()}
    soon = time.strftime("%Y-%m-%d", time.gmtime(time.time() + TRASH_DAYS * DAY))
    assert listed[new].startswith(soon) and listed[old] < listed[new]

    assert core.purge_expired() == {"deleted": 1, "refused": 0, "observations": 0}
    with pytest.raises(NotFound):
        ann.read(old)
    with pytest.raises(NotFound):
        ann.read(note)                            # made inside it, so erased with it
    assert [i["id"] for i in ann.trashed()] == [new]
    assert core.purge_expired() == {"deleted": 0, "refused": 0, "observations": 0}
