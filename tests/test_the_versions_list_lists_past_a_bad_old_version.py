"""The versions list opens each version's title only, so a version whose body will not decrypt is
still listed, with its title, and the rest of the line with it.

The list reads the line's parents in one lineage read rather than one read per parent, and runs
the access checks over one prefetched read memo.
"""
from __future__ import annotations

import base64
import json

import pytest

from mantle.routers import artifacts_router as artifacts

from .test_earlier_versions_are_read_as_their_grants_allow import (  # noqa: F401 — `db` is a fixture
    USER, _note_with_three_versions, _versions, db)


def _corrupt_body(db, version_id: str) -> None:
    """Overwrite the stored ciphertext of one version with bytes that will not decrypt."""
    row = db.artifacts.get_artifact(version_id)
    assert row.get("content_encrypted"), "the fixture stores the body inline and encrypted"
    row["content"] = base64.b64encode(b"not a ciphertext at all, just bytes").decode("ascii")
    with db.artifacts.db.write() as cur:
        cur.execute("UPDATE vertex SET doc = ? WHERE id = ?", (json.dumps(row), version_id))


async def test_a_corrupt_old_body_still_lists_every_version_with_its_title(db, monkeypatch):
    _, aid = await _note_with_three_versions(db)
    oldest = (await _versions(db, USER, aid))[2]["id"]
    _corrupt_body(db, oldest)
    with pytest.raises(Exception):
        artifacts._opened(db.artifacts.get_artifact(oldest))   # the strict read fails on it

    one_by_one, lineage_reads = [], []
    real_get, real_lineage = db.artifacts.get_artifact, db.artifacts.versions_of_many
    monkeypatch.setattr(db.artifacts, "get_artifact",
                        lambda i, *a, **k: (one_by_one.append(str(i)), real_get(i, *a, **k))[1])
    monkeypatch.setattr(db.artifacts, "versions_of_many",
                        lambda r, *a, **k: (lineage_reads.append(list(r)),
                                            real_lineage(r, *a, **k))[1])

    items = await _versions(db, USER, aid)

    assert [i["title"] for i in items] == ["Three", "Two", "One"]
    assert items[2]["id"] == oldest
    assert items[0]["current"] and not any(i["current"] for i in items[1:])
    assert len(lineage_reads) == 1, "the parents come from one lineage read"
    older = {i["id"] for i in items[1:]}
    assert not older & set(one_by_one), "no earlier version is read on its own"
