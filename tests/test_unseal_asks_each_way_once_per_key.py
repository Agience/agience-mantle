"""`seal_titles --unseal` asks the key service about each way of acting once per key, not once per
row: a way refused a key is not asked again for that key's other rows, and every row no way may open
is counted `denied` and left sealed as stored.

2026-11-29, on the release candidate: rows no actor could open were each tried as every holder and
the platform, one grant walk per try, and the pass ran past its 30-minute limit.

Runs on a real store with real content encryption.
"""
from __future__ import annotations

import contextlib
import json
import logging
from collections import Counter

from mantle.db import doc_boundary
from mantle.system import seal_titles

from .test_unseal_tries_a_key_that_will_not_unwrap_once import _shelf_of_notes, db  # noqa: F401


async def test_a_refused_way_is_asked_once_per_key(db, monkeypatch):  # noqa: F811
    _, ids = await _shelf_of_notes(db, 6)
    before = {i: db.artifacts.get_artifact(i)["context"] for i in ids}
    keys = {seal_titles._row_key(db.artifacts.get_artifact(i)) for i in ids}
    assert "" not in keys and len(keys) < len(ids), keys

    acting = []
    asked = Counter()

    def ways(holders):
        for holder in holders:
            for kind in ("user", "service"):
                yield (holder, kind), (lambda w=(holder, kind): contextlib.nullcontext(acting.append(w)))
        yield ("", "platform"), (lambda: contextlib.nullcontext(acting.append(("", "platform"))))

    def refuses(raw):
        asked[(acting[-1], seal_titles._row_key(raw))] += 1
        return "actor"
    monkeypatch.setattr(seal_titles, "_ways", ways)
    monkeypatch.setattr(seal_titles, "_opens", refuses)

    counts = seal_titles.unseal_stored_titles(db)

    assert asked and set(asked.values()) == {1}, asked
    assert counts["denied"] >= len(ids) and counts["unsealed"] == 0, counts
    assert {i: db.artifacts.get_artifact(i)["context"] for i in ids} == before, \
        "left sealed as stored, never emptied"


async def test_rows_still_open_and_the_pass_logs_its_progress(db, monkeypatch, caplog):  # noqa: F811
    _, ids = await _shelf_of_notes(db, 3)
    monkeypatch.setattr(seal_titles, "PROGRESS_S", 0.0)
    with caplog.at_level(logging.INFO, logger=seal_titles.logger.name):
        counts = seal_titles.unseal_stored_titles(db)
    assert counts["unsealed"] >= len(ids) and counts["denied"] == 0, counts
    assert any(" rows, " in r.getMessage() for r in caplog.records), "no progress line"
    for i in ids:
        ctx = json.loads(db.artifacts.get_artifact(i)["context"])
        assert doc_boundary.SEALED not in ctx and ctx["title"].startswith("Note ")
