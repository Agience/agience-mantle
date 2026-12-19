"""A clean stop of the server folds the store's write-ahead log back and resets it
(`main.checkpoint_wal_on_shutdown`, the lifespan's last step), with no warning."""
from __future__ import annotations

import logging
import os

from mantle import main
from mantle.db import backend
from mantle.db import lattice_api as la


def test_a_clean_stop_checkpoints_the_wal_with_no_warning(tmp_path, monkeypatch, caplog):
    store = la.open_database(str(tmp_path / "mantle.db"), origin="node")
    monkeypatch.setattr(backend, "store_handle", lambda: store)
    store.artifacts.put_artifact({"id": "a1", "content_type": "text/plain", "state": "live",
                                  "created_by": "alice", "content": "x" * 50_000})
    wal = store.artifacts.db.path + "-wal"
    assert os.path.getsize(wal) > 0, "the write left frames in the log"

    api = logging.getLogger("agience.api")
    api.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="agience.api"):
            main.checkpoint_wal_on_shutdown()
    finally:
        api.removeHandler(caplog.handler)

    said = [r.getMessage() for r in caplog.records if "WAL checkpoint on shutdown" in r.getMessage()]
    assert said and all("skipped" not in m and "busy" not in m for m in said), said
    assert os.path.getsize(wal) == 0
    store.close()
