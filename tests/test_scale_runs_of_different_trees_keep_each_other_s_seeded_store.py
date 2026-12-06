"""Scale runs of different trees share the seeded-store cache, each under its own digest; a run
prunes only stores nobody has used for a day, so a concurrent run's store is never taken (B-5147).

2026-12-04: two dev_check runs of different Mantle trees on the CI node each selected tests/scale; each
run's keep() unlinked every other store, so the other's timing step failed on a missing file."""
from __future__ import annotations

import os
import time

from .scale import seeding


def test_a_store_in_use_by_another_run_is_kept_and_a_stale_one_goes(tmp_path):
    now = time.time()
    mine, theirs, stale, half = (tmp_path / n for n in ("mine.db", "theirs.db", "stale.db", "x.part"))
    for f in (mine, theirs, stale, half):
        f.write_bytes(b"store")
    old = now - seeding.STALE_SECONDS - 60
    for f in (mine, stale, half):
        os.utime(f, (old, old))
    os.utime(theirs, (now - 60, now - 60))     # another tree's run seeded it a minute ago
    gone = seeding.prune(tmp_path, mine, now=now)
    assert sorted(p.name for p in gone) == ["stale.db", "x.part"]
    assert mine.exists() and theirs.exists()


def test_using_a_store_marks_it_fresh(tmp_path, monkeypatch):
    store = tmp_path / "abc.db"
    store.write_bytes(b"store")
    old = time.time() - seeding.STALE_SECONDS - 60
    os.utime(store, (old, old))
    monkeypatch.setattr(seeding, "kept", lambda: store)
    assert seeding.use() == store
    assert seeding.prune(tmp_path, tmp_path / "other.db") == []
    assert store.exists()
