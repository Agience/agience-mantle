"""A backup leaves no copy of the store behind: not when the snapshot fails, and not when the
download ends, fails or is dropped (`services.backup.snapshot`, `stream_once`)."""
from __future__ import annotations

import asyncio
import os
import sqlite3

import pytest

from mantle.services import backup


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "live.db"
    c = sqlite3.connect(str(path))
    with c:
        c.execute("CREATE TABLE t (v TEXT)")
        c.executemany("INSERT INTO t VALUES (?)", [("x" * 1000,)] * 200)
    c.close()
    return path


def _copies(store):
    return sorted(p.name for p in store.parent.glob(".backup-*"))


def test_a_snapshot_that_fails_after_the_copy_removes_it(store, monkeypatch):
    def broken(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(backup, "key_checks", broken)
    with pytest.raises(OSError, match="disk full"):
        backup.snapshot(store)
    assert _copies(store) == []


def test_a_snapshot_whose_copy_fails_leaves_nothing(store, tmp_path):
    with pytest.raises(sqlite3.Error):
        backup.snapshot(tmp_path / "missing.db")
    assert sorted(p.name for p in tmp_path.glob(".backup-*")) == []


def _read(stream, chunks=None):
    async def go():
        got = []
        try:
            async for data in stream:
                got.append(data)
                if chunks is not None and len(got) >= chunks:
                    break
        finally:
            await stream.aclose()
        return b"".join(got)

    return asyncio.run(go())


def test_a_full_download_removes_the_copy_and_carries_the_store(store):
    copy = backup.snapshot(store, keys_dirs=())
    size = copy.stat().st_size
    assert len(_read(backup.stream_once(copy, chunk=4096))) == size
    assert _copies(store) == []


def test_a_dropped_download_removes_the_copy(store):
    copy = backup.snapshot(store, keys_dirs=())
    _read(backup.stream_once(copy, chunk=4096), chunks=1)
    assert _copies(store) == []


@pytest.mark.skipif(os.name == "nt", reason="an open file's name cannot be removed on Windows")
def test_a_download_that_never_starts_leaves_no_copy(store):
    copy = backup.snapshot(store, keys_dirs=())
    stream = backup.stream_once(copy)
    assert _copies(store) == []
    del stream
