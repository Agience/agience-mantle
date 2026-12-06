"""A blob written to a local store is on disk before its name points at it.

Every local writer (the content cache, the SSE file stores, the shard store and the directory
content mirror) publishes through one helper, which fsyncs the bytes before the rename and the
directory after it. A power cut after a put then leaves the whole blob or none of it.
"""
import hashlib
import os

import pytest

from mantle import atomic_file
from mantle.db.content_cache import FileContentCache
from mantle.db.s3_content import DirContentStore
from mantle.search.mantle.sse import file_stores
from mantle.shard.store import ShardStore


@pytest.fixture
def calls(monkeypatch):
    """Record each fsync (file or directory) and each rename, in order."""
    seen = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        seen.append(("fsync", "dir" if os.path.isdir(_fd_path(fd)) else "file"))
        return real_fsync(fd)

    def replace(src, dst):
        seen.append(("replace", os.path.basename(os.fspath(dst))))
        return real_replace(src, dst)

    fds = {}
    real_open = os.open

    def tracked_open(path, flags, *a, **kw):
        fd = real_open(path, flags, *a, **kw)
        fds[fd] = os.fspath(path)
        return fd

    def _fd_path(fd):
        return fds.get(fd, "")

    monkeypatch.setattr(atomic_file.os, "fsync", fsync)
    monkeypatch.setattr(atomic_file.os, "replace", replace)
    monkeypatch.setattr(atomic_file.os, "open", tracked_open)
    return seen


def _assert_durable(seen, name):
    i = seen.index(("replace", name))
    assert ("fsync", "file") in seen[:i], "the blob must be fsync'd before it is renamed: %r" % seen
    if os.name != "nt":   # Windows cannot open a directory to fsync it
        assert ("fsync", "dir") in seen[i + 1:], "the directory must be fsync'd after: %r" % seen


def test_the_helper_fsyncs_the_blob_before_the_rename_and_the_directory_after(tmp_path, calls):
    target = tmp_path / "a" / "blob"
    atomic_file.write_atomic(target, b"payload")
    assert target.read_bytes() == b"payload"
    _assert_durable(calls, "blob")
    assert os.listdir(target.parent) == ["blob"]


def test_a_failed_write_leaves_no_temp_file(tmp_path, monkeypatch):
    def boom(src, dst):
        raise OSError("disk gone")
    monkeypatch.setattr(atomic_file.os, "replace", boom)
    with pytest.raises(OSError):
        atomic_file.write_atomic(tmp_path / "blob", b"payload")
    assert os.listdir(tmp_path) == []


def test_a_content_cache_put_is_durable(tmp_path, calls):
    plain = b"the only copy on a pilot shard"
    ref = "cas/" + hashlib.sha256(plain).hexdigest()
    cache = FileContentCache(str(tmp_path), key=b"k" * 32)
    assert cache.put(ref, plain, collection="c1")
    _assert_durable(calls, os.path.basename(cache.path_of(ref)))
    assert cache.get(ref, collection="c1") == plain


def test_an_sse_file_store_write_is_durable(tmp_path, calls):
    file_stores._atomic_write(str(tmp_path / "x" / "rec"), b"cell")
    _assert_durable(calls, "rec")


def test_a_shard_store_write_is_durable(tmp_path, calls):
    store = ShardStore(tmp_path)
    store.put_artifact({"id": "cw1", "type": "crosswalk"})
    _assert_durable(calls, "cw1.json")


def test_a_directory_mirror_write_is_durable(tmp_path, calls):
    store = DirContentStore(tmp_path)
    store.put("cas/abc", b"ciphertext")
    _assert_durable(calls, "abc")
    assert store.get("cas/abc") == b"ciphertext"
    assert os.listdir(tmp_path / "cas") == ["abc"]
