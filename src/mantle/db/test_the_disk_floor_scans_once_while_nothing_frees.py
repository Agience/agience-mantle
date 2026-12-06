"""Keeping the content cache above its disk floor does bounded work per write.

Below the floor with nothing provably durable, a pass over the cache frees nothing, and the
next pass would read the same 10,000 objects for the same answer. One pass backs the floor off:
100 writes and reads that re-cache cost one directory scan. A promotion, which makes an object
evictable, ends the backoff, and the next write evicts it. The drain's `evict_for_space` is the
same routine, so it backs off too.
"""
from __future__ import annotations

import collections
import hashlib
import os

import pytest

from mantle.db import content_cache as cc
from mantle.db.content_cache import FileContentCache
from mantle.db.content_tier import TieredContentStore

KEY = b"k" * 32
OBJECTS = 10_000


class Remote:
    """A remote tier that holds what is promoted, and counts the questions asked of it."""

    def __init__(self):
        self.objects = {}
        self.asked = 0

    def put(self, key, data, content_type="application/octet-stream"):
        self.objects[key] = data

    def get(self, key):
        if key not in self.objects:
            raise KeyError(key)
        return self.objects[key]

    def exists(self, key):
        self.asked += 1
        return key in self.objects

    def delete(self, key):
        self.objects.pop(key, None)


def _ref(plain: bytes) -> str:
    return "cas/" + hashlib.sha256(plain).hexdigest()


@pytest.fixture()
def below_floor(tmp_path, monkeypatch):
    """A tiered store over a cache of 10,000 objects not yet promoted, on a volume below its
    floor."""
    from cryptography.fernet import Fernet
    cipher = Fernet(Fernet.generate_key())
    cache = FileContentCache(str(tmp_path / "cas"), key=KEY)
    for n in range(OBJECTS):
        # Objects by name only: the floor reads names and access times, never bodies.
        name = hashlib.sha256(b"%d" % n).hexdigest()
        d = os.path.join(cache.root, name[:2], name[2:4])
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, name), "wb").close()
    remote = Remote()
    tier = TieredContentStore(cache, remote, decrypt=cipher.decrypt, encrypt=cipher.encrypt)

    Usage = collections.namedtuple("Usage", "total used free")
    monkeypatch.setattr(cc.shutil, "disk_usage", lambda p: Usage(10 ** 12, 10 ** 12, 0))
    monkeypatch.setenv("MANTLE_CACHE_MIN_FREE_GB", "1")
    return tier, remote


def test_a_hundred_writes_below_the_floor_scan_once(below_floor):
    tier, remote = below_floor
    for n in range(100):
        plain = b"write %d" % n
        tier.put(_ref(plain), plain, collection="c1")
    assert tier.cache.stats["scans"] == 1
    assert tier.cache.stats["evicted"] == 0
    assert remote.asked <= OBJECTS + 100          # one pass's questions, and the writes' own


def test_reads_that_re_cache_do_not_scan_again(below_floor):
    tier, remote = below_floor
    plain = b"held only in the remote"
    ref = _ref(plain)
    remote.objects[ref] = tier._encrypt(plain)
    for _ in range(100):
        os.unlink(tier.cache.path_of(ref)) if ref in tier.cache else None
        assert tier.get(ref, collection="c1") == plain
    assert tier.cache.stats["scans"] == 1


def test_a_promotion_ends_the_backoff_and_the_next_write_evicts(below_floor):
    tier, remote = below_floor
    first = b"first"
    tier.put(_ref(first), first, collection="c1")
    assert tier.cache.stats["scans"] == 1 and tier.cache.stats["evicted"] == 0

    tier.promote_one(_ref(first), collection="c1")
    second = b"second"
    tier.put(_ref(second), second, collection="c1")
    assert tier.cache.stats["scans"] == 2
    assert _ref(first) not in tier.cache          # durable, so evicted
    assert _ref(second) in tier.cache             # the only copy stays


def test_the_drain_uses_the_same_routine_and_backs_off(below_floor):
    tier, _remote = below_floor
    first = tier.evict_for_space(min_free_bytes=2 ** 40)
    again = tier.evict_for_space(min_free_bytes=2 ** 40)
    assert first["evicted"] == 0 and tier.cache.stats["scans"] == 1
    assert "backing off" in again["reason"]
