"""A key the oracle holds goes once its TTL passes, whoever's key is remembered next, and neither the
key cache nor the verifier's memo grows past its bound.

The oracle holds unwrapped master and collection keys for at most `cache_ttl_s`. An expired entry
was dropped only when its own principal was asked again, so a key for a collection nobody reopens
stayed in memory for good, and the verifier's memo was a dict that only `invalidate` emptied.
"""
from __future__ import annotations

from mantle.search.mantle.oracle import LightConeGrantVerifier, OracleService


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_an_expired_key_is_gone_after_the_next_remember_of_another_key():
    clock = _Clock()
    oracle = OracleService(None, cache_ttl_s=30, clock=clock)
    oracle._remember("collection-a", b"a" * 32)
    clock.now += 31
    oracle._remember("collection-b", b"b" * 32)
    assert "collection-a" not in oracle._cache
    assert oracle._cached("collection-b") == b"b" * 32


def test_a_key_still_in_its_ttl_stays():
    clock = _Clock()
    oracle = OracleService(None, cache_ttl_s=30, clock=clock)
    oracle._remember("collection-a", b"a" * 32)
    clock.now += 10
    oracle._remember("collection-b", b"b" * 32)
    assert oracle._cached("collection-a") == b"a" * 32


def test_the_key_cache_never_holds_more_than_its_bound():
    clock = _Clock()
    oracle = OracleService(None, cache_ttl_s=30, clock=clock, cache_max=3)
    for n in range(10):
        oracle._remember(f"collection-{n}", bytes([n]) * 32)
        assert len(oracle._cache) <= 3
    assert list(oracle._cache) == ["collection-7", "collection-8", "collection-9"]


def test_a_key_remembered_again_counts_as_newest():
    clock = _Clock()
    oracle = OracleService(None, cache_ttl_s=30, clock=clock, cache_max=2)
    oracle._remember("a", b"a" * 32)
    oracle._remember("b", b"b" * 32)
    oracle._remember("a", b"a" * 32)
    oracle._remember("c", b"c" * 32)
    assert list(oracle._cache) == ["a", "c"]


def test_the_verifier_memo_drops_the_expired_and_never_exceeds_its_bound():
    clock = _Clock()
    verifier = LightConeGrantVerifier(None, ttl_s=30, clock=clock, cache_max=4)
    verifier._memo(("old", "user", "read"), clock.now + 5, frozenset(), clock.now)
    clock.now += 6
    verifier._memo(("new", "user", "read"), clock.now + 30, frozenset(), clock.now)
    assert ("old", "user", "read") not in verifier._cache
    for n in range(20):
        verifier._memo((f"p{n}", "user", "read"), clock.now + 30, frozenset(), clock.now)
        assert len(verifier._cache) <= 4
