"""Inside one request the oracle reads a requester's grants once (B-1053).

A page of encrypted artifacts asks the oracle for a key twice per artifact. With the memo TTL at
0 every ask re-read every grant the user holds. `one_read()` holds them for the request; the next
request reads afresh, and `invalidate` drops what an open scope holds.
"""
from __future__ import annotations

from mantle.entities.grant import Grant
from mantle.search.mantle.oracle import LightConeGrantVerifier, one_read


class _Resolver:
    def __init__(self, grants):
        self.grants = list(grants)
        self.calls = 0

    def _grants_for(self, requester_id, requester_type):
        self.calls += 1
        return list(self.grants)


def _grant(rid, effect="allow"):
    return Grant(id="g-" + rid, resource_id=rid, grantee_type="user", grantee_id="u-1",
                 granted_by="admin", can_read=True, effect=effect, state="active")


def _split(v):
    """`(allow, deny)` for read from the verifier's grants for this request (`_grants`)."""
    from mantle.entities.grant import mask_of
    held = v._grants("u-1", "user")
    return (frozenset(g.resource_id for g in held if mask_of(g).allows("read")),
            frozenset(g.resource_id for g in held if mask_of(g).is_deny))


def _verifier(grants):
    r = _Resolver(grants)
    return LightConeGrantVerifier(object(), resolver=r, ttl_s=0), r


def test_one_request_reads_the_grants_once():
    v, r = _verifier([_grant("c-1"), _grant("c-2", "deny")])
    with one_read():
        for _ in range(50):
            allow, deny = _split(v)
            v._grants("u-1", "user")
    assert r.calls == 1
    assert allow == {"c-1"} and deny == {"c-2"}


def test_without_a_scope_each_ask_reads_afresh():
    v, r = _verifier([_grant("c-1")])
    _split(v)
    _split(v)
    assert r.calls == 2


def test_a_revoked_grant_is_gone_on_the_next_request():
    v, r = _verifier([_grant("c-1")])
    with one_read():
        assert _split(v)[0] == {"c-1"}
    r.grants = []
    with one_read():
        assert _split(v)[0] == frozenset()


def test_invalidate_drops_what_an_open_scope_holds():
    v, r = _verifier([_grant("c-1")])
    with one_read():
        _split(v)
        r.grants = []
        v.invalidate("u-1")
        assert _split(v)[0] == frozenset()
    assert r.calls == 2


def test_a_nested_scope_shares_the_outer_one():
    v, r = _verifier([_grant("c-1")])
    with one_read():
        v._grants("u-1", "user")
        with one_read():
            v._grants("u-1", "user")
        v._grants("u-1", "user")
    assert r.calls == 1


def test_a_listed_page_opens_its_bodies_in_one_scope(monkeypatch):
    """B-4411: `_decrypt_page` opened each member outside any scope, so each body's key ask
    re-read the caller's grants, and a page by the Board account held the lane for minutes."""
    from mantle.routers import artifacts_router
    from mantle.search.mantle import oracle

    seen = []
    monkeypatch.setattr(artifacts_router.store, "decrypt_listed",
                        lambda row: seen.append(oracle._ONE_READ.get()))
    artifacts_router._decrypt_page([{"id": str(i)} for i in range(5)])
    assert len(seen) == 5 and seen[0] is not None and all(s is seen[0] for s in seen)
    assert oracle._ONE_READ.get() is None
