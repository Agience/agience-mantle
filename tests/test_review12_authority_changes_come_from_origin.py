"""Review 12, decision 1 and L13: Mantle applies the authority changes a person makes at Origin from
Origin's feed, verified.

* A grant, an invite, a deny or a claim is written in Mantle, and the authority co-signs it
  (B-4991). A grant key and its members are minted at Origin's own page: with the ledger
  installed, Mantle's key routes answer 409 naming it.
* Mantle applies every entry made in a person's Origin session (`origin_session`, the kind
  Origin writes for it; review 17) from the feed:
  grants (denies and invites included) and containment edges, with their masks.
* Before applying anything, Mantle checks each entry: its hash recomputed from its body, its
  co-signature by the kid's key from the authority manifest's Origin anchor (never the feed's own
  key list), and the chain from the last entry it applied. An entry that fails stops the pass.
"""
from __future__ import annotations

import base64
import hashlib
import json

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from jose import jwk

from mantle.db import lattice_api as la
from mantle.db import reach_journal
from mantle.services import authority_ledger

GENESIS = "0" * 64
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _jwk(key, kid):
    pub = key.public_key().public_bytes(serialization.Encoding.PEM,
                                        serialization.PublicFormat.SubjectPublicKeyInfo)
    j = jwk.construct(pub, "RS256").to_dict()
    j = {a: (b.decode() if isinstance(b, bytes) else b) for a, b in j.items()}
    j.update({"kid": kid, "use": "sig"})
    return j


@pytest.fixture(autouse=True)
def manifest(tmp_path, monkeypatch):
    (tmp_path / "authority.manifest.json").write_text(json.dumps(
        {"issuer": "https://origin.test", "artifact_id": "m",
         "trust_anchors": {"origin": {"jwks": {"keys": [_jwk(KEY, "origin-1")]}}}}))
    monkeypatch.setenv("KEYS_DIR", str(tmp_path))


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _entry(seq, prev, body, *, kind_of="origin_session", actor="alice", key=KEY, kid="origin-1",
           tamper=False):
    env = {"v": 2, "seq": seq, "prev": prev, "body": body, "actor": actor,
           "credential_kind": kind_of, "credential_ref": "session:alice", "bootstrap": False,
           "compensates": None, "kid": kid, "claimed_from": None}
    digest = hashlib.sha256(_canonical(env).encode()).hexdigest()
    sig = base64.urlsafe_b64encode(key.sign(digest.encode("ascii"), padding.PKCS1v15(),
                                            hashes.SHA256())).rstrip(b"=").decode()
    b = dict(body)
    if tamper:
        b["actions"] = ["read", "admin"]
    return {"seq": seq, "kind": body["kind"], "body": b, "actor": actor,
            "credential_kind": kind_of, "credential_ref": "session:alice", "bootstrap": False,
            "compensates": None, "claimed_from": None, "submitted_by": None, "prev_hash": prev,
            "entry_hash": digest, "signature": sig, "kid": kid}


def _grant_body(gid="g-1", actions=("read",), effect="allow"):
    return {"kind": "grant", "grant_id": gid, "grantee_id": "bob", "grantee_type": "user",
            "resource_id": "C1", "actions": list(actions), "effect": effect, "state": "active",
            "expires_at": None, "target": None, "max_claims": None}


class Feed:
    def __init__(self, entries):
        self.entries = entries

    def ledger_feed(self, after):
        return {"entries": [e for e in self.entries if e["seq"] > after],
                "keys": {"origin-1": "forged"}}


@pytest.fixture
def db(tmp_path):
    return la.LatticeDatabase(str(tmp_path / "f.db"), origin="f")


def _grant(db, gid="g-1"):
    return la.get_grant_by_id(db, gid)


def test_a_session_grant_from_the_feed_is_applied(db):
    e1 = _entry(1, GENESIS, _grant_body())
    assert authority_ledger.apply_remote(db, Feed([e1])) == 1
    g = _grant(db)
    assert g is not None and g.grantee_id == "bob" and g.can_read and not g.can_admin


def test_a_grant_from_the_feed_holds_at_once_not_after_the_memo_s_ttl(db, monkeypatch):
    """2026-11-13, 71/test: an invitee who accepted could not open the workspace until a later
    sign-in, because the light-cone memo still held the decision from before the grant."""
    from mantle.search.mantle import wiring
    dropped = []
    monkeypatch.setattr(wiring, "invalidate_grant_cache", lambda *a: dropped.append(a))
    assert authority_ledger.apply_remote(db, Feed([_entry(1, GENESIS, _grant_body())])) == 1
    assert dropped, "the memo was not dropped after a grant was applied"
    dropped.clear()
    assert authority_ledger.apply_remote(db, Feed([_entry(1, GENESIS, _grant_body())])) == 0
    assert not dropped, "a pass that applied nothing drops nothing"


def test_a_grant_from_the_feed_is_announced_on_its_item_after_the_memo_is_dropped(db, monkeypatch):
    """An invitee's list learns of an accepted share when Mantle applies it, not at its next load:
    the event names the item alone, and is sent once the memo no longer refuses it."""
    from mantle.events import event_bus
    from mantle.search.mantle import wiring
    order = []
    monkeypatch.setattr(wiring, "invalidate_grant_cache", lambda *a: order.append("memo"))
    monkeypatch.setattr(event_bus, "publish_event_sync", order.append)
    e1 = _entry(1, GENESIS, _grant_body("g-1"))
    e2 = _entry(2, e1["entry_hash"], _grant_body("g-2", actions=("read", "update")))
    assert authority_ledger.apply_remote(db, Feed([e1, e2])) == 2
    assert order[0] == "memo"
    events = order[1:]
    assert len(events) == 1, "one announcement per item"
    ev = events[0]
    assert ev.name == authority_ledger.ACCESS_CHANGED and ev.artifact_id == "C1"
    assert ev.payload == {"artifact_id": "C1"} and ev.container_id is None
    order.clear()
    assert authority_ledger.apply_remote(db, Feed([e1, e2])) == 0
    assert order == [], "a pass that applied nothing announces nothing"


def test_a_session_deny_and_an_edge_with_its_mask_are_applied(db):
    e1 = _entry(1, GENESIS, _grant_body("g-d", effect="deny"))
    e2 = _entry(2, e1["entry_hash"], {"kind": "edge.add", "src": "C1", "dst": "A1",
                                      "origin": False, "propagate": ["read"]})
    assert authority_ledger.apply_remote(db, Feed([e1, e2])) == 2
    assert _grant(db, "g-d").effect == "deny"
    assert la.get_edge(db, "C1", "A1")


def test_an_entry_whose_body_does_not_match_its_hash_is_refused(db):
    e1 = _entry(1, GENESIS, _grant_body(), tamper=True)
    assert authority_ledger.apply_remote(db, Feed([e1])) == 0
    assert _grant(db) is None


def test_an_entry_signed_by_a_key_the_manifest_does_not_anchor_is_refused(db):
    e1 = _entry(1, GENESIS, _grant_body(), key=OTHER)
    assert authority_ledger.apply_remote(db, Feed([e1])) == 0
    assert _grant(db) is None


def test_a_broken_chain_stops_the_pass_before_the_break(db):
    e1 = _entry(1, GENESIS, _grant_body("g-1"))
    e2 = _entry(2, "f" * 64, _grant_body("g-2"))
    assert authority_ledger.apply_remote(db, Feed([e1, e2])) == 1
    assert _grant(db, "g-1") is not None and _grant(db, "g-2") is None
    # The next pass resumes at entry 2 and still refuses it.
    assert authority_ledger.apply_remote(db, Feed([e1, e2])) == 0


def test_mantle_s_own_entries_are_verified_and_passed_over(db):
    e1 = _entry(1, GENESIS, _grant_body("g-own"), kind_of="access")
    e2 = _entry(2, e1["entry_hash"], _grant_body("g-2"))
    assert authority_ledger.apply_remote(db, Feed([e1, e2])) == 1
    assert _grant(db, "g-own") is None and _grant(db, "g-2") is not None


def test_a_key_route_names_origin_s_page_while_the_ledger_is_installed():
    from fastapi import HTTPException

    from mantle.routers import grants_router

    reach_journal.install(lambda *a, **k: None)
    try:
        with pytest.raises(HTTPException) as refused:
            grants_router.keys_are_minted_at_origin()
        assert refused.value.status_code == 409 and "Origin" in refused.value.detail
    finally:
        reach_journal.uninstall()
    grants_router.keys_are_minted_at_origin()     # no ledger: Mantle alone


def _rules_of(method, path):
    from mantle.routers import grants_router

    def calls(dep):
        yield dep.call
        for d in dep.dependencies:
            yield from calls(d)

    route = next(r for r in grants_router.router.routes
                 if r.path == path and method in r.methods)
    return set(calls(route.dependant))


@pytest.mark.parametrize("method,path", [
    ("POST", "/grants/keys"), ("DELETE", "/grants/keys/{key_id}"),
    ("POST", "/grants/keys/{key_id}/members"),
    ("DELETE", "/grants/keys/{key_id}/members/{member_id}"),
])
def test_every_key_route_carries_origin_s_key_rule(method, path):
    from mantle.routers import grants_router

    assert grants_router.keys_are_minted_at_origin in _rules_of(method, path)


@pytest.mark.parametrize("method,path", [
    ("POST", "/grants"), ("POST", "/grants/claim"), ("DELETE", "/grants/{grant_id}"),
    ("POST", "/grants/{grant_id}/accept"),
])
def test_a_grant_is_written_here_with_an_authority_named(method, path):
    """B-4991: grants are written and decided in Mantle; the authority co-signs each under the
    ledger's mode (tests/test_grants_are_managed_through_mcp.py)."""
    from mantle.routers import grants_router

    assert grants_router.keys_are_minted_at_origin not in _rules_of(method, path)


def test_mantle_s_entry_hash_is_origin_s():
    origin_ledger = pytest.importorskip("origin.services.authority_ledger")
    e = _entry(7, "a" * 64, _grant_body("g-p"))
    assert authority_ledger.entry_hash(e) == origin_ledger.entry_hash(
        seq=7, prev_hash="a" * 64, body=e["body"], actor=e["actor"],
        credential_kind=e["credential_kind"], credential_ref=e["credential_ref"],
        bootstrap=False, compensates=None, kid=e["kid"], claimed_from=None)


def _key_body(state="active"):
    return {"kind": "key", "grant_id": "k-1", "token_hash": hashlib.sha256(b"agk_t").hexdigest(),
            "hint": "_t", "name": "reader", "expires_at": "2099-01-01T00:00:00+00:00",
            "state": state}


def test_a_key_minted_at_origin_s_page_authenticates_here_with_what_its_members_carry(db):
    """John, 2026-11-14: a key is minted at Origin's own page; this node applies it, and the token
    resolves to the key's own principal with its members' actions, never to the person."""
    from mantle.services import grant_key_service
    member = {**_grant_body("m-1", actions=("read",)), "grantee_id": "k-1",
              "grantee_type": "grant"}
    own = {**_grant_body("g-alice", actions=("read", "admin")), "grantee_id": "alice"}
    e0 = _entry(1, GENESIS, own)
    e1 = _entry(2, e0["entry_hash"], _key_body(), kind_of="origin_page")
    e2 = _entry(3, e1["entry_hash"], member, kind_of="origin_page")
    assert authority_ledger.apply_remote(db, Feed([e0, e1, e2])) == 3
    root = grant_key_service.authenticate(db, "agk_t")
    assert root is not None and root.id == "k-1" and root.granted_by == "alice"
    held = grant_key_service.resolve(db, root)
    assert [(g.resource_id, g.can_read, g.can_update) for g in held] == [("C1", True, False)]
    e3 = _entry(4, e2["entry_hash"], _key_body("revoked"), kind_of="origin_page")
    assert authority_ledger.apply_remote(db, Feed([e0, e1, e2, e3])) == 1
    assert grant_key_service.authenticate(db, "agk_t") is None


def test_the_operator_revokes_a_key_this_node_holds_and_nothing_else(db):
    e1 = _entry(1, GENESIS, _key_body("revoked"), kind_of="operator")
    assert authority_ledger.apply_remote(db, Feed([e1])) == 0      # unknown here: nothing to do


def test_the_operator_s_restored_creation_edge_is_applied(db):
    """2026-11-14: a removal took a member's creation edge while another container held it; the
    operator restores it at Origin, and this node puts it back as it was."""
    la.add_artifact_to_collection(db, "C", "X", origin=False, propagate=[])
    e1 = _entry(1, GENESIS, {"kind": "edge.add", "src": "A", "dst": "X", "origin": True,
                             "propagate": None}, kind_of="operator")
    assert authority_ledger.apply_remote(db, Feed([e1])) == 1
    assert la.get_origin_parent(db, "X")[0] == "A"
    assert la.get_edge(db, "C", "X")["origin"] is False


def test_the_operator_s_conducted_link_is_applied_in_its_place(db):
    """2026-11-15: the operator conducts an existing link stored with the empty mask; this node
    restates the mask and keeps the link's place and kind."""
    la.add_artifact_to_collection(db, "C", "X", origin=False, propagate=[])
    la.add_artifact_to_collection(db, "C", "Y", origin=False, propagate=[])
    before = la.get_edge(db, "C", "X")["order_key"]
    e1 = _entry(1, GENESIS, {"kind": "edge.add", "src": "C", "dst": "X", "origin": False,
                             "propagate": None}, kind_of="operator")
    assert authority_ledger.apply_remote(db, Feed([e1])) == 1
    e = la.get_edge(db, "C", "X")
    assert e["origin"] is False and e["propagate"] is None
    assert before and e["order_key"] == before, "the link keeps its place"
    assert la.get_edge(db, "C", "Y")["propagate"] == [], "the other link is untouched"


def test_the_operator_s_link_entry_for_a_missing_link_makes_nothing(db):
    e1 = _entry(1, GENESIS, {"kind": "edge.add", "src": "C", "dst": "X", "origin": False,
                             "propagate": None}, kind_of="operator")
    assert authority_ledger.apply_remote(db, Feed([e1])) == 0
    assert not la.get_edge(db, "C", "X")


def test_a_key_member_s_name_is_applied_with_it_and_held_as_the_key_s_role(db):
    """A key member named at the mint gives the key that role on its resource: the grant applied
    here carries the name, so the queue reads it as one of the key's roles; its revocation keeps it."""
    from types import SimpleNamespace

    from mantle.services import grant_key_service, work_queue
    member = {**_grant_body("m-1", actions=("read", "update")), "grantee_id": "k-1",
              "grantee_type": "grant", "name": "role-triage"}
    own = {**_grant_body("g-alice", actions=("read", "update", "admin")), "grantee_id": "alice"}
    e0 = _entry(1, GENESIS, own)
    e1 = _entry(2, e0["entry_hash"], _key_body(), kind_of="origin_page")
    e2 = _entry(3, e1["entry_hash"], member, kind_of="origin_page")
    assert authority_ledger.apply_remote(db, Feed([e0, e1, e2])) == 3
    held = grant_key_service.resolve(db, grant_key_service.authenticate(db, "agk_t"))
    assert [g.name for g in held] == ["role-triage"]
    auth = SimpleNamespace(principal_type="grant_key", grants=held)
    assert work_queue.roles_held(db, auth, "C1") == {"role-triage"}
    e3 = _entry(4, e2["entry_hash"], {**member, "state": "revoked"}, kind_of="origin_page")
    assert authority_ledger.apply_remote(db, Feed([e0, e1, e2, e3])) == 1
    assert la.get_grant_by_id(db, "m-1").name == "role-triage"
