"""A principal's master key opens only where the principal is (architecture §61).

The store holds each key wrapped under the principal's own secrets. It serves the key while one of
their holders (a session, an agent's delegation) is open, refuses it once none is, and never mints
over a key it cannot open. Nothing it holds at rest opens without a secret the server never keeps.
"""
from __future__ import annotations

import json
import os

import pytest

from mantle.search.mantle import principal_custody as pc

ANN, BOB = "u-ann", "u-bob"


class _Artifacts:
    def __init__(self):
        self.docs = {}

    def get_artifact(self, i):
        return self.docs.get(i)

    def put_artifact(self, d):
        self.docs[d["id"]] = dict(d)

    def delete_artifact(self, i):
        return self.docs.pop(i, None) is not None

    def list_artifacts(self, *, content_type=None):
        return [d for d in self.docs.values() if d.get("content_type") == content_type]


class _Db:
    def __init__(self):
        self.artifacts = _Artifacts()


@pytest.fixture
def bound():
    """The test presents tokens, and each request is served only the holder it comes from."""


@pytest.fixture(autouse=True)
def _any_open_holder_serves(request, monkeypatch):
    """Tests about wraps, migration and reach act as whichever holder is open; those that request
    `bound` present tokens and are held to the request's own holder."""
    if "bound" not in request.fixturenames:
        monkeypatch.setattr(pc.PrincipalHeldMasterKeyStore, "_held",
                            lambda self, principal_id: self._live(principal_id))


@pytest.fixture
def world():
    db, now = _Db(), [1000.0]
    return db, now, pc.PrincipalHeldMasterKeyStore(lambda: db, clock=lambda: now[0])


def _passcode():
    return os.urandom(32)


def test_a_key_is_minted_only_while_its_principal_is_here_and_served_while_they_stay(world):
    db, now, store = world
    with pytest.raises(pc.KeyClosed):
        store.put(ANN, os.urandom(32))
    s = _passcode()
    assert store.open_for(ANN, "session-1", s, expires=2000) is False     # no key yet
    assert store.get(ANN) is None                                         # absent: the oracle mints
    key = os.urandom(32)
    store.put(ANN, key)
    assert store.get(ANN) == key
    store.close("session-1")
    with pytest.raises(pc.KeyClosed):
        store.get(ANN)


def test_the_store_holds_nothing_that_opens_without_the_secret(world):
    db, now, store = world
    s, key = _passcode(), os.urandom(32)
    store.open_for(ANN, "s", s, expires=2000)
    store.put(ANN, key)
    at_rest = json.dumps(db.artifacts.docs)
    assert key.hex() not in at_rest and pc._b64(key) not in at_rest and pc._b64(s) not in at_rest
    with pytest.raises(pc.SecretRefused):
        store.open_for(ANN, "thief", _passcode(), expires=2000)
    with pytest.raises(pc.SecretRefused):
        store.open_for(ANN, "short", b"x" * 8, expires=2000)


def test_a_wrap_moved_to_another_principal_opens_nothing(world):
    db, now, store = world
    s = _passcode()
    store.open_for(ANN, "s", s, expires=2000)
    store.put(ANN, os.urandom(32))
    db.artifacts.put_artifact(dict(db.artifacts.docs["master-key:" + ANN], id="master-key:" + BOB))
    with pytest.raises(pc.SecretRefused):
        store.open_for(BOB, "s", s, expires=2000)


def test_a_holder_closes_when_its_time_ends_and_another_holder_keeps_it_open(world):
    db, now, store = world
    s, key = _passcode(), os.urandom(32)
    store.open_for(ANN, "session", s, expires=1500)
    store.put(ANN, key)
    assert store.open_for(ANN, "agent-delegation", s, expires=3000) is True
    now[0] = 2000
    assert store.get(ANN) == key, "the delegation keeps it open"
    now[0] = 3001
    with pytest.raises(pc.KeyClosed):
        store.get(ANN)


def test_a_recovery_secret_opens_the_same_key(world):
    db, now, store = world
    device, recovery, key = _passcode(), _passcode(), os.urandom(32)
    store.open_for(ANN, "s", device, expires=2000)
    store.put(ANN, key)
    store.add_wrap(ANN, "s", recovery)
    store.close("s")
    assert store.open_for(ANN, "new-device", recovery, expires=2000) is True
    assert store.get(ANN) == key


def test_a_key_under_the_nodes_custody_moves_to_the_principals_at_enrolment(world):
    db, now, store = world
    db.artifacts.put_artifact({"id": "master-key:" + ANN, "content_type": "application/vnd.agience.master-key+json",
                               "token": "wrapped-by-the-node"})
    with pytest.raises(pc.MasterKeyUnavailable):
        store.get(ANN)                                    # never read as absent, never minted over
    s, key = _passcode(), os.urandom(32)
    store.enrol(ANN, key, s)
    assert db.artifacts.docs["master-key:" + ANN]["token"], "kept until an open confirms the secret"
    assert store.open_for(ANN, "s", s, expires=2000) is True and store.get(ANN) == key
    assert "token" not in db.artifacts.docs["master-key:" + ANN]


def test_a_key_is_never_minted_over_one_that_exists(world):
    db, now, store = world
    s = _passcode()
    store.open_for(ANN, "s", s, expires=2000)
    store.put(ANN, os.urandom(32))
    with pytest.raises(pc.MasterKeyUnavailable):
        store.put(ANN, os.urandom(32))


async def test_the_routes_open_and_close_only_the_signed_in_persons_own_key_for_their_sign_in(
        world, monkeypatch, bound):
    import base64
    from fastapi import HTTPException
    from mantle.routers import custody_router as cr
    from mantle.services.dependencies import AuthContext
    db, now, store = world
    monkeypatch.setattr(pc, "_store", store)
    monkeypatch.setattr(pc.time, "time", lambda: now[0])
    ann = AuthContext(principal_id=ANN, principal_type="user", user_id=ANN)
    s = base64.b64encode(_passcode()).decode()
    with _from(_token(sid="laptop", jti="t1")):
        assert (await cr.open_key(cr.OpenRequest(secret=s), auth=ann)) == {"existed": False, "secrets": 0}
        store.put(ANN, os.urandom(32))
        assert store.get(ANN)
    with _from(_token(sid="laptop", jti="t2")):
        await cr.close_key(auth=ann)
        with pytest.raises(pc.KeyClosed):
            store.get(ANN)
        with pytest.raises(HTTPException) as e:
            await cr.open_key(cr.OpenRequest(secret=base64.b64encode(_passcode()).decode()), auth=ann)
        assert e.value.status_code == 409, "a secret that is not theirs opens nothing"
        assert e.value.detail["error"] == "secret_refused", "the app tells it from no custody here"
    with _from(None), pytest.raises(HTTPException) as e:
        await cr.open_key(cr.OpenRequest(secret=s), auth=ann)
    assert e.value.status_code == 403, "a request from no sign-in has nothing to open it for"
    key_auth = AuthContext(principal_id="k-1", principal_type="grant_key", user_id=None)
    with pytest.raises(HTTPException) as e:
        await cr.open_key(cr.OpenRequest(secret=s), auth=key_auth)
    assert e.value.status_code == 403


def _node_world():
    from mantle.search.mantle.oracle import LatticeMasterKeyStore

    class _Kek:
        def wrap(self, raw):
            return pc._b64(raw[::-1])

        def unwrap(self, token):
            return pc._unb64(token)[::-1]

    db, now = _Db(), [1000.0]
    node = LatticeMasterKeyStore(_Kek(), lambda: db)
    key = os.urandom(32)
    node.put(ANN, key)
    return db, node, key, pc.PrincipalHeldMasterKeyStore(lambda: db, clock=lambda: now[0], node=node)


def test_a_key_under_the_nodes_custody_moves_once_a_separate_open_confirms_the_secret():
    db, node, key, store = _node_world()
    s = _passcode()
    assert store.open_for(ANN, "first-sign-in", s, expires=2000) is True
    assert store.get(ANN) == key, "the same key, so everything sealed under it still opens"
    assert node.get(ANN) == key, "the node's copy stays until the secret comes back"
    assert store.open_for(ANN, "first-sign-in", s, expires=2000) is True
    assert node.get(ANN) == key, "the same holder reopening confirms nothing"
    store.close("first-sign-in")
    assert store.open_for(ANN, "next-sign-in", s, expires=2000) is True
    assert node.get(ANN) is None and "token" not in db.artifacts.docs["master-key:" + ANN]
    store.close("next-sign-in")
    with pytest.raises(pc.KeyClosed):
        store.get(ANN)
    assert store.open_for(ANN, "again", s, expires=2000) is True and store.get(ANN) == key


def test_a_first_secret_that_never_comes_back_leaves_the_key_with_the_node():
    db, node, key, store = _node_world()
    store.open_for(ANN, "wrongly-derived", _passcode(), expires=2000)
    store.close("wrongly-derived")
    assert node.get(ANN) == key, "the key is not lost"
    s = _passcode()
    assert store.open_for(ANN, "derived-right", s, expires=2000) is True and store.get(ANN) == key
    store.close("derived-right")
    assert store.open_for(ANN, "derived-right-again", s, expires=2000) is True
    assert node.get(ANN) is None


async def test_an_operator_reads_how_many_principals_are_still_on_the_nodes_custody(monkeypatch):
    from fastapi import HTTPException
    from mantle.routers import custody_router as cr
    from mantle.services.dependencies import AuthContext
    db, node, key, store = _node_world()
    node.put(BOB, os.urandom(32))
    node.put("ck:c-1", os.urandom(32))                    # a collection's key is no principal
    assert store.still_with_node() == {"node": 2, "moving": 0}
    s = _passcode()
    store.open_for(ANN, "first", s, expires=2000)
    assert store.still_with_node() == {"node": 1, "moving": 1}, "the node's copy is not yet confirmed"
    store.close("first")
    store.open_for(ANN, "second", s, expires=2000)
    assert store.still_with_node() == {"node": 1, "moving": 0}
    monkeypatch.setattr(pc, "_store", store)
    admin = AuthContext(principal_id="op", principal_type="user", user_id="op")
    monkeypatch.setattr(cr, "require_platform_admin", lambda auth, db: auth.user_id)
    answer = await cr.still_with_node(auth=admin, store_db=db)
    assert answer == {"node": 1, "moving": 0} and BOB not in json.dumps(answer)

    def refuse(auth, db):
        raise HTTPException(403, "Platform admin access required")
    monkeypatch.setattr(cr, "require_platform_admin", refuse)
    with pytest.raises(HTTPException) as e:
        await cr.still_with_node(auth=admin, store_db=db)
    assert e.value.status_code == 403


# -- collection keys: wrapped to each principal they reach ------------------------------------------

CK = "ck:c-shared"


def _open_with_key(store, principal, holder="s"):
    store.open_for(principal, holder, s := _passcode(), expires=2000)
    store.put(principal, os.urandom(32))
    return s


def test_a_collection_key_is_wrapped_to_a_reader_whose_key_is_closed_and_opens_through_theirs(world):
    db, now, store = world
    _open_with_key(store, ANN, "ann")
    s_bob = _open_with_key(store, BOB, "bob")
    store.close("bob")
    ck = os.urandom(32)
    assert store.wrap_to(CK, ck, [ANN, BOB]) == [ANN, BOB]       # Bob's key is closed: sealed anyway
    assert ck.hex() not in json.dumps(db.artifacts.docs) and pc._b64(ck) not in json.dumps(
        db.artifacts.docs)
    store.close("ann")
    with pytest.raises(pc.KeyClosed):                            # nobody it reaches is here
        store.get(CK)
    store.open_for(BOB, "bob-again", s_bob, expires=2000)
    assert store.get(CK) == ck                                   # Bob opens it with his own key


def test_a_collection_key_is_never_wrapped_to_no_one_nor_to_a_principal_with_no_custody_key(world):
    db, now, store = world
    with pytest.raises(pc.KeyClosed):
        store.wrap_to(CK, os.urandom(32), [ANN])                 # Ann has no custody key yet
    _open_with_key(store, ANN)
    assert store.wrap_to(CK, os.urandom(32), [ANN, "u-never-signed-in"]) == [ANN]
    with pytest.raises(pc.MasterKeyUnavailable):
        store.put(CK, os.urandom(32))                            # only ever wrapped to principals


def test_a_wrap_moved_to_another_principal_of_a_collection_key_opens_nothing(world):
    db, now, store = world
    _open_with_key(store, ANN, "ann")
    _open_with_key(store, BOB, "bob")
    store.wrap_to(CK, os.urandom(32), [ANN])
    doc = db.artifacts.docs["master-key:" + CK]
    doc["to"] = {BOB: doc["to"][ANN]}
    store.close("ann")
    from cryptography.exceptions import InvalidTag
    with pytest.raises(InvalidTag):
        store.get(CK)


def test_a_collection_key_still_under_the_nodes_custody_is_served_from_the_node(world):
    db, now, _ = world

    class _Node:
        def get(self, key_id):
            return b"n" * 32 if key_id == CK else None

    store = pc.PrincipalHeldMasterKeyStore(lambda: db, clock=lambda: now[0], node=_Node())
    db.artifacts.put_artifact({"id": "master-key:" + CK,
                               "content_type": "application/vnd.agience.master-key+json"})
    assert store.get(CK) == b"n" * 32


def test_a_collections_first_write_mints_its_key_wrapped_to_who_writes_it(world, monkeypatch):
    """Under principal custody the oracle mints a collection key and wraps it to the minting
    principal; once they leave, nothing on the node opens it."""
    from mantle.search.mantle import oracle as o
    db, now, store = world

    class _Yes:
        def authorized(self, **_k):
            return True

    oracle = o.OracleService(store, grant_verifier=_Yes(), cache_ttl_s=0)
    monkeypatch.setattr(o.OracleService, "_check_drop_key", lambda *a, **k: None)
    _open_with_key(store, ANN, "ann")
    write = o.KeyRequest(requester_id=ANN, purpose=o.KeyPurpose.GRANT, action="create",
                         may_create=True)
    from mantle.services.acting_principal import acting_as
    with acting_as(ANN, principal_type="user"):
        key = oracle.get_or_create_collection_key(ANN, "c-new", write)
        assert list(db.artifacts.docs["master-key:ck:c-new"]["to"]) == [ANN]
        read = o.KeyRequest(requester_id=ANN, purpose=o.KeyPurpose.GRANT)
        assert oracle.get_or_create_collection_key(ANN, "c-new", read) == key
        store.close("ann")
        with pytest.raises(pc.KeyClosed):
            oracle.get_or_create_collection_key(ANN, "c-new", read)


def _oracle(store, monkeypatch):
    from mantle.search.mantle import oracle as o

    class _Yes:
        def authorized(self, **_k):
            return True

    monkeypatch.setattr(o.OracleService, "_check_drop_key", lambda *a, **k: None)
    return o, o.OracleService(store, grant_verifier=_Yes(), cache_ttl_s=0)


def test_a_reader_the_grant_check_admits_gets_their_own_wrap_and_opens_it_alone(world, monkeypatch):
    from mantle.services.acting_principal import acting_as
    db, now, store = world
    o, oracle = _oracle(store, monkeypatch)
    _open_with_key(store, ANN, "ann")
    s_bob = _open_with_key(store, BOB, "bob")
    with acting_as(ANN, principal_type="user"):
        key = oracle.get_or_create_collection_key(ANN, "c-1", o.KeyRequest(
            requester_id=ANN, purpose=o.KeyPurpose.GRANT, action="create", may_create=True))
    with acting_as(BOB, principal_type="user"):
        read = o.KeyRequest(requester_id=BOB, purpose=o.KeyPurpose.GRANT)
        assert oracle.get_or_create_collection_key(ANN, "c-1", read) == key
        assert sorted(db.artifacts.docs["master-key:ck:c-1"]["to"]) == [ANN, BOB]
        store.close("ann")
        store.close("bob")
        store.open_for(BOB, "bob-2", s_bob, expires=2000)
        assert oracle.get_or_create_collection_key(ANN, "c-1", read) == key    # Ann is gone


def test_a_collection_key_under_the_nodes_custody_moves_to_its_owner_and_reader(world, monkeypatch):
    from mantle.services.acting_principal import acting_as
    db, now, _ = world
    ck = b"n" * 32

    class _Node:
        def get(self, key_id):
            return ck if key_id == "ck:c-old" else None

    store = pc.PrincipalHeldMasterKeyStore(lambda: db, clock=lambda: now[0], node=_Node())
    db.artifacts.put_artifact({"id": "master-key:ck:c-old",
                               "content_type": "application/vnd.agience.master-key+json"})
    o, oracle = _oracle(store, monkeypatch)
    read = o.KeyRequest(requester_id=BOB, purpose=o.KeyPurpose.GRANT)
    with acting_as(BOB, principal_type="user"):
        assert oracle.get_or_create_collection_key(ANN, "c-old", read) == ck   # nobody can take it
        assert db.artifacts.docs["master-key:ck:c-old"]["content_type"] != pc.COLLECTION_CONTENT_TYPE
        _open_with_key(store, ANN, "ann")
        _open_with_key(store, BOB, "bob")
        assert oracle.get_or_create_collection_key(ANN, "c-old", read) == ck
    assert sorted(db.artifacts.docs["master-key:ck:c-old"]["to"]) == [ANN, BOB]


def test_a_wrap_is_removed_for_whom_the_key_no_longer_reaches_but_never_the_last(world):
    db, now, store = world
    _open_with_key(store, ANN, "ann")
    _open_with_key(store, BOB, "bob")
    store.wrap_to(CK, os.urandom(32), [ANN, BOB])
    store.unwrap_from(CK, [BOB])
    assert list(db.artifacts.docs["master-key:" + CK]["to"]) == [ANN]
    store.unwrap_from(CK, [ANN])
    assert list(db.artifacts.docs["master-key:" + CK]["to"]) == [ANN]


def test_a_principal_the_grant_check_no_longer_admits_loses_their_wrap_at_the_next_open(world, monkeypatch):
    from mantle.search.mantle import oracle as o
    from mantle.services.acting_principal import acting_as
    db, now, store = world
    admitted = {ANN, BOB}

    class _Reach:
        def authorized(self, *, requester_id, **_k):
            return requester_id in admitted

    monkeypatch.setattr(o.OracleService, "_check_drop_key", lambda *a, **k: None)
    oracle = o.OracleService(store, grant_verifier=_Reach(), cache_ttl_s=0)
    _open_with_key(store, ANN, "ann")
    _open_with_key(store, BOB, "bob")
    with acting_as(ANN, principal_type="user"):
        oracle.get_or_create_collection_key(ANN, "c-2", o.KeyRequest(
            requester_id=ANN, purpose=o.KeyPurpose.GRANT, action="create", may_create=True))
    read_bob = o.KeyRequest(requester_id=BOB, purpose=o.KeyPurpose.GRANT)
    with acting_as(BOB, principal_type="user"):
        oracle.get_or_create_collection_key(ANN, "c-2", read_bob)
    assert store.wrapped_to("ck:c-2") == [ANN, BOB]
    admitted.discard(BOB)                                         # Bob's grant ends
    with acting_as(ANN, principal_type="user"):
        oracle.get_or_create_collection_key(ANN, "c-2", o.KeyRequest(
            requester_id=ANN, purpose=o.KeyPurpose.GRANT))
    assert store.wrapped_to("ck:c-2") == [ANN]


# -- an agent's Key: opens only while its token is presented ---------------------------------------

AGENT, TOKEN = "agent-1", "agk_key-1.s3cr3t-s3cr3t-s3cr3t-s3cr3t"


def test_a_key_opens_a_collection_in_its_reach_with_only_its_token_presented(world, monkeypatch):
    from mantle.search.mantle import oracle as o
    from mantle.services import content_crypto
    from mantle.services.acting_principal import acting_as
    db, now, store = world
    o_, oracle = _oracle(store, monkeypatch)
    monkeypatch.setattr(content_crypto, "_within_reach", lambda a, reach: a in reach)
    _open_with_key(store, ANN, "ann")
    with acting_as(ANN, principal_type="user"):
        key = oracle.get_or_create_collection_key(ANN, "c-in", o.KeyRequest(
            requester_id=ANN, purpose=o.KeyPurpose.GRANT, action="create", may_create=True))
        oracle.get_or_create_collection_key(ANN, "c-out", o.KeyRequest(
            requester_id=ANN, purpose=o.KeyPurpose.GRANT, action="create", may_create=True))
    kp = store.open_token("key-1", TOKEN, person=ANN, actor=AGENT, reach=["c-in"], expires=2000)
    assert TOKEN not in json.dumps(db.artifacts.docs)
    read = o.KeyRequest(requester_id=ANN, purpose=o.KeyPurpose.GRANT)
    with acting_as(ANN, principal_type="user", actor=AGENT):        # the agent, Ann present
        oracle.get_or_create_collection_key(ANN, "c-in", read)
        oracle.get_or_create_collection_key(ANN, "c-out", read)
    assert store.wrapped_to("ck:c-in") == sorted([ANN, kp])
    assert store.wrapped_to("ck:c-out") == [ANN]                    # nothing wider than its reach
    store.close("ann")
    with acting_as(ANN, principal_type="user", actor=AGENT):        # the agent alone
        assert oracle.get_or_create_collection_key(ANN, "c-in", read) == key
        with pytest.raises(pc.KeyClosed):
            oracle.get_or_create_collection_key(ANN, "c-out", read)
    now[0] = 3000                                                   # the token is no longer here
    with acting_as(ANN, principal_type="user", actor=AGENT):
        with pytest.raises(pc.KeyClosed):
            oracle.get_or_create_collection_key(ANN, "c-in", read)


def test_another_token_does_not_open_a_keys_wraps(world):
    db, now, store = world
    _open_with_key(store, ANN, "ann")
    kp = store.open_token("key-1", TOKEN, person=ANN, actor=AGENT, reach=["c"], expires=2000)
    store.wrap_to(CK, os.urandom(32), [kp])
    store.close("ann")
    store._open.clear()
    store.open_token("key-1", TOKEN + "x", person=ANN, actor=AGENT, reach=["c"], expires=2000)
    from cryptography.exceptions import InvalidTag
    with pytest.raises(InvalidTag):
        store.get(CK)


# -- wraps added at once all stay ------------------------------------------------------------------


def test_two_first_opens_with_different_secrets_both_open_the_key_they_mint(world):
    db, now, store = world
    phone, laptop, key = _passcode(), _passcode(), os.urandom(32)
    store.open_for(ANN, "phone", phone, expires=2000)
    store.open_for(ANN, "laptop", laptop, expires=2000)
    store.put(ANN, key)
    store.close("phone")
    store.close("laptop")
    assert store.open_for(ANN, "p", phone, expires=2000) and store.get(ANN) == key
    assert store.open_for(ANN, "l", laptop, expires=2000) and store.get(ANN) == key


def test_two_enrolments_of_one_key_at_once_keep_both_wraps(world):
    db, now, store = world
    phone, laptop, key = _passcode(), _passcode(), os.urandom(32)
    store.enrol(ANN, key, phone)        # each saw the node's custody, so each enrols
    store.enrol(ANN, key, laptop)
    assert store.open_for(ANN, "p", phone, expires=2000) and store.get(ANN) == key
    assert store.open_for(ANN, "l", laptop, expires=2000) and store.get(ANN) == key


def test_a_wrap_added_while_another_is_being_added_keeps_both(world):
    import threading
    db, now, store = world
    first, phone, laptop, key = _passcode(), _passcode(), _passcode(), os.urandom(32)
    store.open_for(ANN, "s", first, expires=2000)
    store.put(ANN, key)
    read, other = db.artifacts.get_artifact, []

    def get_artifact(i):                # the laptop's add starts between the phone's read and write
        doc = read(i)
        if not other:
            other.append(threading.Thread(target=store.add_wrap, args=(ANN, "s", laptop)))
            other[0].start()
            other[0].join(0.2)
        return doc

    db.artifacts.get_artifact = get_artifact
    store.add_wrap(ANN, "s", phone)
    other[0].join()
    db.artifacts.get_artifact = read
    for s in (first, phone, laptop):
        assert store.open_for(ANN, "x", s, expires=2000) is True


# -- recovery: the principal's own second secret ---------------------------------------------------


async def test_an_open_key_takes_a_second_secret_that_opens_it_alone_once_the_first_is_gone(
        world, monkeypatch, bound):
    import base64
    from fastapi import HTTPException
    from mantle.routers import custody_router as cr
    from mantle.services.dependencies import AuthContext
    db, now, store = world
    monkeypatch.setattr(pc, "_store", store)
    monkeypatch.setattr(pc.time, "time", lambda: now[0])
    ann = AuthContext(principal_id=ANN, principal_type="user", user_id=ANN)
    passkey, recovery, key = _passcode(), _passcode(), os.urandom(32)
    b64 = lambda b: base64.b64encode(b).decode()                   # noqa: E731
    with _from(_token(sid="first")) as acting:
        store.open_for(ANN, acting.holder, passkey, expires=2000)
        store.put(ANN, key)
        store.close(acting.holder)
    with _from(_token(sid="laptop")):
        with pytest.raises(HTTPException) as e:                    # a secret that opens nothing
            await cr.open_key(cr.OpenRequest(secret=b64(_passcode()), add_secret=b64(recovery)),
                              auth=ann)
        assert e.value.status_code == 409
        assert await cr.open_key(cr.OpenRequest(secret=b64(passkey)), auth=ann) == {
            "existed": True, "secrets": 1}, "one secret alone opens it: the app asks for another"
        assert await cr.open_key(cr.OpenRequest(secret=b64(passkey), add_secret=b64(recovery)),
                                 auth=ann) == {"existed": True, "secrets": 2}
    doc = db.artifacts.docs["master-key:" + ANN]
    doc["wraps"] = [w for w in doc["wraps"] if pc.unwrap(ANN, w, passkey) is None]   # passkey lost
    later = pc.PrincipalHeldMasterKeyStore(lambda: db, clock=lambda: now[0])      # a new process
    with _from(_token(sid="new-device")) as acting:
        assert later.open_for(ANN, acting.holder, recovery, expires=2000) is True
        assert later.get(ANN) == key


# -- an open serves only the sign-in or delegation that opened it ----------------------------------


def _token(**claims):
    import base64
    from mantle.services.acting_principal import ForwardedCredential
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return ForwardedCredential("e30." + body + ".sig")


def _from(token, actor=None, principal=ANN):
    from mantle.services.acting_principal import acting_as
    return acting_as(principal, principal_type="user", actor=actor, credential=token)


def test_another_session_of_the_same_person_is_not_served_the_key_one_session_opened(
        world, monkeypatch, bound):
    from mantle.search.mantle import oracle as o
    db, now, store = world
    monkeypatch.setattr(o.OracleService, "_check_drop_key", lambda *a, **k: None)

    class _Yes:
        def authorized(self, **_k):
            return True

    oracle = o.OracleService(store, grant_verifier=_Yes(), cache_ttl_s=300)
    laptop, renewed = _token(sid="laptop", jti="t1"), _token(sid="laptop", jti="t2")
    phone = _token(sid="phone", jti="t3")
    write = o.KeyRequest(requester_id=ANN, purpose=o.KeyPurpose.GRANT, action="create",
                         may_create=True)
    read = o.KeyRequest(requester_id=ANN, purpose=o.KeyPurpose.GRANT)
    with _from(laptop) as acting:
        store.open_for(ANN, acting.holder, _passcode(), expires=2000)
        key = oracle.get_or_create_master_key(ANN, write)
        ck = oracle.get_or_create_collection_key(ANN, "c-1", write)
    with _from(renewed):                                   # the same sign-in, its token renewed
        assert oracle.get_or_create_master_key(ANN, read) == key
        assert oracle.get_or_create_collection_key(ANN, "c-1", read) == ck
    with _from(phone):                                     # another sign-in, nothing opened there
        with pytest.raises(pc.KeyClosed):
            oracle.get_or_create_master_key(ANN, read)
        with pytest.raises(pc.KeyClosed):
            oracle.get_or_create_collection_key(ANN, "c-1", read)
    with _from(None):                                      # no sign-in at all
        with pytest.raises(pc.KeyClosed):
            store.get(ANN)


def test_an_agents_delegation_opens_with_its_own_id_and_is_not_served_the_persons_open(
        world, bound):
    db, now, store = world
    person, delegation = _token(sid="laptop", jti="t1"), _token(jti="d-1")
    s, key = _passcode(), os.urandom(32)
    with _from(person) as acting:
        store.open_for(ANN, acting.holder, s, expires=2000)
        store.put(ANN, key)
    with _from(delegation, actor=AGENT) as acting:
        with pytest.raises(pc.KeyClosed):
            store.get(ANN)
        store.open_for(ANN, acting.holder, s, expires=2000)
        assert store.get(ANN) == key


# -- a person opens their key for a delegation they issued -----------------------------------------


@pytest.fixture
def signed_in(world, monkeypatch, bound):
    """Ann signed in on her laptop, her key open there until 2000; `open_for` opens it for a
    delegation through the route, as Ann on that sign-in."""
    from mantle.routers import custody_router as cr
    from mantle.services.dependencies import AuthContext
    db, now, store = world
    monkeypatch.setattr(pc, "_store", store)
    monkeypatch.setattr(pc.time, "time", lambda: now[0])
    key, laptop = os.urandom(32), _token(sid="laptop")
    with _from(laptop) as acting:
        store.open_for(ANN, acting.holder, _passcode(), expires=2000)
        store.put(ANN, key)
    ann = AuthContext(principal_id=ANN, principal_type="user", user_id=ANN)

    async def open_for(jti, for_s=3600):
        with _from(laptop):
            return await cr.open_for_delegation(cr.DelegationRequest(jti=jti, for_s=for_s),
                                                auth=ann)
    return store, now, key, laptop, open_for


async def test_a_delegation_is_served_the_key_once_its_person_opens_it_for_it(signed_in):
    store, now, key, laptop, open_for = signed_in
    with _from(_token(jti="d-1"), actor=AGENT):
        with pytest.raises(pc.KeyClosed):
            store.get(ANN)
    assert await open_for("d-1") == {"opened": True}
    with _from(_token(jti="d-1"), actor=AGENT):
        assert store.get(ANN) == key
    with _from(_token(jti="d-2"), actor=AGENT):              # another delegation: not opened for
        with pytest.raises(pc.KeyClosed):
            store.get(ANN)


async def test_a_delegation_is_served_no_longer_than_its_persons_own_open(signed_in):
    store, now, key, laptop, open_for = signed_in
    await open_for("d-1", for_s=12 * 3600)
    now[0] = 1999
    with _from(_token(jti="d-1"), actor=AGENT):
        assert store.get(ANN) == key
    now[0] = 2001                                           # Ann's own open has ended
    with _from(_token(jti="d-1"), actor=AGENT):
        with pytest.raises(pc.KeyClosed):
            store.get(ANN)


async def test_closing_the_persons_sign_in_closes_the_delegations_opened_from_it(signed_in):
    store, now, key, laptop, open_for = signed_in
    await open_for("d-1")
    with _from(laptop) as acting:
        store.close(acting.holder)
    with _from(_token(jti="d-1"), actor=AGENT):
        with pytest.raises(pc.KeyClosed):
            store.get(ANN)


async def test_a_delegation_someone_else_issued_is_never_served_the_persons_key(signed_in):
    store, now, key, laptop, open_for = signed_in
    await open_for("bobs-delegation")                       # Ann names Bob's delegation
    with _from(_token(jti="bobs-delegation"), actor=AGENT, principal=BOB):
        with pytest.raises(pc.KeyClosed):
            store.get(ANN)
        assert store._open_key(ANN) is None, "nor does a collection key open through Ann's"


async def test_a_key_not_open_on_this_sign_in_opens_for_no_delegation(world, monkeypatch, bound):
    from fastapi import HTTPException
    from mantle.routers import custody_router as cr
    from mantle.services.dependencies import AuthContext
    db, now, store = world
    monkeypatch.setattr(pc, "_store", store)
    ann = AuthContext(principal_id=ANN, principal_type="user", user_id=ANN)
    with _from(_token(sid="laptop")):
        with pytest.raises(HTTPException) as e:
            await cr.open_for_delegation(cr.DelegationRequest(jti="d-1"), auth=ann)
    assert e.value.status_code == 409


# -- a grant's name and notes are sealed to the principals on it -----------------------------------


@pytest.fixture
def grants(world, monkeypatch, bound):
    """Ann grants Bob; both hold custody keys, and neither is open. `rows` stands in for the
    store, written and read through the grant boundary as the store does."""
    from mantle.db import lattice_api as la
    db, now, store = world
    monkeypatch.setattr(pc, "_store", store)
    tokens = {ANN: _token(sid="ann-laptop"), BOB: _token(sid="bob-phone")}
    secrets = {ANN: _passcode(), BOB: _passcode()}
    for who in (ANN, BOB):
        with _from(tokens[who], principal=who) as acting:
            store.open_for(who, acting.holder, secrets[who], expires=2000)
            store.put(who, os.urandom(32))
            store.close(acting.holder)
    rows = {}
    monkeypatch.setattr(la, "get_grant_by_id", lambda _db, gid: (
        la.from_lattice_doc(dict(rows[gid]), _grant_cls()) if gid in rows else None))
    write = lambda _db, g: rows.__setitem__(g.id, la.to_lattice_doc(g)) or g     # noqa: E731
    monkeypatch.setattr(la, "create_grant", write)
    monkeypatch.setattr(la, "update_grant", write)

    def read_as(who):
        with _from(tokens.get(who), principal=who or "u-node") as acting:
            if who:
                store.open_for(who, acting.holder, secrets[who], expires=2000)
            try:
                return la.get_grant_by_id(None, "g-1")
            finally:
                store.close(acting.holder or "")
    return rows, store, read_as


def _grant_cls():
    from mantle.entities.grant import Grant
    return Grant


def _ann_grants_bob(name="Bob's review", notes="until the audit closes"):
    g = _grant_cls()(resource_id="c-1", grantee_type="user", grantee_id=BOB, granted_by=ANN,
                     id="g-1", can_read=True)
    g.name, g.notes = name, notes
    return g


def test_a_grants_name_and_notes_do_not_open_with_the_nodes_keys_alone(grants):
    from mantle.db import lattice_api as la
    rows, store, read_as = grants
    la.create_grant(None, _ann_grants_bob())
    stored = json.dumps(rows["g-1"])
    assert "Bob's review" not in stored and "audit" not in stored
    from mantle.db import node_seal
    node_seal.unseal_fields(dict(rows["g-1"]))       # the node's key opens no name either
    g = read_as(None)
    assert g.name is None and g.notes is None and g.can_read and g.grantee_id == BOB


def test_a_grants_name_and_notes_open_for_its_grantor_and_its_grantee(grants):
    from mantle.db import lattice_api as la
    rows, store, read_as = grants
    la.create_grant(None, _ann_grants_bob())
    for who in (ANN, BOB):
        g = read_as(who)
        assert (g.name, g.notes) == ("Bob's review", "until the audit closes"), who


def test_a_grant_to_a_party_with_no_custody_key_is_sealed_under_the_node(grants):
    from mantle.db import lattice_api as la
    from mantle.db import node_seal
    rows, store, read_as = grants
    g = _ann_grants_bob()
    g.grantee_type, g.grantee_id = "group", "grp-1"
    la.create_grant(None, g)
    assert node_seal.SEALED in rows["g-1"]
    assert read_as(None).name == "Bob's review"


def test_a_ledger_reapply_keeps_a_name_it_cannot_open(grants):
    from mantle.db import lattice_api as la
    from mantle.services import authority_ledger
    rows, store, read_as = grants
    la.create_grant(None, _ann_grants_bob())
    body = {"kind": "grant", "resource_id": "c-1", "grantee_type": "user", "grantee_id": BOB,
            "grant_id": "g-1", "actions": ["read", "update"]}
    authority_ledger._apply_session(None, {"body": body, "actor": ANN})   # background: none open
    g = read_as(BOB)
    assert g.can_update and (g.name, g.notes) == ("Bob's review", "until the audit closes")


# -- key versions: a grant that ends starts the collection's next key --------------------------------

CAROL = "u-carol"


@pytest.fixture
def revoked(world, monkeypatch):
    """Ann's collection c-v, read by Bob and Carol, a body written under its first key; then Bob's
    grant ends and Ann's next open starts the next key. Yields what Bob held before."""
    from mantle.search.mantle import oracle as o
    from mantle.search.mantle import wiring
    from mantle.services import content_crypto as cc
    from mantle.services.acting_principal import acting_as
    db, now, store = world
    admitted = {ANN, BOB, CAROL}

    class _Reach:
        def authorized(self, *, requester_id, **_k):
            return requester_id in admitted

    oracle = o.OracleService(store, grant_verifier=_Reach(), cache_ttl_s=0)
    monkeypatch.setattr(wiring, "_build_oracle", lambda: oracle)
    for p in (ANN, BOB, CAROL):
        _open_with_key(store, p, p)
    from mantle.search.mantle.indexer import MantleIndexer
    from mantle.search.mantle.sse.indexer import SseIndexer
    from mantle.search.mantle.sse.posting import InMemoryPostingStore
    from mantle.search.mantle.stores import InMemoryCellStore
    postings, cells = InMemoryPostingStore(), InMemoryCellStore()
    write = o.KeyRequest(requester_id=ANN, purpose=o.KeyPurpose.GRANT, action="update")
    with acting_as(ANN, principal_type="user"):
        old = cc.encrypt_content(ANN, b"before", collection_id="c-v")
        SseIndexer(oracle, postings).index_artifact(ANN, "c-v", "a-old", {"content": "glacier"},
                                                    write)
        MantleIndexer(oracle, cells)._upsert_into_cell(
            ANN, "c-v", [{"artifact_id": "a-old", "chunk_id": "0"}], "k", write)
    for p in (BOB, CAROL):
        with acting_as(p, principal_type="user"):
            held = oracle.get_or_create_collection_key(
                ANN, "c-v", o.KeyRequest(requester_id=p, purpose=o.KeyPurpose.GRANT))
    admitted.discard(BOB)
    store.close(BOB)
    with acting_as(ANN, principal_type="user"):
        oracle.get_or_create_collection_key(ANN, "c-v", o.KeyRequest(
            requester_id=ANN, purpose=o.KeyPurpose.GRANT))
    return {"db": db, "store": store, "oracle": oracle, "old": old, "bob_key": held, "o": o,
            "postings": postings, "cells": cells, "write": write}


def _as(p, fn, *a, **k):
    from mantle.services.acting_principal import acting_as
    with acting_as(p, principal_type="user"):
        return fn(*a, **k)


def test_a_write_after_a_revoke_is_under_a_next_key_the_revoked_reader_never_held(revoked):
    from cryptography.exceptions import InvalidTag

    from mantle.services import content_crypto as cc
    new = _as(ANN, cc.encrypt_content, ANN, b"after", collection_id="c-v")
    assert new[:4] == b"MEC4"
    with pytest.raises(InvalidTag):
        cc.decrypt_content(ANN, new, collection_id="c-v",
                           collection_key_provider=lambda *_a: revoked["bob_key"])
    assert _as(ANN, cc.decrypt_content, ANN, new, collection_id="c-v") == b"after"
    assert _as(CAROL, cc.decrypt_content, ANN, new, collection_id="c-v") == b"after"
    doc = revoked["db"].artifacts.docs["master-key:ck:c-v"]
    assert BOB not in json.dumps(doc)                       # no wrap of Bob's on any version
    with pytest.raises(revoked["o"].GrantDenied):              # and the grant check refuses
        _as(BOB, cc.decrypt_content, ANN, new, collection_id="c-v")


def test_content_written_before_a_revoke_keeps_its_key_and_opens_for_who_still_reads(revoked):
    from mantle.services import content_crypto as cc
    assert revoked["old"][:4] == b"MEC3"
    assert _as(ANN, cc.decrypt_content, ANN, revoked["old"], collection_id="c-v") == b"before"
    assert _as(CAROL, cc.decrypt_content, ANN, revoked["old"], collection_id="c-v") == b"before"


def test_a_drop_after_a_revoke_is_sealed_to_the_next_key_alone(revoked):
    from mantle.services import content_crypto as cc
    oracle = revoked["oracle"]
    public = oracle._seal_row("c-v")["public"]
    assert public != pc._b64(cc.drop_public_key(revoked["bob_key"]))
    drop = cc.encrypt_drop(ANN, b"added", collection_id="c-v", artifact_id="a-1",
                           public_key=pc._unb64(public))
    with pytest.raises(Exception):
        cc._decrypt_drop(ANN, drop, "c-v", "a-1", revoked["bob_key"])
    with cc.content_key_artifact("a-1"):
        assert _as(CAROL, cc.decrypt_content, ANN, drop, collection_id="c-v") == b"added"


def test_a_store_with_one_key_version_writes_and_reads_content_as_before(monkeypatch):
    from mantle.services import content_crypto as cc
    from mantle.search.mantle import oracle as o
    from mantle.search.mantle import wiring

    class _Store:
        def __init__(self):
            self.keys = {}

        def get(self, k):
            return self.keys.get(k)

        def put(self, k, v):
            self.keys[k] = v

    class _Yes:
        def authorized(self, **_k):
            return True

    store = _Store()
    monkeypatch.setattr(o.OracleService, "_check_drop_key", lambda *a, **k: None)
    oracle = o.OracleService(store, grant_verifier=_Yes(), cache_ttl_s=0)
    monkeypatch.setattr(wiring, "_build_oracle", lambda: oracle)
    blob = _as(ANN, cc.encrypt_content, ANN, b"plain", collection_id="c-l")
    assert blob[:4] == b"MEC3" and list(store.keys) == ["ck:c-l"]
    assert cc.decrypt_content(ANN, blob, collection_id="c-l",
                              collection_key_provider=lambda *_a: store.keys["ck:c-l"]) == b"plain"
    assert _as(ANN, cc.decrypt_content, ANN, blob, collection_id="c-l") == b"plain"


def _found(provider, postings, word, request):
    from mantle.search.mantle.sse.indexer import _analyze_field
    from mantle.search.mantle.sse.narrowing import TokenNarrower
    return set(TokenNarrower(provider, postings).ids_for_stems(
        _analyze_field(word)[1], [(ANN, "c-v")], request))


def test_the_index_after_a_revoke_is_under_the_next_key_and_searched_across_both(revoked):
    from mantle.search.mantle import oracle as o
    from mantle.search.mantle.indexer import MantleIndexer
    from mantle.search.mantle.sse.indexer import SseIndexer
    oracle, postings, write = revoked["oracle"], revoked["postings"], revoked["write"]
    _as(ANN, SseIndexer(oracle, postings).index_artifact, ANN, "c-v", "a-new",
        {"content": "moraine"}, write)
    _as(ANN, MantleIndexer(oracle, revoked["cells"])._upsert_into_cell,
        ANN, "c-v", [{"artifact_id": "a-new", "chunk_id": "0"}], "k", write)
    read = o.KeyRequest(requester_id=CAROL, purpose=o.KeyPurpose.GRANT)
    assert _as(CAROL, _found, oracle, postings, "glacier", read) == {"a-old"}
    assert _as(CAROL, _found, oracle, postings, "moraine", read) == {"a-new"}
    chunks = _as(CAROL, MantleIndexer(oracle, revoked["cells"]).chunks_in_cell, ANN, "c-v", "k", read)
    assert sorted(c["artifact_id"] for c in chunks) == ["a-new", "a-old"]

    bob_key = revoked["bob_key"]

    class _Bob:                                    # what Bob derives from the key he kept
        def derive_sse_key(self, principal_id, request, collection_id=None):
            return o.HKDF(algorithm=o.hashes.SHA256(), length=32,
                          salt=o._HKDF_SALT_COLLECTION_SSE,
                          info=o._HKDF_SSE_INFO + b"\x00" + principal_id.encode()).derive(bob_key)

    assert _found(_Bob(), postings, "moraine", read) == set()
    from mantle.search.mantle import cell as cell_mod
    with pytest.raises(cell_mod.CellTampered):
        cell_mod.unpack_cell(revoked["cells"].get(ANN, "c-v", "k"),
                             oracle._derive(bob_key, o._owner_bound(ANN, "c-v"), "k"),
                             collection_id=cell_mod.cell_aad("c-v", "k"))


# -- a job: its own principal, opened with its own key on the node it runs on ---------------------


def _job_grant(state="active", grant_id="jg-1", reach=("c-in",)):
    return {"credential_kind": "origin_page", "actor": ANN,
            "body": {"kind": "job_grant", "grant_id": grant_id, "job": "lumen.timer.t-1",
                     "principal": ANN, "collections": [], "reach": list(reach),
                     "expires_at": "2999-01-01T00:00:00Z", "state": state}}


@pytest.fixture
def job(signed_in, monkeypatch, tmp_path):
    """Ann's job grant `jg-1` reaching c-in, as the ledger records it; c-in and c-out exist under
    Ann's key; `approve` is Ann approving the job on her laptop; `firing` acts as one of its
    delegations, minted under the grant."""
    from mantle.routers import custody_router as cr
    from mantle.search.mantle import device_seal as ds
    from mantle.services import authority_ledger, content_crypto
    from mantle.services.dependencies import AuthContext
    store, now, key, laptop, _ = signed_in
    db = store._db_factory()
    monkeypatch.setattr(content_crypto, "_within_reach", lambda a, reach: a in reach)
    monkeypatch.setattr(ds, "_seal", ds.DeviceSeal(tmp_path))
    o, oracle = _oracle(store, monkeypatch)
    write = o.KeyRequest(requester_id=ANN, purpose=o.KeyPurpose.GRANT, action="create",
                         may_create=True)
    with _from(laptop):
        keys = {c: oracle.get_or_create_collection_key(ANN, c, write) for c in ("c-in", "c-out")}
    assert authority_ledger._apply_one(db, _job_grant()) == 1
    ann = AuthContext(principal_id=ANN, principal_type="user", user_id=ANN)

    async def approve(approve_hosted=False, auth=ann):
        with _from(laptop):
            return await cr.approve_job(cr.JobRequest(job_grant="jg-1",
                                                      approve_hosted=approve_hosted), auth=auth)

    def read(collection):
        return oracle.get_or_create_collection_key(
            ANN, collection, o.KeyRequest(requester_id=ANN, purpose=o.KeyPurpose.GRANT))

    firing = _token(jti="f-1", job_grant="jg-1", job_reach=["c-in"])
    return store, db, laptop, keys, approve, read, firing


async def test_a_jobs_firing_opens_its_reach_with_its_own_key_once_approved_and_no_wider(job):
    store, db, laptop, keys, approve, read, firing = job
    with _from(firing):
        with pytest.raises(pc.KeyClosed):
            read("c-in")                                    # not before it is approved
    assert (await approve())["collections"] == ["c-in"]
    with _from(laptop) as acting:
        store.close(acting.holder)                          # Ann's key closed: the job alone
    with _from(firing):
        assert read("c-in") == keys["c-in"]
        with pytest.raises(pc.KeyClosed):
            read("c-out")                                   # nothing wider than its reach
    assert pc.JOB_PREFIX + "jg-1" not in store.wrapped_to("ck:c-out")
    sealed = db.artifacts.docs["master-key:" + pc.JOB_PREFIX + "jg-1"]
    assert "sealed" in sealed and "key" not in sealed


async def test_a_jobs_firing_is_never_served_the_persons_open(job, signed_in):
    store, db, laptop, keys, approve, read, firing = job
    await signed_in[4]("f-1")                               # Ann opens her key for its jti
    with _from(firing):
        with pytest.raises(pc.KeyClosed):
            store.get(ANN)
        with pytest.raises(pc.KeyClosed):
            read("c-in")


async def test_a_job_grant_that_ends_takes_the_jobs_key_and_wraps_and_the_next_version(job):
    from mantle.services import authority_ledger
    store, db, laptop, keys, approve, read, firing = job
    await approve()
    authority_ledger._apply_one(db, _job_grant(state="revoked"))
    with _from(firing):
        with pytest.raises(pc.KeyClosed):
            read("c-in")
    with _from(laptop):
        read("c-in")                                        # the next open follows reach
    assert store.wrapped_to("ck:c-in") == [ANN]
    assert store.version("ck:c-in") == 2


async def test_a_hosted_node_holds_a_jobs_key_only_with_the_persons_approval(job, monkeypatch):
    from fastapi import HTTPException
    from mantle.services.dependencies import AuthContext
    store, db, laptop, keys, approve, read, firing = job
    bob = AuthContext(principal_id=BOB, principal_type="user", user_id=BOB)
    with pytest.raises(HTTPException) as e:
        await approve(auth=bob)                             # not Bob's job grant
    assert e.value.status_code == 403
    monkeypatch.setenv("MANTLE_HOSTED_NODE", "true")
    with pytest.raises(HTTPException) as e:
        await approve()
    assert e.value.status_code == 403
    assert pc.JOB_PREFIX + "jg-1" not in store.wrapped_to("ck:c-in")
    assert (await approve(approve_hosted=True))["collections"] == ["c-in"]


async def test_a_node_without_principal_custody_answers_409_naming_no_refused_secret(monkeypatch):
    import base64
    from fastapi import HTTPException
    from mantle.routers import custody_router as cr
    from mantle.services.dependencies import AuthContext
    monkeypatch.setattr(pc, "store", lambda: None)
    ann = AuthContext(principal_id=ANN, principal_type="user", user_id=ANN)
    with pytest.raises(HTTPException) as e:
        await cr.open_key(cr.OpenRequest(secret=base64.b64encode(_passcode()).decode()), auth=ann)
    assert e.value.status_code == 409 and not isinstance(e.value.detail, dict)


# -- a grantee is wrapped the key; a person's first collection mints their key -----------------------


@pytest.fixture
def granted(world, monkeypatch, bound):
    """Ann and Bob each hold a custody key, closed; Ann's collection c-g, its key wrapped to Ann; a
    grant on c-g names Bob, and the grant check admits whom `admitted` holds."""
    from mantle.search.mantle import lightcone
    from mantle.search.mantle import oracle as o
    db, now, store = world
    admitted = {ANN, BOB}

    class _Reach:
        def authorized(self, *, requester_id, **_k):
            return requester_id in admitted

    monkeypatch.setattr(o.OracleService, "_check_drop_key", lambda *a, **k: None)
    monkeypatch.setattr(lightcone.LightConeResolver, "holders", lambda self, c, action: (
        [(BOB, "user")] if c == "c-g" and action == "read" else []))
    oracle = o.OracleService(store, grant_verifier=_Reach(), cache_ttl_s=0)
    tokens = {ANN: _token(sid="ann-laptop"), BOB: _token(sid="bob-phone")}
    secrets = {ANN: _passcode(), BOB: _passcode()}
    for who in (ANN, BOB):
        with _from(tokens[who], principal=who) as acting:
            store.open_for(who, acting.holder, secrets[who], expires=2000)
            store.put(who, os.urandom(32))
            if who == ANN:
                key = oracle.get_or_create_collection_key(ANN, "c-g", o.KeyRequest(
                    requester_id=ANN, purpose=o.KeyPurpose.GRANT, action="create",
                    may_create=True))
            store.close(acting.holder)
    assert store.wrapped_to("ck:c-g") == [ANN]

    def as_(who, fn):
        with _from(tokens[who], principal=who) as acting:
            store.open_for(who, acting.holder, secrets[who], expires=2000)
            try:
                return fn()
            finally:
                store.close(acting.holder)

    def read(who):
        return oracle.get_or_create_collection_key(
            ANN, "c-g", o.KeyRequest(requester_id=who, purpose=o.KeyPurpose.GRANT))
    return store, oracle, key, admitted, as_, read


def test_a_grantee_is_wrapped_the_key_at_its_holders_next_open_and_opens_it_alone(granted):
    store, oracle, key, admitted, as_, read = granted
    with pytest.raises(pc.KeyClosed):
        as_(BOB, lambda: read(BOB))                        # not wrapped to Bob yet
    assert as_(ANN, lambda: read(ANN)) == key              # Ann opens it: Bob is wrapped
    assert store.wrapped_to("ck:c-g") == [ANN, BOB]
    assert as_(BOB, lambda: read(BOB)) == key              # Bob alone, Ann gone
    admitted.discard(BOB)                                  # the grant ends
    as_(ANN, lambda: read(ANN))
    assert store.wrapped_to("ck:c-g") == [ANN], "wrap and unwrap follow one rule"


def test_a_grant_made_while_the_grantors_key_is_open_wraps_the_grantee_then(granted):
    store, oracle, key, admitted, as_, read = granted
    as_(ANN, lambda: oracle.wrap_readers("c-g"))
    assert store.wrapped_to("ck:c-g") == [ANN, BOB]
    assert as_(BOB, lambda: read(BOB)) == key
    oracle.wrap_readers("c-g")                             # nobody here: nothing changes, no error


def test_a_persons_first_collection_mints_their_key_while_they_are_here_and_not_after(
        world, monkeypatch, bound):
    db, now, store = world
    o, oracle = _oracle(store, monkeypatch)
    write = o.KeyRequest(requester_id=ANN, purpose=o.KeyPurpose.GRANT, action="create",
                         may_create=True)
    with _from(_token(sid="laptop")) as acting:
        assert store.open_for(ANN, acting.holder, _passcode(), expires=2000) is False
        oracle.get_or_create_collection_key(ANN, "c-first", write)
        assert store.wrapped_to("ck:c-first") == [ANN] and store.public_key(ANN) is not None
    with _from(_token(sid="phone"), principal=BOB):        # Bob is not here: nothing is minted
        with pytest.raises(pc.KeyClosed):
            oracle.get_or_create_collection_key(BOB, "c-bob", o.KeyRequest(
                requester_id=BOB, purpose=o.KeyPurpose.GRANT, action="create", may_create=True))
    assert store.public_key(BOB) is None


def _held_on(monkeypatch, where, grantee):
    """The grant naming `grantee` sits on `where`, and the collection c-g sits under c-parent."""
    from mantle.db import lattice_api as la
    from mantle.search.mantle import lightcone
    monkeypatch.setattr(lightcone.LightConeResolver, "holders", lambda self, c, action, *_: (
        [grantee] if c == where and action == "read" else []))
    monkeypatch.setattr(la, "contains_ancestors", lambda db, nodes, cap: set(nodes) | {"c-parent"})


def test_a_reader_through_a_parent_collections_grant_is_wrapped_and_opens_it_alone(
        granted, monkeypatch):
    store, oracle, key, admitted, as_, read = granted
    _held_on(monkeypatch, "c-parent", (BOB, "user"))
    assert as_(ANN, lambda: read(ANN)) == key
    assert store.wrapped_to("ck:c-g") == [ANN, BOB]
    assert as_(BOB, lambda: read(BOB)) == key


def test_a_group_member_is_wrapped_while_in_the_group_and_unwrapped_once_out(granted, monkeypatch):
    from mantle.db import group_claims
    store, oracle, key, admitted, as_, read = granted
    group = group_claims.group_id("tenant", "gardeners")
    _held_on(monkeypatch, "c-g", (group, "group"))
    group_claims.record(BOB, [group], exp=10**10)
    try:
        assert as_(ANN, lambda: read(ANN)) == key
        assert store.wrapped_to("ck:c-g") == [ANN, BOB]
        assert as_(BOB, lambda: read(BOB)) == key
        group_claims.record(BOB, [], None)                 # Bob's next token names no group
        admitted.discard(BOB)
        as_(ANN, lambda: read(ANN))
        assert store.wrapped_to("ck:c-g") == [ANN]
    finally:
        group_claims.clear()
