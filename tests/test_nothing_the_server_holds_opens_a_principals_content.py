"""Nothing the server holds opens a principal's content; the principal, and whom they let in, do.

A node under principal custody (`MANTLE_MASTER_KEY_CUSTODY=principal`, architecture §61), run as
the server runs: one store file, the local index, the real key oracle over the real key store, the
custody and artifact routes answered over HTTP. Ann opens her key with a secret only her client
holds, writes notes into a collection, shares it with Bob, opens her key for an agent's delegation
and approves a job on her job collection; she also writes a record to the core (`/core`) and finds
it by a word of it. Then Ann signs out and every open is closed.

What the server side holds is then taken whole: every row of the store file (every doc and the
change feed with them), the index directories, the node's key files (its key-encryption key, its
device secret, the key that seals fields, the core's `core.key`), what the oracle and the custody
store keep in memory. The core's record opens under none of it, and none of it makes the core's
search tokens of her words; with her key closed, the core refuses her write rather than seal it
under `core.key`.
Every key-shaped value in all of it, and everything those values open, is tried against every
sealed thing: each content blob, each wrap of a collection key, each wrap of a master key. None
opens Ann's notes, and their words appear nowhere in the bytes.

The one thing the node opens alone is the job's key, sealed under its device secret: Ann approved
that the operator's node holds it for the job's life. It reaches the job's collection and nothing
else.

Then the positive side: Ann, signed in again with her secret, reads her notes; the agent's
delegation reads once Ann opened her key for it, and not before; the job's firing reads its own
collection and not Ann's notes; Bob, with his own secret, reads what Ann shared; and a person new
to the node writes their first collection, their master key minted then, while they are here.
"""
from __future__ import annotations

import base64
import json
import os
import re
import sqlite3
from pathlib import Path

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from mantle.search.mantle import device_seal as ds
from mantle.search.mantle import principal_custody as pc

ANN, BOB, AGENT = "u-ann", "u-bob", "agent-7"
NOTES_TITLE = "Ann's garden ledger"
NOTES = "the quince by the north fence needs pruning before the thaw"
JOB_NOTE = "water the seedlings on the porch at dawn"
CORE_TITLE = "Ann's seed catalogue"
CORE_NOTE = "heirloom marrowfat peas sown under the cold frame"


def _jwt(**claims) -> str:
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return "e30." + body + ".sig"


def _bearer(token: str) -> dict:
    return {"Authorization": "Bearer " + token}


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


@pytest.fixture
def node(tmp_path, monkeypatch):
    """A standalone node under principal custody, its routes answered over HTTP. A bearer is the
    claims of a verified Origin token; the request acts as `sub`, as `get_auth` sets it."""
    from mantle.core import router as core_router
    from mantle.db import backend
    from mantle.db import lattice_api as la
    from mantle.routers import artifacts_router, custody_router
    from mantle.search.mantle.principal_custody import KeyClosed
    from mantle.search.ingest import pipeline_unified
    from mantle.search.mantle import wiring
    from mantle.services import dependencies as deps
    from mantle.services import workspace_service as ws
    from mantle.services.acting_principal import (ForwardedCredential, acting_from_auth,
                                                  set_acting_principal)
    from mantle.services.dependencies import AuthContext, get_auth, get_store_db

    data, keys = tmp_path / "node", tmp_path / "node" / "keys"
    keys.mkdir(parents=True)
    monkeypatch.setenv("MANTLE_MASTER_KEY_CUSTODY", "principal")
    monkeypatch.setenv("MANTLE_HOSTED_NODE", "true")
    monkeypatch.setenv("KEYS_DIR", str(keys))
    monkeypatch.delenv("MANTLE_SSE_STORE", raising=False)
    monkeypatch.delenv("MANTLE_CELL_STORE", raising=False)
    monkeypatch.setenv("MANTLE_SSE_DIR", str(data / "sse"))
    monkeypatch.setenv("MANTLE_CELL_DIR", str(data / "cells"))
    monkeypatch.setenv("MANTLE_CORE_PATH", str(data / "mantle-core.db"))
    monkeypatch.setattr(core_router, "_core", None)
    monkeypatch.setattr(core_router, "provisioned", lambda auth: None)
    monkeypatch.setattr(wiring, "edge_object_storage_is_configured", lambda: False)
    monkeypatch.setattr(wiring, "edge_s3_if_reachable", lambda what: (None, None))
    monkeypatch.setattr(pipeline_unified, "index_queue", None)
    monkeypatch.setattr(ws, "_store_content_in_s3",
                        lambda artifact_id, content, context_str, **_: (
                            f"artifacts/{artifact_id}.content", content, None))
    db = la.LatticeDatabase(str(data / "live.db"), origin="custody-test")
    monkeypatch.setattr(backend, "_HANDLE", db)
    monkeypatch.setattr(wiring, "_oracle_singleton", None)
    ds.set_device_seal(ds.DeviceSeal(keys))
    oracle = wiring._build_oracle()
    assert oracle is not None and isinstance(pc.store(), pc.PrincipalHeldMasterKeyStore)

    async def _auth(request: Request) -> AuthContext:
        raw = request.headers.get("Authorization", "")[7:]
        claims = json.loads(base64.urlsafe_b64decode(raw.split(".")[1] + "=="))
        actor = (claims.get("act") or {}).get("sub")
        auth = AuthContext(principal_id=claims["sub"], principal_type="user",
                           user_id=claims["sub"], actor=actor)
        set_acting_principal(acting_from_auth(auth, ForwardedCredential(raw)))
        return auth

    app = FastAPI()
    app.include_router(custody_router.router)
    app.include_router(artifacts_router.router)
    app.include_router(core_router.router)
    app.add_exception_handler(KeyClosed, core_router.key_closed)
    app.dependency_overrides[get_auth] = _auth
    app.dependency_overrides[get_store_db] = lambda: db
    monkeypatch.setattr(deps, "get_store_db", lambda: iter([db]))
    with TestClient(app) as client:
        yield data, keys, db, oracle, client
    ds.set_device_seal(None)
    pc.set_store(None)


COLLECTION = "application/vnd.agience.collection+json"
ANN_LAPTOP, BOB_PHONE = _jwt(sub=ANN, sid="ann-laptop"), _jwt(sub=BOB, sid="bob-phone")
DELEGATION = _jwt(sub=ANN, jti="d-1", act={"sub": AGENT})


def _create(client, token, context, container=None, content=None):
    body = {"context": json.dumps(context)}
    if container:
        body["container_id"] = container
    if content is not None:
        body["content"] = content
    r = client.post("/artifacts", json=body, headers=_bearer(token))
    assert r.status_code in (200, 201), r.text
    return r.json()["id"]


def _read(client, token, artifact_id):
    return client.get("/artifacts/" + artifact_id, headers=_bearer(token))


def _share_with_bob(db, collection):
    from mantle.db import lattice_api as la
    from mantle.entities.grant import Grant
    from mantle.services.acting_principal import ForwardedCredential, acting_as
    with acting_as(ANN, principal_type="user", credential=ForwardedCredential(ANN_LAPTOP)):
        la.create_grant(db, Grant(resource_id=collection, grantee_type="user", grantee_id=BOB,
                                  granted_by=ANN, can_read=True))


def _job_grant(collection):
    return {"credential_kind": "origin_page", "actor": ANN,
            "body": {"kind": "job_grant", "grant_id": "jg-1", "job": "lumen.timer.t-1",
                     "principal": ANN, "collections": [], "reach": [collection],
                     "expires_at": "2999-01-01T00:00:00Z", "state": "active"}}


def _keys_while_open(oracle, who, token, collection):
    """Ann's master key and her collection's key, read while she is here: what must stay out of
    reach once she is gone."""
    from mantle.search.mantle.oracle import KeyPurpose, KeyRequest
    from mantle.services.acting_principal import ForwardedCredential, acting_as
    with acting_as(who, principal_type="user", credential=ForwardedCredential(token)):
        read = KeyRequest(requester_id=who, purpose=KeyPurpose.GRANT)
        return {pc.store().get(who), oracle.collection_key(who, collection, read)[0]}


@pytest.fixture
def world(node):
    """Ann's notes in her collection, shared with Bob; an agent's delegation Ann opened her key for;
    a job Ann approved on the operator's node, reaching her job collection alone. Then Ann and
    Bob sign out, and nothing is open."""
    from mantle.services import authority_ledger
    data, keys, db, oracle, client = node
    secrets = {ANN: os.urandom(32), BOB: os.urandom(32)}
    for token, who in ((ANN_LAPTOP, ANN), (BOB_PHONE, BOB)):
        r = client.post("/custody/open", json={"secret": _b64(secrets[who])}, headers=_bearer(token))
        assert r.status_code == 200 and r.json()["existed"] is False, r.text
    _create(client, BOB_PHONE, {"title": "Bob's shelf", "content_type": COLLECTION})
    notes = _create(client, ANN_LAPTOP, {"title": "Garden", "content_type": COLLECTION})
    note = _create(client, ANN_LAPTOP, {"title": NOTES_TITLE, "content_type": "text/plain"},
                   container=notes, content=NOTES)
    chores = _create(client, ANN_LAPTOP, {"title": "Chores", "content_type": COLLECTION})
    chore = _create(client, ANN_LAPTOP, {"title": "Porch", "content_type": "text/plain"},
                    container=chores, content=JOB_NOTE)
    _share_with_bob(db, notes)
    secret_keys = _keys_while_open(oracle, ANN, ANN_LAPTOP, notes)

    r = client.post("/custody/delegation", json={"jti": "d-1"}, headers=_bearer(ANN_LAPTOP))
    assert r.json() == {"opened": True}, r.text
    assert _read(client, DELEGATION, note).json()["content"] == NOTES

    assert authority_ledger._apply_one(db, _job_grant(chores)) == 1
    r = client.post("/custody/job", json={"job_grant": "jg-1"}, headers=_bearer(ANN_LAPTOP))
    assert r.status_code == 403, "the operator's node holds a job's key only with Ann's approval"
    r = client.post("/custody/job", json={"job_grant": "jg-1", "approve_hosted": True},
                    headers=_bearer(ANN_LAPTOP))
    assert r.json()["collections"] == [chores], r.text

    r = client.post("/core/nodes", json={"content_type": "text/plain",
                                         "context": {"title": CORE_TITLE}, "content": CORE_NOTE},
                    headers=_bearer(ANN_LAPTOP))
    assert r.status_code == 201, r.text
    core_note = r.json()["id"]
    assert client.get("/core/nodes/" + core_note, headers=_bearer(ANN_LAPTOP)).json()["content"] == CORE_NOTE
    hits = client.get("/core/search", params={"q": "marrowfat"}, headers=_bearer(ANN_LAPTOP)).json()
    assert core_note in [h["id"] for h in hits["items"]], hits

    for token in (ANN_LAPTOP, BOB_PHONE):
        assert client.post("/custody/close", headers=_bearer(token)).json() == {"closed": True}
    held = pc.store()
    assert not any(held._live(p) for p in list(held._open)), "every open is closed"
    for token in (ANN_LAPTOP, DELEGATION, BOB_PHONE):
        assert _read(client, token, note).status_code != 200
    return dict(data=data, keys=keys, db=db, oracle=oracle, client=client, secrets=secrets,
                notes=notes, note=note, chores=chores, chore=chore, secret_keys=secret_keys,
                core_note=core_note)


# -- what the server side holds, taken whole -------------------------------------------------------

_TOKEN = re.compile(r"[A-Za-z0-9+/_=-]{20,}")
_SEALED_MAGIC = (b"MEC1", b"MEC3", b"MEC4", b"MED1")


def _decodings(text: str):
    """Every byte string `text`, or a token in it, decodes to: base64 (either alphabet) or hex."""
    for tok in {text, *_TOKEN.findall(text)}:
        for decode in (lambda t: base64.b64decode(t + "=" * (-len(t) % 4), validate=True),
                       lambda t: base64.urlsafe_b64decode(t + "=" * (-len(t) % 4)),
                       bytes.fromhex):
            try:
                yield decode(tok.strip())
            except (ValueError, TypeError):
                pass


def _strings(value):
    """Every string inside `value`, with JSON in a string opened and walked too."""
    if isinstance(value, bytes):
        for codec in ("utf-8", "latin-1"):
            try:
                value = value.decode(codec)
                break
            except UnicodeDecodeError:
                continue
    if isinstance(value, str):
        yield value
        if value[:1] in "{[":
            try:
                yield from _strings(json.loads(value))
            except ValueError:
                pass
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _strings(k)
            yield from _strings(v)
    elif isinstance(value, (list, tuple, set)):
        for v in value:
            yield from _strings(v)


def _rows(path: Path):
    con = sqlite3.connect(str(path))
    try:
        for (table,) in con.execute("select name from sqlite_master where type='table'"):
            yield from con.execute(f'select * from "{table}"')
    finally:
        con.close()


def _taken(world):
    """Everything the server side holds once Ann is gone: every row of every store file (every doc,
    the change feed, the index), every file under the node's data, the node's key-encryption key
    and the key it seals fields with (one key), its device secret, and what the oracle and the
    custody store keep in memory."""
    from prism.trust.key_manager import get_encryption_key
    data = world["data"]
    rows = [r for f in data.rglob("*.db") for r in _rows(f)]
    files = {f: f.read_bytes() for f in data.rglob("*") if f.is_file()}
    memory = [vars(world["oracle"]), {p: vars(h) for p, h in pc.store()._open.items()}]
    from mantle.core.seal import read_secret
    keys = [get_encryption_key(), ds.device_seal()._device_secret(),
            read_secret(str(world["keys"]))]
    return rows, files, memory, keys


def _harvest(world):
    """Every key-shaped value in what was taken, and everything those values open with the node's
    own means, until nothing new opens: Fernet tokens under each candidate key, what the device
    seal opens alone, each collection key wrap through each candidate as a master key, each master
    key wrap under each candidate as a secret."""
    from cryptography.fernet import Fernet, InvalidToken
    from mantle.services import sealed_box
    rows, files, memory, keys = _taken(world)
    texts = [t for v in (*rows, *memory, *keys) for t in _strings(v)]
    texts += [t for b in files.values() for t in _TOKEN.findall(b.decode("latin-1"))]
    docs = [d for t in texts if t[:1] == "{" for d in [_json(t)] if isinstance(d, dict)]
    found = {b for t in texts for b in _decodings(t) if len(b) >= 16}
    found |= {w for b in list(found) for w in _windows(b)}
    found |= {k if isinstance(k, bytes) else k.encode() for k in keys}
    found |= {v for m in memory for v in _bytes_in(m)}
    fernet_tokens = {t for t in texts if t.startswith("gAAAA")}
    wraps = [(d["id"][len("master-key:"):], w) for d in docs
             if str(d.get("id", "")).startswith("master-key:") for w in d.get("wraps") or ()]
    boxes = [(d["id"][len("master-key:"):], v, p, b) for d in docs
             if d.get("content_type") == pc.COLLECTION_CONTENT_TYPE
             for v, to in pc.PrincipalHeldMasterKeyStore._slots(d)[0].items()
             for p, b in to.items()]
    sealed = [(d["id"][len("master-key:"):], d["sealed"]) for d in docs
              if str(d.get("id", "")).startswith("master-key:") and d.get("sealed")]
    seal = ds.device_seal()
    for principal, blob in sealed:
        try:
            found.add(seal.open_alone(base64.b64decode(blob), principal.encode()))
        except Exception:  # noqa: BLE001 — tried, did not open
            pass
    tried: set = set()
    while found - tried:
        for k in found - tried:
            tried.add(k)
            new = set()
            if len(k) == 32:
                f = Fernet(base64.urlsafe_b64encode(k))
                for t in fernet_tokens:
                    try:
                        new.add(f.decrypt(t.encode()))
                    except InvalidToken:
                        pass
                private = sealed_box.private_key(k, salt=pc._PAIR_SALT, info=pc._PAIR_INFO)
                for base, version, principal, box in boxes:
                    try:
                        new.add(sealed_box.open_box(
                            base64.b64decode(box), private=private, label=pc._BOX_LABEL,
                            aad=pc._box_aad(pc._vid(base, int(version)), principal)))
                    except Exception:  # noqa: BLE001
                        pass
            if len(k) >= pc.MIN_SECRET:
                for principal, w in wraps:
                    opened = pc.unwrap(principal, w, k)
                    if opened:
                        new.add(opened)
            found |= new | {w for v in new for w in _windows(v)}
    return found, rows, files


def _core_rows(data):
    """Each record of the core's store: (node id, root id, sealed blob)."""
    con = sqlite3.connect(str(data / "mantle-core.db"))
    try:
        return [(i, r, bytes(b)) for i, r, b in
                con.execute("SELECT id, root_id, sealed FROM nodes WHERE sealed IS NOT NULL")]
    finally:
        con.close()


def _core_postings(data):
    con = sqlite3.connect(str(data / "mantle-core.db"))
    try:
        return {t for (t,) in con.execute("SELECT token FROM postings UNION "
                                          "SELECT token FROM stream_postings")}
    finally:
        con.close()


def _core_opens(root_id, node_id, blob, key) -> bool:
    """Whether `key`, as the node's core secret or as a person's master key, opens a core record:
    both derive a root's key the same way."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    root_key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
                    info=b"agience-core root " + root_id.encode()).derive(key)
    try:
        AESGCM(root_key).decrypt(blob[4:16], blob[16:], node_id.encode())
        return True
    except Exception:  # noqa: BLE001
        return False


def _core_tokens(key, text):
    from mantle.core.search import search_key
    from mantle.search.mantle.sse.blind_tokens import FIELD_CONTENT, blind_tokens_for_terms
    from mantle.search.mantle.sse.tokenizer import tokenize
    return set(blind_tokens_for_terms(search_key(key), FIELD_CONTENT, tokenize(text)))


def test_a_core_write_with_no_open_key_is_refused_and_nothing_is_sealed_under_core_key(world):
    """Ann signed out, and Cara never opened a key here: neither writes to the core, and no
    person's record in the core is sealed under the node's `core.key`."""
    from mantle.core.seal import MAGIC, PERSON
    client = world["client"]
    for token in (ANN_LAPTOP, _jwt(sub="u-cara", sid="cara-tablet")):
        r = client.post("/core/nodes", json={"content_type": "text/plain",
                                             "context": {"title": "left out"}, "content": "x"},
                        headers=_bearer(token))
        assert r.status_code == 409 and r.json()["detail"]["error"] == "key_closed", r.text
    core = world["data"] / "mantle-core.db"
    con = sqlite3.connect(str(core))
    owners = dict(con.execute("SELECT root_id, owner FROM root_owners"))
    con.close()
    for node_id, root_id, blob in _core_rows(world["data"]):
        if owners.get(root_id) != "core":
            assert blob[:4] == PERSON and blob[:4] != MAGIC, (node_id, owners.get(root_id))


def _windows(value: bytes):
    """Each 32 bytes of an opened value: a key framed with a header or a principal is still a key."""
    if 32 < len(value) <= 512:
        for i in range(len(value) - 31):
            yield value[i:i + 32]


def _json(text):
    try:
        return json.loads(text)
    except ValueError:
        return None


def _bytes_in(value, seen=None):
    """Every byte string of 16 bytes or more reachable from `value`: what a process keeps."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, (bytes, bytearray)):
        if len(value) >= 16:
            yield bytes(value)
    elif isinstance(value, dict):
        for v in list(value.values()):
            yield from _bytes_in(v, seen)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for v in list(value):
            yield from _bytes_in(v, seen)
    elif hasattr(value, "__dict__") and not isinstance(value, type) and \
            type(value).__module__.startswith("mantle"):
        yield from _bytes_in(vars(value), seen)


def _content_blobs(rows):
    """Each sealed content blob in the store, with the artifact it is the body of, as the doc's
    owner and key scope name it."""
    for row in rows:
        for text in _strings(row):
            doc = _json(text) if text[:1] == "{" else None
            if not isinstance(doc, dict) or not doc.get("id"):
                continue
            for value in _strings(doc):
                for blob in _decodings(value):
                    if blob[:4] in _SEALED_MAGIC:
                        yield doc["id"], doc, blob


def _opens(blob, doc, key) -> bool:
    from mantle.services import content_crypto as cc
    principal = doc.get("content_key_principal") or doc.get("created_by") or ANN
    scope = doc.get("content_key_scope") or doc.get("collection_id")
    try:
        with cc.content_key_artifact(doc.get("root_id") or doc["id"]):
            cc.decrypt_content(principal, blob, collection_id=scope,
                               master_key_provider=lambda _p: key,
                               collection_key_provider=lambda *_a: key)
        return True
    except Exception:  # noqa: BLE001 — every failure to open counts as not opening
        return False


def test_nothing_the_server_holds_opens_anns_notes_only_the_job_she_approved_opens_its_own(world):
    found, rows, files = _harvest(world)
    assert not world["secret_keys"] & found, "Ann's master key or her collection's key is held"
    assert not set(world["secrets"].values()) & found, "a principal's secret is held"
    blobs = list(_content_blobs(rows))
    assert {doc_id for doc_id, _, _ in blobs} >= {world["note"], world["notes"]}, \
        "the walk finds the sealed bodies it must fail to open"
    opened = {doc_id for doc_id, doc, blob in blobs for k in found if len(k) == 32
              and _opens(blob, doc, k)}
    assert opened <= {world["chores"], world["chore"]}, (
        "a key the server holds opens content outside the job Ann approved: %s" % sorted(opened))
    assert world["chore"] in opened, "the job's key, held by the node with Ann's approval, opens its reach"
    core_rows = _core_rows(world["data"])
    assert world["core_note"] in {r[0] for r in core_rows}, "the walk finds the core's record"
    for node_id, root_id, blob in core_rows:
        if node_id == world["core_note"]:
            assert not any(_core_opens(root_id, node_id, blob, k) for k in found if len(k) == 32), \
                "a key the server holds opens Ann's record in the core"
    words = {t for k in found if len(k) == 32 for t in _core_tokens(k, CORE_NOTE)}
    assert not words & _core_postings(world["data"]), \
        "a key the server holds makes the core's search tokens for Ann's words"
    for plain in (NOTES, NOTES_TITLE, JOB_NOTE, CORE_NOTE, CORE_TITLE):
        for name, data in files.items():
            assert plain.encode() not in data, "%r in clear in %s" % (plain, name)
            assert plain.encode("utf-16-le") not in data, "%r in clear in %s" % (plain, name)


# -- where the principal is, and whom they let in ---------------------------------------------------


def test_ann_signed_in_again_with_her_secret_reads_her_notes_and_another_secret_does_not(world):
    client, phone = world["client"], _jwt(sub=ANN, sid="ann-phone")
    r = client.post("/custody/open", json={"secret": _b64(os.urandom(32))}, headers=_bearer(phone))
    assert r.status_code == 409 and r.json()["detail"]["error"] == "secret_refused"
    assert _read(client, phone, world["note"]).status_code != 200
    r = client.post("/custody/open", json={"secret": _b64(world["secrets"][ANN])},
                    headers=_bearer(phone))
    assert r.json()["existed"] is True, r.text
    read = _read(client, phone, world["note"]).json()
    assert read["content"] == NOTES and read["name"] == NOTES_TITLE
    assert _read(client, ANN_LAPTOP, world["note"]).status_code != 200, "only the sign-in that opened"


def test_an_agent_reads_on_its_delegation_only_once_ann_opens_her_key_for_it(world):
    client, phone = world["client"], _jwt(sub=ANN, sid="ann-phone")
    delegation = _jwt(sub=ANN, jti="d-2", act={"sub": AGENT})
    assert _read(client, delegation, world["note"]).status_code != 200
    client.post("/custody/open", json={"secret": _b64(world["secrets"][ANN])}, headers=_bearer(phone))
    assert _read(client, delegation, world["note"]).status_code != 200, "not before Ann opens for it"
    assert client.post("/custody/delegation", json={"jti": "d-2"},
                       headers=_bearer(phone)).json() == {"opened": True}
    assert _read(client, delegation, world["note"]).json()["content"] == NOTES
    assert _read(client, DELEGATION, world["note"]).status_code != 200, "another delegation is not"
    client.post("/custody/close", headers=_bearer(phone))
    assert _read(client, delegation, world["note"]).status_code != 200, "it closes with Ann's sign-in"


def test_the_jobs_firing_reads_its_own_collection_and_not_anns_notes(world):
    client = world["client"]
    firing = _jwt(sub=ANN, jti="f-1", job_grant="jg-1", job_reach=[world["chores"]])
    assert _read(client, firing, world["chore"]).json()["content"] == JOB_NOTE
    assert _read(client, firing, world["note"]).status_code != 200


def test_bob_signed_in_with_his_own_secret_reads_what_ann_shared(world):
    client, laptop = world["client"], _jwt(sub=BOB, sid="bob-laptop")
    ann = _jwt(sub=ANN, sid="ann-phone")
    client.post("/custody/open", json={"secret": _b64(world["secrets"][ANN])}, headers=_bearer(ann))
    assert _read(client, ann, world["note"]).status_code == 200      # Ann here, with Bob's grant
    r = client.post("/custody/open", json={"secret": _b64(world["secrets"][BOB])},
                    headers=_bearer(laptop))
    assert r.json()["existed"] is True, r.text
    assert _read(client, laptop, world["note"]).json()["content"] == NOTES


def test_a_person_new_to_the_node_writes_their_first_collection_once_they_open(node):
    data, keys, db, oracle, client = node
    r = client.post("/custody/open", json={"secret": _b64(os.urandom(32))},
                    headers=_bearer(ANN_LAPTOP))
    assert r.json()["existed"] is False
    _create(client, ANN_LAPTOP, {"title": "First", "content_type": COLLECTION})


def test_a_reader_through_a_parent_collection_or_a_group_opens_with_their_own_secret(node):
    """Bob reads Beds by Ann's grant on Garden, which holds it; Cara by Ann's grant to a group her
    token names, until a token names it no more. Whom the key is wrapped to is whom the grant check
    admits."""
    from mantle.db import group_claims
    from mantle.db import lattice_api as la
    from mantle.entities.grant import Grant
    from mantle.services.acting_principal import ForwardedCredential, acting_as
    data, keys, db, oracle, client = node
    cara = "u-cara"
    secrets = {w: os.urandom(32) for w in (ANN, BOB, cara)}

    def signed_in(who, n):
        token = _jwt(sub=who, sid=f"{who}-{n}")
        r = client.post("/custody/open", json={"secret": _b64(secrets[who])},
                        headers=_bearer(token))
        assert r.status_code == 200, r.text
        return token

    def out(token):
        assert client.post("/custody/close", headers=_bearer(token)).json() == {"closed": True}

    for who in (BOB, cara):                     # each one's first write mints their key
        token = signed_in(who, 0)
        _create(client, token, {"title": "Shelf", "content_type": COLLECTION})
        out(token)
    ann = signed_in(ANN, 0)
    garden = _create(client, ann, {"title": "Garden", "content_type": COLLECTION})
    beds = _create(client, ann, {"title": "Beds", "content_type": COLLECTION}, container=garden)
    note = _create(client, ann, {"title": NOTES_TITLE, "content_type": "text/plain"},
                   container=beds, content=NOTES)
    gardeners = group_claims.group_id("tenant", "gardeners")
    group_claims.record(cara, [gardeners], exp=10**10)
    with acting_as(ANN, principal_type="user", credential=ForwardedCredential(ann)):
        la.create_grant(db, Grant(resource_id=garden, grantee_type="user", grantee_id=BOB,
                                  granted_by=ANN, can_read=True))
        la.create_grant(db, Grant(resource_id=beds, grantee_type="group", grantee_id=gardeners,
                                  granted_by=ANN, can_read=True))
    out(ann)

    def agree():
        ann = signed_in(ANN, len(agree.seen))
        agree.seen.append(ann)
        assert _read(client, ann, note).status_code == 200      # Ann here: the readers are wrapped
        out(ann)
        wrapped = set(pc.store().wrapped_to("ck:" + beds))
        admitted = {w for w in (ANN, BOB, cara) if oracle._verifier.authorized(
            requester_id=w, requester_type="user", principal_id=ANN, collection_id=beds,
            action="read")}
        assert wrapped == admitted, "the key is wrapped to whom the grant check admits"
        return wrapped
    agree.seen = []

    try:
        assert agree() == {ANN, BOB, cara}
        for who in (BOB, cara):
            token = signed_in(who, 1)
            assert _read(client, token, note).json()["content"] == NOTES
            out(token)
        group_claims.record(cara, [], None)                     # her next token names no group
        assert agree() == {ANN, BOB}
        token = signed_in(cara, 2)
        assert _read(client, token, note).status_code != 200
    finally:
        group_claims.clear()
