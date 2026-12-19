"""A notice put in a person's Inbox is pushed to each device they enrolled there (Pharos
design/reminders.md): Mantle alone holds the VAPID key, which it mints once; the push is encrypted to
the device's subscription (RFC 8291), so only that device reads it, and it names the title and the
artifact, never the artifact's content."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from mantle.db import lattice_api as store
from mantle.entities.grant import Grant
from mantle.key_files import is_secret
from mantle.services import webpush, workflow

from . import test_a_notice_on_the_store_path_goes_to_a_reader_s_inbox as notices
from . import test_a_schedule_fires_its_target_on_its_cron_and_records_each_firing as base

db = base.db


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _point(key) -> bytes:
    return key.public_key().public_bytes(serialization.Encoding.X962,
                                         serialization.PublicFormat.UncompressedPoint)


def _hkdf(salt, ikm, info, n):
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    return hmac.new(prk, info + b"\x01", hashlib.sha256).digest()[:n]


class Device:
    """A browser's side of a subscription: its key pair and auth secret, and how it opens a push."""

    def __init__(self):
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.auth = b"0123456789abcdef"

    def subscription(self, endpoint):
        return {"endpoint": endpoint, "keys": {"p256dh": _b64(_point(self.key)), "auth": _b64(self.auth)}}

    def open(self, body: bytes) -> bytes:
        salt, idlen = body[:16], body[20]
        as_public = body[21:21 + idlen]
        sender = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), as_public)
        shared = self.key.exchange(ec.ECDH(), sender)
        ikm = _hkdf(self.auth, shared, b"WebPush: info\x00" + _point(self.key) + as_public, 32)
        cek = _hkdf(salt, ikm, b"Content-Encoding: aes128gcm\x00", 16)
        nonce = _hkdf(salt, ikm, b"Content-Encoding: nonce\x00", 12)
        plain = AESGCM(cek).decrypt(nonce, body[21 + idlen:], None)
        assert plain.endswith(b"\x02"), "one record, the last"
        return plain[:-1]


def _verifies(header: str, endpoint: str) -> dict:
    token, k = (part.split("=", 1)[1] for part in header[len("vapid "):].split(", "))
    signing, sig = token.rsplit(".", 1)
    raw = _unb64(sig)
    public = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), _unb64(k))
    public.verify(encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big")),
                  signing.encode(), ec.ECDSA(hashes.SHA256()))
    claims = json.loads(_unb64(signing.split(".")[1]))
    assert claims["aud"] == "https://push.example.test" and claims["sub"].startswith("https://")
    assert k == webpush.public_key(), "signed by the key the device subscribed with"
    return claims


@pytest.fixture
def sent(monkeypatch, tmp_path):
    monkeypatch.setenv("KEYS_DIR", str(tmp_path / "keys"))
    out = []
    monkeypatch.setattr(webpush, "post", lambda url, body, headers: out.append((url, body, headers)) or 201)
    return out


def _world(db):
    db.artifacts.put_artifact({"id": "todo-1", "content_type": "text/markdown", "collection_id": base.COLL,
                               "state": "live", "content": "the furnace is in the basement",
                               "context": json.dumps({"title": "Home to-dos"})})
    store.add_artifact_to_collection(db, base.COLL, "todo-1", origin=True)
    store.create_grant(db, Grant(base.COLL, "user", "bo", "viewer"))
    return notices._inbox(db, "bo")


def _enrol(db, inbox, device, endpoint="https://push.example.test/send/abc"):
    doc = {"id": "dev-1", "content_type": webpush.SUBSCRIPTION_CT, "collection_id": inbox, "state": "live",
           "created_by": "bo", "context": json.dumps(device.subscription(endpoint))}
    db.artifacts.put_artifact(doc)
    store.add_artifact_to_collection(db, inbox, "dev-1", origin=True)


def test_a_notice_is_pushed_to_an_enrolled_device_which_alone_reads_it(db, sent):
    inbox = _world(db)
    phone = Device()
    _enrol(db, inbox, phone)
    assert workflow.Items(db).notify("bo", "todo-1", "Furnace filter", "due")
    [(url, body, headers)] = sent
    assert url == "https://push.example.test/send/abc"
    assert headers["Content-Encoding"] == "aes128gcm" and int(headers["TTL"]) > 0
    assert json.loads(phone.open(body)) == {"title": "Furnace filter", "about": "todo-1"}
    assert b"furnace is in the basement" not in phone.open(body), "never the artifact's content"
    with pytest.raises(Exception):
        Device().open(body)
    _verifies(headers["Authorization"], url)


def test_no_enrolled_device_sends_nothing(db, sent):
    _world(db)
    assert workflow.Items(db).notify("bo", "todo-1", "Furnace filter", "due")
    assert sent == []


def test_the_node_mints_its_push_key_once_and_keeps_it_secret(sent):
    assert webpush.public_key() == webpush.public_key()
    assert len(_unb64(webpush.public_key())) == 65
    assert is_secret(webpush.KEY_NAME)
