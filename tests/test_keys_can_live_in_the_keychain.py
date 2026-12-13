"""A node can keep its secret keys in the macOS Keychain instead of files (`mantle.key_provider`).

The Keychain is reached through `/usr/bin/security`; these tests stand a fake in for it that keeps
its items in a dict and records every command line, so they run anywhere. They check that each
reader of a secret takes it from the Keychain when `MANTLE_KEY_PROVIDER=keychain`, with no secret
file on disk, that a value is never put on a command line, and that a keyset moves into the
Keychain only once it reads back whole.
"""
from __future__ import annotations

import base64
import os
import shlex
import subprocess

import pytest
from cryptography.fernet import Fernet

from mantle import key_provider as kp
from mantle.scripts import keys_to_keychain


class FakeSecurity:
    """`security` as far as the provider uses it: find-generic-password, and add-generic-password
    on `-i`'s standard input."""

    def __init__(self):
        self.items = {}
        self.argvs = []

    def __call__(self, argv, input=None, capture_output=True, text=True):
        self.argvs.append(list(argv))
        if argv[1:2] == ["find-generic-password"]:
            key = (argv[argv.index("-s") + 1], argv[argv.index("-a") + 1])
            if key not in self.items:
                return subprocess.CompletedProcess(argv, 44, "", "item not found")
            return subprocess.CompletedProcess(argv, 0, self.items[key] + "\n", "")
        if argv[1:2] == ["-i"]:
            words = shlex.split(input)
            assert words[0] == "add-generic-password"
            key = (words[words.index("-s") + 1], words[words.index("-a") + 1])
            self.items[key] = words[words.index("-w") + 1]
            return subprocess.CompletedProcess(argv, 0, "", "")
        return subprocess.CompletedProcess(argv, 1, "", "unknown command")


@pytest.fixture
def keychain(monkeypatch):
    monkeypatch.setenv(kp.PROVIDER_ENV, "keychain")
    monkeypatch.delenv(kp.SERVICE_ENV, raising=False)
    fake = FakeSecurity()
    chain = kp.Keychain(kp.DEFAULT_SERVICE, run=fake, tool="security")
    kp.use(chain)
    yield chain, fake
    kp.use(None)


def test_a_secret_round_trips_and_its_value_is_never_on_a_command_line(keychain):
    chain, fake = keychain
    secret = os.urandom(32)
    chain.put("principal.secret", secret)
    chain.forget()
    assert chain.get("principal.secret") == secret
    encoded = base64.b64encode(secret).decode()
    assert not any(encoded in " ".join(a) for a in fake.argvs)
    assert chain.get("content.key") is None


def test_a_refused_read_is_an_error_not_a_missing_key():
    def refuse(argv, **kw):
        return subprocess.CompletedProcess(argv, 51, "", "user interaction is not allowed")

    with pytest.raises(kp.KeyProviderError, match="refused"):
        kp.Keychain(run=refuse, tool="security").get("content.key")


def test_every_reader_takes_its_secret_from_the_keychain(keychain, tmp_path, monkeypatch):
    chain, _ = keychain
    keys = tmp_path / "keys"
    keys.mkdir()
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    pem = rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption())
    content, old = Fernet.generate_key(), Fernet.generate_key()
    chain.put("content.key", content)
    chain.put("content.key.1", old)
    chain.put("mantle.private.pem", pem)
    chain.put("encryption.key", Fernet.generate_key())
    assert not any(keys.iterdir()), "no secret is on disk"

    from mantle.db import content_tier
    content_tier._KEY_CACHE.clear()
    cipher = content_tier.content_cipher(keys)
    assert Fernet(content).decrypt(cipher.encrypt(b"x")) == b"x"
    assert cipher.decrypt(Fernet(old).encrypt(b"y")) == b"y", "the earlier key still opens"

    from mantle.services import peer_signing
    monkeypatch.setenv("KEYS_DIR", str(keys))
    peer_signing.init()
    assert peer_signing._pem() == pem.decode()

    from prism.trust import key_manager
    key_manager.init_encryption_key(kp.key_ref(keys, "encryption.key"))
    assert key_manager.get_encryption_key() == chain.get("encryption.key").decode()

    from mantle.shard import region
    minted = region.principal_secret(keys, create=True)
    assert chain.get(kp.entry_name(chain, keys, region.SECRET_FILENAME)) == minted
    assert region.principal_secret(keys) == minted
    assert not any(keys.iterdir()), "a minted secret goes to the Keychain, not to disk"

    from mantle.mesh import identity
    monkeypatch.setenv("MANTLE_NODE_ID", "n-1")
    monkeypatch.setenv("EMBER_NODE_ID", "n-1")
    try:
        identity.require(keys)
    except identity.MeshIdentityError as e:
        assert "content.key" not in str(e)


def test_public_files_stay_on_disk_whatever_the_provider(keychain, tmp_path):
    ref = kp.key_ref(tmp_path, "mantle.public.pem")
    assert ref == tmp_path / "mantle.public.pem"
    assert isinstance(kp.key_ref(tmp_path, "content.key"), kp.StoredKey)


def test_with_no_provider_set_a_key_is_its_file(tmp_path, monkeypatch):
    monkeypatch.delenv(kp.PROVIDER_ENV, raising=False)
    assert kp.key_ref(tmp_path, "content.key") == tmp_path / "content.key"
    assert kp.check_usable() is None


def test_an_unknown_provider_or_a_missing_keychain_refuses(monkeypatch):
    monkeypatch.setenv(kp.PROVIDER_ENV, "vault")
    with pytest.raises(kp.KeyProviderError, match="names no key provider"):
        kp.key_ref("/k", "content.key")
    monkeypatch.setenv(kp.PROVIDER_ENV, "keychain")
    kp.use(kp.Keychain(tool="/nonexistent/security"))
    try:
        with pytest.raises(kp.KeyProviderError, match="needs the macOS Keychain"):
            kp.check_usable()
    finally:
        kp.use(None)


def test_a_keyset_moves_into_the_keychain_and_leaves_its_public_files(keychain, tmp_path):
    chain, _ = keychain
    keys = tmp_path / "keys"
    keys.mkdir()
    (keys / "content.key").write_bytes(b"c" * 44)
    (keys / "encryption.key").write_bytes(b"e" * 44)
    (keys / "mantle.public.pem").write_bytes(b"public")
    moved = keys_to_keychain.move(keys, chain, say=lambda *_: None)
    assert moved == ["content.key", "encryption.key"]
    assert sorted(p.name for p in keys.iterdir()) == ["mantle.public.pem"]
    assert chain.get(kp.entry_name(chain, keys, "content.key")) == b"c" * 44


def test_a_key_that_does_not_read_back_whole_stays_on_disk(tmp_path):
    class Lossy(kp.Keychain):
        def get(self, name):
            return b"other"

    keys = tmp_path / "keys"
    keys.mkdir()
    (keys / "content.key").write_bytes(b"c" * 44)
    with pytest.raises(kp.KeyProviderError, match="differs"):
        keys_to_keychain.move(keys, Lossy(run=FakeSecurity(), tool="security"), say=lambda *_: None)
    assert (keys / "content.key").read_bytes() == b"c" * 44


def test_two_keysets_on_one_machine_keep_their_own_entries(keychain, tmp_path):
    """One service, two keys directories (a shard each): each keyset writes and reads its own
    entries, so the second neither overwrites the first's nor reads them as its own."""
    chain, _ = keychain
    one, two = tmp_path / "one", tmp_path / "two"
    kp.write_key(one, "content.key", b"1" * 44)
    assert not kp.key_ref(two, "content.key").exists(), "a fresh keyset reads as empty"
    kp.write_key(two, "content.key", b"2" * 44, exclusive=True)
    assert kp.key_ref(one, "content.key").read_bytes() == b"1" * 44
    assert kp.key_ref(two, "content.key").read_bytes() == b"2" * 44
    assert kp.entry_name(chain, one, "content.key") != kp.entry_name(chain, two, "content.key")


def test_entries_stored_by_bare_name_stay_with_the_keyset_that_first_reads_them(keychain, tmp_path):
    """A machine set up before keysets were told apart holds its keys by bare name: the keyset that
    reads them first keeps them, and any other keyset on the machine sees none of them."""
    chain, _ = keychain
    chain.put("content.key", b"old" * 11)
    one, two = tmp_path / "one", tmp_path / "two"
    assert kp.key_ref(one, "content.key").read_bytes() == b"old" * 11
    assert not kp.key_ref(two, "content.key").exists()
    kp.write_key(two, "content.key", b"2" * 44)
    assert kp.key_ref(one, "content.key").read_bytes() == b"old" * 11
    assert chain.get(kp.LEGACY_OWNER) == kp.keyset_of(one).encode()
