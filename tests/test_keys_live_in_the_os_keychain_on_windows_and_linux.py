"""On a laptop a shard's secret keys live in the OS keychain: the Windows Credential Manager, the
Secret Service on Linux, the macOS Keychain (`mantle.key_provider`, `MANTLE_KEY_PROVIDER=keychain`).

`mantle-init-keys` puts the secrets there and leaves only the public files in `KEYS_DIR`, and the
shard starts from them and serves. On Windows that runs against the real Credential Manager under a
service name of its own, removed after. On Linux `secret-tool` is stood in by a script on `PATH`
that keeps its items in a file, so it runs with no keyring daemon; the same calls reach the real
Secret Service where one runs.
"""
from __future__ import annotations

import base64
import os
import stat
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import pytest

from mantle import key_provider as kp
from mantle.key_files import SECRET_NAMES

from .test_a_shard_without_origin_logs_no_traceback import _Shard, _work


class FakeSecretTool:
    """`secret-tool` as far as the provider uses it: lookup, store (the value on stdin) and clear."""

    def __init__(self):
        self.items, self.argvs = {}, []

    def __call__(self, argv, input=None, capture_output=True, text=True):
        self.argvs.append(list(argv))
        op, rest = argv[1], argv[2:]
        if op == "store":
            rest = rest[2:]                                   # --label L
        key = tuple(rest)
        if op == "lookup":
            if key not in self.items:
                return subprocess.CompletedProcess(argv, 1, "", "")
            return subprocess.CompletedProcess(argv, 0, self.items[key], "")
        if op == "store":
            self.items[key] = input
            return subprocess.CompletedProcess(argv, 0, "", "")
        if op == "clear":
            self.items.pop(key, None)
            return subprocess.CompletedProcess(argv, 0, "", "")
        return subprocess.CompletedProcess(argv, 1, "", "unknown command")


class FakeWinApi:
    def __init__(self):
        self.items = {}

    def read(self, target):
        return self.items.get(target)

    def write(self, target, user, blob):
        self.items[target] = bytes(blob)

    def delete(self, target):
        self.items.pop(target, None)


def test_a_secret_round_trips_through_the_secret_service_and_never_on_a_command_line():
    fake = FakeSecretTool()
    store = kp.SecretService("svc", run=fake, tool="secret-tool")
    secret = os.urandom(48)
    assert store.get("content.key") is None
    store.put("content.key", secret)
    store.forget()
    assert store.get("content.key") == secret
    assert not any(base64.b64encode(secret).decode() in " ".join(a) for a in fake.argvs)
    assert ["secret-tool", "lookup", "service", "svc", "account", "content.key"] in fake.argvs


def test_a_refused_secret_service_read_is_an_error_not_a_missing_key():
    def refuse(argv, **kw):
        return subprocess.CompletedProcess(argv, 1, "", "Cannot autolaunch D-Bus")
    with pytest.raises(kp.KeyProviderError, match="refused to read"):
        kp.SecretService(run=refuse, tool="secret-tool").get("content.key")


class SilentSecretTool(FakeSecretTool):
    """`secret-tool` where no keyring serves: with no D-Bus session a store fails and says why; with
    a locked keyring a store succeeds and the lookup after it finds nothing. Either way a lookup
    exits 1 and says nothing, as it does for an item that is not there."""

    def __init__(self, locked):
        super().__init__()
        self.locked = locked

    def __call__(self, argv, input=None, capture_output=True, text=True):
        self.argvs.append(list(argv))
        if argv[1] == "store" and not self.locked:
            return subprocess.CompletedProcess(argv, 1, "", "Cannot autolaunch D-Bus without X11 $DISPLAY")
        if argv[1] == "lookup":
            return subprocess.CompletedProcess(argv, 1, "", "")
        return subprocess.CompletedProcess(argv, 0, "", "")


@pytest.mark.parametrize("locked", [False, True], ids=["no-dbus", "locked-keyring"])
def test_a_secret_service_that_cannot_keep_a_key_is_refused_never_read_as_missing(monkeypatch, tmp_path, locked):
    tool = SilentSecretTool(locked)
    store = kp.SecretService("svc", run=tool, tool="secret-tool")
    with pytest.raises(kp.KeyProviderError, match="Secret Service"):
        store.get("content.key")
    monkeypatch.setenv(kp.PROVIDER_ENV, "keychain")
    monkeypatch.setenv(kp.SERVICE_ENV, "svc")
    kp.use(kp.SecretService("svc", run=SilentSecretTool(locked), tool="secret-tool"))
    try:
        with pytest.raises(kp.KeyProviderError, match="Secret Service"):
            kp.check_usable()
        with pytest.raises(kp.KeyProviderError):
            kp.write_key(tmp_path / "keys", "content.key", os.urandom(32), exclusive=True)
    finally:
        kp.use(None)


def test_a_secret_service_that_keeps_a_key_reads_a_missing_one_as_missing():
    store = kp.SecretService("svc", run=FakeSecretTool(), tool="secret-tool")
    assert store.usable() is None
    assert store.get("content.key") is None


def test_two_processes_minting_one_key_at_once_keep_one(tmp_path):
    """Each process has its own store, holding what it read; both have read no key, then both mint
    at once. One stores its key; the other is told the key exists and reads the winner's."""
    import threading
    import time

    class SlowApi(FakeWinApi):
        def write(self, target, user, blob):
            time.sleep(0.05)                                  # widen the window between check and write
            super().write(target, user, blob)

    api, keys = SlowApi(), tmp_path / "keys"
    stores = [kp.WindowsCredentials("svc", api=api) for _ in range(2)]
    for s in stores:
        assert s.get(kp.entry_name(s, keys, "content.key")) is None
    start, outcome = threading.Barrier(2), [None, None]
    minted = [os.urandom(32), os.urandom(32)]

    def mint(i):
        start.wait()
        try:
            kp.mint_key(stores[i], keys, "content.key", minted[i])
            outcome[i] = "stored"
        except FileExistsError:
            outcome[i] = "exists"

    threads = [threading.Thread(target=mint, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(outcome) == ["exists", "stored"], outcome
    kept = minted[outcome.index("stored")]
    for s in stores:
        assert s.get(kp.entry_name(s, keys, "content.key")) == kept


def test_init_keys_refuses_to_write_a_keyset_beside_secret_files_under_the_keychain(monkeypatch, tmp_path):
    from mantle.scripts import dev_init_keys
    monkeypatch.setenv(kp.PROVIDER_ENV, "keychain")
    monkeypatch.delenv(kp.SERVICE_ENV, raising=False)
    api = FakeWinApi()
    kp.use(kp.WindowsCredentials(kp.DEFAULT_SERVICE, api=api))
    try:
        keys = tmp_path / "keys"
        keys.mkdir()
        (keys / "encryption.key").write_bytes(b"an old plaintext secret")
        for force in ([], ["--force"]):
            assert dev_init_keys.main(["--keys-dir", str(keys), *force]) == 1
        assert api.items == {}, "nothing is written to the keychain"
        assert (keys / "encryption.key").read_bytes() == b"an old plaintext secret"
    finally:
        kp.use(None)


def test_a_windows_credential_holds_the_secret_s_own_bytes_and_refuses_one_too_large():
    api = FakeWinApi()
    store = kp.WindowsCredentials("svc", api=api)
    secret = os.urandom(32)
    store.put("content.key", secret)
    assert api.items["svc/content.key"] == secret
    store.forget()
    assert store.get("content.key") == secret
    with pytest.raises(kp.KeyProviderError, match="keeps at most"):
        store.put("mantle.private.pem", b"x" * (kp.WINDOWS_MAX_BLOB + 1))


def test_the_keychain_is_this_platform_s_own_store(monkeypatch):
    for platform, kind in (("darwin", kp.Keychain), ("win32", kp.WindowsCredentials),
                           ("linux", kp.SecretService)):
        monkeypatch.setattr(sys, "platform", platform)
        assert isinstance(kp.native("svc"), kind), platform


def test_a_missing_secret_tool_refuses_at_start(monkeypatch):
    monkeypatch.setenv(kp.PROVIDER_ENV, "keychain")
    kp.use(kp.SecretService(tool="no-such-secret-tool-here"))
    try:
        with pytest.raises(kp.KeyProviderError, match="secret-tool"):
            kp.check_usable()
    finally:
        kp.use(None)


def test_init_keys_puts_each_secret_in_the_keychain_and_only_public_files_on_disk(monkeypatch, tmp_path):
    from mantle.scripts import dev_init_keys
    monkeypatch.setenv(kp.PROVIDER_ENV, "keychain")
    monkeypatch.delenv(kp.SERVICE_ENV, raising=False)
    store = kp.WindowsCredentials(kp.DEFAULT_SERVICE, api=FakeWinApi())
    kp.use(store)
    try:
        keys = tmp_path / "keys"
        assert dev_init_keys.main(["--keys-dir", str(keys)]) == 0
        on_disk = sorted(p.name for p in keys.iterdir())
        assert on_disk == ["authority.manifest.json", "instance.uuid", "keyset.owner", "mantle.public.pem"]
        for name in ("content.key", "encryption.key", "inbound_nonce.secret", "mantle.private.pem"):
            assert store.get(kp.entry_name(store, keys, name)), name
        assert dev_init_keys.verify_keyset(keys) == []
        assert dev_init_keys.main(["--keys-dir", str(keys)]) == 1, "a keyset in the keychain is not overwritten"
    finally:
        kp.use(None)


FAKE_TOOL = '''import json, os, sys
path = os.environ["FAKE_SECRETS"]
items = json.load(open(path)) if os.path.exists(path) else {}
op, rest = sys.argv[1], sys.argv[2:]
if op == "store":
    rest = rest[2:]
key = " ".join(rest)
if op == "lookup":
    if key not in items:
        sys.exit(1)
    sys.stdout.write(items[key]); sys.exit(0)
if op == "store":
    items[key] = sys.stdin.read()
elif op == "clear":
    items.pop(key, None)
json.dump(items, open(path, "w"))
'''


@pytest.fixture
def keychain_env(tmp_path):
    """The environment a shard keeps its keys in this platform's keychain under, and its cleanup."""
    service = "agience-mantle-test-%s" % uuid.uuid4().hex[:12]
    env = {kp.PROVIDER_ENV: "keychain", kp.SERVICE_ENV: service}
    if sys.platform == "win32":
        yield env
        store = kp.WindowsCredentials(service)
        for name in SECRET_NAMES + ("content.key",):
            store.delete(name)
        store.delete(kp.LEGACY_OWNER)
        return
    if sys.platform == "darwin":
        pytest.skip("the macOS Keychain asks the person to allow access")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    tool = bin_dir / "secret-tool"
    tool.write_text("#!%s\n%s" % (sys.executable, FAKE_TOOL))
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    env.update(PATH=str(bin_dir) + os.pathsep + os.environ.get("PATH", ""),
               FAKE_SECRETS=str(tmp_path / "secrets.json"))
    yield env


def test_a_shard_starts_and_serves_from_keys_held_only_in_the_keychain(keychain_env):
    with tempfile.TemporaryDirectory(prefix="shard-") as d:
        root = Path(d)
        shard = _Shard(root, None, extra=keychain_env)
        try:
            names = {p.name for p in (root / "keys").iterdir()}
            assert not names & set(SECRET_NAMES + ("content.key",)), sorted(names)
            assert "keys from the" in shard.log()
            _work(shard)
        finally:
            shard.stop()
            if sys.platform == "win32":                       # the real Credential Manager: leave nothing
                store = kp.WindowsCredentials(keychain_env[kp.SERVICE_ENV])
                for name in SECRET_NAMES + ("content.key",):
                    store.delete(kp.entry_name(store, root / "keys", name))


def test_a_logon_with_no_credential_manager_is_one_plain_line_and_a_non_zero_exit(monkeypatch, tmp_path, capsys):
    # B-9148: a remote session signed in by key has no Credential Manager (error 1312), and mantle-init-keys
    # ended in a traceback naming only the error number.
    from mantle.scripts import dev_init_keys

    class NoLogonApi(FakeWinApi):
        def read(self, target):
            raise kp._WinApi.refused("read", target, 1312)

        def write(self, target, user, blob):
            raise kp._WinApi.refused("store", target, 1312)

    monkeypatch.setenv(kp.PROVIDER_ENV, "keychain")
    monkeypatch.delenv(kp.SERVICE_ENV, raising=False)
    api = NoLogonApi()
    kp.use(kp.WindowsCredentials(kp.DEFAULT_SERVICE, api=api))
    try:
        keys = tmp_path / "keys"
        assert dev_init_keys.main(["--keys-dir", str(keys)]) == 1
        err = capsys.readouterr().err
        assert "Traceback" not in err and api.items == {}
        assert "no Credential Manager in this logon" in err and "desktop session" in err and "KEYS_DIR" in err
        assert err.count("MANTLE_KEY_PROVIDER") == 1 and err.count("keep keys in KEYS_DIR") == 1, err  # B-9177
        with pytest.raises(kp.KeyProviderError, match="no Credential Manager in this logon"):
            kp.check_usable()
    finally:
        kp.use(None)
    assert "(error 5)" in str(kp._WinApi.refused("read", "svc/x", 5)), "a code with no plain meaning keeps its number"
