"""`mantle-doctor` names each way a local shard is unsafe for real data, and passes a safe one.

A shard is built the way a pilot laptop has one: `mantle-init-keys` writes the keyset, the store
is opened (which records its schema step), and content is written under the shard's own key. Each
test then plants one failure (a 0644 key, a listener on every interface, another store's key, an
old schema step, a full disk) and sees the doctor name it on its own line and exit 1. The doctor
only reads, so each test also checks that no file under the data directory changed.
"""
from __future__ import annotations

import hashlib
import os
import socket
import sqlite3
from pathlib import Path

import pytest

from mantle import key_provider as kp
from mantle.db import open_lattice
from mantle.db.content_cache import FileContentCache, shared_content_key
from mantle.scripts import dev_init_keys
from mantle.scripts import doctor

posix_only = pytest.mark.skipif(os.name == "nt", reason="Windows keeps no group or world bits")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _store_content(data: Path, keys: Path, bodies) -> None:
    secret = hashlib.blake2b(kp.key_ref(keys, "content.key").read_bytes().strip(), digest_size=32).digest()
    cache = FileContentCache(str(data / "cas"), key=shared_content_key(secret))
    for body in bodies:
        cache.put("cas/" + hashlib.sha256(body).hexdigest(), body, collection="c")


def _shard(root: Path) -> dict:
    data = root / "data"
    keys = data / "keys"
    data.mkdir(parents=True)
    assert dev_init_keys.main(["--keys-dir", str(keys)]) == 0
    db = data / "mantle-lattice.db"
    L = open_lattice(str(db), origin="test-origin", leaves=16)
    L.artifacts.db.close()
    _store_content(data, keys, [b"first body", b"second body"])
    if os.name != "nt":
        for d, _subs, files in os.walk(data):
            os.chmod(d, 0o700)
        os.chmod(data, 0o700)
    return {"data": data, "keys": keys, "db": db}


def _snapshot(data: Path) -> dict:
    return {str(p): (p.stat().st_mode, p.read_bytes()) for p in sorted(data.rglob("*"))
            if p.is_file() and not p.name.endswith(("-wal", "-shm"))}


@pytest.fixture
def shard(tmp_path):
    return _shard(tmp_path / "a")


def _doctor(shard, capsys, *extra) -> tuple:
    before = _snapshot(shard["data"])
    code = doctor.main(["--path", str(shard["db"]), "--keys-dir", str(shard["keys"]),
                        "--port", str(extra[0] if extra else _free_port()), "--min-free-mb", "1"])
    assert _snapshot(shard["data"]) == before, "the doctor changed a file under the data directory"
    lines = capsys.readouterr().out.splitlines()
    return code, {ln.split(":")[0]: ln for ln in lines if ln.startswith(("PASS", "FAIL"))}


def test_a_clean_shard_passes_every_line(shard, capsys):
    with socket.socket() as srv:                      # a server on loopback, as mantle-serve binds
        srv.bind(("127.0.0.1", 0))
        srv.listen()
        code, lines = _doctor(shard, capsys, srv.getsockname()[1])
    assert code == 0, lines
    assert set(lines) == {"PASS key files", "PASS bind", "PASS keys match the store",
                          "PASS schema", "PASS free disk"}, lines


class DictStore:
    """A key provider's secret store kept in a dict, as `key_provider.use` installs one."""

    kind, service = "test store", kp.DEFAULT_SERVICE

    def __init__(self):
        self.items = {}

    def get(self, name):
        return self.items.get(name)

    def put(self, name, value):
        self.items[name] = bytes(value)

    def forget(self):
        pass


def test_a_shard_whose_keys_are_in_the_keychain_passes_every_line(tmp_path, capsys, monkeypatch):
    """B-9016: under MANTLE_KEY_PROVIDER=keychain no content.key file is on disk, and the doctor
    read only the file, so the Windows quickstart's check step printed a FAIL on a sound shard. It
    reads the key where the server does, through the provider."""
    monkeypatch.setenv(kp.PROVIDER_ENV, "keychain")
    kp.use(DictStore())
    try:
        keychain_shard = _shard(tmp_path / "k")
        assert not (keychain_shard["keys"] / "content.key").exists()
        with socket.socket() as srv:
            srv.bind(("127.0.0.1", 0))
            srv.listen()
            code, lines = _doctor(keychain_shard, capsys, srv.getsockname()[1])
    finally:
        kp.use(None)
    assert code == 0, lines
    assert lines["PASS keys match the store"].startswith("PASS keys match the store: test store:"), lines


@posix_only
def test_a_key_others_can_read_fails(shard, capsys):
    os.chmod(shard["keys"] / "content.key", 0o644)
    code, lines = _doctor(shard, capsys)
    assert code == 1
    assert "FAIL key files" in lines
    assert "chmod 600 %s" % (shard["keys"] / "content.key") in lines["FAIL key files"]


@posix_only
def test_a_data_directory_others_can_enter_fails(shard, capsys):
    os.chmod(shard["data"], 0o755)
    code, lines = _doctor(shard, capsys)
    assert code == 1
    assert "chmod 700 %s" % shard["data"] in lines["FAIL key files"]


def test_a_server_on_every_interface_fails(shard, capsys):
    outside = doctor.outside_addresses()
    if not outside:
        pytest.skip("this machine has no address beyond loopback to listen on")
    with socket.socket() as srv:
        srv.bind(("0.0.0.0", 0))
        srv.listen()
        code, lines = _doctor(shard, capsys, srv.getsockname()[1])
    assert code == 1
    assert "FAIL bind" in lines
    assert "no --host" in lines["FAIL bind"]


def test_a_key_from_another_store_fails(shard, tmp_path, capsys):
    other = _shard(tmp_path / "b")
    content_key = shard["keys"] / "content.key"
    os.chmod(content_key, 0o600)
    content_key.write_bytes((other["keys"] / "content.key").read_bytes())
    code, lines = _doctor(shard, capsys)
    assert code == 1
    assert "FAIL keys match the store" in lines
    assert "not the key this store was written with" in lines["FAIL keys match the store"]


def test_an_old_schema_fails(shard, capsys):
    conn = sqlite3.connect(str(shard["db"]))
    conn.execute("PRAGMA user_version = 0")
    conn.commit()
    conn.close()
    code, lines = _doctor(shard, capsys)
    assert code == 1
    assert "FAIL schema" in lines
    assert "schema step 0" in lines["FAIL schema"]
    assert "start mantle-serve once" in lines["FAIL schema"]


def test_a_schema_newer_than_this_release_fails(shard, capsys):
    from mantle.db import schema
    conn = sqlite3.connect(str(shard["db"]))
    conn.execute("PRAGMA user_version = %d" % (schema.SCHEMA_STEP + 1))
    conn.commit()
    conn.close()
    code, lines = _doctor(shard, capsys)
    assert code == 1
    assert "upgraded by Mantle" in lines["FAIL schema"]


def test_low_disk_fails(shard, capsys, monkeypatch):
    real = doctor.shutil.disk_usage

    def nearly_full(path):
        u = real(path)
        return type(u)(u.total, u.total - 100 * 1024 * 1024, 100 * 1024 * 1024)

    monkeypatch.setattr(doctor.shutil, "disk_usage", nearly_full)
    before = _snapshot(shard["data"])
    code = doctor.main(["--path", str(shard["db"]), "--keys-dir", str(shard["keys"]),
                        "--port", str(_free_port())])
    assert _snapshot(shard["data"]) == before
    lines = capsys.readouterr().out
    assert code == 1
    assert "FAIL free disk: 100 MB free" in lines and "below the 512 MB reserve" in lines


def test_no_store_is_refused_and_none_is_made(tmp_path, capsys):
    missing = tmp_path / "nothing" / "mantle-lattice.db"
    assert doctor.main(["--path", str(missing)]) == 2
    assert not missing.exists()
