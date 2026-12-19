"""Pilots A14 and A9, on the core: a local shard's keys and store are its owner's alone, it listens on
this machine only, and a second server on the same data says so in one line.

The pilot measured the old release: `content.key` was written 0644 beside 0600 secrets, the data
directory 0755, and the lattice and `cas/` under the shell's umask; `mantle-serve` bound 0.0.0.0; and
a second server on the same data exited with an ERROR and a whole startup log. Here a fresh keyset is
written under a loose umask, the core's own key (`core.key`) and store file are made as
`mantle-serve` makes them, and the server's own entry point is asked to start twice.
"""
from __future__ import annotations

import asyncio
import os
import stat
from pathlib import Path

import pytest

from mantle import key_files
from mantle.core.seal import KEY_NAME, make_secret
from mantle.core.store import Store
from mantle.scripts import dev_init_keys, serve

posix = pytest.mark.skipif(os.name == "nt", reason="file modes are POSIX")


def _mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


@pytest.fixture
def loose_umask():
    old = os.umask(0o022)
    yield
    os.umask(old)


@posix
def test_a_fresh_shard_s_secrets_are_owner_only_in_owner_only_directories(tmp_path, loose_umask):
    keys = tmp_path / "data" / "keys"
    assert dev_init_keys.main(["--keys-dir", str(keys)]) == 0
    make_secret(str(keys))
    for name in ("content.key", "encryption.key", "mantle.private.pem", KEY_NAME):
        assert _mode(keys / name) == 0o600, name
    for d in (keys, tmp_path / "data"):
        assert _mode(d) == 0o700, d
    assert key_files.exposed(keys) == []


@posix
def test_the_core_s_store_is_owner_only_under_the_server_s_umask(tmp_path, monkeypatch):
    seen = []

    def run(target, **options):
        # What the server writes from here on: the core's directory and store file.
        data = tmp_path / "data"
        data.mkdir()
        Store(str(data / "mantle-core.db")).close()
        seen.extend([_mode(data), _mode(data / "mantle-core.db")])

    monkeypatch.setattr("uvicorn.run", run)
    monkeypatch.delenv("MANTLE_WORKERS", raising=False)
    old = os.umask(0o022)
    try:
        assert serve.main(["--port", "0"]) == 0
    finally:
        os.umask(old)
    assert seen == [0o700, 0o600]


@posix
def test_the_server_refuses_to_start_on_a_key_others_can_read(tmp_path, loose_umask, monkeypatch):
    """The app's own start-up, on a keyset whose `content.key` others can write: it stops before
    it takes the server's lock or loads a key."""
    from mantle import main
    from mantle.services import server_lock

    keys = tmp_path / "keys"
    assert dev_init_keys.main(["--keys-dir", str(keys)]) == 0
    os.chmod(keys / "content.key", 0o646)
    monkeypatch.setenv("KEYS_DIR", str(keys))
    monkeypatch.setenv("MANTLE_LATTICE_PATH", str(tmp_path / "data" / "mantle.db"))
    monkeypatch.delenv(key_files.MODE_ENV, raising=False)
    taken = []
    monkeypatch.setattr(server_lock, "take_for_server", lambda *a, **k: taken.append(a))

    async def start():
        async with main.lifespan(main.app):
            pass

    with pytest.raises(key_files.KeyFilesExposed, match=r"content.key \(0646\)"):
        asyncio.run(start())
    assert not taken, "the start stopped before the server took its lock"


def test_the_server_listens_on_this_machine_only_unless_told(monkeypatch):
    """`mantle-serve` itself, with uvicorn stood in: it binds loopback, and another address only
    when `--host` names it."""
    from mantle.services import server_lock

    monkeypatch.setattr(server_lock, "hold", lambda path=None: None)
    monkeypatch.delenv(server_lock.PARENT_SETTING, raising=False)
    monkeypatch.delenv("MANTLE_WORKERS", raising=False)
    hosts = []
    monkeypatch.setattr("uvicorn.run", lambda target, **options: hosts.append(options["host"]))
    old = os.umask(0o022)
    try:
        assert serve.main(["--port", "0"]) == 0
        assert serve.main(["--port", "0", "--host", "0.0.0.0"]) == 0
    finally:
        os.umask(old)
    assert hosts == ["127.0.0.1", "0.0.0.0"]


def test_a_second_server_on_the_same_data_says_so_in_one_line(monkeypatch, capsys):
    from mantle.services import server_lock

    def taken(path=None):
        raise RuntimeError("another Mantle server holds it")
    monkeypatch.setattr(server_lock, "hold", taken)
    started = []
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: started.append(a))
    assert serve.main([]) == 3
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "already running" in err[0], err
    assert not started
