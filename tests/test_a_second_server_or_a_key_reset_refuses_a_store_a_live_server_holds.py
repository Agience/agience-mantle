"""A second server, or a key reset, refuses to run on a store a live server holds, on every plane.

The server's lock refused a second start only on the production plane; elsewhere it logged and the
second server ran beside the first. `mantle-init-keys --force` wrote a new keyset under a running
server, which kept writing under the keys it had loaded. One rule now holds on every plane, with
`MANTLE_SERVER_LOCK=shared` the one override, and `mantle-serve` takes the lock in its own process,
so its workers start under the lock their parent holds.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from mantle.services import server_lock


@pytest.fixture
def held_by_another_process(tmp_path, monkeypatch):
    path = str(tmp_path / "mantle-lattice.db.server.lock")
    monkeypatch.setenv("MANTLE_SERVER_LOCK_PATH", path)
    monkeypatch.delenv("MANTLE_SERVER_LOCK", raising=False)
    monkeypatch.delenv("MANTLE_SERVER_LOCK_PARENT", raising=False)
    code = ("import sys, time; from mantle.services import server_lock as s\n"
            "s.hold(sys.argv[1]); print('held', flush=True); time.sleep(60)\n")
    other = subprocess.Popen([sys.executable, "-c", code, path], stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline().strip() == "held"
        yield path
    finally:
        other.kill()
        other.wait()


@pytest.mark.parametrize("plane", ["dev", "home", "local", ""])
def test_a_second_server_start_is_refused_off_production(held_by_another_process, monkeypatch, plane):
    monkeypatch.setenv("AGIENCE_PLANE", plane)
    with pytest.raises(RuntimeError, match="MANTLE_SERVER_LOCK=shared"):
        server_lock.take_for_server()


def test_a_worker_whose_parent_holds_the_lock_starts(held_by_another_process, monkeypatch):
    monkeypatch.setenv("MANTLE_SERVER_LOCK_PARENT", str(os.getppid()))
    assert server_lock.take_for_server() is None


def test_a_parent_named_that_is_not_this_process_s_parent_does_not_count(held_by_another_process,
                                                                          monkeypatch):
    monkeypatch.setenv("MANTLE_SERVER_LOCK_PARENT", str(os.getppid() + 1))
    with pytest.raises(RuntimeError):
        server_lock.take_for_server()


def test_a_forced_key_reset_exits_non_zero_while_a_server_holds_the_store(
        held_by_another_process, tmp_path, monkeypatch, capsys):
    from mantle.scripts import dev_init_keys

    monkeypatch.setattr("mantle.config.load_env", lambda *a, **k: None)
    keys = tmp_path / "keys"
    monkeypatch.setenv("MANTLE_SERVER_LOCK_PATH", str(tmp_path / "before.server.lock"))
    assert dev_init_keys.main(["--keys-dir", str(keys), "--issuer", "http://node.test"]) == 0
    before = {f.name: f.read_bytes() for f in keys.iterdir()}
    capsys.readouterr()

    monkeypatch.setenv("MANTLE_SERVER_LOCK_PATH", held_by_another_process)
    assert dev_init_keys.main(["--keys-dir", str(keys), "--issuer", "http://node.test",
                               "--force"]) == 1
    assert "A Mantle server holds" in capsys.readouterr().err
    assert {f.name: f.read_bytes() for f in keys.iterdir()} == before


def test_a_key_reset_with_no_server_running_writes_the_keyset(tmp_path, monkeypatch):
    from mantle.scripts import dev_init_keys

    monkeypatch.setenv("MANTLE_SERVER_LOCK_PATH", str(tmp_path / "free.server.lock"))
    monkeypatch.setattr("mantle.config.load_env", lambda *a, **k: None)
    keys = tmp_path / "keys"
    assert dev_init_keys.main(["--keys-dir", str(keys), "--issuer", "http://node.test"]) == 0
    assert any(keys.iterdir())


@pytest.mark.skipif(os.name == "nt", reason="file modes are POSIX")
def test_a_key_reset_s_lock_check_leaves_the_store_owner_only_under_any_umask(tmp_path, monkeypatch):
    """The lock check is the first write into a new store, before the keys: its directory is 0700
    and the lock 0600 even under a shell umask of 002."""
    from mantle.scripts import dev_init_keys

    store = tmp_path / "shard" / ".data"
    monkeypatch.setenv("MANTLE_SERVER_LOCK_PATH", str(store / "mantle-lattice.db.server.lock"))
    monkeypatch.setattr("mantle.config.load_env", lambda *a, **k: None)
    before = os.umask(0o002)
    try:
        assert dev_init_keys.main(["--keys-dir", str(store / "keys"), "--issuer", "http://node.test"]) == 0
    finally:
        os.umask(before)
    assert store.stat().st_mode & 0o777 == 0o700
    assert (store / "mantle-lattice.db.server.lock").stat().st_mode & 0o777 == 0o600


def test_mantle_serve_holds_the_lock_itself_and_names_itself_to_its_workers(tmp_path, monkeypatch):
    pytest.importorskip("uvicorn")
    from mantle.scripts import serve

    path = str(tmp_path / "serve.server.lock")
    monkeypatch.setenv("MANTLE_SERVER_LOCK_PATH", path)
    monkeypatch.setenv("MANTLE_LATTICE_PATH", str(tmp_path / "mantle-lattice.db"))
    monkeypatch.setenv("MANTLE_SERVER_LOCK_PARENT", "")
    monkeypatch.setattr("mantle.config.load_env", lambda *a, **k: None)
    seen = []
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: seen.append(
        (path in server_lock._HELD, os.environ.get("MANTLE_SERVER_LOCK_PARENT"))))
    try:
        assert serve.main([]) == 0
    finally:
        held = server_lock._HELD.get(path)
        if held is not None:
            server_lock.release(held)
    assert seen == [(True, str(os.getpid()))]
