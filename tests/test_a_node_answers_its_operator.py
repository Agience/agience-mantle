"""The operational surface a node offers whoever runs it.

`/health` answers readiness with no token. `/openapi.json` names the release it describes. A
backup is a consistent copy taken while the server runs, never a copy of the live file, through
`GET /system/backup` for a platform admin or `python -m mantle.scripts.backup` on the node. A
second server on the same store exits with one line.
"""
from __future__ import annotations

import sqlite3
import threading

import pytest
from fastapi.testclient import TestClient

from mantle.db.seq import LatticeConn
from mantle.services import backup


@pytest.fixture
def client():
    from mantle import main
    return TestClient(main.app, raise_server_exceptions=False)


def test_health_needs_no_token_and_says_ok(client, monkeypatch):
    from mantle import main

    async def ok():
        return {"store_status": True, "status": "ok"}

    monkeypatch.setattr(main, "check_backend_status", ok)
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_health_is_503_while_the_store_does_not_answer(client, monkeypatch):
    from mantle import main

    async def busy():
        return {"store_status": False, "status": "busy", "error": "store reads did not answer in 5s"}

    monkeypatch.setattr(main, "check_backend_status", busy)
    r = client.get("/health")
    assert r.status_code == 503
    assert r.json()["status"] == "busy" and r.headers.get("retry-after")


def test_the_schema_names_the_release_it_describes(client):
    schema = client.get("/openapi.json").json()
    version = client.get("/version").json()["version"]
    assert schema["info"]["version"]
    assert schema["info"]["version"] in (version, "0.0.0+unknown")
    assert "/system/backup" in schema["paths"] and "/system/backup/core" in schema["paths"]


def _store(tmp_path, rows=3):
    db = LatticeConn(str(tmp_path / "mantle-lattice.db"))
    with db.write() as cur:
        cur.execute("CREATE TABLE IF NOT EXISTS t (x)")
        cur.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(rows)])
    return db


def test_a_snapshot_holds_every_committed_row_while_a_write_is_open(tmp_path):
    db = _store(tmp_path)
    taken, release = threading.Event(), threading.Event()

    def long_write():
        with db.write() as cur:
            cur.execute("INSERT INTO t VALUES (99)")
            taken.set()
            release.wait(10)

    th = threading.Thread(target=long_write, daemon=True)
    th.start()
    assert taken.wait(10)
    out = backup.snapshot(tmp_path / "mantle-lattice.db", tmp_path / "copy.db")
    release.set()
    th.join(10)
    with sqlite3.connect(out) as c:
        assert sorted(r[0] for r in c.execute("SELECT x FROM t")) == [0, 1, 2], \
            "the committed rows, not the open write"


def test_a_snapshot_never_replaces_a_file(tmp_path):
    _store(tmp_path)
    (tmp_path / "copy.db").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        backup.snapshot(tmp_path / "mantle-lattice.db", tmp_path / "copy.db")
    assert (tmp_path / "copy.db").read_bytes() == b"keep"


def test_the_backup_command_writes_a_copy(tmp_path, capsys):
    from mantle.scripts import backup as cmd
    _store(tmp_path)
    assert cmd.main(["--store", str(tmp_path / "mantle-lattice.db"),
                     "--to", str(tmp_path / "out.db")]) == 0
    with sqlite3.connect(tmp_path / "out.db") as c:
        assert c.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 3


def test_the_backup_route_is_for_platform_admins(client):
    assert client.get("/system/backup").status_code in (401, 403)


def test_the_backup_route_streams_a_snapshot_to_an_admin(tmp_path, monkeypatch):
    from mantle import main
    from mantle.routers import system_router
    from mantle.services.dependencies import get_auth, get_store_db

    db = _store(tmp_path)

    class Store:
        conn = db

    main.app.dependency_overrides[get_auth] = lambda: object()
    main.app.dependency_overrides[get_store_db] = lambda: Store()
    monkeypatch.setattr(system_router, "require_platform_admin", lambda auth, store: "admin")
    try:
        r = TestClient(main.app).get("/system/backup")
    finally:
        main.app.dependency_overrides.clear()
    assert r.status_code == 200
    out = tmp_path / "got.db"
    out.write_bytes(r.content)
    with sqlite3.connect(out) as c:
        assert c.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 3
    assert not list(tmp_path.glob(".backup-*")), "the snapshot is removed once sent"


def test_a_second_server_on_the_same_store_exits_with_one_line(tmp_path, monkeypatch, capsys):
    from mantle.scripts import serve
    from mantle.services import server_lock

    monkeypatch.setenv("MANTLE_LATTICE_PATH", str(tmp_path / "mantle-lattice.db"))
    def taken(path=None):
        raise RuntimeError("another Mantle server holds it")

    monkeypatch.setattr(server_lock, "hold", taken)
    ran = []
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: ran.append(a))
    assert serve.main([]) == 3
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "already running" in err[0]
    assert not ran
