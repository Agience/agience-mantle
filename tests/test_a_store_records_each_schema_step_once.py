"""A store records each schema step it applies: `PRAGMA user_version` holds the last, and `meta`
names each step, the release that applied it and when. A store from a release that recorded none
(0.3.3) applies every step once on its next open; a second open applies nothing. A store a newer
release has upgraded is refused, by the store and by `mantle-serve`, naming that release."""
from __future__ import annotations

import json
import sqlite3

import pytest

from mantle.db import lattice_api as la
from mantle.db import schema
from mantle.scripts import serve


def _open(path):
    return la.LatticeDatabase(str(path), origin="m")


def _meta(path):
    with sqlite3.connect(str(path)) as c:
        rows = dict(c.execute("SELECT k, v FROM meta WHERE k LIKE 'schema.%'").fetchall())
        return c.execute("PRAGMA user_version").fetchone()[0], rows


@pytest.fixture
def counted(monkeypatch):
    runs = []
    steps = tuple((n, name, (lambda conn, run=run, n=n: (runs.append(n), run(conn))))
                  for n, name, run in schema.SCHEMA_STEPS)
    monkeypatch.setattr(schema, "SCHEMA_STEPS", steps)
    return runs


def _as_before_steps(path):
    """The store as 0.3.3 left it: no step recorded and no grant_reach certificate."""
    with sqlite3.connect(str(path)) as c:
        c.execute("DELETE FROM meta WHERE k LIKE 'schema.%' OR k = ?", (schema.GRANT_REACH_BUILT,))
        c.execute("PRAGMA user_version = 0")


def test_a_fresh_store_records_every_step_without_running_one(tmp_path, counted):
    _open(tmp_path / "m.db")
    at, rows = _meta(tmp_path / "m.db")
    assert at == schema.SCHEMA_STEP and counted == []
    for n, name, _ in schema.SCHEMA_STEPS:
        step = json.loads(rows["schema.step.%d" % n])
        assert step["name"] == name and step["fresh"] is True and step["release"]
    assert rows[schema.SCHEMA_RELEASE] == schema.mantle_release()


def test_an_older_store_applies_each_step_once_and_a_second_open_applies_none(tmp_path, counted):
    path = tmp_path / "m.db"
    _open(path)
    _as_before_steps(path)
    _open(path)
    assert counted == [n for n, _, _ in schema.SCHEMA_STEPS]
    at, rows = _meta(path)
    assert at == schema.SCHEMA_STEP
    assert all(json.loads(rows["schema.step.%d" % n])["fresh"] is False
               for n, _, _ in schema.SCHEMA_STEPS)
    _open(path)
    assert counted == [n for n, _, _ in schema.SCHEMA_STEPS], "a second open applies nothing"


def _upgraded_past_this_release(path):
    _open(path)
    with sqlite3.connect(str(path)) as c:
        c.execute("PRAGMA user_version = %d" % (schema.SCHEMA_STEP + 1))
        c.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, '9.9.9')", (schema.SCHEMA_RELEASE,))


def test_a_store_upgraded_by_a_newer_release_is_refused_naming_it(tmp_path):
    path = tmp_path / "m.db"
    _upgraded_past_this_release(path)
    with pytest.raises(schema.StoreTooNew) as e:
        _open(path)
    assert "Mantle 9.9.9" in str(e.value) and "or later" in str(e.value)


def test_mantle_serve_refuses_it_in_one_line_before_starting(tmp_path, monkeypatch, capsys):
    path = tmp_path / "m.db"
    _upgraded_past_this_release(path)
    monkeypatch.setenv("MANTLE_LATTICE_PATH", str(path))
    pytest.importorskip("uvicorn")
    started = []
    import uvicorn
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: started.append(a))
    monkeypatch.setattr("mantle.services.server_lock.hold", lambda path=None: None)
    monkeypatch.setenv("MANTLE_SERVER_LOCK_PARENT", "")
    monkeypatch.setattr("mantle.config.load_env", lambda *a, **k: None)
    assert serve.main([]) == 2
    assert not started
    err = capsys.readouterr().err
    assert "Mantle 9.9.9 or later" in err and "Traceback" not in err
