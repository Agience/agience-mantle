"""A local shard made by Mantle 0.3.3, the release the pilot runs, opens under this release's wheel
with its data intact.

0.3.3's wheel (`fixtures/released/`, built from the `v0.3.3` tag; a released wheel never changes)
is installed in one venv and this tree's wheel in another, both offline over the suite's own
dependencies, as `test_the_installed_wheel_passes_the_pilot_acceptance` installs one. 0.3.3 makes
the keys and the shard and writes artifacts with versions (each with its creation grants); this
release then serves the same data directory, setting owner-only the key file 0.3.3 left readable
by others. Every row 0.3.3 wrote reads the same, every artifact
answers with the same content and versions, and a recall finds the same artifacts. The schema steps
apply once and are recorded; a second start applies none.

0.3.3 recorded no schema step and checks none, so it cannot refuse a directory a later release
upgraded: started on one, it is checked here to serve the same data. A later release refuses a
directory upgraded past it, naming the release needed (`test_a_store_records_each_schema_step_once`).

POSIX only, as the acceptance module is.
"""
from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

from mantle.db import schema

from .test_the_installed_wheel_passes_the_pilot_acceptance import (
    BOOT_S, COLLECTION, _env, _found, _free_port, _indexed, _ok, _run, _suite_path, _wheel)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the acceptance harness is POSIX")

RELEASED = Path(__file__).resolve().parent / "fixtures" / "released" / \
    "agience_mantle-0.3.3-py3-none-any.whl"
WORD = "upgradeheronx"


def _venv(root: Path, name: str, wheel: Path, env: dict) -> Path:
    venv = root / name
    _run([sys.executable, "-m", "venv", venv], root, env)
    py = venv / "bin" / "python"
    own = _run([py, "-c", "import site; print(site.getsitepackages()[0])"], root, env).stdout.strip()
    Path(own, "suite-path.pth").write_text("".join(p + "\n" for p in _suite_path()))
    _run([py, "-m", "pip", "install", "--quiet", "--no-deps", "--no-index", "--ignore-installed",
          wheel], root, env)
    return venv / "bin"


@contextmanager
def _serving(bin_: Path, data: Path, env: dict, token: str, log: Path):
    port = _free_port()
    url = "http://127.0.0.1:%d" % port
    with open(log, "a") as out:
        proc = subprocess.Popen([str(bin_ / "mantle-serve"), "--port", str(port)], cwd=data,
                                env=env, stdout=out, stderr=subprocess.STDOUT,
                                start_new_session=True)
    try:
        deadline = time.monotonic() + BOOT_S
        while True:
            assert proc.poll() is None, "mantle-serve exited %s:\n%s" % (
                proc.returncode, log.read_text()[-4000:])
            try:
                if httpx.get(url + "/health", timeout=5).status_code < 500:
                    break
            except httpx.HTTPError:
                pass
            assert time.monotonic() < deadline, "no answer in %d s:\n%s" % (
                BOOT_S, log.read_text()[-4000:])
            time.sleep(0.5)
        with httpx.Client(base_url=url, headers={"Authorization": "Bearer " + token},
                          timeout=60) as api:
            yield api
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(30)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(30)


def _rows(db: Path, table: str, columns=None):
    with sqlite3.connect("file:%s?mode=ro" % db, uri=True) as c:
        cols = columns or [r[1] for r in c.execute("PRAGMA table_info(%s)" % table)]
        rows = c.execute("SELECT %s FROM %s" % (", ".join(cols), table)).fetchall()
    return cols, sorted(rows, key=repr)


def _schema(db: Path):
    with sqlite3.connect("file:%s?mode=ro" % db, uri=True) as c:
        at = c.execute("PRAGMA user_version").fetchone()[0]
        meta = dict(c.execute("SELECT k, v FROM meta WHERE k LIKE 'schema.%'").fetchall())
        grants = c.execute("SELECT count(*) FROM vertex WHERE ct = ?", (schema.GRANT_CT,)).fetchone()[0]
        has_reach = c.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' "
                              "AND name = 'grant_reach'").fetchone()
        reach = c.execute("SELECT count(*) FROM grant_reach").fetchone()[0] if has_reach else None
    return at, meta, grants, reach


def _read(api, ids):
    out = {}
    for aid in ids:
        got = _ok(api.get("/artifacts/%s" % aid))
        versions = _ok(api.get("/artifacts/%s/versions" % aid))
        listed = versions.get("items") if isinstance(versions, dict) else versions   # `_page`
        out[aid] = (got.get("content"), got.get("content_type"),
                    sorted(v.get("id") for v in listed or []))
    return out


@pytest.fixture(scope="module")
def shard():
    """A shard 0.3.3 wrote, then served once by this release: its paths, both readings and the
    store's rows before and after."""
    assert RELEASED.is_file(), "the 0.3.3 wheel fixture is missing: %s" % RELEASED
    root = Path(tempfile.mkdtemp(prefix="mantle-upgrade-"))
    home, data = root / "home", root / "shard"
    home.mkdir()
    data.mkdir()
    env = _env(home, data / ".data" / "keys")
    # The umask of a person's own shell, which 0.3.3's files were written under on the pilots'
    # machines (a CI user's 002 leaves the keys directory group-writable, which no pilot has).
    umask = os.umask(0o022)
    try:
        old, new = _venv(root, "v033", RELEASED, env), _venv(root, "next", _wheel(), env)
        port = _free_port()
        _run([old / "mantle-init-keys", "--issuer", "http://localhost:%d" % port], data, env)
        token = _run([old / "mantle-token", "--token-only", "--url", "http://127.0.0.1:%d" % port],
                     data, env).stdout.strip()
        log = root / "serve.log"
        with _serving(old, data, env, token, log) as api:
            coll = _ok(api.post("/artifacts", json={"name": "upgrade", "content_type": COLLECTION}))
            ids = [coll["id"]]
            for i in range(3):
                aid = _ok(api.post("/artifacts", json={
                    "container_id": coll["id"], "name": "note %d" % i, "content_type": "text/plain",
                    "content": "first version %d %s" % (i, WORD)}))["id"]
                _ok(api.patch("/artifacts/%s" % aid, json={"content": "second version %d %s" % (i, WORD)}))
                ids.append(aid)
            _indexed(api, ids[-1], WORD)
            before = {"read": _read(api, ids), "found": _found(api, WORD) & set(ids)}
        db = data / ".data" / "mantle-lattice.db"
        assert db.is_file(), "0.3.3 wrote no store at %s" % db
        rows = {t: _rows(db, t) for t in ("vertex", "edge")}
        steps_before = _schema(db)
        keys = data / ".data" / "keys"
        modes = {p.name: p.stat().st_mode & 0o777 for p in keys.iterdir() if p.is_file()}
        with _serving(new, data, env, token, log) as api:
            after = {"read": _read(api, ids), "found": _found(api, WORD) & set(ids)}
        steps_after = _schema(db)
        with _serving(new, data, env, token, log):
            pass
        steps_again = _schema(db)
        after_modes = {p.name: p.stat().st_mode & 0o777 for p in keys.iterdir() if p.is_file()}
        yield {"modes": (modes, after_modes), "root": root, "data": data, "env": env, "token": token, "log": log, "db": db,
               "old": old, "ids": ids, "before": before, "after": after, "rows": rows,
               "steps": (steps_before, steps_after, steps_again)}
    finally:
        os.umask(umask)
        # `root` is under the run's own temporary folder, which the suite removes when it ends. A
        # `shutil.rmtree` here opens the shard's `.data` by its bare name (relative to its parent's
        # descriptor), which the install-root guard reads against the checkout.


def test_every_row_0_3_3_wrote_reads_the_same_under_this_release(shard):
    for table, (cols, rows) in shard["rows"].items():
        _, now = _rows(shard["db"], table, cols)
        missing = set(rows) - set(now)
        assert not missing, "%d %s rows 0.3.3 wrote changed or went: %s" % (
            len(missing), table, sorted(missing, key=repr)[:3])


def test_every_artifact_answers_with_the_same_content_and_versions(shard):
    assert shard["after"]["read"] == shard["before"]["read"]
    assert all(len(v[2]) >= 2 for aid, v in shard["before"]["read"].items()
               if aid != shard["ids"][0]), "each note was written twice, so has two versions"


def test_a_recall_finds_the_same_artifacts(shard):
    assert shard["before"]["found"] == set(shard["ids"][1:])
    assert shard["after"]["found"] == shard["before"]["found"]


def test_the_schema_steps_apply_once_and_are_recorded(shard):
    (at0, meta0, grants, _), (at1, meta1, grants1, reach1), (at2, meta2, _, _) = shard["steps"]
    assert at0 == 0 and not meta0 and shard["steps"][0][3] is None, (
        "0.3.3 records no schema step and has no grant_reach")
    assert at1 == schema.SCHEMA_STEP
    for n, name, _ in schema.SCHEMA_STEPS:
        step = json.loads(meta1["schema.step.%d" % n])
        assert step["name"] == name and step["fresh"] is False
    assert grants1 == grants > 0 and reach1 == grants, "every 0.3.3 grant has its reach row"
    assert (at2, meta2) == (at1, meta1), "a second start applies nothing"


def test_the_key_0_3_3_left_readable_is_owner_only_after_the_first_start(shard):
    before, after = shard["modes"]
    assert before.get("content.key", 0) & 0o004, "0.3.3 leaves content.key readable by others"
    assert after["content.key"] == 0o600


def test_0_3_3_on_the_upgraded_directory_serves_the_same_data(shard):
    """0.3.3 checks no schema step, so it cannot refuse: it is held to serving the data unharmed."""
    with _serving(shard["old"], shard["data"], shard["env"], shard["token"], shard["log"]) as api:
        assert _read(api, shard["ids"]) == shard["before"]["read"]
