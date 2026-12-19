"""After an erase, no file of the shard holds a byte of what the erased artifact's rows held.

A node from this tree is started the way the README starts a local shard (`AGIENCE_BASE_DIR`,
`KEYS_DIR` and `MANTLE_LATTICE_PATH` inside one data directory), so the store, its WAL and SHM, the
CAS, the search index and the cells all live under it. An artifact is written in three versions,
linked into a second collection and indexed, then erased through `DELETE /artifacts/{id}` while
the node serves. The node is stopped, and every file under the data directory but the keyset is
read in plain bytes.

Bodies and names are encrypted at rest, so a marker word in the body is never in a file even
before the erase: looking for it proves nothing. What the scan looks for is what the store held
for this artifact: each long token of each version row's stored document (its ciphertext and its
content addresses) that no other row holds. Before the erase every one of them is in a file, which
shows the scan sees them; after it, none may be. With `secure_delete` off, freed cells keep them
(`test_the_scan_finds_what_a_store_without_secure_delete_leaves`).
"""
from __future__ import annotations

import os
import re
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the node is stopped by its process group")

REPO = Path(__file__).resolve().parents[1]
COLLECTION = "application/vnd.agience.collection+json"
WORD = "erasewrenkestrelx"
BOOT_S = 180
INDEX_S = 120

#: Runs one of Mantle's console scripts from this tree: `-c LAUNCH MODULE ARGS...`, with
#: `secure_delete` turned off when the environment asks.
LAUNCH = (
    "import importlib, os, sys\n"
    "if os.environ.get('ERASE_TEST_SECURE_DELETE_OFF'):\n"
    "    import mantle.db.schema as s\n"
    "    s.PRAGMAS[:] = ['PRAGMA secure_delete=OFF' if p == 'PRAGMA secure_delete=ON' else p\n"
    "                    for p in s.PRAGMAS]\n"
    "mod = sys.argv[1]\n"
    "sys.argv = [mod] + sys.argv[2:]\n"
    "importlib.import_module(mod).main()\n"
)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Node:
    """A node from this tree serving a fresh data directory."""

    def __init__(self, root: Path, *, secure_delete: bool = True):
        self.data = root / "shard"
        self.store = self.data / ".data" / "mantle.db"
        keys = self.data / ".data" / "keys"
        self.data.mkdir(parents=True)
        env = {k: v for k, v in os.environ.items()
               if k != "KEYS_DIR" and not k.startswith(("MANTLE_", "AGIENCE_", "ORIGIN_"))}
        env.update(PYTHONPATH=os.pathsep.join([str(REPO / "src")] + [
                       p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]),
                   AGIENCE_BASE_DIR=str(self.data), KEYS_DIR=str(keys),
                   MANTLE_LATTICE_PATH=str(self.store), MANTLE_LEXICAL_BODY="full",
                   HOME=str(root), PYTHONDONTWRITEBYTECODE="1")
        if not secure_delete:
            env["ERASE_TEST_SECURE_DELETE_OFF"] = "1"
        self.env = env
        port = _free_port()
        self.url = "http://127.0.0.1:%d" % port
        self._run("mantle.scripts.dev_init_keys", "--issuer", "http://localhost:%d" % port)
        token = self._run("mantle.scripts.dev_mint_token", "--token-only", "--url", self.url).strip()
        self.log_path = root / "serve.log"
        self._log = self.log_path.open("w")
        self.proc = subprocess.Popen(
            [sys.executable, "-c", LAUNCH, "mantle.scripts.serve", "--port", str(port)],
            cwd=self.data, env=env, stdout=self._log, stderr=subprocess.STDOUT,
            start_new_session=True)
        deadline = time.monotonic() + BOOT_S
        while True:
            assert self.proc.poll() is None, "the node exited:\n" + self._tail()
            try:
                if httpx.get(self.url + "/health", timeout=5).status_code < 500:
                    break
            except httpx.HTTPError:
                pass
            assert time.monotonic() < deadline, "the node did not answer in %d s:\n%s" % (
                BOOT_S, self._tail())
            time.sleep(0.5)
        self.api = httpx.Client(base_url=self.url, headers={"Authorization": "Bearer " + token},
                                timeout=60)

    def _run(self, module: str, *args: str) -> str:
        proc = subprocess.run([sys.executable, "-c", LAUNCH, module, *args], cwd=self.data,
                              env=self.env, capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0, "%s failed:\n%s" % (module, proc.stderr[-3000:])
        return proc.stdout

    def _tail(self) -> str:
        return self.log_path.read_text(errors="replace")[-4000:]

    def stop(self) -> None:
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                os.killpg(self.proc.pid, signal.SIGKILL)
        self.api.close()
        self._log.close()


def _ok(r: httpx.Response) -> dict:
    assert r.status_code < 300, "%s %s answered %d: %s" % (
        r.request.method, r.request.url.path, r.status_code, r.text[:2000])
    return r.json()


def _found(api, word: str) -> set:
    hits = _ok(api.post("/artifacts/recall", json={"query_text": word, "state": "live",
                                                   "size": 50}))["hits"]
    return {h.get("id") for h in hits} | {h.get("root_id") for h in hits}


def _written(node: _Node) -> str:
    """An artifact in three versions, linked into a second collection and indexed: its id."""
    api = node.api
    shelf = _ok(api.post("/artifacts", json={"name": "shelf", "content_type": COLLECTION}))["id"]
    other = _ok(api.post("/artifacts", json={"name": "other", "content_type": COLLECTION}))["id"]
    aid = _ok(api.post("/artifacts", json={"container_id": shelf, "name": "note " + WORD,
                                           "content": "first " + WORD,
                                           "content_type": "text/plain"}))["id"]
    _ok(api.patch("/artifacts/%s" % aid, json={"content": "second " + WORD}))
    _ok(api.patch("/artifacts/%s" % aid, json={"content": "third " + WORD}))
    _ok(api.post("/artifacts/memberships", json={"artifact_ids": [aid], "add": [other]}))
    deadline = time.monotonic() + INDEX_S
    while aid not in _found(api, WORD):
        assert time.monotonic() < deadline, "%s was not indexed within %d s" % (aid, INDEX_S)
        time.sleep(1)
    return aid


def _held(store: Path, aid: str) -> list:
    """Each token of 48 or more characters in the stored documents of `aid`'s versions that no
    other row's document holds: its ciphertext and content addresses."""
    con = sqlite3.connect("file:%s?mode=ro" % store, uri=True)
    try:
        mine = [d or "" for (d,) in con.execute(
            "SELECT doc FROM vertex WHERE root_id = ? OR id = ?", (aid, aid))]
        others = "\n".join(d or "" for (d,) in con.execute(
            "SELECT doc FROM vertex WHERE NOT (root_id = ? OR id = ?)", (aid, aid)))
    finally:
        con.close()
    assert len(mine) >= 3, "the store holds %d versions of %s, not three" % (len(mine), aid)
    return sorted({t[:64] for d in mine for t in re.findall(r"[A-Za-z0-9+/=_-]{48,}", d)
                   if t not in others})


def _files_holding(data: Path, needles: list) -> dict:
    """{file: count} of the needles each file under `data` holds, the keyset left out."""
    out = {}
    for p in sorted(data.rglob("*")):
        if p.is_file() and "keys" not in p.relative_to(data).parts:
            raw = p.read_bytes()
            n = sum(1 for x in needles if x.encode() in raw)
            if n:
                out[str(p.relative_to(data))] = n
    return out


def _erased(tmp_path: Path, *, secure_delete: bool) -> tuple:
    """`(needles, holders before the erase, holders after the erase and the stop, the change
    feed's rows about the artifact)`."""
    node = _Node(tmp_path, secure_delete=secure_delete)
    try:
        aid = _written(node)
        needles = _held(node.store, aid)
        assert needles, "the store holds no token of %s's versions to look for" % aid
        before = _files_holding(node.data, needles)
        _ok(node.api.delete("/artifacts/%s" % aid))
        assert aid not in _found(node.api, WORD), "a recall still finds the erased artifact"
    finally:
        node.stop()
    from mantle.events.row_feed import KeptLog
    from mantle.events.row_feed import CORE_ORIGIN, RowFeed
    con = sqlite3.connect(str(node.store))
    try:
        reader = type("_Conn", (), {"read": lambda self: con})()
        feed = RowFeed(reader, kept=KeptLog(reader, CORE_ORIGIN, ensure=False))
        feed = [(e.name, e.payload) for e in feed.read_since(None, limit=100_000)
                if e.artifact_id == aid]
    finally:
        con.close()
    return needles, before, _files_holding(node.data, needles), feed


def test_after_an_erase_no_file_of_the_shard_holds_the_erased_rows_bytes(tmp_path):
    needles, before, after, feed = _erased(tmp_path, secure_delete=True)
    assert sum(before.values()) >= len(needles), (
        "before the erase the files held %s of %d tokens, so the scan cannot see them" % (
            before, len(needles)))
    assert not after, "after the erase these files still hold the erased rows' bytes: %s" % after
    assert feed, "the change feed holds no entry for the erased artifact"
    assert all(name == "artifact.deleted" and not payload for name, payload in feed), (
        "the change feed still serves more of the erased artifact than its tombstone: %s" % feed)


def test_the_scan_finds_what_a_store_without_secure_delete_leaves(tmp_path):
    _needles, _before, after, _feed = _erased(tmp_path, secure_delete=False)
    assert after, "with secure_delete off the freed cells kept nothing, so the scan proves nothing"
