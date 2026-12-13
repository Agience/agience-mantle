"""A single-operator shard runs without Origin, and its log stays readable.

A shard set up as the README sets one up (`mantle-init-keys`, `mantle-serve`, `mantle-token`) names
no authority, so it calls none and logs nothing about one. A shard that names an Origin which is
not running (a laptop off the network) keeps working: reads and writes go on, each change to reach
is written without a receipt and says so, and the background loops that call Origin log one line
when it stops answering, not a traceback every few seconds.
"""
from __future__ import annotations

import json
import logging
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

SRC = str(Path(__file__).resolve().parents[1] / "src")


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class _Shard:
    def __init__(self, root: Path, origin: str | None, extra: dict | None = None):
        self.root = root
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("ORIGIN", "AUTHORITY", "MANTLE_", "AGIENCE_", "CONTENT_",
                                    "EMBER_", "PYTEST"))}
        # The shard's own source first, then whatever path the suite runs with (a sibling or
        # dependency that is on the path rather than installed).
        env.update(PYTHONPATH=os.pathsep.join(p for p in (SRC, os.environ.get("PYTHONPATH")) if p),
                   AGIENCE_BASE_DIR=str(root), KEYS_DIR=str(root / "keys"),
                   MANTLE_LATTICE_PATH=str(root / "mantle.db"), MANTLE_CELL_STORE="file",
                   MANTLE_SSE_STORE="file", AWS_EC2_METADATA_DISABLED="true",
                   PYTHONUNBUFFERED="1")
        if origin:
            env["ORIGIN_URI"] = origin
        env.update(extra or {})
        self.env = env
        py = sys.executable
        subprocess.run([py, "-m", "mantle.scripts.dev_init_keys", "--keys-dir", str(root / "keys")],
                       env=env, check=True, capture_output=True)
        self.token = subprocess.run(
            [py, "-m", "mantle.scripts.dev_mint_token", "--keys-dir", str(root / "keys"),
             "--token-only"], env=env, check=True, capture_output=True, text=True).stdout.strip()
        self.port = _free_port()
        self.log_path = root / "serve.log"
        self._log = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen([py, "-m", "mantle.scripts.serve", "--port", str(self.port)],
                                     env=env, stdout=self._log, stderr=subprocess.STDOUT)
        self.base = f"http://127.0.0.1:{self.port}"
        deadline = time.monotonic() + 120
        while True:
            try:
                urllib.request.urlopen(self.base + "/health", timeout=2)
                break
            except Exception:
                if self.proc.poll() is not None or time.monotonic() > deadline:
                    raise AssertionError("the shard did not start:\n" + self.log())
                time.sleep(0.3)

    def call(self, method: str, path: str, body=None):
        req = urllib.request.Request(
            self.base + path, method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": "Bearer " + self.token, "Content-Type": "application/json",
                     "Accept": "application/json, text/event-stream"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.status, json.loads(resp.read() or b"null")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", "replace")

    def tool(self, name: str, arguments: dict) -> dict:
        status, answer = self.call("POST", "/mcp", {
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": arguments}})
        assert status == 200 and "result" in answer, answer
        return json.loads(answer["result"]["content"][0]["text"])

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(10)
        self._log.close()

    def log(self) -> str:
        if not self._log.closed:
            self._log.flush()
        return self.log_path.read_text(encoding="utf-8", errors="replace")


@pytest.fixture
def shard_dir():
    with tempfile.TemporaryDirectory(prefix="shard-") as d:
        yield Path(d)


def _work(shard: _Shard) -> None:
    status, _ = shard.call("GET", "/artifacts/visible")
    assert status == 200
    # Recall reads the title, description and tags, never the body.
    made = shard.tool("create_artifact", {"name": "Kickoff: the lexical arm ships first",
                                          "content_type": "text/markdown",
                                          "content": "We agreed on the order."})
    found = shard.tool("search", {"query": "lexical arm"})
    assert made["id"] in {r["id"] for r in found["results"]}


def test_a_shard_that_names_no_origin_calls_none_and_logs_no_traceback(shard_dir):
    shard = _Shard(shard_dir, origin=None)
    try:
        _work(shard)
        time.sleep(6)  # past a ledger feed interval, had one started
    finally:
        shard.stop()
    log = shard.log()
    assert "Traceback" not in log, log
    assert "authority ledger: record" not in log and "ALARM" not in log
    assert "Origin" not in "\n".join(line for line in log.splitlines() if "WARNING" in line or "ERROR" in line)


def test_a_shard_whose_origin_is_down_keeps_working_and_logs_no_traceback(shard_dir):
    down = f"http://127.0.0.1:{_free_port()}"
    shard = _Shard(shard_dir, origin=down)
    try:
        _work(shard)
        time.sleep(12)  # two ledger feed intervals at least
    finally:
        shard.stop()
    log = shard.log()
    assert "Traceback" not in log, log
    assert "authority ledger: record" in log
    assert sum("authority ledger feed: Origin is unreachable" in line for line in log.splitlines()) == 1


# -- the reporting, unit by unit ------------------------------------------------------------------


def test_an_outage_is_one_line_until_origin_answers_again(caplog):
    from mantle.clients.origin_key_share_client import OriginUnreachable
    from mantle.services.authority_ledger import _Outage

    outage = _Outage("authority ledger feed")
    with caplog.at_level(logging.INFO, logger="mantle.services.authority_ledger"):
        for _ in range(5):
            outage.failed(OriginUnreachable("Origin is unreachable (ConnectError)"))
        outage.answered()
        outage.answered()
        outage.failed(OriginUnreachable("Origin is unreachable (ConnectError)"))
    lines = [r.getMessage() for r in caplog.records]
    assert lines == [
        "authority ledger feed: Origin is unreachable (ConnectError); tried again each interval, "
        "and logged again when it answers",
        "authority ledger feed: Origin answers again",
        "authority ledger feed: Origin is unreachable (ConnectError); tried again each interval, "
        "and logged again when it answers",
    ]
    assert not any(r.exc_info for r in caplog.records)


@pytest.mark.parametrize("error", ["refused", "fault"])
def test_any_other_failure_keeps_its_traceback_each_time(caplog, error):
    from mantle.clients.origin_key_share_client import AuthorityRefused
    from mantle.services.authority_ledger import _Outage

    exc = AuthorityRefused(403, "no") if error == "refused" else KeyError("cursor")
    outage = _Outage("authority ledger feed")
    with caplog.at_level(logging.WARNING, logger="mantle.services.authority_ledger"):
        for _ in range(2):
            try:
                raise exc
            except Exception as raised:  # noqa: BLE001
                outage.failed(raised)
    assert len(caplog.records) == 2 and all(r.exc_info for r in caplog.records)
