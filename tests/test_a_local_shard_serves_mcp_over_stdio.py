"""A local shard serves MCP over stdio for a desktop client: `mantle-mcp --data-dir` starts the node
in its own process, answers one JSON-RPC message per line on stdin with one line on stdout, as the
local operator, and listens on no network port while it runs.

The command runs as a subprocess over a fresh data directory and keyset, with none of this test
process's node settings, as a desktop client would start it."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

linux = pytest.mark.skipif(not Path("/proc/net/tcp").exists(), reason="reads /proc for sockets")


def _env(home: Path) -> dict:
    keep = {k: v for k, v in os.environ.items()
            if k not in ("KEYS_DIR",) and not k.startswith(("MANTLE_", "AGIENCE_", "ORIGIN_"))}
    import mantle
    src = str(Path(mantle.__file__).resolve().parents[1])     # the code under test, not an install
    path = os.pathsep.join([src] + [p for p in keep.get("PYTHONPATH", "").split(os.pathsep) if p])
    return {**keep, "HOME": str(home), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": path}


class Client:
    """A desktop client's side of the stdio transport: one message per line each way."""

    def __init__(self, data: Path, home: Path):
        env = _env(home)
        subprocess.run([sys.executable, "-m", "mantle.scripts.dev_init_keys",
                        "--keys-dir", str(data / ".data" / "keys")],
                       check=True, capture_output=True, env=env)
        # Its log to a file, not a pipe: a pipe nobody reads fills and blocks the server.
        self.log = data / "mcp.log"
        with open(self.log, "w") as log:
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "mantle.scripts.mcp_stdio", "--data-dir", str(data)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                env=env, cwd=str(data))
        self.n = 0

    def ask(self, method: str, params: dict | None = None) -> dict:
        self.n += 1
        msg = {"jsonrpc": "2.0", "id": self.n, "method": method}
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        assert line, "mantle-mcp ended: " + self.log.read_text(errors="replace")[-3000:]
        got = json.loads(line)
        assert got.get("id") == self.n, got
        return got

    def tell(self, method: str) -> None:
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method}) + "\n")
        self.proc.stdin.flush()

    def call(self, name: str, arguments: dict) -> dict:
        got = self.ask("tools/call", {"name": name, "arguments": arguments})
        assert "result" in got and not got["result"].get("isError"), got
        return got["result"]

    def close(self) -> int:
        self.proc.stdin.close()
        try:
            return self.proc.wait(timeout=60)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()


@pytest.fixture
def client(tmp_path):
    data = tmp_path / "shard"
    data.mkdir()
    c = Client(data, tmp_path / "home")
    yield c
    if c.proc.poll() is None:
        c.close()


def _text(result: dict) -> str:
    return " ".join(b.get("text", "") for b in result.get("content") or [])


def test_a_client_lists_the_tools_writes_an_artifact_and_recalls_it(client):
    init = client.ask("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                     "clientInfo": {"name": "desktop", "version": "1"}})
    assert init["result"]["serverInfo"]["name"]
    client.tell("notifications/initialized")                    # a notification: no answer
    tools = {t["name"] for t in client.ask("tools/list")["result"]["tools"]}
    assert {"create_artifact", "recall"} <= tools

    # Recall reads the title, description and tags, never the body.
    made = client.call("create_artifact", {"content": "notes from stdio",
                                           "name": "the vermilionquartz note"})
    made_id = (made.get("structuredContent") or json.loads(_text(made)))["id"]
    found = client.call("recall", {"query_text": "vermilionquartz"})
    assert made_id in json.dumps(found), "recall did not find what the same client wrote"
    assert client.close() == 0


def test_a_line_that_is_not_json_gets_a_parse_error_and_the_server_goes_on(client):
    client.proc.stdin.write("not json\n")
    client.proc.stdin.flush()
    got = json.loads(client.proc.stdout.readline())
    assert got["error"]["code"] == -32700
    assert client.ask("ping")["result"] == {}


def _listening(pid: int) -> list:
    """The network sockets process `pid` listens on (TCP in LISTEN, or any bound UDP)."""
    inodes = set()
    for fd in Path("/proc/%d/fd" % pid).iterdir():
        try:
            target = os.readlink(fd)
        except OSError:
            continue
        if target.startswith("socket:["):
            inodes.add(target[8:-1])
    found = []
    for table in ("tcp", "tcp6", "udp", "udp6"):
        path = Path("/proc/net") / table
        if not path.exists():
            continue
        for row in path.read_text().splitlines()[1:]:
            cols = row.split()
            if cols[9] in inodes and (table.startswith("udp") or cols[3] == "0A"):
                found.append((table, cols[1]))
    return found


@linux
def test_it_listens_on_no_network_port(client):
    client.ask("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                              "clientInfo": {"name": "desktop", "version": "1"}})
    client.call("create_artifact", {"content": "a note", "name": "n"})
    time.sleep(0.2)
    assert _listening(client.proc.pid) == []


def test_it_will_not_start_without_a_keyset(tmp_path):
    data = tmp_path / "empty"
    data.mkdir()
    done = subprocess.run([sys.executable, "-m", "mantle.scripts.mcp_stdio", "--data-dir", str(data)],
                          input="", capture_output=True, text=True, env=_env(tmp_path / "home"),
                          timeout=120)
    assert done.returncode == 2, done.stderr[-2000:]
    assert "mantle-init-keys" in done.stderr
    assert done.stdout == "", "stdout carries the protocol alone"
