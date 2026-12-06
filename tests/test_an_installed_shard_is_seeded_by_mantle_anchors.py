"""A shard installed from the wheel switches semantic search on with its own command:
`mantle-anchors load` admits a small AnchorSet into a fresh shard, `/status` then reports it
provisioned, and a recall that carries a vector answers in score order, not coverage order.

The wheel is built from this tree and installed into a directory of its own with its entry points,
and every step runs the installed commands as an operator types them: `mantle-init-keys`,
`mantle-anchors`, `mantle-serve` and `mantle-token`. While no set is loaded, `/status` names the command.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from mantle.search.anchors.anchorset import AnchorSet

from .test_the_installed_wheel_passes_the_pilot_acceptance import _suite_path
from .test_wheel_ships_its_data import _wheel

MODEL = "hf:test@1.0"
DIM = 16


def _installed(tmp: Path) -> Path:
    """The wheel's files and commands, installed under ``tmp`` (its dependencies are this
    environment's): the directory that holds the commands. The install runs through a fresh venv's
    pip, as the pilot acceptance test's does, since the suite's own interpreter may have none."""
    target, venv = tmp / "site", tmp / "pip-venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True, capture_output=True)
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run([str(py), "-m", "pip", "install", "-q", "--no-deps", "--no-index",
                    "--target", str(target), str(_wheel())], check=True, capture_output=True)
    for d in ("bin", "Scripts"):
        if (target / d / ("mantle-anchors" + (".exe" if os.name == "nt" else ""))).exists():
            return target / d
    raise AssertionError("the installed wheel put no mantle-anchors command in %s" % target)


def _env(tmp: Path, data: Path) -> dict:
    keep = {k: v for k, v in os.environ.items()
            if k not in ("KEYS_DIR", "PYTHONPATH")
            and not k.startswith(("MANTLE_", "AGIENCE_", "ORIGIN_"))}
    # The installed wheel first, then this suite's import path without this checkout: the commands
    # run under the install venv's interpreter, and take their dependencies from the suite.
    path = os.pathsep.join([str(tmp / "site"), *_suite_path()])
    return {**keep, "HOME": str(tmp / "home"), "PYTHONPATH": path,
            "PYTHONDONTWRITEBYTECODE": "1", "AGIENCE_BASE_DIR": str(data)}


def _run(bin_dir: Path, command: str, *args, env: dict, cwd: Path) -> subprocess.CompletedProcess:
    exe = bin_dir / (command + (".exe" if os.name == "nt" else ""))
    return subprocess.run([str(exe), *args], env=env, cwd=str(cwd), capture_output=True,
                          text=True, timeout=300)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _call(url: str, body: dict | None = None, token: str | None = None) -> dict:
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": "Bearer " + token} if token else {})})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def _anchors(path: Path) -> AnchorSet:
    rng = np.random.default_rng(7)
    aset = AnchorSet(MODEL, DIM)
    for i in range(8):
        aset.add_text("anchor-%d" % i, rng.standard_normal(DIM))
    aset.save(path)
    return aset


class _Server:
    def __init__(self, bin_dir, env, cwd):
        self.port = _free_port()
        self.base = "http://127.0.0.1:%d" % self.port
        exe = bin_dir / ("mantle-serve" + (".exe" if os.name == "nt" else ""))
        # To a file, not a pipe: a pipe nobody reads fills with the server's log and blocks it.
        self.log = Path(cwd) / ("serve-%d.log" % self.port)
        with open(self.log, "w") as out:
            self.proc = subprocess.Popen(
                [str(exe), "--host", "127.0.0.1", "--port", str(self.port)],
                env=env, cwd=str(cwd), stdout=out, stderr=subprocess.STDOUT)

    def printed(self) -> str:
        return self.log.read_text(errors="replace")

    def status(self) -> dict:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise AssertionError("mantle-serve ended: " + self.printed()[-3000:])
            try:
                return _call(self.base + "/status")
            except (urllib.error.URLError, ConnectionError, OSError):
                time.sleep(0.5)
        raise AssertionError("mantle-serve did not answer /status in 180 s")

    def stop(self) -> str:
        """Stop the server; answers what it printed."""
        self.proc.terminate()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        return self.printed()


@pytest.fixture
def shard(tmp_path):
    bin_dir = _installed(tmp_path)
    data = tmp_path / "shard"
    data.mkdir()
    env = _env(tmp_path, data)
    keys = data / ".data" / "keys"
    made = _run(bin_dir, "mantle-init-keys", "--keys-dir", str(keys), env=env, cwd=data)
    assert made.returncode == 0, made.stderr[-2000:]
    return bin_dir, data, {**env, "KEYS_DIR": str(keys)}


def test_mantle_anchors_seeds_a_fresh_shard_and_recall_ranks_by_score(shard, tmp_path):
    bin_dir, data, env = shard
    unseeded = _run(bin_dir, "mantle-anchors", "--data-dir", str(data), "show", env=env, cwd=data)
    assert unseeded.returncode == 0 and MODEL not in unseeded.stdout + unseeded.stderr

    aset = _anchors(tmp_path / "anchors.json")
    loaded = _run(bin_dir, "mantle-anchors", "--data-dir", str(data), "load",
                  str(tmp_path / "anchors.json"), env=env, cwd=data)
    assert loaded.returncode == 0, loaded.stderr[-3000:]
    shown = _run(bin_dir, "mantle-anchors", "--data-dir", str(data), "show", env=env, cwd=data)
    assert shown.returncode == 0 and MODEL in shown.stdout + shown.stderr, shown.stderr[-2000:]

    server = _Server(bin_dir, env, data)
    try:
        after = server.status()["anchorset"]
        assert after["provisioned"] is True and after["anchors"] == len(aset), after
        token = _run(bin_dir, "mantle-token", "--keys-dir", env["KEYS_DIR"], "--token-only",
                     env=env, cwd=data).stdout.strip()
        assert token, "mantle-token minted nothing"
        near, far = aset.anchors[0].embedding, aset.anchors[5].embedding
        made = {}
        for name, vec in (("near", near), ("far", far)):
            made[name] = _call(server.base + "/artifacts", {
                "content": "the planning call notes, %s" % name, "content_type": "text/plain",
                "context": json.dumps({"title": "planning %s" % name}),
                "vector": [float(x) for x in vec], "space_id": MODEL}, token)["id"]
        got = _call(server.base + "/artifacts/recall", {
            "query_text": "planning", "vector": [float(x) for x in near], "space_id": MODEL},
            token)
    except Exception as e:
        raise AssertionError("%s; the server printed:\n%s" % (e, server.stop()[-4000:])) from e
    finally:
        server.stop()
    assert got["ordering"] == "semantic", got.get("ordering")
    ids = [h["root_id"] for h in got["hits"]]
    assert ids and ids[0] == made["near"], "the nearer vector ranks first: %s" % got["hits"]


def test_a_load_while_a_server_holds_the_shard_is_refused(shard, tmp_path):
    bin_dir, data, env = shard
    _anchors(tmp_path / "anchors.json")
    server = _Server(bin_dir, env, data)
    try:
        server.status()
        held = _run(bin_dir, "mantle-anchors", "--data-dir", str(data), "load",
                    str(tmp_path / "anchors.json"), env=env, cwd=data)
    finally:
        server.stop()
    assert held.returncode == 3, held.stderr[-2000:]
    assert "Stop it" in held.stderr


def test_status_names_the_command_while_no_set_is_loaded(monkeypatch):
    import mantle.search.anchors as anchors
    from mantle import main
    monkeypatch.setattr(anchors, "get_live_anchorset", lambda *a, **k: None)
    assert main._anchorset_status() == {"anchorset": {
        "provisioned": False, "load_with": "mantle-anchors load anchors.json"}}
