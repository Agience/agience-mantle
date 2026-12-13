"""The README's local-shard quickstart runs as written, on the built wheel, and answers what it says.

A pilot starts from those steps. A step that drifts from the code is found here before a pilot finds
it. The README marks its runnable blocks with HTML comments, which do not render:

* ``<!-- quickstart -->`` before a ``bash`` block: run it, in order;
* ``<!-- quickstart: serves -->`` before a ``bash`` block that ends by starting the node: run it in
  the background and wait until the node answers;
* ``<!-- quickstart: output -->`` before the block that states what the block above it prints.

Each block runs in bash with ``set -e``, in a fresh venv, home and data directory, so a command or a
flag the CLI does not have fails its block. Variables a block sets (``TOKEN``) reach the blocks
after it. Two things are changed, and only these. The ``pip install`` line installs the built wheel
with ``--no-deps`` from no index, its dependencies coming from the suite's own path, so the run is
offline. It installs with ``--ignore-installed``: a suite path that holds an installed ``mantle`` would
otherwise leave pip satisfied, and the venv without the wheel's commands. Port 8081 is a free port, so parallel runs do not share one.

A stated output is checked, not compared byte for byte. JSON: every key it shows is in the answer
with the same value, except that an id may be any id and a time any time. One id must stand for one
id everywhere, so the recall's hit is the artifact the create made and its ``created_by`` is the
token's subject. Text: each line it shows is in the answer, in order, with ids, times, tokens and
paths read the same way, and a line the README wraps with a shell backslash read as one line.

POSIX only, as the install test is.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest

from .test_the_installed_wheel_passes_the_pilot_acceptance import _free_port, _suite_path, _wheel

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the quickstart is a POSIX shell session")

README = Path(__file__).resolve().parents[1] / "README.md"
MARK = re.compile(r"^<!-- quickstart(?::\s*(serves|output))?\s*-->\s*$")
INSTALL = "pip install 'agience-mantle[service]'"
PORT = "8081"
BOOT_S = 180

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})")
_JWT = re.compile(r"eyJ[A-Za-z0-9_.-]*(?:\.\.\.)?")


def blocks(text: str) -> List[Dict[str, str]]:
    """The marked blocks of a README, in order: ``{"kind": run|serves|output, "body": ...}``."""
    lines, out, i = text.splitlines(), [], 0
    while i < len(lines):
        m = MARK.match(lines[i])
        if not m:
            i += 1
            continue
        assert i + 1 < len(lines) and lines[i + 1].startswith("```"), (
            "a quickstart mark at README line %d is not followed by a fenced block" % (i + 1))
        end = next(k for k in range(i + 2, len(lines)) if lines[k].startswith("```"))
        out.append({"kind": m.group(1) or "run", "body": "\n".join(lines[i + 2:end])})
        i = end + 1
    return out


def _same(said: Any, got: Any, ids: Dict[str, str], where: str) -> None:
    """Assert every key ``said`` shows is in ``got`` with the same value, an id standing for one id."""
    if isinstance(said, dict):
        assert isinstance(got, dict), "%s: the README shows an object, the answer is %r" % (where, got)
        for k, v in said.items():
            assert k in got, "%s.%s: the README shows it, the answer has no %r: %s" % (where, k, k, sorted(got))
            _same(v, got[k], ids, "%s.%s" % (where, k))
    elif isinstance(said, list):
        assert isinstance(got, list) and len(got) == len(said), (
            "%s: the README shows %d items, the answer %r" % (where, len(said), got))
        for n, (a, b) in enumerate(zip(said, got)):
            _same(a, b, ids, "%s[%d]" % (where, n))
    elif isinstance(said, str) and _UUID.fullmatch(said):
        assert isinstance(got, str) and _UUID.fullmatch(got), "%s: %r is not an id" % (where, got)
        assert ids.setdefault(said, got) == got, (
            "%s: the README shows the id it showed before, the answer a different one" % where)
    elif isinstance(said, str) and _TIME.fullmatch(said):
        assert isinstance(got, str) and _TIME.fullmatch(got), "%s: %r is not a time" % (where, got)
    else:
        assert said == got, "%s: the README shows %r, the answer is %r" % (where, said, got)


def _json_of(out: str) -> Any:
    """The answer a block printed: its JSON, or the last ``data:`` line of an event stream."""
    text = out.strip()
    data = [ln[len("data:"):].strip() for ln in text.splitlines() if ln.startswith("data:")]
    return json.loads(data[-1] if data else text)


def _plain(text: str, root: Path) -> List[str]:
    """Lines to compare: a line the README wraps with a shell backslash joined to the next, and
    ids, times, tokens, hours and this run's data directory read the same way on both sides."""
    text = re.sub(r"\\\n\s*", " ", text).replace(str(root) + "/", "./")
    text = _JWT.sub("<token>", _TIME.sub("<time>", _UUID.sub("<id>", text)))
    text = re.sub(r"\(\d+ hours?\)", "(<n> hours)", text)
    return [" ".join(ln.split()) for ln in text.splitlines() if ln.strip()]


def check_output(said: str, got: str, ids: Dict[str, str], root: Path, where: str) -> None:
    if said.lstrip().startswith(("{", "[")):
        _same(json.loads(said), _json_of(got), ids, where)
        return
    want, have, at = _plain(said, root), _plain(got, root), 0
    for line in want:
        hit = next((k for k in range(at, len(have)) if line in have[k]), None)
        assert hit is not None, "%s: the README shows %r, not in the output after line %d:\n%s" % (
            where, line, at, "\n".join(have))
        at = hit + 1


class Session:
    """One shell session over the marked blocks: a fresh venv, home and data directory."""

    def __init__(self, text: str):
        self.blocks = blocks(text)
        self.root = Path(tempfile.mkdtemp(prefix="mantle-quickstart-"))
        self.venv, self.home, self.data = self.root / "venv", self.root / "home", self.root / "shard"
        self.home.mkdir()
        self.data.mkdir()
        self.state = self.root / "state.sh"
        self.state.write_text("")
        self.port = str(_free_port())
        self.served = None
        keep = {k: v for k, v in os.environ.items()
                if k not in ("PYTHONPATH", "KEYS_DIR") and not k.startswith(("MANTLE_", "AGIENCE_", "ORIGIN_"))}
        self.env = {**keep, "HOME": str(self.home), "PYTHONDONTWRITEBYTECODE": "1",
                    "PATH": "%s:%s" % (self.venv / "bin", keep.get("PATH", "/usr/bin:/bin"))}

    def __enter__(self):
        subprocess.run([sys.executable, "-m", "venv", str(self.venv)], check=True, capture_output=True,
                       env=self.env)
        own = subprocess.run([str(self.venv / "bin" / "python"), "-c",
                              "import site; print(site.getsitepackages()[0])"],
                             check=True, capture_output=True, text=True, env=self.env).stdout.strip()
        Path(own, "suite-path.pth").write_text("".join(p + "\n" for p in _suite_path()))
        return self

    def __exit__(self, *exc):
        if self.served is not None and self.served.poll() is None:
            try:
                os.killpg(self.served.pid, signal.SIGTERM)
                self.served.wait(30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                os.killpg(self.served.pid, signal.SIGKILL)
        shutil.rmtree(self.root, ignore_errors=True)

    def script(self, body: str) -> str:
        """A block as the session runs it: the two stated changes, the state the blocks before it set."""
        if INSTALL in body:
            body = body.replace(INSTALL, "pip install --quiet --no-deps --no-index --ignore-installed %s" % _wheel())
        body = body.replace("localhost:%s" % PORT, "localhost:%s" % self.port).replace(
            "--port %s" % PORT, "--port %s" % self.port)
        return "set -ea\n. %s\n%s\nexport -p > %s\n" % (self.state, body, self.state)

    def run(self, n: int, block: Dict[str, str]) -> str:
        path = self.root / ("block-%d.sh" % n)
        if block["kind"] == "serves":
            path.write_text(self.script(block["body"]))
            log = open(self.root / "serve.log", "w")
            self.served = subprocess.Popen(["bash", str(path)], cwd=self.data, env=self.env, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + BOOT_S
            while True:
                assert self.served.poll() is None, "quickstart block %d stopped (exit %s):\n%s" % (
                    n, self.served.returncode, (self.root / "serve.log").read_text()[-4000:])
                try:
                    if httpx.get("http://127.0.0.1:%s/health" % self.port, timeout=5).status_code < 500:
                        return ""
                except httpx.HTTPError:
                    pass
                assert time.monotonic() < deadline, "quickstart block %d: no answer in %d s:\n%s" % (
                    n, BOOT_S, (self.root / "serve.log").read_text()[-4000:])
                time.sleep(0.5)
        path.write_text(self.script(block["body"]))
        got = subprocess.run(["bash", str(path)], cwd=self.data, env=self.env, capture_output=True,
                             text=True, timeout=300)
        assert got.returncode == 0, "quickstart block %d failed (exit %d):\n%s\n%s\n%s" % (
            n, got.returncode, block["body"], got.stdout[-3000:], got.stderr[-3000:])
        return got.stdout

    def all(self) -> None:
        ids: Dict[str, str] = {}
        printed, last = "", None
        for n, block in enumerate(self.blocks, 1):
            if block["kind"] == "output":
                assert last is not None, "quickstart block %d states an output with no block before it" % n
                check_output(block["body"], printed, ids, self.data, "quickstart block %d" % last)
                continue
            printed, last = self.run(n, block), n


def test_the_readme_marks_a_quickstart_that_installs_serves_and_searches():
    found = blocks(README.read_text(encoding="utf-8"))
    kinds = [b["kind"] for b in found]
    assert kinds and kinds[0] == "serves", kinds
    assert INSTALL in found[0]["body"], "the first block installs the package as the test expects"
    assert kinds.count("output") >= 2 and any('"search"' in b["body"] for b in found), kinds


def test_the_quickstart_runs_as_written():
    with Session(README.read_text(encoding="utf-8")) as s:
        s.all()


def test_a_flag_the_cli_does_not_have_fails_the_quickstart():
    text = README.read_text(encoding="utf-8").replace("mantle-init-keys --keys-dir", "mantle-init-keys --key-folder")
    with Session(text) as s, pytest.raises(AssertionError, match="quickstart block 1 stopped"):
        s.all()
