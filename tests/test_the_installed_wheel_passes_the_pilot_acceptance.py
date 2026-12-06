"""The built wheel, installed and run the way a pilot runs it, keeps its keys private, listens on
loopback only, finds a body by every word in it, and erases for real.

Each of these has unit tests on source. None of them runs what a person gets: the wheel, installed
into a fresh virtual environment, started with its own console scripts. This module does that.

The node under test:

* the wheel is built from this tree (`test_wheel_ships_its_data._wheel`), or taken from
  `MANTLE_ACCEPT_WHEEL` when that names one, so a released wheel can be checked the same way;
* it is installed with `--no-deps` into a fresh venv whose path ends with the suite's own
  site-packages, so the install is offline and `mantle` itself comes only from the wheel (checked,
  not assumed);
* `mantle-init-keys` writes the keyset, `mantle-token` mints the credential, and `mantle-serve`
  starts the node from a fresh data directory with no `--host`. `--port` is given only so that
  parallel runs do not share a port;
* `MANTLE_LEXICAL_BODY=full` is set, the documented setting for a node whose bodies must be found
  by any word they hold. Without it a body is indexed by its offer, a projection of it.

The four checks are the pilot's reproductions:

* A14: every secret key file is 0600 (KEYS.md names the public ones) and the key and data
  directories are 0700. The lattice database and
  every `cas/` blob are unreadable by group and other.
* A9: the server listens on 127.0.0.1 only.
* A13: a 150-word and a 20,000-word plain-text body are each recalled by every distinct word.
* A11: an erase through the API, while the server runs, removes the content blob and every
  earlier version's blob from `cas/`, and a recall then finds nothing.

File modes and `/proc/net` are POSIX, so the module is skipped on Windows.
"""
from __future__ import annotations

import os
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.skipif(os.name == "nt", reason="file modes and /proc/net are POSIX")

#: Names a wheel to check instead of building one from this tree.
WHEEL_ENV = "MANTLE_ACCEPT_WHEEL"
COLLECTION = "application/vnd.agience.collection+json"
#: The keyset's files that are meant to be read and are 0644 (KEYS.md, "The public files"). Every
#: other file in the keys directory is a secret and must be 0600.
PUBLIC_KEY_FILES = frozenset(("mantle.public.pem", "instance.uuid", "authority.manifest.json", "keyset.owner"))
BOOT_S = 180
INDEX_S = 120

_SYLLABLES = ("ba", "de", "fi", "go", "ku", "la", "me", "ni", "po", "ru", "sa", "te", "vi", "wo", "zu")


def _words(lead: str, count: int) -> list:
    """count distinct letter-only words, each starting with lead, none of them a common word."""
    out, n = [], 0
    while len(out) < count:
        a, b, c = n % 15, (n // 15) % 15, (n // 225) % 15
        out.append(lead + _SYLLABLES[a] + _SYLLABLES[b] + _SYLLABLES[c] + "x")
        n += 1
    return out


def _text(vocab: list, length: int) -> str:
    """length words, at least len(vocab), that use every word of vocab: 7 is coprime with each
    vocabulary size used here, so the first len(vocab) steps visit every word once."""
    assert length >= len(vocab) and len(vocab) % 7
    return " ".join(vocab[(i * 7) % len(vocab)] for i in range(length))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wheel() -> Path:
    named = os.environ.get(WHEEL_ENV)
    if named:
        path = Path(named)
        assert path.is_file(), "%s names %s, which is not a file" % (WHEEL_ENV, named)
        return path
    from .test_wheel_ships_its_data import _wheel as built
    return built()


#: This checkout, whose `src/` must not be on the installed node's path.
_REPO = Path(__file__).resolve().parents[1]


def _suite_path() -> list:
    """The directories on this suite's import path, but none inside this checkout."""
    out = []
    for p in sys.path:
        if not p or not Path(p).is_dir():
            continue
        real = Path(p).resolve()
        if real == _REPO or _REPO in real.parents:
            continue
        out.append(str(real))
    return list(dict.fromkeys(out))


def _env(home: Path, keys: Path) -> dict:
    """The environment a person's shell gives the node: no PYTHONPATH, so nothing but the wheel is
    `mantle`, and none of the suite's own Mantle settings."""
    keep = {k: v for k, v in os.environ.items()
            if k not in ("PYTHONPATH", "KEYS_DIR", "AGIENCE_BASE_DIR")
            and not k.startswith(("MANTLE_", "AGIENCE_", "ORIGIN_"))}
    return {**keep, "HOME": str(home), "KEYS_DIR": str(keys), "MANTLE_LEXICAL_BODY": "full",
            "PYTHONDONTWRITEBYTECODE": "1"}


def _run(args, cwd, env, timeout=300) -> subprocess.CompletedProcess:
    proc = subprocess.run([str(a) for a in args], cwd=cwd, env=env, capture_output=True, text=True,
                          timeout=timeout)
    assert proc.returncode == 0, "%s failed:\n%s\n%s" % (args[0], proc.stdout[-3000:], proc.stderr[-3000:])
    return proc


@pytest.fixture(scope="module")
def node():
    """The installed node, serving: a dict with its url, token, data directory, keys and pid."""
    root = Path(tempfile.mkdtemp(prefix="mantle-accept-"))
    venv, home, data = root / "venv", root / "home", root / "shard"
    home.mkdir()
    data.mkdir()
    keys = data / ".data" / "keys"
    env = _env(home, keys)
    _run([sys.executable, "-m", "venv", venv], root, env)
    py, bin_ = venv / "bin" / "python", venv / "bin"
    # The suite's own import path, after the venv's, as plain path lines: the wheel's dependencies
    # come from there offline, and no .pth inside them (an editable mantle) is processed. This
    # checkout is left out, so `mantle` can come only from the wheel.
    own = _run([py, "-c", "import site; print(site.getsitepackages()[0])"], root, env).stdout.strip()
    Path(own, "suite-path.pth").write_text("".join(p + "\n" for p in _suite_path()))
    _run([py, "-m", "pip", "install", "--quiet", "--no-deps", "--no-index", "--ignore-installed",
          _wheel()], root, env)
    where = _run([py, "-c", "import mantle; print(mantle.__file__)"], data, env).stdout.strip()
    assert Path(where).resolve().is_relative_to(venv.resolve()), (
        "mantle is imported from %s, not from the installed wheel, so nothing below tests the wheel" % where)

    port = _free_port()
    url = "http://127.0.0.1:%d" % port
    _run([bin_ / "mantle-init-keys", "--issuer", "http://localhost:%d" % port], data, env)
    token = _run([bin_ / "mantle-token", "--token-only", "--url", url], data, env).stdout.strip()
    log = open(root / "serve.log", "w")
    proc = subprocess.Popen([str(bin_ / "mantle-serve"), "--port", str(port)], cwd=data, env=env,
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + BOOT_S
        while True:
            assert proc.poll() is None, "mantle-serve exited %s:\n%s" % (
                proc.returncode, (root / "serve.log").read_text()[-4000:])
            try:
                # Up once it answers: a released wheel may have no /health route (0.3.3 answers 404).
                if httpx.get(url + "/health", timeout=5).status_code < 500:
                    break
            except httpx.HTTPError:
                pass
            assert time.monotonic() < deadline, "mantle-serve did not answer /health in %d s:\n%s" % (
                BOOT_S, (root / "serve.log").read_text()[-4000:])
            time.sleep(0.5)
        with httpx.Client(base_url=url, headers={"Authorization": "Bearer " + token}, timeout=60) as api:
            yield {"api": api, "url": url, "port": port, "data": data, "keys": keys, "pid": proc.pid,
                   "log": root / "serve.log"}
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(30)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            os.killpg(proc.pid, signal.SIGKILL)
        log.close()
        # `root` is under the run's own temporary folder, which the suite removes when it ends: a
        # `shutil.rmtree` here opens the node's `.data` by its bare name, which the install-root guard
        # reads against the checkout.


def _ok(r: httpx.Response) -> dict:
    assert r.status_code < 300, "%s %s answered %d: %s" % (r.request.method, r.request.url.path,
                                                           r.status_code, r.text[:2000])
    return r.json()


def _note(api, name: str, content: str) -> str:
    coll = _ok(api.post("/artifacts", json={"name": name + " notes", "content_type": COLLECTION}))
    return _ok(api.post("/artifacts", json={"container_id": coll["id"], "name": name,
                                            "content": content, "content_type": "text/plain"}))["id"]


def _found(api, word: str) -> set:
    hits = _ok(api.post("/artifacts/recall", json={"query_text": word, "state": "live", "size": 50}))["hits"]
    return {h.get("id") for h in hits} | {h.get("root_id") for h in hits}


def _indexed(api, aid: str, word: str) -> None:
    deadline = time.monotonic() + INDEX_S
    while aid not in _found(api, word):
        assert time.monotonic() < deadline, "%s was not found by %r within %d s" % (aid, word, INDEX_S)
        time.sleep(1)


def _blobs(data: Path) -> set:
    return {p for p in data.rglob("*") if p.is_file() and "cas" in p.relative_to(data).parts}


def _mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


def test_a9_the_node_listens_on_loopback_only(node):
    """A9: the listening socket on the node's port is bound to 127.0.0.1, in /proc/net/tcp, and to
    no wildcard or other address in /proc/net/tcp or tcp6."""
    tables = [Path("/proc/net/tcp"), Path("/proc/net/tcp6")]
    if not tables[0].is_file():
        pytest.skip("no /proc/net/tcp on this system")
    bound = []
    for table in tables:
        if not table.is_file():
            continue
        for line in table.read_text().splitlines()[1:]:
            local, state = line.split()[1], line.split()[3]
            addr, port = local.rsplit(":", 1)
            if state == "0A" and int(port, 16) == node["port"]:
                bound.append(addr)
    assert bound, "nothing listens on port %d" % node["port"]
    assert bound == ["0100007F"], (
        "mantle-serve with no --host listens on %s; only 127.0.0.1 (0100007F) is expected" % bound)


def test_a13_a_150_word_body_is_recalled_by_every_word(node):
    vocab = _words("ka", 150)
    aid = _note(node["api"], "short call", _text(vocab, 150))
    _indexed(node["api"], aid, vocab[-1])
    missed = [w for w in vocab if aid not in _found(node["api"], w)]
    assert not missed, "%d of %d distinct words do not recall the artifact, first: %s" % (
        len(missed), len(vocab), missed[:10])


def test_a13_a_20000_word_body_is_recalled_by_every_word(node):
    vocab = _words("zo", 400)
    aid = _note(node["api"], "long call", _text(vocab, 20000))
    _indexed(node["api"], aid, vocab[-1])
    missed = [w for w in vocab if aid not in _found(node["api"], w)]
    assert not missed, "%d of %d distinct words do not recall the artifact, first: %s" % (
        len(missed), len(vocab), missed[:10])


def test_a11_an_erase_while_serving_removes_every_version_s_blob(node):
    api, data = node["api"], node["data"]
    word = "erasekestrelx"
    before = _blobs(data)
    aid = _note(api, "to erase", "first version " + word)
    _ok(api.patch("/artifacts/%s" % aid, json={"content": "second version " + word}))
    _ok(api.patch("/artifacts/%s" % aid, json={"content": "third version " + word}))
    _indexed(api, aid, word)
    written = _blobs(data) - before
    assert len(written) >= 3, "three versions wrote %d blobs to cas/, so there is nothing to erase" % len(written)
    _ok(api.delete("/artifacts/%s" % aid))
    left = sorted(str(p.relative_to(data)) for p in written & _blobs(data))
    assert not left, "the erase left %d of the %d blobs its versions wrote: %s" % (len(left), len(written), left[:5])
    assert aid not in _found(api, word), "a recall still finds the erased artifact"


def test_a14_keys_are_owner_only_and_the_store_is_unreadable_by_others(node):
    """A14, read after the other checks have written: secret key files 0600, key and data directories
    0700, and the lattice database and every cas/ blob unreadable by group and other."""
    keys, data = node["keys"], node["data"] / ".data"
    wrong = []
    for p in sorted(keys.iterdir()):
        if p.is_file() and p.name not in PUBLIC_KEY_FILES and _mode(p) != 0o600:
            wrong.append("%s is %o, not 600" % (p.name, _mode(p)))
    for d in (keys, data):
        if _mode(d) != 0o700:
            wrong.append("%s/ is %o, not 700" % (d.relative_to(node["data"]), _mode(d)))
    stores = [p for p in data.rglob("*.db*") if p.is_file()] + sorted(_blobs(node["data"]))
    assert stores, "no lattice database or cas/ blob under %s" % data
    for p in stores:
        if _mode(p) & 0o044:
            wrong.append("%s is %o, readable by group or other" % (p.relative_to(node["data"]), _mode(p)))
    assert not wrong, "\n".join(wrong)
