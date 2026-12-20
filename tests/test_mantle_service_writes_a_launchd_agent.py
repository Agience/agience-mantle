
"""`mantle-service` runs a local shard as a per-user launchd agent on macOS.

The agent it writes runs `mantle-serve` from this install's Python on 127.0.0.1 only, in the data
directory, logs under it, and is started again only when it exits non-zero. A second agent for the
same directory is refused. These checks read the plist and use a stand-in for launchctl, so they run
anywhere. The live check installs a real agent, kills the node and sees it answer again within 10 s;
it runs only where launchd is.
"""
from __future__ import annotations

import os
import plistlib
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mantle.scripts import service


class Launchctl:
    """A stand-in for launchctl that records each call and answers `code`."""

    def __init__(self, code: int = 0):
        self.calls, self.code = [], code

    def __call__(self, args):
        self.calls.append(list(args))
        return subprocess.CompletedProcess(["launchctl", *args], self.code, "", "refused" if self.code else "")


@pytest.fixture
def where(tmp_path):
    data, agents = tmp_path / "shard", tmp_path / "LaunchAgents"
    data.mkdir()
    return data, agents


def _plist(path: Path) -> dict:
    with open(path, "rb") as f:
        return plistlib.load(f)


def test_the_agent_runs_serve_on_loopback_and_restarts_only_after_a_crash(where):
    data, agents = where
    lc = Launchctl()
    path = service.install(data, 9123, agents=agents, launchctl=lc,
                           env={"KEYS_DIR": "/k", "MANTLE_KEY_PROVIDER": "keychain", "SECRET_THING": "x"})
    p = _plist(path)
    assert path.parent == agents and path.name == p["Label"] + ".plist"
    assert p["Label"].startswith(service.LABEL_PREFIX)
    assert p["ProgramArguments"] == [sys.executable, "-m", "mantle.scripts.serve",
                                     "--host", "127.0.0.1", "--port", "9123"]
    assert "0.0.0.0" not in str(p) and "::" not in " ".join(p["ProgramArguments"])
    assert p["KeepAlive"] == {"SuccessfulExit": False}
    assert p["RunAtLoad"] is True
    log = str(data.resolve() / ".data" / "logs" / "mantle-service.log")
    assert p["StandardOutPath"] == p["StandardErrorPath"] == log
    assert Path(log).parent.is_dir()
    assert p["WorkingDirectory"] == str(data.resolve())
    assert p["EnvironmentVariables"] == {"AGIENCE_BASE_DIR": str(data.resolve()), "KEYS_DIR": "/k",
                                         "MANTLE_KEY_PROVIDER": "keychain"}
    assert lc.calls == [["bootstrap", service._domain(), str(path)]]


def test_a_second_agent_for_the_same_directory_is_refused(where):
    data, agents = where
    first = service.install(data, agents=agents, launchctl=Launchctl(), env={})
    # Under another label too: the directory decides, not the file name.
    first.rename(agents / (service.LABEL_PREFIX + "other.plist"))
    lc = Launchctl()
    with pytest.raises(service.ServiceError, match="an agent already serves"):
        service.install(data, 9999, agents=agents, launchctl=lc, env={})
    assert lc.calls == [] and len(list(agents.iterdir())) == 1


def test_another_directory_gets_its_own_agent(where, tmp_path):
    data, agents = where
    other = tmp_path / "other"
    other.mkdir()
    a = service.install(data, agents=agents, launchctl=Launchctl(), env={})
    b = service.install(other, 8082, agents=agents, launchctl=Launchctl(), env={})
    assert a != b and _plist(a)["Label"] != _plist(b)["Label"]


def test_a_load_launchd_refuses_leaves_no_agent_behind(where):
    data, agents = where
    with pytest.raises(service.ServiceError, match="did not load"):
        service.install(data, agents=agents, launchctl=Launchctl(code=5), env={})
    assert list(agents.iterdir()) == []


def test_remove_unloads_and_deletes_the_agent_and_keeps_the_data(where):
    data, agents = where
    (data / "kept").write_text("x")
    path = service.install(data, agents=agents, launchctl=Launchctl(), env={})
    lc = Launchctl()
    said = service.control("remove", data, agents=agents, launchctl=lc)
    label = path.stem
    assert lc.calls == [["bootout", "%s/%s" % (service._domain(), label)]]
    assert not path.exists() and (data / "kept").exists() and "stays" in said
    with pytest.raises(service.ServiceError, match="no agent serves"):
        service.control("status", data, agents=agents, launchctl=Launchctl())


def test_stop_and_start_ask_launchd_by_the_agent_label(where):
    data, agents = where
    path = service.install(data, agents=agents, launchctl=Launchctl(), env={})
    lc = Launchctl()
    service.control("stop", data, agents=agents, launchctl=lc)
    service.control("start", data, agents=agents, launchctl=lc)
    target = "%s/%s" % (service._domain(), path.stem)
    assert lc.calls == [["kill", "SIGTERM", target], ["kickstart", target]]


def test_a_missing_data_directory_is_refused(tmp_path):
    with pytest.raises(service.ServiceError, match="not a directory"):
        service.install(tmp_path / "nowhere", agents=tmp_path / "a", launchctl=Launchctl(), env={})


def test_the_command_is_macos_windows_and_linux_only(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "platform", "freebsd14")
    assert service.main(["install", "--data-dir", str(tmp_path)]) == 2
    assert "macOS, Windows and Linux only" in capsys.readouterr().err


# --- live: launchd -----------------------------------------------------------------------------

LIVE = sys.platform == "darwin" and shutil.which("launchctl") is not None


def _pid(label: str):
    out = subprocess.run(["launchctl", "print", "%s/%s" % (service._domain(), label)],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        k, _, v = line.strip().partition(" = ")
        if k == "pid" and v.isdigit():
            return int(v)
    return None


def _answers(port: int) -> bool:
    import httpx
    try:
        return httpx.get("http://127.0.0.1:%d/health" % port, timeout=2).status_code < 500
    except httpx.HTTPError:
        return False


def _wait(what, seconds: float):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        got = what()
        if got:
            return got
        time.sleep(0.25)
    return None


@pytest.mark.skipif(not LIVE, reason="launchd is macOS only")
def test_launchd_starts_the_node_again_within_10s_after_a_kill(tmp_path, monkeypatch):
    from .test_the_installed_wheel_passes_the_pilot_acceptance import _free_port

    data = tmp_path / "shard"
    data.mkdir()
    keys = data / ".data" / "keys"
    subprocess.run([sys.executable, "-m", "mantle.scripts.dev_init_keys", "--keys-dir", str(keys)],
                   check=True, capture_output=True)
    port = _free_port()
    monkeypatch.setattr(service, "CARRIED_ENV", service.CARRIED_ENV + ("PYTHONPATH",))
    env = {"KEYS_DIR": str(keys), "MANTLE_LATTICE_PATH": str(data / ".data" / "mantle.db"),
           "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    path = service.install(data, port, env=env)
    try:
        assert _wait(lambda: _answers(port), 180), (data / service.LOG).read_text()[-3000:]
        first = _pid(path.stem)
        assert first
        os.kill(first, signal.SIGKILL)
        again = _wait(lambda: (_pid(path.stem) not in (None, first)) and _answers(port), 10)
        assert again, "the node did not answer again within 10 s:\n%s" % (data / service.LOG).read_text()[-3000:]
    finally:
        service.control("remove", data)
    assert not path.exists()
