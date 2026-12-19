"""On Windows, `mantle-service` runs a local shard from a supervisor the user's Run key starts at logon
(B-9132). The supervisor runs `mantle-serve` on 127.0.0.1 only in the data directory, starts it again
within seconds of a crash, and ends on a clean exit or a stop. These checks use stand-ins for the Run
key, the process start and the clock, so they run anywhere; the live check runs a real supervisor,
kills the node and sees it answer again, only on Windows.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time

import pytest

from mantle.scripts import service


class Child:
    def __init__(self, code, pid, on_wait=None):
        self.code, self.pid, self.on_wait = code, pid, on_wait

    def wait(self):
        if self.on_wait:
            self.on_wait(self.pid - 4000)
        return self.code


class Popen:
    """Starts children that exit with `codes`, in turn; records each argv and its working directory."""

    def __init__(self, *codes, on_wait=None):
        self.codes, self.calls, self.on_wait = list(codes), [], on_wait

    def __call__(self, argv, cwd=None, env=None, **kw):
        self.calls.append((argv, cwd, env))
        return Child(self.codes.pop(0), 4000 + len(self.calls), self.on_wait)


def _installed(tmp_path, port=9124, env=None):
    data = tmp_path / "shard"
    data.mkdir()
    run, spawned = {}, []
    said = service.win_control("install", data, port, run=run, spawn=spawned.append,
                               env=env or {"KEYS_DIR": r".\.data\keys", "SECRET_THING": "x"})
    return data.resolve(), run, spawned, said


def test_install_writes_one_run_value_that_starts_the_supervisor_at_logon(tmp_path):
    data, run, spawned, said = _installed(tmp_path)
    assert list(run) == [service.label_for(data)]
    assert "mantle.scripts.service run --data-dir" in run[service.label_for(data)]
    assert spawned == [service.supervisor_argv(data)], "started at once, as at logon"
    kept = json.loads((data / service.SETTINGS).read_text(encoding="utf-8"))
    assert kept == {"port": 9124, "env": {"KEYS_DIR": r".\.data\keys"}}, "only the carried settings"
    assert "127.0.0.1:9124" in said
    with pytest.raises(service.ServiceError, match="already serves"):
        service.win_control("install", data, run=run, spawn=spawned.append)


def test_the_supervisor_serves_on_loopback_and_starts_the_node_again_after_a_crash(tmp_path):
    data, *_ = _installed(tmp_path)
    naps = []
    popen = Popen(1, -9, 0)
    assert service.supervise(data, popen=popen, sleep=naps.append, env={}) == 3
    argv, cwd, env = popen.calls[0]
    assert argv[1:] == ["-m", "mantle.scripts.serve", "--host", "127.0.0.1", "--port", "9124"]
    assert cwd == str(data) and env["AGIENCE_BASE_DIR"] == str(data) and env["KEYS_DIR"] == r".\.data\keys"
    assert naps == [service.THROTTLE_S] * 2, "within seconds of each crash"
    assert not (data / service.PIDS).exists(), "a clean exit leaves it stopped"


def test_stop_ends_the_supervisor_and_remove_keeps_the_data(tmp_path):
    data, run, spawned, _ = _installed(tmp_path)
    killed = []

    def stop_during(n):
        assert (data / service.PIDS).read_text(encoding="ascii").split()[1] == str(4000 + n)
        assert service.win_control("status", data, run=run, alive=lambda pid: True,
                                   answers=lambda port: True).startswith("running")
        assert service.win_control("stop", data, run=run, alive=lambda pid: True, kill=killed.append) \
            .startswith("stopped")

    assert service.supervise(data, popen=Popen(1, on_wait=stop_during), sleep=lambda s: None, env={}) == 1
    assert killed == [4001], "the node is ended; the stop file keeps it from starting again"
    assert service.win_control("status", data, run=run, alive=lambda pid: False).startswith("stopped")
    assert service.win_control("start", data, run=run, spawn=spawned.append, alive=lambda pid: False) \
        .startswith("started") and len(spawned) == 2
    assert "data stays" in service.win_control("remove", data, run=run, alive=lambda pid: False)
    assert run == {} and (data / service.SETTINGS).exists()
    with pytest.raises(service.ServiceError, match="no service"):
        service.win_control("status", data, run=run)


def test_a_stop_during_the_restart_wait_starts_nothing_more(tmp_path):
    """B-9220: the node crashed and the supervisor waits to start it again; a stop then leaves it stopped."""
    data, run, _, _ = _installed(tmp_path)
    popen = Popen(1, 1)

    def stop_while_waiting(seconds):
        service.win_control("stop", data, run=run, alive=lambda pid: True, kill=lambda pid: None)

    assert service.supervise(data, popen=popen, sleep=stop_while_waiting, env={}) == 1
    assert len(popen.calls) == 1, "no start follows the stop"


def test_a_stop_that_lands_as_a_node_starts_ends_that_node(tmp_path):
    """The stop reads the pid file just before the supervisor writes a new node's pid: the supervisor
    reads the stop file after that write and ends the node itself."""
    data, *_ = _installed(tmp_path)
    ended = []

    class Late(Popen):
        def __call__(self, argv, **kw):
            child = super().__call__(argv, **kw)
            (data / service.STOP).write_text("", encoding="ascii")
            return child

    assert service.supervise(data, popen=Late(1), sleep=lambda s: None, env={}, kill=ended.append) == 1
    assert ended == [4001]


def test_install_that_never_answers_is_undone_with_the_logs_last_error(tmp_path):
    # B-9147: a node that cannot start (no keys) left install saying it serves and status saying running.
    data, run, spawned, _ = _installed(tmp_path)
    (data / service.LOG).parent.mkdir(parents=True, exist_ok=True)
    (data / service.LOG).write_text("INFO starting\nRuntimeError: no signing key in KEYS_DIR\nINFO exit 1\n",
                                    encoding="utf-8")
    clock = iter(range(0, 1000, 10))
    removed = []
    with pytest.raises(service.ServiceError) as refused:
        service.first_answer(data, 9124, lambda: removed.append(service.win_control("remove", data, run=run)),
                             answers=lambda port: False, within=60, sleep=lambda s: None, now=lambda: next(clock))
    assert "nothing is installed" in str(refused.value)
    assert "RuntimeError: no signing key in KEYS_DIR" in str(refused.value), "the log's error, not its last line"
    assert removed and run == {}, "no Run value is left to start it again at logon"
    service.first_answer(data, 9124, lambda: removed.append("again"), answers=lambda port: True,
                         sleep=lambda s: None)
    assert removed[-1] != "again", "a node that answers is kept"


def test_status_says_a_node_that_does_not_answer_is_not_running(tmp_path):
    data, run, *_ = _installed(tmp_path)
    (data / service.PIDS).write_text("100 200", encoding="ascii")
    (data / service.LOG).parent.mkdir(parents=True, exist_ok=True)
    (data / service.LOG).write_text("ValueError: the key provider refused\n", encoding="utf-8")
    said = service.win_control("status", data, run=run, alive=lambda pid: True, answers=lambda port: False)
    assert said.startswith("not answering on 127.0.0.1:9124") and "the key provider refused" in said
    said = service.win_control("status", data, run=run, alive=lambda pid: True, answers=lambda port: True)
    assert said.startswith("running") and "127.0.0.1:9124" in said


def _answers(port, within):
    end = time.monotonic() + within
    while time.monotonic() < end:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return True
        except OSError:
            time.sleep(0.25)
    return False


@pytest.mark.skipif(sys.platform != "win32", reason="the live supervisor runs on Windows")
def test_live_a_killed_node_answers_again_within_seconds(tmp_path):
    from .test_the_installed_wheel_passes_the_pilot_acceptance import _free_port

    data, port = tmp_path.resolve(), _free_port()
    keys = data / ".data" / "keys"
    subprocess.run([sys.executable, "-m", "mantle.scripts.dev_init_keys", "--keys-dir", str(keys)],
                   check=True, capture_output=True)
    path = os.pathsep.join(p for p in sys.path if p)
    (data / service.SETTINGS).write_text(json.dumps({"port": port, "env": {
        "KEYS_DIR": str(keys), "MANTLE_LATTICE_PATH": str(data / ".data" / "mantle.db"), "PYTHONPATH": path}}),
        encoding="utf-8")
    sup = subprocess.Popen([sys.executable, "-m", "mantle.scripts.service", "run", "--data-dir", str(data)],
                           env={**os.environ, "PYTHONPATH": path})
    try:
        assert _answers(port, 120), (data / service.LOG).read_text(errors="replace")[-3000:]
        node = int((data / service.PIDS).read_text(encoding="ascii").split()[1])
        subprocess.run(["taskkill", "/PID", str(node), "/F"], capture_output=True)
        time.sleep(1)
        assert _answers(port, 20), "the node was not started again after it was killed"
        (data / service.STOP).write_text("", encoding="ascii")
        node = int((data / service.PIDS).read_text(encoding="ascii").split()[1])
        subprocess.run(["taskkill", "/PID", str(node), "/F"], capture_output=True)
        assert sup.wait(30) == 0
    finally:
        if sup.poll() is None:
            sup.kill()
