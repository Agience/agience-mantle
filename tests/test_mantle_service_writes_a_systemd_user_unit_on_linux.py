"""`mantle-service` runs a local shard as a systemd user unit on Linux (a server, WSL, a Raspberry Pi), with
the same command as on macOS and Windows.

The unit runs `mantle-serve` from this install's Python on 127.0.0.1 only, in the data directory, logs
under it, is started again only after a failure, and is enabled so it starts with the user's manager. A
second unit for the same directory is refused, and a unit systemctl will not enable is not left behind.
These checks read the unit file and use a stand-in for systemctl, so they run anywhere.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from mantle.scripts import service


class Systemctl:
    """A stand-in for `systemctl --user` that records each call and answers `code` to `fail_on`."""

    def __init__(self, fail_on: str = "", code: int = 1):
        self.calls, self.fail_on, self.code = [], fail_on, code

    def __call__(self, args):
        self.calls.append(list(args))
        failed = bool(self.fail_on) and args[0] == self.fail_on
        return subprocess.CompletedProcess(args, self.code if failed else 0, "ok" if not failed else "",
                                           "refused" if failed else "")


def _install(tmp_path: Path, ctl: Systemctl, **kw):
    data = tmp_path / "node"
    data.mkdir(exist_ok=True)
    units = tmp_path / "units"
    said = service.linux_control("install", data, 8091, units=units, systemctl=ctl, linger=lambda: True,
                                 env={"KEYS_DIR": "/keys", "UNRELATED": "x"}, **kw)
    return data, units, said


def test_install_writes_one_unit_that_serves_the_node_and_enables_it(tmp_path):
    ctl = Systemctl()
    data, units, said = _install(tmp_path, ctl)
    (path,) = list(units.glob("agience-mantle-*.service"))
    text = path.read_text(encoding="utf-8").splitlines()
    assert "WorkingDirectory=%s" % data.resolve() in text
    start = next(ln for ln in text if ln.startswith("ExecStart="))
    assert "mantle" in start and "8091" in start and "127.0.0.1" in start
    assert "Environment=" + service._quoted("AGIENCE_BASE_DIR=%s" % data.resolve()) in text
    assert "Environment=KEYS_DIR=/keys" in text and not any("UNRELATED" in ln for ln in text)
    assert "Restart=on-failure" in text and "WantedBy=default.target" in text
    assert ctl.calls == [["daemon-reload"], ["enable", "--now", path.name]]
    assert (data / service.LOG).parent.is_dir() and str(path) in said


def test_a_second_unit_for_the_same_directory_is_refused(tmp_path):
    _install(tmp_path, Systemctl())
    with pytest.raises(service.ServiceError, match="already serves"):
        _install(tmp_path, Systemctl())


def test_a_unit_systemctl_will_not_enable_is_not_left(tmp_path):
    with pytest.raises(service.ServiceError, match="systemctl enable"):
        _install(tmp_path, Systemctl(fail_on="enable"))
    assert not list((tmp_path / "units").glob("*.service"))


def test_start_stop_status_and_remove_name_the_installed_unit(tmp_path):
    data, units, _ = _install(tmp_path, Systemctl())
    name = service.unit_name(data)
    ctl = Systemctl()
    for op in ("stop", "start", "status"):
        service.linux_control(op, data, units=units, systemctl=ctl)
    said = service.linux_control("remove", data, units=units, systemctl=ctl)
    assert ctl.calls == [["stop", name], ["start", name], ["status", name], ["disable", "--now", name],
                         ["daemon-reload"]]
    assert not (units / name).exists() and "stays" in said
    with pytest.raises(service.ServiceError, match="no unit serves"):
        service.linux_control("status", data, units=units, systemctl=ctl)


def test_a_path_with_spaces_is_quoted_in_the_unit(tmp_path):
    data = tmp_path / "my node"
    data.mkdir()
    text = service.unit(data, 8091, python="/opt/py 3/bin/python")
    assert 'ExecStart="/opt/py 3/bin/python"' in text
    assert 'Environment="AGIENCE_BASE_DIR=%s"' % str(data.resolve()).replace("\\", "\\\\") in text
