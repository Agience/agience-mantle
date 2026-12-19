"""A test run's temp folder is named with its process id, and a run removes the folders of runs
whose process is gone, so a run that was stopped or killed leaves nothing behind for long
(`tests/_guard_child/mantle_run_tmp.py`)."""
from __future__ import annotations

import os
import subprocess
import sys
import time

import mantle_run_tmp as run_tmp


def _dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def _folder(base, name: str) -> str:
    path = os.path.join(str(base), name)
    os.makedirs(os.path.join(path, "inner"))
    with open(os.path.join(path, "inner", "f.db"), "wb") as f:
        f.write(b"x" * 1024)
    return path


def test_a_run_removes_the_folder_of_a_run_whose_process_is_gone(tmp_path):
    dead = _folder(tmp_path, f"mantle-tests-{_dead_pid()}-abc")
    live = _folder(tmp_path, f"mantle-tests-{os.getpid()}-def")
    other = _folder(tmp_path, "someone-else-123-x")
    mine = run_tmp.make(str(tmp_path))
    assert not os.path.exists(dead)
    assert os.path.isdir(live) and os.path.isdir(other)
    assert os.path.basename(mine).startswith(f"mantle-tests-{os.getpid()}-")


def test_an_unnamed_folder_goes_once_nothing_has_written_to_it_for_hours(tmp_path):
    old = _folder(tmp_path, "mantle-tests-k2j3h4")
    fresh = _folder(tmp_path, "mantle-tests-z9y8x7")
    later = time.time() + run_tmp.UNNAMED_AGE + 60
    for top, dirs, files in os.walk(fresh):
        for name in dirs + files + [""]:
            os.utime(os.path.join(top, name), (later, later))
    assert run_tmp.sweep(str(tmp_path), now=later - 1) == ["mantle-tests-k2j3h4"]
    assert not os.path.exists(old) and os.path.isdir(fresh)
