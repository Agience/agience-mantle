"""The README's Windows steps name commands the wheel installs, flags those commands take, and the
same settings the POSIX steps set.

The PowerShell blocks follow ``<!-- quickstart: windows -->``. A POSIX suite cannot run them, so it
checks what can drift: each ``mantle-`` command is one ``[project.scripts]`` installs, each ``--flag``
given to it is in that command's ``--help``, and the variables the blocks set are the ones the POSIX
serve block sets, plus the key provider and the token `mantle-import` reads.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
MARK = "<!-- quickstart: windows -->"


def _blocks(text: str, mark: str):
    """The fenced blocks that follow ``mark``, each as its lines."""
    out, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        if lines[i].strip() == mark:
            i += 1
            while not lines[i].startswith("```"):
                i += 1
            i += 1
            body = []
            while not lines[i].startswith("```"):
                body.append(lines[i])
                i += 1
            out.append(body)
        i += 1
    return out


def _scripts():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return data["project"]["scripts"]


def _help(target: str) -> str:
    module, func = target.split(":")
    code = f"import sys; from {module} import {func} as m; sys.argv[0] = 'x'; m(['--help'])"
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    return run.stdout + run.stderr


def test_the_readme_has_windows_steps():
    assert len(_blocks(README.read_text(encoding="utf-8"), MARK)) >= 2


@pytest.mark.parametrize("line", [
    ln.split("#")[0].strip()
    for b in _blocks(README.read_text(encoding="utf-8"), MARK)
    for ln in b if ln.strip().startswith("mantle-")
])
def test_each_windows_command_and_flag_is_real(line):
    command, *args = line.split()
    scripts = _scripts()
    assert command in scripts, f"{command} is not a command the wheel installs"
    usage = _help(scripts[command])
    for flag in (a for a in args if a.startswith("--")):
        assert flag in usage, f"{command} takes no {flag}"


def test_the_windows_steps_set_what_the_posix_steps_set():
    text = README.read_text(encoding="utf-8")
    serves = text.split("<!-- quickstart: serves -->", 1)[1].split("```", 2)[1]
    posix = set(re.findall(r"\b([A-Z_]{4,})=", serves))
    windows = {name for b in _blocks(text, MARK) for ln in b
               for name in re.findall(r"\$env:([A-Z_]+)\s*=", ln)}
    assert posix <= windows
    assert windows - posix == {"MANTLE_KEY_PROVIDER", "MANTLE_TOKEN"}
