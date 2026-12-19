"""Every `mantle-*` console command runs as `python -m mantle NAME`, so a Windows machine whose application control
blocks an unsigned launcher (mantle-import.exe, B-9149) still runs each one through Python."""
import subprocess
import sys
import tomllib
from pathlib import Path

from mantle import __main__ as cli

ROOT = Path(__file__).resolve().parents[1]


def test_it_serves_every_command_pyproject_declares():
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    assert set(cli.commands()) >= {n[len(cli.PREFIX):] for n in declared if n.startswith(cli.PREFIX)}


def test_a_command_gets_its_arguments_and_an_unknown_one_lists_them():
    got = subprocess.run([sys.executable, "-m", "mantle", "import", "--help"], capture_output=True, text=True)
    assert got.returncode == 0 and "folder" in got.stdout, got.stderr
    bad = subprocess.run([sys.executable, "-m", "mantle", "nosuch"], capture_output=True, text=True)
    assert bad.returncode == 2 and "unknown command 'nosuch'" in bad.stderr and "import" in bad.stderr
