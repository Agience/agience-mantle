"""mantle-init-keys prints the README's start command, so a person who copies either gets the same store."""
from __future__ import annotations

import re
from pathlib import Path

from mantle.scripts import dev_init_keys as dik

README = Path(__file__).resolve().parents[1] / "README.md"


def _readme_start() -> str:
    """The README's POSIX start command: the line that sets AGIENCE_BASE_DIR, joined with its continuation."""
    text = README.read_text(encoding="utf-8")
    m = re.search(r"^(AGIENCE_BASE_DIR=\$PWD [^\n]*?)\s*\\\n\s*(mantle-serve[^\n]*)$", text, re.M)
    assert m, "the README gives a start command that sets AGIENCE_BASE_DIR"
    return "%s %s" % (m.group(1), m.group(2).strip())


def test_the_printed_start_line_is_the_readme_s(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert dik.main(["--keys-dir", "./.data/keys"]) == 0
    printed = [line.strip() for line in capsys.readouterr().out.splitlines() if "mantle-serve" in line]
    assert printed == [_readme_start()]
    assert dik.START % "./.data/keys" == _readme_start()
