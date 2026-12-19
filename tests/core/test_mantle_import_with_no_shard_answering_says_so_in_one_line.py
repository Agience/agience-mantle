"""`mantle-import` run with no shard answering at its `--url` ends with one line naming that URL,
that nothing answers there and how to start or name the shard, and a non-zero exit, not a
traceback."""
from __future__ import annotations

import socket

import pytest

from mantle.scripts import import_sources as imp


def _quiet_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def test_an_import_with_no_shard_answering_says_so_in_one_line(tmp_path):
    (tmp_path / "Notes").mkdir()
    (tmp_path / "Notes" / "a.md").write_text("a note", encoding="utf-8")
    url = _quiet_url()

    with pytest.raises(SystemExit) as ended:
        imp.main(["--url", url, "--token", "t", "folder", str(tmp_path / "Notes")])

    said = ended.value.code
    assert isinstance(said, str), "a message, so the exit status is non-zero"
    assert "\n" not in said
    assert f"nothing answers at {url}" in said
    assert "mantle-serve" in said and "--url" in said
