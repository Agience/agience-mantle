"""`/version` names the build even where nothing stamped `build_info.json`.

2026-10-29: a release installs Mantle from its wheel into a slot, with no `build_info.json`, and
production Mantle answered `{"version": ""}`; the platform check could not tell which build it ran.
"""
from __future__ import annotations

import asyncio
from importlib.metadata import version

from mantle import main


def test_an_unstamped_install_names_its_installed_version(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "BUILD_INFO_PATH", str(tmp_path / "absent.json"))
    monkeypatch.setattr(main, "Path", lambda *a: tmp_path / "nowhere" / "x" / "y")
    info = main._load_build_info()
    assert info["version"] == version("agience-mantle") != ""


def _unstamped(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "BUILD_INFO_PATH", str(tmp_path / "absent.json"))
    monkeypatch.setattr(main, "Path", lambda *a: tmp_path / "nowhere" / "x" / "y")


def test_a_release_wheel_names_its_commit_and_build_time(monkeypatch, tmp_path):
    _unstamped(monkeypatch, tmp_path)
    monkeypatch.setattr(main, "_build_stamp", lambda: {"commit": "a" * 40, "build_time": "2026-11-24T10:00:00Z"})
    monkeypatch.setattr(main, "BUILD_INFO", main._load_build_info())
    answer = asyncio.run(main.version())
    assert answer["commit"] == "a" * 40
    assert answer["build_time"] == "2026-11-24T10:00:00Z"
    assert answer["version"] == version("agience-mantle")


def test_a_build_with_no_stamp_names_no_commit(monkeypatch, tmp_path):
    _unstamped(monkeypatch, tmp_path)
    monkeypatch.setattr(main, "_build_stamp", lambda: {})
    monkeypatch.setattr(main, "BUILD_INFO", main._load_build_info())
    answer = asyncio.run(main.version())
    assert answer["commit"] == "" and answer["build_time"] == ""
