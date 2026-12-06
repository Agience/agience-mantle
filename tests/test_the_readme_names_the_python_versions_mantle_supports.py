"""The README names the Python versions pyproject declares, and links the security policy.

A client reads which Pythons Mantle runs on from the README; the package declares them in
pyproject (`requires-python` and its classifiers). The two must say the same thing.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _declared() -> list:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return re.findall(r'"Programming Language :: Python :: (3\.\d+)"', text)


def test_the_readme_names_every_python_pyproject_declares_and_no_other():
    declared = _declared()
    assert declared, "pyproject declares no Python version classifiers"
    line = next(ln for ln in (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
                if ln.startswith("Mantle runs on Python"))
    assert re.findall(r"3\.\d+", line) == declared, (line, declared)
    low = re.search(r'requires-python = ">=(3\.\d+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert low and low.group(1) == declared[0], "requires-python and the lowest classifier differ"


def test_a_vulnerability_has_a_private_route():
    security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert "connect@agience.ai" in security
    assert "SECURITY.md" in (ROOT / "README.md").read_text(encoding="utf-8")
