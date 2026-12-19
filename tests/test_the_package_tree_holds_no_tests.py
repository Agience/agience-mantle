"""The wheel takes every module under src/mantle (`[tool.setuptools.packages.find]`), so a test module
there ships to every install. Tests live under tests/; this fails when one comes back into the package."""
from __future__ import annotations

import pathlib

PKG = pathlib.Path(__file__).resolve().parents[1] / "src" / "mantle"


def test_the_package_tree_holds_no_test_module():
    assert (PKG / "__init__.py").is_file(), f"the package is not at {PKG}; fix the path"
    found = sorted(str(p.relative_to(PKG)) for p in PKG.rglob("*.py")
                   if p.name.startswith("test_") or p.name == "conftest.py")
    assert found == [], f"test modules inside src/mantle ship in the wheel; move them under tests/: {found}"
