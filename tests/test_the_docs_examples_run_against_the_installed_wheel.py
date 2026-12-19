"""The documentation's examples run, and its pages name the product one way.

Each fenced block in `docs/*.md` whose info string is `python example` is run in its own process, in a fresh
venv where the wheel is the only `mantle` (`_wheel`: the one `MANTLE_ACCEPT_WHEEL` names, as a release check
sets it, else one built from this tree), installed offline over the suite's own dependencies, as the pilot
acceptance installs one. An example that exits non-zero fails the test with its page, its line and its output.

The product's name is set once, in `docs/product.json`. A page that names an "Agience ..." product names it as
that file does, so changing the name is one edit there and this test lists every page still to follow.

POSIX only, as the acceptance module is.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parent.parent / "docs"
FENCE = re.compile(r"^```python example[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S)
PRODUCT = re.compile(r"\bAgience [A-Z][a-z]+\b")


def examples(text: str):
    """The runnable examples in a page's text: (line, code) for each `python example` block."""
    return [(text[:m.start()].count("\n") + 1, m.group(1)) for m in FENCE.finditer(text)]


def failures(pages, python, cwd, env):
    """Every example of pages that does not run under python: (page, line, output)."""
    out = []
    for page in pages:
        for line, code in examples(page.read_text(encoding="utf-8")):
            proc = subprocess.run([str(python), "-c", code], cwd=cwd, env=env, capture_output=True, text=True,
                                  timeout=300)
            if proc.returncode:
                out.append((page.name, line, (proc.stdout + proc.stderr)[-2000:]))
    return out


def test_a_broken_example_is_reported_with_its_page_and_line(tmp_path):
    page = tmp_path / "broken.md"
    page.write_text("# A page\n\n```python example\nprint('ok')\n```\n\n```python example\nraise SystemExit(3)\n```\n"
                    "\n```python\nraise SystemExit(4)\n```\n", encoding="utf-8")
    got = failures([page], sys.executable, tmp_path, dict(os.environ))
    assert [(p, line) for p, line, _ in got] == [("broken.md", 7)], "only the runnable block that fails"


def test_every_page_names_the_product_as_product_json_does():
    name = json.loads((DOCS / "product.json").read_text(encoding="utf-8"))["name"]
    assert (DOCS / "README.md").read_text(encoding="utf-8").startswith("# %s" % name)
    wrong = {p.name: sorted(set(PRODUCT.findall(p.read_text(encoding="utf-8"))) - {name})
             for p in sorted(DOCS.glob("*.md"))}
    assert {p: w for p, w in wrong.items() if w} == {}


@pytest.mark.skipif(os.name == "nt", reason="the acceptance harness is POSIX")
def test_every_docs_example_runs_against_the_installed_wheel():
    from .test_the_installed_wheel_passes_the_pilot_acceptance import _env, _run, _suite_path, _wheel
    pages = sorted(DOCS.glob("*.md"))
    assert any(examples(p.read_text(encoding="utf-8")) for p in pages), "the docs carry at least one example"
    root = Path(tempfile.mkdtemp(prefix="mantle-docs-"))
    env = _env(root / "home", root / "keys")
    venv = root / "venv"
    _run([sys.executable, "-m", "venv", venv], root, env)
    py = venv / "bin" / "python"
    own = _run([py, "-c", "import site; print(site.getsitepackages()[0])"], root, env).stdout.strip()
    Path(own, "suite-path.pth").write_text("".join(p + "\n" for p in _suite_path()))
    _run([py, "-m", "pip", "install", "--quiet", "--no-deps", "--no-index", "--ignore-installed", _wheel()],
         root, env)
    assert failures(pages, py, root, env) == []
