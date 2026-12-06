"""The service starts on an install without `mantle[semantic]`.

`entroptics_context` is in the `semantic` extra, and a host can install Mantle's wheel without it.
Nothing on the service's import path may then fail: `mantle.main` imports, and a recall preview
falls back to the densest window alone. The check blocks `entroptics_context` at the import
system in a subprocess (this process imported it long ago), and first proves the blocker fires.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

_SCRIPT = '''
import json, sys

assert "entroptics_context" not in sys.modules
MARK = "entroptics_context is blocked"


class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "entroptics_context" or fullname.startswith("entroptics_context."):
            raise ImportError(f"{MARK}: {fullname}")
        return None


sys.meta_path.insert(0, Blocker())
v = {}
try:
    import entroptics_context  # noqa: F401
    v["blocked"] = False
except ImportError as exc:
    v["blocked"] = MARK in str(exc)

try:
    import mantle.main  # noqa: F401
    v["main"] = "imported"
except Exception as exc:
    v["main"] = f"{type(exc).__name__}: {exc}"

from mantle.search.beacon.density import dense_excerpt, dense_windows
body = " ".join(["aaaa aaaa aaaa aaaa aaaa"] * 12) + " the quick brown fox jumps over a lazy dog " * 3
v["windows"] = dense_windows(body)
v["excerpt"] = dense_excerpt(body)
print(json.dumps(v))
'''


def _run() -> dict:
    out = subprocess.run([sys.executable, "-c", _SCRIPT], capture_output=True, text=True,
                         env=dict(os.environ), timeout=300)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_the_service_imports_and_a_preview_keeps_its_densest_window_without_the_extra():
    v = _run()
    assert v["blocked"], "the blocker must fire, or this test proves nothing"
    assert v["main"] == "imported"
    assert len(v["windows"]) == 1
    assert "fox" in v["excerpt"]
