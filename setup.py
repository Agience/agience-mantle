"""Stamps a release build with the commit and time it was built from.

The platform release builds the wheel with AGIENCE_BUILD_COMMIT and AGIENCE_BUILD_TIME set; this
writes them into the wheel as `mantle/_build_info.json`, which `/version` reads. A build without
them (a developer's, an editable install) carries no stamp and `/version` names the installed
version alone.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

STAMP = "_build_info.json"


class StampedBuild(build_py):
    def run(self):
        super().run()
        commit = os.environ.get("AGIENCE_BUILD_COMMIT", "").strip()
        if not commit or getattr(self, "editable_mode", False):
            return
        out = Path(self.build_lib) / "mantle" / STAMP
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "commit": commit,
            "build_time": os.environ.get("AGIENCE_BUILD_TIME", "").strip(),
        }), encoding="utf-8")


setup(cmdclass={"build_py": StampedBuild})
