"""Every setting `config` takes from the environment or the store is read by some module.

A setting nothing reads still takes a value and changes nothing, so an operator who sets it is
misled. The settings `config._SETTING_MAP` rebinds are exactly the ones some module under `src`
reads, other than `config` itself and the store's defaults table that mirrors it.
"""
from __future__ import annotations

import pathlib
import re

from mantle import config

_SRC = pathlib.Path(config.__file__).resolve().parent
_MIRRORS = {_SRC / "config.py", _SRC / "services" / "platform_settings_service.py"}


def _source() -> str:
    return "\n".join(p.read_text(encoding="utf-8", errors="replace")
                     for p in sorted(_SRC.rglob("*.py")) if p not in _MIRRORS)


def _read(var: str, text: str) -> bool:
    attr = r"\bconfig\.%s\b|getattr\(\s*\w*config,\s*[\"']%s[\"']" % (var, var)
    imported = r"from mantle(?:\.config)? import [^\n]*\b%s\b|from mantle\.config import \([^)]*\b%s\b" % (var, var)
    return bool(re.search(attr, text) or re.search(imported, text, re.S))


def test_the_settings_config_takes_are_the_settings_read():
    text = _source()
    mapped = {var for var, _conv in config._SETTING_MAP.values()}
    unread = sorted(v for v in mapped if not _read(v, text))
    assert mapped and unread == [], "settings config takes that nothing reads: %s" % unread


def test_a_removed_setting_is_gone():
    for name in ("PLATFORM_ENCRYPTION_KEY", "AUTHORITY_DOMAIN", "SEED_COLLECTION_SLUGS"):
        assert not hasattr(config, name), name
    assert "platform.seed_collection_slugs" not in config._SETTING_MAP
