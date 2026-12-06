"""OUTBOUND.md names every module of the package that can open a connection.

A pilot reads OUTBOUND.md as the list of every connection a node may open and how to turn each
off. This test reads every module under ``src/mantle`` for an import of a network client, under
its own name, inside a function or under an alias, and fails naming any such module the document
does not name, and any module the document names that no longer imports one (or no longer exists).
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DOC = ROOT / "OUTBOUND.md"

#: The libraries that open a connection, by module name (a submodule counts as its package).
CLIENTS = ("httpx", "requests", "aiohttp", "urllib.request", "urllib3", "http.client", "socket",
           "boto3", "botocore", "aioboto3", "aiobotocore", "smbclient", "smbprotocol", "redis",
           "paho", "hvac", "googleapiclient", "google.auth.transport", "websockets", "websocket",
           "grpc", "ftplib", "smtplib")

_NAMED = re.compile(r"`(src/mantle/[\w/]+\.py)`")


def clients_of(source: str) -> set:
    """The network clients ``source`` imports."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
        else:
            continue
        found |= {c for c in CLIENTS for m in names if m == c or m.startswith(c + ".")}
    return found


def connecting(src: Path) -> set:
    """``src/mantle/...py`` for each module under ``src`` that imports a network client."""
    return {"src/" + p.relative_to(src).as_posix() for p in sorted((src / "mantle").rglob("*.py"))
            if clients_of(p.read_text(encoding="utf-8"))}


def named(doc: str) -> set:
    return set(_NAMED.findall(doc))


def check(src: Path, doc: str) -> None:
    have, listed = connecting(src), named(doc)
    missing, stale = sorted(have - listed), sorted(listed - have)
    assert not missing, (
        "these modules import a network client and OUTBOUND.md does not name them; add each under "
        "the connection it opens, or among the commands: %s" % missing)
    assert not stale, ("OUTBOUND.md names these, which import no network client or do not exist: %s"
                       % stale)


def test_outbound_names_every_module_that_connects():
    check(SRC, DOC.read_text(encoding="utf-8"))


def test_the_scan_sees_every_way_an_import_is_written():
    probe = ("import json\nfrom urllib.request import urlopen as fetch\n"
             "def f():\n    import httpx as h\n    from botocore.config import Config\n")
    assert clients_of(probe) == {"urllib.request", "httpx", "botocore"}
    assert clients_of("import urllib.parse\nfrom .socket import x\n") == set()


def test_a_new_module_that_imports_httpx_fails_naming_it(tmp_path):
    src = tmp_path / "src"
    (src / "mantle" / "services").mkdir(parents=True)
    (src / "mantle" / "services" / "rogue.py").write_text("import httpx\n", encoding="utf-8")
    (src / "mantle" / "services" / "known.py").write_text("import httpx\n", encoding="utf-8")
    doc = "- `src/mantle/services/known.py`\n"
    try:
        check(src, doc)
    except AssertionError as e:
        assert "src/mantle/services/rogue.py" in str(e) and "known.py" not in str(e)
    else:
        raise AssertionError("a module importing httpx that OUTBOUND.md does not name passed")


def test_a_module_dropped_from_the_document_fails_and_so_does_a_stale_name():
    doc = DOC.read_text(encoding="utf-8")
    dropped = doc.replace("`src/mantle/services/oidc.py`", "the issuer module")
    try:
        check(SRC, dropped)
    except AssertionError as e:
        assert "src/mantle/services/oidc.py" in str(e)
    else:
        raise AssertionError("a module removed from OUTBOUND.md passed")
    try:
        check(SRC, doc + "\n- `src/mantle/services/gone.py`\n")
    except AssertionError as e:
        assert "src/mantle/services/gone.py" in str(e)
    else:
        raise AssertionError("a module named in OUTBOUND.md that does not exist passed")
