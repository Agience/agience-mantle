"""The core seals a node's content under its origin root's key, bound to the node (Pharos §24,
§51), and reads the custodian's secret once per request."""
from __future__ import annotations

import os

import pytest

from mantle.core.seal import KEY_NAME, Seal, SealError, make_secret, read_secret


def _seal():
    reads = []
    secret = os.urandom(32)

    def fetch():
        reads.append(1)
        return secret
    return Seal(fetch), reads, secret


def test_content_opens_for_its_node_and_root():
    s, _, _ = _seal()
    blob = s.seal("R", "n1", {"title": "plan", "body": "text"})
    assert b"plan" not in blob and b"text" not in blob
    assert s.open("R", "n1", blob) == {"title": "plan", "body": "text"}


def test_a_blob_does_not_open_for_another_node_or_root_or_once_altered():
    s, _, _ = _seal()
    blob = s.seal("R", "n1", {"title": "plan"})
    with pytest.raises(SealError):
        s.open("R", "n2", blob)
    with pytest.raises(SealError):
        s.open("Q", "n1", blob)
    with pytest.raises(SealError):
        s.open("R", "n1", blob[:-1] + bytes([blob[-1] ^ 1]))
    with pytest.raises(SealError):
        s.open("R", "n1", b"something else")


def test_one_request_reads_the_secret_once_however_many_roots():
    s, reads, _ = _seal()
    for r in ("R", "Q", "R"):
        s.open(r, "n", s.seal(r, "n", {}))
    assert len(reads) == 1


def test_another_request_with_the_same_secret_opens_what_this_one_sealed():
    s, _, secret = _seal()
    blob = s.seal("R", "n1", {"x": 1})
    assert Seal(lambda: secret).open("R", "n1", blob) == {"x": 1}


def test_the_secret_is_made_once_and_never_replaced(tmp_path, monkeypatch):
    monkeypatch.delenv("MANTLE_KEY_PROVIDER", raising=False)
    make_secret(str(tmp_path))
    first = read_secret(str(tmp_path))
    with pytest.raises(Exception):
        make_secret(str(tmp_path))
    assert read_secret(str(tmp_path)) == first and len(first) == 32
    assert (tmp_path / KEY_NAME).exists()


def test_the_custodian_secret_is_kept_as_a_secret():
    from mantle.key_files import is_secret
    assert is_secret(KEY_NAME)


def test_a_new_core_makes_its_secret_and_an_existing_one_never_does(tmp_path, monkeypatch):
    from mantle.core.router import _open
    monkeypatch.delenv("MANTLE_KEY_PROVIDER", raising=False)
    keys, path = tmp_path / "keys", str(tmp_path / "core.db")
    keys.mkdir()
    _open(path, str(keys)).close()
    first = read_secret(str(keys))
    (keys / KEY_NAME).unlink()
    _open(path, str(keys)).close()
    assert not (keys / KEY_NAME).exists()
    _open(str(tmp_path / "other.db"), str(keys)).close()
    assert read_secret(str(keys)) != first


def test_the_core_sits_beside_the_node_s_lattice_store(tmp_path, monkeypatch):
    from mantle.core.router import core_path
    monkeypatch.delenv("MANTLE_CORE_PATH", raising=False)
    monkeypatch.setenv("MANTLE_LATTICE_PATH", str(tmp_path / "data" / "lattice.db"))
    assert core_path() == str(tmp_path / "data" / "mantle-core.db")
    monkeypatch.setenv("MANTLE_CORE_PATH", str(tmp_path / "elsewhere.db"))
    assert core_path() == str(tmp_path / "elsewhere.db")
