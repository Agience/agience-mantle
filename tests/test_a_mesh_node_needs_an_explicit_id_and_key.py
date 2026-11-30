"""A mesh node without an explicit node id or a content key refuses to boot.

Two boxes under one id fork the mesh, so the id is never derived from the host name."""
from __future__ import annotations

import socket
import types

import pytest

from mantle.mesh import daemon, identity, sync


def _store(keys_dir):
    return types.SimpleNamespace(keys_dir=keys_dir)


def test_no_node_id_exits_at_boot_with_a_clear_error(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("EMBER_NODE_ID", raising=False)
    (tmp_path / "content.key").write_bytes(b"x")
    with pytest.raises(SystemExit) as ex:
        daemon.run(_store(tmp_path), interval=0)
    assert ex.value.code == 2
    assert "EMBER_NODE_ID is not set" in capsys.readouterr().err


def test_no_content_key_exits_at_boot_with_a_clear_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("EMBER_NODE_ID", "box-a")
    with pytest.raises(SystemExit) as ex:
        daemon.run(_store(tmp_path), interval=0)
    assert ex.value.code == 2
    assert "no content.key" in capsys.readouterr().err


def test_a_blank_node_id_is_no_id(monkeypatch):
    monkeypatch.setenv("EMBER_NODE_ID", "   ")
    with pytest.raises(identity.MeshIdentityError):
        identity.node_id()


def test_the_host_name_is_never_the_node_id(monkeypatch):
    monkeypatch.delenv("EMBER_NODE_ID", raising=False)
    monkeypatch.delenv("EMBER_SHARDS", raising=False)
    monkeypatch.setattr(socket, "gethostname", lambda: "same-name-box")
    with pytest.raises(identity.MeshIdentityError):
        sync._node_id()


def test_an_explicit_id_and_key_pass(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBER_NODE_ID", "box-a")
    (tmp_path / "content.key").write_bytes(b"x")
    assert identity.require(tmp_path) == "box-a"
    assert sync._node_id() == "box-a"
