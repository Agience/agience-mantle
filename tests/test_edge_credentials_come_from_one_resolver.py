"""The edge store's credentials come from one resolver (`content_service._edge_credentials`), at
import and at every `reinit_edge_clients`, so `CONTENT_EDGE_*` takes effect after boot.

Boot always reinitialises the edge clients. When reinit read only the MinIO names and a literal
default, an operator's `CONTENT_EDGE_ACCESS_KEY_ID` applied until boot finished and then was
replaced, while the search wiring still counted it as configured.
"""
from __future__ import annotations

import pytest

from mantle.services import content_service as cs

_NAMES = ("CONTENT_EDGE_ACCESS_KEY_ID", "CONTENT_EDGE_SECRET_ACCESS_KEY", "MINIO_ROOT_USER",
          "CONTENT_ROOT_USER", "CONTENT_ROOT_PASSWORD")


@pytest.fixture
def made(monkeypatch):
    """The credentials each edge client is made with, and a MinIO password in the key files."""
    for name in _NAMES:
        monkeypatch.delenv(name, raising=False)
    from prism.trust import key_manager
    monkeypatch.setattr(key_manager, "get_minio_pass", lambda: "minio-pass")
    clients: list = []
    monkeypatch.setattr(cs, "_make_s3_client", lambda **kw: clients.append(kw) or object())
    monkeypatch.setattr(cs, "forget_edge_presence", lambda: None)
    for name in ("_s3_edge_internal", "_s3_edge_public", "_s3_edge_server",
                 "_EDGE_ACCESS_KEY_ID", "_EDGE_SECRET_ACCESS_KEY", "_BUCKET_CHECKED",
                 "_CORS_APPLIED", "_CORS_UNSUPPORTED"):
        monkeypatch.setattr(cs, name, getattr(cs, name))
    return clients


def _keys(clients):
    return {(c["access_key_id"], c["secret_access_key"]) for c in clients}


def test_the_edge_settings_win_after_reinit(made, monkeypatch):
    monkeypatch.setenv("CONTENT_EDGE_ACCESS_KEY_ID", "edge-id")
    monkeypatch.setenv("CONTENT_EDGE_SECRET_ACCESS_KEY", "edge-secret")
    monkeypatch.setenv("MINIO_ROOT_USER", "minio-user")
    cs.reinit_edge_clients()
    assert made and _keys(made) == {("edge-id", "edge-secret")}
    assert (cs._EDGE_ACCESS_KEY_ID, cs._EDGE_SECRET_ACCESS_KEY) == ("edge-id", "edge-secret")


def test_a_minio_stack_uses_its_own_user_and_password(made, monkeypatch):
    monkeypatch.setenv("MINIO_ROOT_USER", "minio-user")
    cs.reinit_edge_clients()
    assert _keys(made) == {("minio-user", "minio-pass")}


def test_no_access_key_id_is_invented(made):
    cs.reinit_edge_clients()
    assert _keys(made) == {(None, "minio-pass")}
    assert cs._edge_credentials() == (None, "minio-pass")


def test_with_no_secret_the_clients_are_left_as_they_were(made, monkeypatch):
    from prism.trust import key_manager

    def unset():
        raise RuntimeError("MinIO password not initialized")

    monkeypatch.setattr(key_manager, "get_minio_pass", unset)
    cs.reinit_edge_clients()
    assert made == []
    monkeypatch.setenv("CONTENT_ROOT_PASSWORD", "root-pass")
    monkeypatch.setenv("CONTENT_ROOT_USER", "root-user")
    assert cs._edge_credentials() == ("root-user", "root-pass")
