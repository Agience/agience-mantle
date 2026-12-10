"""Peer signing and seed provisioning read one keys directory, so the system principal is found.

With `KEYS_DIR` unset, the seed loader mints `instance.uuid` under `config.KEYS_DIR`
(`BASE_DIR/.data/keys`). Peer signing must read the same file, or `get_system_principal_id()`
comes back empty and every caller that acts as the system principal finds no one.
"""
from __future__ import annotations

import json
import uuid

import pytest

from mantle import config
from mantle.services import oidc, peer_signing
from mantle.services.seed_provisioning import loader


@pytest.fixture
def unset_keys_dir(tmp_path, monkeypatch):
    """`KEYS_DIR` absent from the environment; `config.KEYS_DIR` at its default under a fresh
    `BASE_DIR`, with nothing in it yet."""
    base = tmp_path / "base"
    monkeypatch.delenv("KEYS_DIR", raising=False)
    monkeypatch.setattr(config, "BASE_DIR", base)
    monkeypatch.setattr(config, "KEYS_DIR", base / ".data" / "keys")
    return base / ".data" / "keys"


def test_with_keys_dir_unset_both_resolve_the_default_keys_directory(unset_keys_dir):
    assert config.keys_dir() == unset_keys_dir
    assert loader.get_instance_namespace is peer_signing.get_instance_namespace


def test_the_namespace_the_loader_mints_is_the_one_peer_signing_reads(unset_keys_dir):
    assert not (unset_keys_dir / "instance.uuid").exists()

    ns = loader.get_instance_namespace()

    assert (unset_keys_dir / "instance.uuid").read_text(encoding="utf-8").strip() == str(ns)
    assert peer_signing.get_instance_namespace() == ns
    system = peer_signing.get_system_principal_id()
    assert system
    assert system == loader.derive_uuid(ns, "platform", "platform-system-principal")


def test_peer_signing_alone_finds_a_system_principal_with_keys_dir_unset(unset_keys_dir):
    system = peer_signing.get_system_principal_id()
    assert system
    assert peer_signing.get_system_principal_id() == system
    assert uuid.UUID((unset_keys_dir / "instance.uuid").read_text(encoding="utf-8").strip())


def test_seed_file_templates_and_the_authority_manifest_read_the_same_directory(unset_keys_dir):
    unset_keys_dir.mkdir(parents=True)
    manifest = {"trust_anchors": {"mantle": {"jwks": {"keys": []}}}}
    (unset_keys_dir / "authority.manifest.json").write_text(json.dumps(manifest))
    ns = loader.get_instance_namespace()

    assert loader._resolve_directive("{{file:authority.manifest.json}}", ns) == manifest
    assert oidc._read_authority_manifest() == manifest


def test_an_instance_uuid_that_does_not_read_is_never_replaced(unset_keys_dir, monkeypatch):
    """Every platform id derives from the namespace, so a read that fails (text that is not a
    UUID, or an OS error such as running out of file handles) is refused and the file kept: a new
    namespace would move the system principal, and every type definition with it (B-7080)."""
    import errno
    import os
    import pathlib

    import pytest

    unset_keys_dir.mkdir(parents=True)
    path = unset_keys_dir / "instance.uuid"
    path.write_text("not-a-uuid", encoding="utf-8")
    with pytest.raises(peer_signing.InstanceNamespaceUnreadable):
        peer_signing.get_instance_namespace()
    assert path.read_text(encoding="utf-8") == "not-a-uuid"

    kept = "11111111-1111-4111-8111-111111111111"
    path.write_text(kept, encoding="utf-8")
    real = pathlib.Path.read_text

    # Out of file handles (EMFILE, prod 12-08) and a file the process may not read (EACCES).
    for code in (errno.EMFILE, errno.EACCES):
        def refused(self, *a, _code=code, **k):
            if self.name == "instance.uuid":
                raise OSError(_code, os.strerror(_code))
            return real(self, *a, **k)

        monkeypatch.setattr(pathlib.Path, "read_text", refused)
        with pytest.raises(peer_signing.InstanceNamespaceUnreadable, match=os.strerror(code)):
            peer_signing.get_instance_namespace()
        monkeypatch.setattr(pathlib.Path, "read_text", real)
        assert path.read_text(encoding="utf-8") == kept
    assert str(loader.get_instance_namespace()) == kept
