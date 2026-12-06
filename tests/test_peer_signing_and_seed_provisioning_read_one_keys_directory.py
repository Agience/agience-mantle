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


def test_an_unreadable_instance_uuid_is_replaced_in_place(unset_keys_dir):
    unset_keys_dir.mkdir(parents=True)
    (unset_keys_dir / "instance.uuid").write_text("not-a-uuid", encoding="utf-8")

    ns = peer_signing.get_instance_namespace()

    assert (unset_keys_dir / "instance.uuid").read_text(encoding="utf-8").strip() == str(ns)
    assert loader.get_instance_namespace() == ns
