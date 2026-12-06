"""Every secret key file is its owner's alone, and the server will not start while another user can
read one. A fresh `mantle-init-keys` gives 0600 keys (`content.key` among them) in a 0700 directory;
a key the node mints later is 0600; `mantle-serve` writes everything under umask 077. At start a
key file only its owner could have written (as an earlier release left it under the shell's umask)
is set to 0600 and logged, and the lifespan refuses any other key file the group or the world can
read, unless `MANTLE_KEY_MODES=warn`.
File modes are POSIX: on Windows these tests are skipped and the check finds nothing."""
from __future__ import annotations

import asyncio
import logging
import os
import stat
from pathlib import Path

import pytest

from mantle import key_files
from mantle.scripts import dev_init_keys

posix = pytest.mark.skipif(os.name == "nt", reason="file modes are POSIX")


def _mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


@pytest.fixture
def loose_umask():
    old = os.umask(0o022)
    yield
    os.umask(old)


@posix
def test_a_fresh_init_gives_owner_only_keys_in_owner_only_directories(tmp_path, loose_umask):
    keys = tmp_path / "data" / "deep" / "keys"
    assert dev_init_keys.main(["--keys-dir", str(keys)]) == 0
    for name in dev_init_keys._KEYSET:
        want = 0o600 if key_files.is_secret(name) else 0o644
        assert _mode(keys / name) == want, name
    assert (keys / "content.key").is_file(), "the content cipher's key is part of the keyset"
    for d in (keys, keys.parent, tmp_path / "data"):
        assert _mode(d) == 0o700, d
    assert key_files.exposed(keys) == []


@posix
def test_a_forced_init_over_a_readable_keyset_leaves_it_owner_only(tmp_path, loose_umask):
    keys = tmp_path / "keys"
    assert dev_init_keys.main(["--keys-dir", str(keys)]) == 0
    for name in ("encryption.key", "content.key", "mantle.private.pem"):
        os.chmod(keys / name, 0o644)
    os.chmod(keys, 0o755)
    assert dev_init_keys.main(["--keys-dir", str(keys), "--force"]) == 0
    assert key_files.exposed(keys) == []
    assert _mode(keys) == 0o700


@posix
def test_a_key_the_node_mints_is_owner_only(tmp_path, loose_umask):
    from mantle.shard import content, region
    keys = tmp_path / "keys"
    keys.mkdir()
    content._KEY_CACHE.clear()
    content._content_key(keys, create=True)
    assert _mode(keys / "content.key") == 0o600
    region.principal_secret(keys, create=True)
    assert _mode(keys / region.SECRET_FILENAME) == 0o600
    region.provision_secret(tmp_path / "other", os.urandom(region.SECRET_BYTES).hex())
    assert _mode(tmp_path / "other" / region.SECRET_FILENAME) == 0o600


@posix
def test_a_readable_key_is_refused_and_named_with_its_fix(tmp_path, caplog):
    """In a keys directory the group can write, someone else could have put the key there: it is
    refused, not tightened."""
    keys = tmp_path / "keys"
    keys.mkdir()
    os.chmod(keys, 0o770)
    (keys / "content.key").write_text("k\n")
    (keys / "mantle.public.pem").write_text("public\n")
    os.chmod(keys / "content.key", 0o644)
    os.chmod(keys / "mantle.public.pem", 0o644)
    with pytest.raises(key_files.KeyFilesExposed) as e:
        key_files.check_key_modes([keys], env={})
    said = str(e.value)
    assert "content.key (0644)" in said and "chmod 600 %s" % (keys / "content.key") in said
    assert "mantle.public.pem" not in said, "public material is meant to be read"
    assert "MANTLE_KEY_MODES=warn" in said

    with caplog.at_level(logging.WARNING, logger="mantle.key_files"):
        assert key_files.check_key_modes([keys], env={"MANTLE_KEY_MODES": "warn"})
    assert "Starting anyway" in caplog.text

    os.chmod(keys / "content.key", 0o600)
    os.chmod(keys, 0o700)
    assert key_files.check_key_modes([keys], env={}) == []


@posix
def test_a_keys_directory_as_the_platform_installer_leaves_it_starts(tmp_path):
    """The installer's modes: secrets 0400, public material 0444, `minio.pass` 0444 for the object
    store's container, and the directory 0711. The node starts beside them."""
    keys = tmp_path / "keys"
    keys.mkdir()
    for name, mode in (("encryption.key", 0o400), ("platform_internal.secret", 0o400),
                       ("mantle.private.pem", 0o400), ("mantle.public.pem", 0o444),
                       ("instance.uuid", 0o444), ("minio.pass", 0o444)):
        (keys / name).write_text("x\n")
        os.chmod(keys / name, mode)
    os.chmod(keys, 0o711)
    key_files.check_key_modes([keys], env={})


@posix
def test_the_server_refuses_to_start_with_a_readable_key(tmp_path, monkeypatch):
    keys = tmp_path / "keys"
    keys.mkdir()
    os.chmod(keys, 0o770)
    (keys / "encryption.key").write_text("not-loaded\n")
    os.chmod(keys / "encryption.key", 0o644)
    monkeypatch.setenv("KEYS_DIR", str(keys))
    monkeypatch.setenv("MANTLE_LATTICE_PATH", str(tmp_path / "db" / "mantle.db"))
    monkeypatch.delenv("MANTLE_KEY_MODES", raising=False)
    from mantle import main

    async def start():
        async with main.lifespan(main.app):
            pass

    with pytest.raises(key_files.KeyFilesExposed, match="encryption.key"):
        asyncio.run(start())


@posix
def test_mantle_serve_writes_under_an_owner_only_umask(monkeypatch):
    import uvicorn
    from mantle.scripts import serve
    seen = []

    def _run(target, **options):
        u = os.umask(0)
        os.umask(u)
        seen.append(u)

    monkeypatch.setattr(uvicorn, "run", _run)
    monkeypatch.delenv("MANTLE_WORKERS", raising=False)
    old = os.umask(0o022)
    try:
        assert serve.main(["--port", "0"]) == 0
    finally:
        os.umask(old)
    assert seen == [0o077]


def test_a_secret_is_written_whole_and_an_exclusive_write_never_replaces_one(tmp_path):
    p = tmp_path / "k"
    key_files.write_secret(p, b"first")
    key_files.write_secret(p, b"second")
    assert p.read_bytes() == b"second"
    with pytest.raises(FileExistsError):
        key_files.write_secret(p, b"third", exclusive=True)
    assert p.read_bytes() == b"second"


def _earlier_release_keys(tmp_path, mode):
    """A keys directory as an earlier release left it: 0700, its keys written under the shell's
    umask."""
    keys = tmp_path / "keys"
    keys.mkdir(mode=0o700)
    os.chmod(keys, 0o700)
    for name in ("content.key", "encryption.key", "mantle.public.pem"):
        (keys / name).write_text("k\n")
        os.chmod(keys / name, 0o644 if name.endswith(".pem") else mode)
    return keys


@posix
def test_a_key_an_earlier_release_left_readable_is_set_owner_only_and_logged(tmp_path, caplog):
    keys = _earlier_release_keys(tmp_path, 0o644)
    with caplog.at_level(logging.WARNING, logger="mantle.key_files"):
        assert key_files.check_key_modes([keys], env={}) == []
    for name in ("content.key", "encryption.key"):
        assert _mode(keys / name) == 0o600, name
        assert "%s was 0644; set to 0600" % (keys / name) in caplog.text
    assert _mode(keys / "mantle.public.pem") == 0o644, "public material is left as it is"
    assert key_files.tighten(keys) == [], "once: a second start changes nothing"


@posix
def test_a_group_writable_key_is_set_owner_only_only_where_the_group_is_the_owner_s_own(
        tmp_path, monkeypatch):
    keys = _earlier_release_keys(tmp_path, 0o664)
    monkeypatch.setattr(key_files, "_private_group", lambda gid, uid: False)
    with pytest.raises(key_files.KeyFilesExposed, match=r"content.key \(0664\)"):
        key_files.check_key_modes([keys], env={})
    monkeypatch.setattr(key_files, "_private_group", lambda gid, uid: True)
    assert key_files.check_key_modes([keys], env={}) == []
    assert _mode(keys / "content.key") == 0o600


@posix
def test_a_key_another_user_owns_is_still_refused(tmp_path, monkeypatch):
    keys = _earlier_release_keys(tmp_path, 0o644)
    me = os.geteuid()
    monkeypatch.setattr(key_files.os, "geteuid", lambda: me + 1)
    with pytest.raises(key_files.KeyFilesExposed, match="content.key"):
        key_files.check_key_modes([keys], env={})
    assert _mode(keys / "content.key") == 0o644


@posix
def test_a_key_under_a_group_writable_directory_or_world_writable_is_still_refused(tmp_path):
    keys = _earlier_release_keys(tmp_path, 0o644)
    os.chmod(keys, 0o770)
    with pytest.raises(key_files.KeyFilesExposed, match="content.key"):
        key_files.check_key_modes([keys], env={})
    os.chmod(keys, 0o700)
    os.chmod(keys / "content.key", 0o646)
    with pytest.raises(key_files.KeyFilesExposed, match=r"content.key \(0646\)"):
        key_files.check_key_modes([keys], env={})

