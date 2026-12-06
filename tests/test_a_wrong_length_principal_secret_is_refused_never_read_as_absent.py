"""A principal secret file of the wrong length is refused, by every reader, with an error naming it.

An empty or truncated `principal.secret` read as absent would send this node back to cleartext
region ids while its peers blind theirs, splitting routing with nothing logged. Reading and
provisioning share one read, so they cannot disagree about one file.
"""
import os

import pytest

from mantle.key_provider import key_ref
from mantle.shard import region


def _secret_file(keys, raw: bytes):
    keys.mkdir(parents=True, exist_ok=True)
    p = key_ref(keys, region.SECRET_FILENAME)
    p.write_bytes(raw)
    return p


@pytest.mark.parametrize("raw", [b"", os.urandom(region.SECRET_BYTES - 1)],
                         ids=["empty", "truncated"])
def test_a_read_of_a_wrong_length_secret_raises_naming_the_file(tmp_path, raw):
    _secret_file(tmp_path / "keys", raw)
    with pytest.raises(ValueError, match=region.SECRET_FILENAME):
        region.principal_secret(tmp_path / "keys")
    with pytest.raises(ValueError, match=region.SECRET_FILENAME):
        region.secret_fingerprint(tmp_path / "keys")


@pytest.mark.parametrize("raw", [b"", os.urandom(region.SECRET_BYTES - 1)],
                         ids=["empty", "truncated"])
def test_provisioning_over_a_wrong_length_secret_raises_and_leaves_it(tmp_path, raw):
    p = _secret_file(tmp_path / "keys", raw)
    offered = os.urandom(region.SECRET_BYTES)
    with pytest.raises(ValueError, match=region.SECRET_FILENAME):
        region.provision_secret(tmp_path / "keys", offered.hex())
    assert p.read_bytes() == raw


def test_an_absent_secret_reads_as_none_and_provisions(tmp_path):
    keys = tmp_path / "keys"
    assert region.principal_secret(keys) is None
    offered = os.urandom(region.SECRET_BYTES)
    assert region.provision_secret(keys, offered.hex()) == offered
    assert region.principal_secret(keys) == offered
    assert region.provision_secret(keys, offered.hex()) == offered      # same bytes: no-op
    with pytest.raises(ValueError, match="DIFFERENT"):
        region.provision_secret(keys, os.urandom(region.SECRET_BYTES).hex())
