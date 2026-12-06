"""`mantle-serve` with no `--host` listens on 127.0.0.1, so a local shard is not reachable from the
network unless the person running it says so; `--host 0.0.0.0` still listens on every interface."""

import pytest

from mantle.scripts import serve


@pytest.fixture
def started(monkeypatch):
    import uvicorn

    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda target, **options: calls.append(options))
    for name in ("MANTLE_WORKERS", "MANTLE_BACKPLANE_KIND", "MANTLE_BACKPLANE_URI"):
        monkeypatch.delenv(name, raising=False)
    return calls


def test_no_host_binds_to_loopback(started):
    serve.main(["--port", "0"])
    assert [c["host"] for c in started] == ["127.0.0.1"]


def test_listening_on_every_interface_is_asked_for(started):
    serve.main(["--host", "0.0.0.0", "--port", "0"])
    assert [c["host"] for c in started] == ["0.0.0.0"]
