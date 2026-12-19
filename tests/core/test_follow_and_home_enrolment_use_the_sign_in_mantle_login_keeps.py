"""`mantle-follow` and home enrolment, given no token, act as the person `mantle-login` signed in (B-9139).
`mantle-follow` reads that sign-in again before each request, so a follow that runs for days keeps a current token;
with no sign-in kept for the source, each says how to sign in."""
from __future__ import annotations

import pytest

from mantle.scripts import follow, login


class _Answer:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


class _Client:
    def __init__(self):
        self.sent = []

    def get(self, path, params=None, headers=None, timeout=None):
        self.sent.append(headers["Authorization"])
        return _Answer({"mark": 7})


def test_each_request_carries_the_token_current_then():
    tokens = iter(["first", "refreshed"])
    client = _Client()
    peer = follow.HttpPeer(client, lambda: next(tokens), "root-1")
    peer.mark()
    peer.mark()
    assert client.sent == ["Bearer first", "Bearer refreshed"]


def test_a_plain_token_is_sent_as_given():
    client = _Client()
    follow.HttpPeer(client, "given", "root-1").mark()
    assert client.sent == ["Bearer given"]


def test_with_no_token_and_no_sign_in_it_names_mantle_login(monkeypatch, capsys):
    monkeypatch.delenv("MANTLE_SOURCE_TOKEN", raising=False)
    monkeypatch.setattr(login, "current_token", lambda url, *a, **k: None)
    with pytest.raises(SystemExit) as e:
        follow.main(["--source", "https://mantle.example", "--root", "root-1", "--once"])
    assert e.value.code == 2
    assert "mantle-login --url https://mantle.example" in capsys.readouterr().err


def test_an_expired_sign_in_says_so(monkeypatch, capsys):
    monkeypatch.delenv("MANTLE_SOURCE_TOKEN", raising=False)

    def expired(url, *a, **k):
        raise login.LoginError(f"the sign-in to {url} has expired; run mantle-login again")

    monkeypatch.setattr(login, "current_token", expired)
    with pytest.raises(SystemExit):
        follow.main(["--source", "https://mantle.example", "--root", "root-1", "--once"])
    assert "has expired; run mantle-login again" in capsys.readouterr().err


def test_home_enrolment_takes_the_same_sign_in_or_a_token_file(monkeypatch, tmp_path):
    from mantle.system import enrol_home

    monkeypatch.setattr(login, "current_token", lambda url, *a, **k: "signed-in" if "origin" in url else None)
    assert enrol_home.source_token("https://origin.example") == "signed-in"
    f = tmp_path / "token"
    f.write_text("from-file\n", encoding="utf-8")
    assert enrol_home.source_token("https://origin.example", str(f)) == "from-file"
    with pytest.raises(SystemExit) as e:
        enrol_home.source_token("https://elsewhere.example")
    assert "mantle-login --url https://elsewhere.example" in str(e.value)
