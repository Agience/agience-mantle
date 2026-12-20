"""B-9025, B-9145: `mantle-login` signs a person in through the OIDC issuer the node trusts, in
their own browser, with the code sent back to it on the loopback address and bound to it by PKCE;
`mantle-import` and an MCP search then run as that person.

The node is the real app, trusting a stub issuer as `AGIENCE_TRUSTED_ISSUERS` names it. The issuer
answers its discovery document, the code exchange (checking the verifier against the challenge the
browser carried) and the refresh grant, and signs each access token with its own key. The browser is
a function that follows the sign-in address's redirect to the real loopback listener. Every request
to the node goes through the real auth dependency; the test reads who it resolved.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import urlopen

import httpx
import pytest
from fastapi.testclient import TestClient

from mantle.main import app
from mantle.scripts import import_sources as imp
from mantle.scripts import login

from .. import test_a_local_shard_signs_in_with_an_external_issuer as external
from ..test_a_local_shard_signs_in_with_an_external_issuer import AUDIENCE, ISSUER, _sub_id, _token
from .test_an_external_issuer_s_token_reaches_the_core_as_its_person import core  # noqa: F401

issuer = external.issuer
signed_in = external.signed_in

NODE = "http://testserver"
CLIENT_ID = login.DEFAULT_CLIENT_ID
AUTHORIZE = ISSUER + "/v1/authorize"
TOKEN = ISSUER + "/v1/token"
PERSON_SUB = "00u-person"


class StubIssuer:
    """The issuer's sign-in page and token endpoint, and the node itself, on one transport."""

    def __init__(self, priv, node: TestClient) -> None:
        self.priv, self.node = priv, node
        self.challenges = {}
        self.refreshed = 0
        self.asked = []

    def browser(self, where: str, answer=None) -> None:
        """The person's browser: the sign-in page signs them in and redirects to the callback
        with a code (or with `answer`, as given), the way a real one would."""
        parts = urlsplit(where)
        assert f"{parts.scheme}://{parts.netloc}{parts.path}" == AUTHORIZE
        ask = {k: v[0] for k, v in parse_qs(parts.query).items()}
        assert ask["client_id"] == CLIENT_ID and ask["code_challenge_method"] == "S256"
        assert ask["redirect_uri"].startswith("http://127.0.0.1:")
        self.challenges["code-1"] = (ask["code_challenge"], ask["redirect_uri"])
        query = answer if answer is not None else {"code": "code-1", "state": ask["state"]}
        with urlopen(ask["redirect_uri"] + "?" + urlencode(query), timeout=10) as r:
            assert r.status == 200 and b"Signed in" in r.read()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.startswith(NODE):
            r = self.node.get(request.url.path)
            return httpx.Response(r.status_code, content=r.content, headers=dict(r.headers))
        if url == ISSUER + "/.well-known/openid-configuration":
            return httpx.Response(200, json={"issuer": ISSUER, "jwks_uri": ISSUER + "/v1/keys",
                                             "authorization_endpoint": AUTHORIZE,
                                             "token_endpoint": TOKEN})
        form = dict(httpx.QueryParams(request.content.decode()))
        self.asked.append((url, form))
        if url == TOKEN and form["grant_type"] == "authorization_code":
            challenge, redirect = self.challenges.pop(form["code"], (None, None))
            digest = hashlib.sha256(form["code_verifier"].encode("ascii")).digest()
            if challenge != base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii") \
                    or form["redirect_uri"] != redirect or form["client_id"] != CLIENT_ID:
                return httpx.Response(400, json={"error": "invalid_grant"})
            return httpx.Response(200, json={"access_token": self._access(), "expires_in": 3600,
                                             "refresh_token": "refresh-1", "token_type": "Bearer"})
        if url == TOKEN and form["grant_type"] == "refresh_token":
            assert form["refresh_token"] == "refresh-1"
            self.refreshed += 1
            return httpx.Response(200, json={"access_token": self._access(), "expires_in": 3600})
        return httpx.Response(404)

    def _access(self) -> str:
        return _token(self.priv, ISSUER, AUDIENCE, "idp-key-1", sub=PERSON_SUB,
                      jti=os.urandom(8).hex())


@pytest.fixture
def world(issuer, signed_in, core, tmp_path, monkeypatch):  # noqa: F811
    priv, configure, _ = issuer
    configure()
    node = TestClient(app)
    stub = StubIssuer(priv, node)
    clock = [1_000_000.0]
    with httpx.Client(transport=httpx.MockTransport(stub)) as client:
        yield {"node": node, "stub": stub, "client": client, "home": tmp_path / "home",
               "clock": clock, "seen": signed_in}


def _login(world, out, browser=None):
    return login.browser_login(world["client"], NODE, out=out.append, port=0,
                               open_url=browser or world["stub"].browser, wait_s=10,
                               now=lambda: world["clock"][0], home=world["home"])


def test_a_person_signs_in_in_the_browser_then_imports_and_searches_as_themselves(world, tmp_path):
    said = []
    kept = _login(world, said)
    assert said[0].startswith(f"Sign in at {AUTHORIZE}?")
    assert not world["stub"].challenges, "the code was exchanged once, with the verifier"
    path = login.kept_path(NODE, world["home"])
    assert json.loads(path.read_text(encoding="utf-8"))["issuer"] == ISSUER
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

    token = login.current_token(NODE, now=lambda: world["clock"][0], home=world["home"])
    assert token == kept["access_token"]

    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "plan.md").write_text("The quokka launch moves to spring.", encoding="utf-8")
    shard = imp.Shard(world["node"], token)
    assert imp.import_folder(shard, notes) == {"made": 1, "rewritten": 0, "kept": 0, "skipped": []}

    r = world["node"].post("/mcp", headers={"Authorization": "Bearer " + token},
                           json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                 "params": {"name": "search", "arguments": {"query": "quokka"}}})
    assert r.status_code == 200 and "error" not in r.json(), r.text
    assert "quokka" in json.dumps(r.json()["result"])
    assert {a.user_id for a in world["seen"]} == {_sub_id(PERSON_SUB)}, "every call ran as the person"


def test_a_token_near_expiry_is_refreshed_and_kept(world):
    kept = _login(world, [])
    world["clock"][0] += 3600 - login.EARLY_S + 1
    fresh = login.current_token(NODE, world["client"], now=lambda: world["clock"][0],
                                home=world["home"])
    assert world["stub"].refreshed == 1 and fresh != kept["access_token"]
    again = json.loads(login.kept_path(NODE, world["home"]).read_text(encoding="utf-8"))
    assert again["access_token"] == fresh and again["refresh_token"] == "refresh-1"


def test_an_answer_for_another_sign_in_or_a_refusal_keeps_nothing(world):
    stub = world["stub"]
    with pytest.raises(login.LoginError) as e:
        _login(world, [], lambda where: stub.browser(where, {"code": "code-1", "state": "not-mine"}))
    assert "another sign-in" in str(e.value)
    with pytest.raises(login.LoginError) as e:
        _login(world, [], lambda where: stub.browser(where, {"error": "access_denied",
                                                              "state": parse_qs(urlsplit(where).query)["state"][0]}))
    assert "access_denied" in str(e.value)
    assert not login.kept_path(NODE, world["home"]).exists()


def test_with_no_browser_and_no_answer_the_sign_in_ends_in_time(world):
    with pytest.raises(login.LoginError) as e:
        login.browser_login(world["client"], NODE, out=lambda s: None, port=0,
                            open_url=lambda where: False, wait_s=0.2, home=world["home"])
    assert e.value.code == 1 and "in time" in str(e.value)


def test_the_default_client_is_agience_s_own_with_its_one_callback():
    assert (login.DEFAULT_CLIENT_ID, login.CALLBACK_PORT, login.CALLBACK_PATH) == \
        ("agience-cli", 53134, "/callback")


def test_a_node_that_names_no_issuer_is_said_in_one_line(tmp_path, monkeypatch):
    from mantle import config

    monkeypatch.setattr(config, "TRUSTED_ISSUERS", [])
    monkeypatch.setattr(config, "authorization_servers", lambda: [])
    node = TestClient(app)

    def route(request):
        r = node.get(request.url.path)
        return httpx.Response(r.status_code, content=r.content, headers=dict(r.headers))

    with httpx.Client(transport=httpx.MockTransport(route)) as client:
        with pytest.raises(login.LoginError) as e:
            login.browser_login(client, NODE, out=lambda s: None, port=0, home=tmp_path)
    assert e.value.code == 2 and "names no issuer" in str(e.value)


def test_no_kept_sign_in_reads_as_none(tmp_path):
    assert login.current_token(NODE, home=tmp_path) is None


def test_a_refresh_refused_because_another_process_refreshed_first_takes_its_token(tmp_path):
    """Two processes share one kept sign-in: the one whose refresh the issuer refuses (its refresh
    token already spent) takes the token the other kept, and a refusal with nothing newer kept
    still says to sign in again."""
    path = login.kept_path(NODE, tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = {"access_token": "old", "refresh_token": "r0", "expires_at": 100, "client_id": "c",
            "token_endpoint": "https://issuer/token", "issuer": "https://issuer"}
    path.write_text(json.dumps(kept), encoding="utf-8")

    class Refused:
        status_code = 400

        def json(self):
            return {"error": "invalid_grant"}

    class Other:
        def post(self, url, data):  # the other process refreshes first, then the issuer refuses r0
            path.write_text(json.dumps(dict(kept, access_token="theirs", refresh_token="r1",
                                            expires_at=10_000)), encoding="utf-8")
            return Refused()

    assert login.current_token(NODE, Other(), now=lambda: 99, home=tmp_path) == "theirs"

    class Alone:
        def post(self, url, data):
            return Refused()

    path.write_text(json.dumps(kept), encoding="utf-8")
    with pytest.raises(login.LoginError):
        login.current_token(NODE, Alone(), now=lambda: 99, home=tmp_path)
