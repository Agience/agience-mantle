"""A sign-in Origin narrows to Mantle for a native client (mantle-login's, scope `mantle:home`) is
the owner's own: it enrols their home node (the key export included), dials its lane and runs the
upstream round over the owner's roots, and reaches no other route."""
from __future__ import annotations

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from mantle.routers import home_enrol_router
from mantle.services import dependencies as D

USER = "u-1"


def _home(scope="mantle:home"):
    return D.AuthContext(principal_id=USER, principal_type="user", user_id=USER, actor="mantle",
                         delegation_aud="mantle", narrowed=True, scope=scope)


def _req(method, path):
    return Request({"type": "http", "method": method, "headers": [], "path": path,
                    "query_string": b""})


@pytest.mark.parametrize("method, path", [
    ("POST", "/keys/home-enrol"),
    ("GET", "/mesh/plane/lane-1"),
    ("HEAD", "/mesh/plane/lane-1"),
    ("PUT", "/mesh/plane/lane-1"),
    ("GET", "/core/roots"),
    ("GET", "/core/peer/r-1/digest"),
    ("GET", "/core/peer/r-1/keys/7"),
    ("GET", "/core/peer/r-1/wait"),
    ("POST", "/core/peer/r-1/rows"),
    ("POST", "/core/peer/r-1/apply"),
])
def test_it_reaches_the_home_routes_as_the_owner(method, path):
    auth = _home()
    D.enforce_narrowed_bounds(auth, _req(method, path))
    assert home_enrol_router._own_sign_in(auth) == USER


@pytest.mark.parametrize("method, path", [
    ("GET", "/artifacts/visible"),
    ("POST", "/artifacts"),
    ("GET", "/core/nodes/r-1"),
    ("POST", "/core/peer/r-1/digest"),
    ("DELETE", "/mesh/plane/lane-1"),
    ("POST", "/keys/home-enrol/other"),
])
def test_it_reaches_nothing_else(method, path):
    with pytest.raises(HTTPException) as e:
        D.enforce_narrowed_bounds(_home(), _req(method, path))
    assert e.value.status_code == 403


def test_another_audience_s_delegation_does_not_reach_the_home_routes():
    ember = D.AuthContext(principal_id=USER, principal_type="user", user_id=USER, actor="ember",
                          delegation_aud="ember", narrowed=True, scope="mantle:home")
    with pytest.raises(HTTPException):
        D.enforce_narrowed_bounds(ember, _req("POST", "/keys/home-enrol"))


def _acting(scope, narrowed="mantle", actor="mantle"):
    from types import SimpleNamespace
    return SimpleNamespace(principal_id=USER, principal_type="user", source="request",
                           credential=SimpleNamespace(token="t"), scope=scope, narrowed=narrowed,
                           actor=actor)


def test_the_export_takes_the_home_sign_in_and_no_other_narrowed_one():
    from mantle.search.mantle.threshold_custody import is_persons_own_credential
    from mantle.services.home_enrol import HOME_SCOPE

    home = _acting(HOME_SCOPE)
    assert is_persons_own_credential(home, scope=HOME_SCOPE)               # enrol's export
    assert not is_persons_own_credential(home)                             # splitting a key: never
    assert not is_persons_own_credential(_acting("ember:memory", "ember", "ember"), scope=HOME_SCOPE)
    assert not is_persons_own_credential(_acting(HOME_SCOPE, actor="agience-server-iris"),
                                         scope=HOME_SCOPE)                 # a persona: never
