"""A sign-in Origin narrows to Mantle for a native client (mantle-login's, scope `mantle:home`) is
the owner's own: it enrols their home node and dials its lane, and reaches no other route."""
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
])
def test_it_reaches_the_home_routes_as_the_owner(method, path):
    auth = _home()
    D.enforce_narrowed_bounds(auth, _req(method, path))
    assert home_enrol_router._own_sign_in(auth) == USER


@pytest.mark.parametrize("method, path", [
    ("GET", "/artifacts/visible"),
    ("POST", "/artifacts"),
    ("GET", "/core/roots"),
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
