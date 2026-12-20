"""Crystal's server delegation reaches the core's routes that answer what its `/artifacts` routes
answered, and the core's update, which a type's operation writes through as the person (a notice's
Done and Snooze): Mantle decides that write by the person's own Update. It erases nothing.

Crystal's client reads and writes the core (`crystal/mantle.py`): a person's New workspace goes
through Crystal's `/types/name`, and Crystal reads the core on the delegation Origin narrowed to it.
Refused there, the app made no workspace.
"""
from __future__ import annotations

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from mantle.services import dependencies as D

USER = "u-1"
NODE = "8ffa2099-a941-584a-a479-c916acde43c3"


def _crystal():
    return D.AuthContext(principal_id=USER, principal_type="user", user_id=USER,
                         actor="agience-server-crystal", delegation_aud="mantle", narrowed=True,
                         scope="persona:crystal")


def _req(method, path):
    return Request({"type": "http", "method": method, "headers": [], "path": path,
                    "query_string": b""})


REACHED = [
    ("GET", f"/core/nodes/{NODE}"),
    ("GET", f"/core/nodes/{NODE}/children"),
    ("GET", f"/core/nodes/{NODE}/links"),
    ("GET", "/core/visible"),
    ("GET", "/core/roots"),
    ("GET", "/core/search"),
    ("POST", "/core/nodes"),
    ("POST", f"/core/nodes/{NODE}/children"),
    ("POST", f"/core/nodes/{NODE}/links"),
    ("PUT", f"/core/nodes/{NODE}"),
]

REFUSED = [
    ("DELETE", f"/core/nodes/{NODE}"),
    ("POST", f"/core/nodes/{NODE}/trash"),
    ("DELETE", f"/core/nodes/{NODE}/links/member"),
    ("GET", f"/core/nodes/{NODE}/history"),
]


@pytest.mark.parametrize("method,path", REACHED)
def test_crystal_reads_and_files_on_the_core(method, path):
    D.enforce_narrowed_bounds(_crystal(), _req(method, path))


@pytest.mark.parametrize("method,path", REFUSED)
def test_crystal_erases_nothing_on_the_core(method, path):
    with pytest.raises(HTTPException) as e:
        D.enforce_narrowed_bounds(_crystal(), _req(method, path))
    assert e.value.status_code == 403


def test_a_timer_s_crystal_delegation_writes_its_own_state_on_the_core(monkeypatch):
    monkeypatch.setattr(D, "job_reach_of", lambda auth: {"seeds": [NODE]})
    D.enforce_narrowed_bounds(_crystal(), _req("PUT", f"/core/nodes/{NODE}"))


def test_another_persona_s_delegation_does_not_reach_the_core():
    auth = D.AuthContext(principal_id=USER, principal_type="user", user_id=USER,
                         actor="agience-server-seraph", delegation_aud="mantle", narrowed=True,
                         scope="persona:seraph")
    with pytest.raises(HTTPException):
        D.enforce_narrowed_bounds(auth, _req("GET", "/core/visible"))
