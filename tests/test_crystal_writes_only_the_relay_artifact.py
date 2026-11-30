"""Crystal, as the desktop relay's host, writes the person's relay server artifact and nothing else (B-892).

Origin exchanges a delegation narrowed to the relay (scope `relay:host`) from Crystal only, for
Crystal's server delegation with that scope. Mantle lets that delegation create the person's relay
server artifact (identity `relay:<person>`) and update its relay block, and refuses every other route
and every other body.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

from fastapi import HTTPException

from mantle.services import dependencies as D
from mantle.services.artifact_identity import derive_artifact_id

USER = "user-relay-1"
OTHER = "user-relay-2"
MCP = "application/vnd.agience.mcp-server+json"


def _auth(actor="agience-server-crystal", scope="relay:host", user=USER):
    return D.AuthContext(principal_id=user, principal_type="user", user_id=user, actor=actor,
                         delegation_aud="mantle", narrowed=True, scope=scope)


def _reaches(auth, method, path):
    try:
        D.enforce_narrowed_bounds(auth, NS(method=method, url=NS(path=path)))
        return True
    except HTTPException:
        return False


def _create(**over):
    body = {"content_type": MCP, "name": "Desktop relay", "identity": f"relay:{USER}",
            "context": {"mcp_server": {"kind": "relay", "online": True}}}
    body.update(over)
    return {k: v for k, v in body.items() if v is not None}


def _write_ok(auth, body, artifact_id=None):
    try:
        D.relay_write_allowed(auth, body, artifact_id)
        return True
    except HTTPException:
        return False


RELAY_ID = derive_artifact_id(USER, f"relay:{USER}")


def test_the_relay_host_reaches_create_and_update_only():
    a = _auth()
    assert _reaches(a, "POST", "/artifacts")
    assert _reaches(a, "PATCH", f"/artifacts/{RELAY_ID}")
    for method, path in (("GET", f"/artifacts/{RELAY_ID}"), ("DELETE", f"/artifacts/{RELAY_ID}"),
                         ("POST", "/artifacts/search"), ("GET", "/artifacts")):
        assert not _reaches(a, method, path), (method, path)


def test_another_persona_or_scope_does_not_reach_the_relay_routes():
    assert not _reaches(_auth(actor="agience-server-lumen"), "PATCH", f"/artifacts/{RELAY_ID}")
    assert not _reaches(_auth(scope="relay:host persona:crystal x:y"), "PATCH",
                        f"/artifacts/{RELAY_ID}")


def test_the_create_is_the_person_s_own_relay_artifact():
    a = _auth()
    assert _write_ok(a, _create())
    assert not _write_ok(a, _create(identity=f"relay:{OTHER}"))
    assert not _write_ok(a, _create(identity="notes"))
    assert not _write_ok(a, _create(content_type="text/plain"))
    assert not _write_ok(a, _create(container_id="col-1"))
    assert not _write_ok(a, _create(source_artifact_id="art-1"))
    assert not _write_ok(a, _create(content="anything"))
    assert not _write_ok(a, _create(context={"mcp_server": {"kind": "stdio", "online": True}}))
    assert not _write_ok(a, _create(context={"mcp_server": {"kind": "relay"}, "x": 1}))
    assert not _write_ok(a, _create(context={"mcp_server": {"kind": "relay", "url": "x"}}))


def test_the_update_is_the_relay_block_on_that_artifact_alone():
    a = _auth()
    off = {"context": {"mcp_server": {"kind": "relay", "online": False}}}
    assert _write_ok(a, off, RELAY_ID)
    assert not _write_ok(a, off, derive_artifact_id(OTHER, f"relay:{OTHER}"))
    assert not _write_ok(a, off, "some-other-artifact")
    assert not _write_ok(a, dict(off, name="renamed"), RELAY_ID)
    assert not _write_ok(a, {"content": "x"}, RELAY_ID)
    assert not _write_ok(a, {"context": {"mcp_server": {"kind": "relay", "online": "no"}}}, RELAY_ID)


def test_other_delegations_are_untouched_by_the_relay_check():
    lumen = D.AuthContext(principal_id=USER, principal_type="user", user_id=USER,
                          actor="agience-server-lumen", delegation_aud="mantle", narrowed=True,
                          scope="persona:lumen")
    assert _write_ok(lumen, {"content_type": "text/plain", "content": "x"})
    crystal = _auth(scope="persona:crystal")
    assert _write_ok(crystal, {"content_type": "text/plain", "content": "x"}, "art-1")
    plain = D.AuthContext(principal_id=USER, principal_type="user", user_id=USER)
    assert _write_ok(plain, {"name": "x"}, "art-1")


def test_is_relay_host():
    assert D.is_relay_host(_auth())
    assert not D.is_relay_host(_auth(actor="agience-server-lumen"))
    assert not D.is_relay_host(_auth(scope="persona:crystal"))
