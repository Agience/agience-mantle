"""A Key's token conducts the actions the Key names, share and admin included, and never more than
its maker holds at each check; a credential held to a reach makes a grant only where its reach
carries the right to. A Key at Collaborator lists share and may invite; at Admin it grants
a person directly; one that holds only read makes no grant at all, whatever its maker may do."""
from __future__ import annotations

import pytest
from fastapi import HTTPException

from mantle.routers import credentials_router, mcp_router
from mantle.services import dependencies as D

from . import test_a_card_shared_alone_opens_for_its_reader as _card
from . import test_a_key_artifact_issues_its_token as _keys
from .test_a_timer_s_delegation_reaches_only_its_grant import _allowed, _space
from .test_there_is_no_promotion_state import USER

COLLABORATOR = ["create", "read", "update", "delete", "evict", "invoke", "add", "share"]
ADMIN = COLLABORATOR + ["admin"]

db = _card.db
keyed = _keys.keyed


async def _token(store, runs, actions):
    out = await _keys._key(store, runs, (runs,), actions=actions)
    return D.resolve_auth(out["issued"]["token_hash"], store)


async def _issue(store, auth, **args):
    return await mcp_router._call_tool("issue_grant", args, auth=auth, store_db=store, request=None)


async def test_a_collaborator_key_lists_share_and_holds_it_on_its_collection(keyed):
    _, runs, _, _, record = await _space(keyed)
    auth = await _token(keyed, runs, COLLABORATOR)
    me = await credentials_router.credential_self(auth=auth)
    assert "share" in me["actions"] and "admin" not in me["actions"]
    assert _allowed(keyed, auth, runs, "share") and _allowed(keyed, auth, record, "delete")
    assert not _allowed(keyed, auth, runs, "admin")


async def test_a_key_that_holds_only_read_makes_no_grant(keyed):
    _, runs, _, _, _ = await _space(keyed)
    auth = await _token(keyed, runs, ["read"])
    for args in ({"grantee_type": "user", "grantee_id": _card.OTHER},
                 {"grantee_type": "invite"}):
        with pytest.raises(HTTPException) as refused:
            await _issue(keyed, auth, resource_id=runs, can_read=True, **args)
        assert refused.value.status_code == 403, args
        assert "reach does not carry" in str(refused.value.detail), refused.value.detail


async def test_a_collaborator_key_passes_the_invite_check_and_not_the_direct_one(keyed):
    _, runs, _, _, _ = await _space(keyed)
    auth = await _token(keyed, runs, COLLABORATOR)
    with pytest.raises(HTTPException) as direct:
        await _issue(keyed, auth, resource_id=runs, grantee_type="user", grantee_id=_card.OTHER)
    assert "reach does not carry admin" in str(direct.value.detail)
    with pytest.raises(HTTPException) as invite:
        await _issue(keyed, auth, resource_id=runs, grantee_type="invite")
    # Past the reach: an invite names its sender by a verified address, which a key has none of.
    assert "reach does not carry" not in str(invite.value.detail)


async def test_an_admin_key_grants_a_person_on_its_collection(keyed, monkeypatch):
    """A Key's client is an agent acting for its maker: past its reach, its grant also needs the
    maker's permission slip for it (`services.agent_slip`)."""
    import json
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from mantle import slip
    from mantle.routers.grants_router import CreateGrantRequest
    from mantle.services import agent_slip
    from .test_a_permission_slip_is_checked_offline_from_public_keys import RP, passkey_sign
    passkey = ec.generate_private_key(ec.SECP256R1())
    pem = passkey.public_key().public_bytes(serialization.Encoding.PEM,
                                            serialization.PublicFormat.SubjectPublicKeyInfo).decode()
    monkeypatch.setattr(agent_slip, "published", lambda who: {
        "rp_id": RP, "keys": [{"credential_id": "cred-1", "public_key_pem": pem}]})
    from mantle.db import lattice_api as la
    from mantle.services.seed_provisioning import user_provisioning
    keyed.artifacts.put_artifact({"id": "inbox-maker", "content_type": "application/vnd.agience.collection+json",
                                  "state": "live", "created_by": USER, "context": json.dumps({"title": "Inbox"})})
    monkeypatch.setattr(user_provisioning, "inbox_of", lambda _db, who: "inbox-maker" if who == USER else None)
    _, runs, _, _, _ = await _space(keyed)
    auth = await _token(keyed, runs, ADMIN)
    asked = dict(resource_id=runs, grantee_type="user", grantee_id=_card.OTHER, can_read=True)
    with pytest.raises(HTTPException) as unsigned:
        await _issue(keyed, auth, **asked)
    assert unsigned.value.detail["error"] == "slip_required"
    does = slip.does("grant", agent_slip.arguments(CreateGrantRequest(**asked),
                                                    ("grant_id", "proof", "permission_slip")))
    request = json.loads(next(a["content"] for a in la.list_collection_artifacts(keyed, "inbox-maker")
                              if a.get("content_type") == slip.SLIP_CONTENT_TYPE))
    assert request["does"] == does and request["on"] == runs
    signed = passkey_sign(request, passkey)
    made = await _issue(keyed, auth, **asked, permission_slip=json.dumps(signed))
    assert made["state"] == "active" and made["granted_by"] == USER


async def test_a_key_conducts_no_more_than_its_maker_holds(keyed):
    _, runs, _, _, _ = await _space(keyed)
    _card._share(keyed, runs)                       # the other person reads runs, nothing more
    theirs = D.AuthContext(principal_id=_card.OTHER, principal_type="user", user_id=_card.OTHER,
                           actor="agent-x", scope=D.AGENT_SCOPE, job_reach=(runs,),
                           reach_actions=frozenset(ADMIN))
    assert _allowed(keyed, theirs, runs, "read")
    for action in ("update", "share", "admin"):
        assert not _allowed(keyed, theirs, runs, action), action
