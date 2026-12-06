"""Mantle issues, revokes and lists grants through its own API, over MCP as over
HTTP (B-4907). `issue_grant`, `revoke_grant` and `list_grants` dispatch into the `/grants`
handlers, so the admin check and the clamp are the API's. Each write updates the resolver's
`grant_reach` rows in the same store write: the check that follows a revoke, with nothing in
between, already refuses. With an authority named, each write goes to it to be co-signed under the
ledger's mode (B-4991): a refusal writes nothing, and under threshold custody neither does an
authority that cannot be asked.
"""
from __future__ import annotations

import asyncio
import contextlib
import time
import traceback

import pytest
from fastapi import HTTPException

from mantle.db import group_claims
from mantle.db import lattice_api
from mantle.db import reach_journal
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant
from mantle.routers import mcp_router
from mantle.services.dependencies import AuthContext, check_access

pytestmark = pytest.mark.usefixtures("content_keys")

TENANT = "https://idp.example.test"
ARTIFACT, CONTAINER, OWNER, READER, MEMBER = "a-1", "col-1", "u-owner", "u-reader", "u-member"


@pytest.fixture(autouse=True)
def fresh_claims():
    group_claims.clear()
    yield
    group_claims.clear()


@pytest.fixture
def store(tmp_path):
    db = lattice_api.LatticeDatabase(str(tmp_path / "grants.db"), origin="node-a")
    lattice_api.create_artifact(db, Artifact(
        id=CONTAINER, collection_id="", name="quarterly", content="", created_by=OWNER))
    lattice_api.create_artifact(db, Artifact(
        id=ARTIFACT, root_id=ARTIFACT, collection_id=CONTAINER, name="memo", content="",
        created_by=OWNER, modified_by=OWNER))
    lattice_api.add_artifact_to_collection(db, CONTAINER, ARTIFACT)
    # The creator holds what its grant gives, as a create's own grant does: every action.
    lattice_api.create_grant(db, Grant(
        id="g-owner", resource_id=CONTAINER, grantee_type="user", grantee_id=OWNER, granted_by=OWNER,
        can_create=True, can_read=True, can_update=True, can_delete=True, can_invoke=True,
        can_add=True, can_share=True, can_admin=True, state="active"))
    return db


def _user(uid, authority=None):
    return AuthContext(principal_id=uid, principal_type="user", user_id=uid, authority=authority)


def _tool(store, name, args, auth=None):
    return asyncio.run(mcp_router._call_tool(name, args, auth=auth or _user(OWNER, TENANT),
                                             store_db=store, request=None))


def _allowed(store, auth, action="read", target=ARTIFACT) -> bool:
    try:
        check_access(auth, target, action, store)
        return True
    except HTTPException:
        return False


def _reach(store, uid):
    return [rid for rid, _mask, _gid in lattice_api.active_reach(store, uid, "user")]


def test_a_grant_issued_listed_and_revoked_through_mcp_is_seen_by_the_resolver_at_once(store):
    reader = _user(READER)
    assert not _allowed(store, reader)

    made = _tool(store, "issue_grant", {"resource_id": CONTAINER, "grantee_id": READER,
                                        "can_read": True})
    assert made["grantee_id"] == READER and made["state"] == "active"
    assert _allowed(store, reader) and not _allowed(store, reader, "update")
    assert CONTAINER in _reach(store, READER)

    listed = _tool(store, "list_grants", {"resource_id": CONTAINER})
    assert made["id"] in {g["id"] for g in listed}

    assert _tool(store, "revoke_grant", {"grant_id": made["id"]}) == {"id": made["id"],
                                                                      "state": "revoked"}
    assert not _allowed(store, reader), "the next check after the revoke refuses"
    assert CONTAINER not in _reach(store, READER), "the reach row went with the grant"
    states = {g["id"]: g["state"] for g in _tool(store, "list_grants", {"resource_id": CONTAINER})}
    assert states[made["id"]] == "revoked"


def test_a_group_grant_issued_through_mcp_reaches_its_members_until_revoked(store):
    made = _tool(store, "issue_grant", {"resource_id": CONTAINER, "grantee_type": "group",
                                        "grantee_id": "Engineering", "role": "viewer"})
    group_claims.record(MEMBER, group_claims.ids_from_claim(TENANT, ["Engineering"]),
                        time.time() + 3600)
    member = _user(MEMBER, TENANT)
    assert _allowed(store, member)
    _tool(store, "revoke_grant", {"grant_id": made["id"]})
    assert not _allowed(store, member)


def test_only_an_admin_issues_lists_or_revokes(store):
    made = _tool(store, "issue_grant", {"resource_id": CONTAINER, "grantee_id": READER})
    stranger = _user("u-stranger")
    # A grant the stranger cannot act on is not found, as one that does not exist is; the
    # resource they name is refused.
    for name, args, status in (
            ("issue_grant", {"resource_id": CONTAINER, "grantee_id": "u-x"}, 403),
            ("list_grants", {"resource_id": CONTAINER}, 403),
            ("revoke_grant", {"grant_id": made["id"]}, 404),
            ("revoke_grant", {"grant_id": "no-such-grant"}, 404)):
        with pytest.raises(HTTPException) as e:
            _tool(store, name, args, auth=stranger)
        assert e.value.status_code == status, name
    assert _allowed(store, _user(READER))


class _Origin:
    """Origin's `/internal/authority/entries`: co-signs, refuses, or cannot be asked."""

    def __init__(self, refuse=False, down=False):
        self.entries, self.refuse, self.down = [], refuse, down

    def submit_entry(self, entry, *, credential, proof=None, compensates=None, batch=None):
        from mantle.clients.origin_key_share_client import AuthorityRefused, CustodianUnavailable

        if self.down:
            raise CustodianUnavailable("Origin is unreachable")
        if self.refuse:
            raise AuthorityRefused(403, "the actor holds neither share nor admin")
        self.entries.append((entry, credential))
        n = len(self.entries)
        return {"seq": n, "entry_hash": "h" * 64, "signature": "sig", "kid": "origin-1",
                "head_seq": n, "outcome": "appended"}


@pytest.fixture
def ledger():
    from mantle.services import authority_ledger
    from mantle.services.acting_principal import ForwardedCredential, acting_as

    def install(origin, mode):
        reach_journal.install(authority_ledger.Submitter(origin, mode))
        return origin

    with acting_as(OWNER, principal_type="user", source="request",
                   credential=ForwardedCredential("owner-token")):
        try:
            yield install
        finally:
            reach_journal.uninstall()


@contextlib.contextmanager
def refused_change():
    """`pytest.raises(ReachChangeRefused)`, then the locals of the frames its traceback and causes
    hold are cleared. Each `asyncio.run` leaves a worker thread whose last future keeps the
    exception, and with it the store connection those frames hold, past the end of the test."""
    with pytest.raises(reach_journal.ReachChangeRefused) as caught:
        yield caught
    e, seen = caught.value, set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        traceback.clear_frames(e.__traceback__)
        e = e.__cause__ or e.__context__


def _receipt(store, gid):
    return reach_journal.receipt_of_row(store.graph.db.read(), f"grant:{gid}")


def _grant_ids(store):
    return {g["id"]: g["state"] for g in _tool(store, "list_grants", {"resource_id": CONTAINER})}


@pytest.mark.parametrize("mode", ["record", "enforce"])
def test_with_an_authority_named_a_grant_written_here_is_co_signed_and_keeps_its_receipt(
        store, ledger, mode):
    """B-4991: Mantle writes the grant, in the person's session, and the authority co-signs it.
    `record` is the ledger's mode with Origin named; `enforce` is threshold custody's."""
    origin = ledger(_Origin(), mode)
    made = _tool(store, "issue_grant", {"resource_id": CONTAINER, "grantee_id": READER})
    entry, credential = origin.entries[-1]
    assert entry["kind"] == "grant" and entry["grant_id"] == made["id"]
    assert credential is not None, "sent on the person's own credential"
    assert _receipt(store, made["id"])["seq"] == len(origin.entries)
    assert _allowed(store, _user(READER))

    _tool(store, "revoke_grant", {"grant_id": made["id"]})
    entry, _ = origin.entries[-1]
    assert entry["grant_id"] == made["id"] and entry["state"] == "revoked"
    assert not _allowed(store, _user(READER))


@pytest.mark.parametrize("mode", ["record", "enforce"])
def test_a_grant_the_authority_refuses_is_not_written_in_either_mode(store, ledger, mode):
    from mantle.main import _refused_reach_status

    ledger(_Origin(refuse=True), mode)
    with refused_change() as refused:
        _tool(store, "issue_grant", {"resource_id": CONTAINER, "grantee_id": READER})
    assert _refused_reach_status(refused.value) == 403
    assert list(_grant_ids(store)) == ["g-owner"]
    assert not _allowed(store, _user(READER))


def test_under_threshold_a_grant_the_authority_cannot_co_sign_is_refused(store, ledger):
    from mantle.main import _refused_reach_status

    ledger(_Origin(down=True), "enforce")
    with refused_change() as refused:
        _tool(store, "issue_grant", {"resource_id": CONTAINER, "grantee_id": READER})
    assert _refused_reach_status(refused.value) == 503
    assert list(_grant_ids(store)) == ["g-owner"]


def test_in_record_mode_a_grant_is_written_without_a_receipt_when_the_authority_is_down(
        store, ledger):
    ledger(_Origin(down=True), "record")
    made = _tool(store, "issue_grant", {"resource_id": CONTAINER, "grantee_id": READER})
    assert _grant_ids(store)[made["id"]] == "active" and _receipt(store, made["id"]) is None
