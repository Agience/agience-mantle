"""The platform operators, provisioned on the operator's own credential against a real Origin app:
the operators' collection comes into being at Origin before any creation edge from it is asked
for, so Origin co-signs every edge. B-978, the home test node on rc.9: "Origin did not co-sign this
edge.add change: the collection is unknown to Origin's replica"."""
from __future__ import annotations

import uuid

import pytest

pytest.importorskip("origin")

from mantle.services.acting_principal import ForwardedCredential, acting_as  # noqa: E402
from mantle.services.seed_provisioning import platform_operators as P  # noqa: E402

from .test_a_first_sign_in_is_co_signed_by_a_real_origin import (  # noqa: E402,F401
    _edges_to, _replica, custodian, origin_client)

NS = uuid.UUID("33333333-3333-4333-8333-333333333333")


@pytest.fixture
def node(tmp_path, monkeypatch, origin_client):
    from origin.tests import authority_fixtures as af

    from mantle.services.seed_provisioning import loader, platform_email

    from .test_there_is_no_promotion_state import real_node
    d = real_node(tmp_path, monkeypatch)
    monkeypatch.setattr(loader, "get_instance_namespace", lambda: NS)
    monkeypatch.setattr(platform_email, "_operator_id", lambda db: af.OPERATOR)
    monkeypatch.setattr(P, "apply_remote", lambda _db: 0, raising=False)
    return d


def _provision(node, token):
    from origin.tests import authority_fixtures as af
    with acting_as(af.OPERATOR, principal_type="user", source="request",
                   credential=ForwardedCredential(token)):
        return P.ensure_platform_operators(node)


def test_every_operator_has_its_creation_edge_at_a_real_origin(custodian, node, monkeypatch):
    from origin.models.authority_ledger import AuthorityRoot
    from origin.tests import authority_fixtures as af

    token = af.operator(monkeypatch)
    assert _provision(node, token)
    known = P.ids()
    coll = known[P._COLLECTION_SLUG]
    with _replica() as db:
        assert db.get(AuthorityRoot, coll) is not None, "the collection is a root at Origin"
    for op in P.OPERATORS:
        assert _edges_to(known[op["slug"]]) == [(coll, known[op["slug"]])], op["slug"]
    assert _provision(node, token), "a second pass converges"


@pytest.fixture
def recording(origin_client, monkeypatch):
    """Mantle outside threshold custody: the ledger in record mode, as on the home node."""
    from mantle.db import reach_journal
    from mantle.services import authority_ledger

    from .test_a_first_sign_in_is_co_signed_by_a_real_origin import custodian as made
    gen = made.__wrapped__(origin_client, monkeypatch)
    custodian = next(gen)
    reach_journal.install(authority_ledger.Submitter(custodian, "record"))
    try:
        yield custodian
    finally:
        gen.close()


def test_startup_without_a_credential_leaves_the_seed_route_to_create_the_collection(
        recording, node, monkeypatch):
    """Startup provisions with no request and so no credential of the operator's: Origin cannot be
    asked, and nothing it would have to co-sign is written. The seed route, on the operator's own
    credential, then creates the collection at Origin and co-signs every creation edge."""
    from origin.models.authority_ledger import AuthorityRoot
    from origin.tests import authority_fixtures as af

    token = af.operator(monkeypatch)
    # What startup's provisioning acts as: the operator, with no credential of theirs.
    with acting_as(af.OPERATOR, principal_type="user", scope="platform.operators-provisioning"):
        assert not P.ensure_platform_operators(node), "startup leaves the collection to the seed route"
    known = P.ids()
    assert not P._exists(node, known[P._COLLECTION_SLUG])
    coll = known[P._COLLECTION_SLUG]
    assert _provision(node, token)
    with _replica() as db:
        assert db.get(AuthorityRoot, coll) is not None, "the collection is a root at Origin"
    for op in P.OPERATORS:
        assert _edges_to(known[op["slug"]]) == [(coll, known[op["slug"]])], op["slug"]


def test_a_collection_written_before_origin_co_signed_is_rooted_by_the_seed_route(
        recording, node, monkeypatch):
    """The home test node held an operators collection, and an operator in it, written by an earlier
    start before Origin co-signed this store's reach: Origin's replica did not know the collection
    and refused every creation edge from it. The seed route roots it, on the operator's own
    credential, and every creation edge is then co-signed."""
    from origin.models.authority_ledger import AuthorityRoot
    from origin.tests import authority_fixtures as af

    token = af.operator(monkeypatch)
    known = P.ids()
    coll = known[P._COLLECTION_SLUG]
    first = P.OPERATORS[0]
    with acting_as(af.OPERATOR, principal_type="user", scope="platform.operators-provisioning"):
        P._ensure(node, coll, content_type=P.COLLECTION_CT, name="Platform operators",
                  description="", context={"content_type": P.COLLECTION_CT}, content="",
                  owner=af.OPERATOR)
        P._ensure(node, known[first["slug"]], content_type=P.OPERATOR_CT, name=first["title"],
                  description=first["description"], context=P._context(first), content="",
                  owner=af.OPERATOR)
    with _replica() as db:
        assert db.get(AuthorityRoot, coll) is None, "Origin does not know the collection yet"
    assert _provision(node, token)
    with _replica() as db:
        assert db.get(AuthorityRoot, coll) is not None, "the collection is a root at Origin"
    for op in P.OPERATORS:
        assert _edges_to(known[op["slug"]]) == [(coll, known[op["slug"]])], op["slug"]
    assert _provision(node, token), "a second pass converges"


def _orphan(node):
    """An operators collection, and its first operator, written before Origin co-signed this store."""
    from origin.tests import authority_fixtures as af
    known = P.ids()
    first = P.OPERATORS[0]
    with acting_as(af.OPERATOR, principal_type="user", scope="platform.operators-provisioning"):
        P._ensure(node, known[P._COLLECTION_SLUG], content_type=P.COLLECTION_CT,
                  name="Platform operators", description="",
                  context={"content_type": P.COLLECTION_CT}, content="", owner=af.OPERATOR)
        P._ensure(node, known[first["slug"]], content_type=P.OPERATOR_CT, name=first["title"],
                  description=first["description"], context=P._context(first), content="",
                  owner=af.OPERATOR)
    return known


def test_a_wrapped_origin_client_still_roots_the_collection(recording, node, monkeypatch):
    """Origin's client reached through a wrapper with no `custodian` (a seed plan's check) is still
    where every edge goes, so the collection is rooted there first."""
    from mantle.db import reach_journal
    from origin.models.authority_ledger import AuthorityRoot
    from origin.tests import authority_fixtures as af

    token = af.operator(monkeypatch)
    known = _orphan(node)
    coll = known[P._COLLECTION_SLUG]
    inner = reach_journal._authority

    def wrapped(entry, **kw):
        return inner(entry, **kw)

    reach_journal.install(wrapped)
    try:
        assert _provision(node, token)
    finally:
        reach_journal.install(inner)
    with _replica() as db:
        assert db.get(AuthorityRoot, coll) is not None, "the collection is a root at Origin"
    for op in P.OPERATORS:
        assert _edges_to(known[op["slug"]]) == [(coll, known[op["slug"]])], op["slug"]

