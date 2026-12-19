"""An approval is an artifact, and its decision is an edit like any other: the version that sets its
state is signed by the person deciding, names the version before it, and is written only by someone
who holds update. Who decided is stamped from that writer, so it cannot be written by hand, and a
person who only reads the approval cannot decide it."""
from __future__ import annotations

import os

import pytest

from mantle.attenuation import Mask
from mantle.core.seal import Seal, digest
from mantle.core.service import Core, NotFound
from mantle.core.store import GrantRow, Store
from mantle.services import type_offers

APPROVAL = "application/vnd.agience.approval+json"
WORKSPACE = "application/vnd.agience.workspace+json"
READ = Mask.of(("read",)).code
DECIDE = Mask.of(("read", "update")).code


@pytest.fixture
def world(tmp_path):
    type_offers.set_definitions({APPROVAL: {"content_type": APPROVAL, "fields": {
        "decided_by": {"on_update": {"stamp": "caller", "when": "state"}},
        "decided_at": {"on_update": {"stamp": "time", "when": "state"}}}}})
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    ann = core.session("ann")
    home = ann.create(content_type=WORKSPACE, context={"title": "Releases"})["id"]
    ask = ann.create(content_type=APPROVAL, context={"title": "ship 202612.12", "state": "pending"},
                     parent=home)["id"]
    core.store.put_grant(GrantRow("g-carol", "carol", home, DECIDE, "active"))
    core.store.put_grant(GrantRow("g-bob", "bob", home, READ, "active"))
    yield core, ask
    core.store.close()
    type_offers.set_definitions({})


def _record(core, node_id):
    n = core.store.node(node_id)
    return Seal(core.secret).open(n.root_id, n.id, n.sealed)


def test_a_decision_is_a_version_signed_by_the_person_deciding(world):
    core, ask = world
    before = _record(core, ask)
    carol = core.session("carol")
    carol.update(ask, context={**carol.read(ask)["context"], "state": "approved"})
    after = _record(core, ask)
    assert after["context"]["state"] == "approved"
    assert after["context"]["decided_by"] == "carol"
    assert after["context"]["decided_at"]
    assert (after["signed_by"], after["parent"]) == ("carol", digest(before))


def test_who_decided_is_stamped_from_the_writer_not_written_by_hand(world):
    core, ask = world
    carol = core.session("carol")
    carol.update(ask, context={**carol.read(ask)["context"], "state": "declined",
                               "decided_by": "ann"})
    assert _record(core, ask)["context"]["decided_by"] == "carol"


def test_a_person_who_only_reads_the_approval_cannot_decide_it(world):
    core, ask = world
    bob = core.session("bob")
    with pytest.raises(NotFound):
        bob.update(ask, context={**bob.read(ask)["context"], "state": "approved"})
    ctx = _record(core, ask)["context"]
    assert ctx["state"] == "pending"
    assert "decided_by" not in ctx
