"""The one-way migration copies what a person reaches in the current store into the core, opened by
the current store's own keys once and resealed: the same nodes and edges by count, the same
content, one grant per root where the current store held one per artifact, and nothing of what
the person does not reach."""
from __future__ import annotations

import json
import os
import uuid

from mantle.attenuation import ACTIONS
from mantle.core import shard
from mantle.core.migrate import migrate
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.db import lattice_api as la
from mantle.entities.grant import Grant
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from ..test_a_card_shared_alone_opens_for_its_reader import _create, db  # noqa: F401
from ..test_there_is_no_promotion_state import OTHER, USER

COLLECTION = "application/vnd.agience.collection+json"


def _grant(db, who, resource_id):  # noqa: F811
    la.create_grant(db, Grant(id=str(uuid.uuid4()), resource_id=resource_id, grantee_type="user",
                              grantee_id=who, granted_by=USER, effect="allow",
                              state=Grant.STATE_ACTIVE, **{f"can_{a}": True for a in ACTIONS}))


async def _world(db):  # noqa: F811
    with acting_as(USER, principal_type="user"):
        space = ws.create_container(db, USER, content_type="application/vnd.agience.workspace+json",
                                    name="Home").id
    shelf = (await _create(db, container_id=space, content_type=COLLECTION, name="Shelf"))["id"]
    items = {}
    for title, where in (("Garden plan", space), ("Recipe", shelf), ("Taxes", shelf)):
        a = await _create(db, container_id=where, content=f"body of {title}",
                          context=json.dumps({"title": title}))
        items[title] = a.get("root_id") or a["id"]
    _grant(db, USER, items["Recipe"])            # redundant: the workspace already reaches it
    with acting_as(OTHER, principal_type="user"):
        theirs = ws.create_container(db, OTHER, content_type="application/vnd.agience.workspace+json",
                                     name="Not yours").id
    return space, shelf, items, theirs


async def test_what_the_person_reaches_moves_by_count_and_opens_the_same(db, tmp_path):  # noqa: F811
    space, shelf, items, theirs = await _world(db)
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    with acting_as(USER, principal_type="user"):
        rep = migrate(db, core, USER)
    assert rep.ok, rep.as_dict()
    assert rep.nodes == 5 and rep.edges == 4         # space, shelf and three items
    s = core.session(USER)
    for title, rid in items.items():
        got = s.read(rid)
        assert got["context"]["title"] == title and got["content"] == f"body of {title}"
    assert [h["id"] for h in s.search("taxes")] == [items["Taxes"]]
    assert {n["id"] for n in s.list(shelf)["items"]} == {items["Recipe"], items["Taxes"]}
    assert core.store.node(theirs) is None
    assert core.store.node(items["Taxes"]).root_id == space
    core.store.close()


async def test_grants_collapse_to_the_roots_reach_needs(db, tmp_path):  # noqa: F811
    space, _, items, _ = await _world(db)
    core = Core(Store(str(tmp_path / "core.db")), lambda: b"k" * 32)
    with acting_as(USER, principal_type="user"):
        rep = migrate(db, core, USER)
    assert rep.grants_read >= 2 and rep.grants_kept == 1
    assert [g.resource for g in core.store.grants_of_on(USER, [space, items["Recipe"]])] == [space]
    core.store.close()


async def test_a_second_run_skips_what_is_copied_and_adds_nothing_twice(db, tmp_path):  # noqa: F811
    await _world(db)
    core = Core(Store(str(tmp_path / "core.db")), lambda: b"k" * 32)
    with acting_as(USER, principal_type="user"):
        first = migrate(db, core, USER)
        second = migrate(db, core, USER)
    assert first.ok and second.ok and first.skipped == 0 and second.skipped == first.nodes
    assert (second.nodes, second.edges, second.grants_kept) == (first.nodes, first.edges,
                                                                 first.grants_kept)
    count = core.store.connect().execute(            # the shard root is the core's own
        "SELECT COUNT(*) FROM nodes WHERE content_type != ?", (shard.CONTENT_TYPE,)).fetchone()[0]
    assert count == first.nodes
    core.store.close()


async def test_a_run_stopped_part_way_goes_on_where_it_stopped(db, tmp_path, monkeypatch):  # noqa: F811
    from mantle.core import migrate as m
    await _world(db)
    core = Core(Store(str(tmp_path / "core.db")), lambda: b"k" * 32)
    monkeypatch.setattr(m, "BATCH", 2)
    real, calls = core.store.put_node, []

    def stop_at_the_third(node):
        calls.append(node.id)
        if len(calls) == 3:
            raise RuntimeError("stopped")
        real(node)
    monkeypatch.setattr(core.store, "put_node", stop_at_the_third)
    with acting_as(USER, principal_type="user"):
        try:
            migrate(db, core, USER)
        except RuntimeError:
            pass
        done = core.store.connect().execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        monkeypatch.setattr(core.store, "put_node", real)
        rep = migrate(db, core, USER)
    assert done == 2                       # the first batch was kept, the second rolled back
    assert rep.skipped == 2 and rep.ok
    core.store.close()


async def test_a_dry_run_counts_and_writes_nothing(db, tmp_path):  # noqa: F811
    await _world(db)
    core = Core(Store(str(tmp_path / "core.db")), lambda: b"k" * 32)
    with acting_as(USER, principal_type="user"):
        rep = migrate(db, core, USER, dry_run=True)
    assert (rep.nodes, rep.edges, rep.core_nodes) == (5, 4, 0) and rep.grants_read >= 2
    assert core.store.connect().execute("SELECT COUNT(*) FROM nodes").fetchone()[0] == 0
    core.store.close()


async def test_named_links_between_what_moves_move_with_it_once(db, tmp_path):  # noqa: F811
    """A container's `numbered_by` link moves, so a number rule finds its provider in the core;
    a link to what the person does not reach stays behind, and a second run adds nothing."""
    space, shelf, items, theirs = await _world(db)
    with acting_as(USER, principal_type="user"):
        la.add_artifact_to_collection(db, space, items["Recipe"], relationship="numbered_by",
                                      origin=False, propagate=[])
        la.add_artifact_to_collection(db, shelf, theirs, relationship="see_also", origin=False,
                                      propagate=[])
    core = Core(Store(str(tmp_path / "core.db")), lambda: b"k" * 32)
    with acting_as(USER, principal_type="user"):
        rep = migrate(db, core, USER)
        assert rep.ok and rep.links == rep.core_links == 1, rep.as_dict()
        assert core.store.links_out(space) == [("numbered_by", items["Recipe"])]
        assert core.store.links_out(shelf) == []
        again = migrate(db, core, USER)
    assert again.ok and again.core_links == 1
    assert core.store.links_out(space) == [("numbered_by", items["Recipe"])]
    core.store.close()


async def test_a_second_run_takes_a_change_the_current_store_made_and_keeps_the_core_s(db, tmp_path):  # noqa: F811
    """A run copies again a node the current store changed after the core's copy, and keeps one
    the core changed since: the newer write wins, so a cutover's last run loses no update."""
    space, shelf, items, _ = await _world(db)
    core = Core(Store(str(tmp_path / "core.db")), lambda: b"k" * 32)
    with acting_as(USER, principal_type="user"):
        first = migrate(db, core, USER)
        assert first.ok and first.refreshed == 0, first.as_dict()
        ws.update_artifact(db, USER, shelf, items["Taxes"], content="taxes, filed")
        core.session(USER).update(items["Recipe"], content="recipe, changed on the core")
        again = migrate(db, core, USER)
    assert again.ok and again.refreshed == 1, again.as_dict()
    s = core.session(USER)
    assert s.read(items["Taxes"])["content"] == "taxes, filed"
    assert s.read(items["Recipe"])["content"] == "recipe, changed on the core"
    core.store.close()
