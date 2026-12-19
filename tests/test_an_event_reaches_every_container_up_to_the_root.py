"""An event reaches every container above its artifact, up to the shard root, and each subscriber
is still sent only what it may read (Pharos design/local-first-shard.md, 'Events up the tree, and
one subscription per shard').

The world: a root workspace holds a collection, and the collection holds a grandchild by an edge
whose propagate mask is empty, so a reader granted the root reads the collection but not the
grandchild. An event on the grandchild is addressed to the collection and the root, nearest first;
the owner, subscribed at either, is sent it, and the reader is sent nothing that names it.
"""
from __future__ import annotations

import asyncio
import uuid

import pytest

from mantle.db import lattice_api as store
from mantle.entities.artifact import COLLECTION_CONTENT_TYPE
from mantle.attenuation import ACTIONS
from mantle.entities.grant import Grant as GrantEntity
from mantle.events import containment, event_bus
from mantle.routers import events_router as router
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_there_is_no_promotion_state import OTHER, USER, _auth, _container, real_node


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


@pytest.fixture(autouse=True)
def _clean_bus():
    event_bus._filtered_subscribers.clear()
    yield
    event_bus._filtered_subscribers.clear()
    event_bus.set_container_resolver(None)


def _collection(db, name: str) -> str:
    with acting_as(USER, principal_type="user"):
        return ws.create_container(db, USER, content_type=COLLECTION_CONTENT_TYPE, name=name).id


def _grant_read(db, resource_id: str, grantee: str) -> None:
    store.create_grant(db, GrantEntity(
        id=str(uuid.uuid4()), resource_id=resource_id, grantee_type="user", grantee_id=grantee,
        granted_by=USER, effect="allow", state=GrantEntity.STATE_ACTIVE,
        **{f"can_{a}": (a == "read") for a in ACTIONS}))


@pytest.fixture
def tree(db):
    root = _container(db, "Root")
    middle = _collection(db, "Middle")
    leaf = _collection(db, "Leaf")
    store.add_artifact_to_collection(db, root, middle, origin=False)
    store.add_artifact_to_collection(db, middle, leaf, origin=False, propagate=[])
    _grant_read(db, root, OTHER)
    return root, middle, leaf


def _visible(db, user: str, event) -> bool:
    access = router._Access(router._Session("t", _auth(user), db))
    return router._event_visible_to(_auth(user), event, access)


def test_an_event_on_a_grandchild_is_addressed_to_each_container_up_to_the_root(db, tree):
    root, middle, leaf = tree
    event_bus.set_container_resolver(containment.resolver(db))
    event = event_bus.Event(name="artifact.updated", payload={}, artifact_id=leaf,
                            container_id=middle)
    assert event_bus.containers_of(event) == (middle, root), "nearest first, up to the root"


def test_subscribers_at_the_container_and_at_the_root_both_hear_it(db, tree):
    root, middle, leaf = tree
    event_bus.set_container_resolver(containment.resolver(db))

    async def scenario():
        at_middle = await event_bus.subscribe_filtered(event_bus.EventFilter(container_id=middle))
        at_root = await event_bus.subscribe_filtered(event_bus.EventFilter(container_id=root))
        await event_bus.publish_event(event_bus.Event(
            name="artifact.updated", payload={}, artifact_id=leaf, container_id=middle))
        return at_middle.get_nowait(), at_root.get_nowait()

    heard_middle, heard_root = asyncio.run(scenario())
    assert heard_middle.artifact_id == heard_root.artifact_id == leaf


def test_a_reader_with_no_read_on_the_grandchild_is_sent_nothing_that_names_it(db, tree):
    root, middle, leaf = tree
    event_bus.set_container_resolver(containment.resolver(db))
    on_leaf = event_bus.Event(name="artifact.updated", payload={}, artifact_id=leaf,
                              container_id=middle)
    on_leaf.containers = event_bus.containers_of(on_leaf)
    assert root in on_leaf.containers
    assert _visible(db, USER, on_leaf), "the owner reads the grandchild"
    assert not _visible(db, OTHER, on_leaf), \
        "the reader's grant on the root does not cross the propagate-0 edge to the grandchild"
    on_middle = event_bus.Event(name="artifact.updated", payload={}, artifact_id=middle,
                                container_id=root)
    assert _visible(db, OTHER, on_middle), "the reader is sent what its grant does reach"


def test_the_walk_stops_at_its_cap(db, tree):
    root, middle, leaf = tree
    assert containment.ancestors(db, [leaf], cap=1) == [middle]
    assert containment.ancestors(db, [leaf]) == [middle, root]
