"""A key held to some grants makes a top-level collection of its own.

Anyone signed in makes something and shares it by grants; a key (each role's Board key is one) acts
for the account that issued it, held to its grants. A root it makes is that account's, whose one
grant is the creator's, and joins the key as a member with the key's own bits: the key reads and
writes what it made on its next request and never holds more than it was minted with (an editor
key does not share). A key with no grant on the new collection cannot see it.
"""
from __future__ import annotations

import os

import pytest

from mantle.core import router as core_router
from mantle.core.service import Core, NotFound
from mantle.core.store import Store
from mantle.db import backend, reach_journal
from mantle.services import grant_key_service
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext

from ..test_there_is_no_promotion_state import USER, real_node

COLLECTION = "application/vnd.agience.collection+json"


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A node whose store holds two collections the person owns, each a key's root, and a core."""
    reach_journal.uninstall()
    db = real_node(tmp_path, monkeypatch)
    monkeypatch.setattr(backend, "store_handle", lambda: db)
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    with acting_as(USER, principal_type="user"):
        board = ws.create_container(db, USER, content_type=COLLECTION, name="Board").id
        other = ws.create_container(db, USER, content_type=COLLECTION, name="Elsewhere").id
    yield db, core, board, other
    core.store.close()


def _key(db, resource, role="editor"):
    with acting_as(USER, principal_type="user"):
        root, _token = grant_key_service.mint(db, user_id=USER, name="role key", resource_id=resource,
                                              role=role)
    return root


def _as_key(db, root):
    """The key's request: its grants as Mantle resolves them now."""
    return AuthContext(principal_id=root.id, principal_type="grant_key", grant_key_id=root.id,
                       bearer_grant=root, grants=grant_key_service.resolve(db, root))


def test_a_key_makes_a_top_level_collection_its_issuer_owns_and_it_reaches(world):
    db, core, board, _ = world
    key = _key(db, board)
    made = core_router.session_of(_as_key(db, key), core).create(
        content_type=COLLECTION, context={"title": "Pharos"})["id"]

    assert core.store.owner_of(made) == USER
    again = core_router.session_of(_as_key(db, key), core)
    assert again.read(made)["context"]["title"] == "Pharos"
    again.update(made, context={"title": "Pharos specs"})
    assert core.session(USER).read(made)["context"]["title"] == "Pharos specs"


def test_the_key_holds_no_more_on_what_it_made_than_it_was_minted_with(world):
    db, core, board, _ = world
    key = _key(db, board, role="editor")
    made = core_router.session_of(_as_key(db, key), core).create(
        content_type=COLLECTION, context={"title": "Pharos"})["id"]
    reach = core_router.session_of(_as_key(db, key), core).reach
    assert reach.can(made, "update")
    assert not reach.can(made, "share")


def test_a_key_with_no_grant_on_it_cannot_see_it(world):
    db, core, board, other = world
    made = core_router.session_of(_as_key(db, _key(db, board)), core).create(
        content_type=COLLECTION, context={"title": "Pharos"})["id"]
    stranger = core_router.session_of(_as_key(db, _key(db, other)), core)
    with pytest.raises(NotFound):
        stranger.read(made)
