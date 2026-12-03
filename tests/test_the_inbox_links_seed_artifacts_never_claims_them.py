"""A new Inbox links the platform's seed artifacts; it never makes their creation edge.

The seed artifacts (the "Start Here" and "Platform Artifacts" collections among them) are the
platform's: each already has its creation, and a platform root's is itself, so it has no creation
edge in the store. An Inbox link made with `origin=None` read that as "no creation yet" and asked
Origin for a creation edge, which Origin refuses ("an existing id has its creation once"), so every
new account's Inbox came up without its seed artifacts.
"""
from __future__ import annotations

from unittest.mock import patch

from mantle.services.seed_provisioning import user_provisioning as up


def test_each_seed_root_is_linked_into_the_inbox_as_a_link_not_a_creation():
    calls = []
    rows = [{"root_id": "start-here"}, {"root_id": "platform-artifacts"}, {"root_id": "start-here"}]
    with patch.object(up, "INBOX_MATERIALIZATION_SLUGS", ("agience-inbox-seeds",)), \
            patch.object(up, "get_id_optional", lambda slug: "seeds-collection"), \
            patch.object(up, "db_list_collection_artifacts", lambda db, cid: rows), \
            patch.object(up, "db_get_edge", lambda db, src, dst: None), \
            patch.object(up, "db_add_artifact_to_collection",
                         lambda db, cid, root, **kw: calls.append((cid, root, kw))):
        up._materialize_inbox(object(), "person-1", "inbox-1")
    assert [(c, r) for c, r, _ in calls] == [("inbox-1", "start-here"), ("inbox-1", "platform-artifacts")]
    assert all(kw.get("origin") is False for _, _, kw in calls), calls


def test_a_seed_root_already_in_the_inbox_is_left_where_the_person_put_it():
    calls = []
    with patch.object(up, "INBOX_MATERIALIZATION_SLUGS", ("agience-inbox-seeds",)), \
            patch.object(up, "get_id_optional", lambda slug: "seeds-collection"), \
            patch.object(up, "db_list_collection_artifacts", lambda db, cid: [{"root_id": "start-here"}]), \
            patch.object(up, "db_get_edge", lambda db, src, dst: {"src": src, "dst": dst}), \
            patch.object(up, "db_add_artifact_to_collection",
                         lambda *a, **kw: calls.append(a)):
        up._materialize_inbox(object(), "person-1", "inbox-1")
    assert calls == []
