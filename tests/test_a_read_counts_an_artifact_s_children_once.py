"""A read takes one count of an artifact's members: `has_children` is that count above zero, so
the read asks the containment index once, not "any?" and then "how many?"."""
from __future__ import annotations

import inspect

from mantle.routers import artifacts_router


def test_read_artifact_counts_once_and_asks_nothing_else():
    src = inspect.getsource(artifacts_router.read_artifact)
    assert src.count("db_count_children(") == 1
    assert "has_children(" not in src.replace('doc["has_children"]', "")
    assert not hasattr(artifacts_router, "db_has_children")


def test_has_children_follows_the_count():
    src = inspect.getsource(artifacts_router.read_artifact)
    assert 'doc["has_children"] = doc["child_count"] > 0' in src
