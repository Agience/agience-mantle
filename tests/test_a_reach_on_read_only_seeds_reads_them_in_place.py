"""A `Reach` made on seeds that cannot change (a frozenset, or a read-only view) reads them in place:
answering for a node by its up walk costs the same whatever the number of seeds, so a pass that
makes one `Reach` per decision over tens of thousands of seeds stays linear (B-8098). It answers as
it does on the same seeds copied."""
from __future__ import annotations

from collections.abc import Set as AbstractSet

import pytest

from mantle.search.mantle.diamond import Reach

from .test_diamond_equals_the_cone import _world

pytestmark = pytest.mark.usefixtures("content_keys")


class _Counted(AbstractSet):
    """A read-only set that counts how often it is walked whole."""

    def __init__(self, items) -> None:
        self._items = frozenset(items)
        self.walked = 0

    def __contains__(self, x) -> bool:
        return x in self._items

    def __iter__(self):
        self.walked += 1
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)


@pytest.mark.parametrize("seed", range(6))
def test_a_read_only_seed_set_answers_as_a_copy_does_without_being_walked(tmp_path, seed):
    db, nodes = _world(tmp_path, seed)
    far = ["far-%05d" % i for i in range(20_000)]           # seeds on no node of the world
    seeds = _Counted(nodes[:3] + far)
    for action in ("read", "update"):
        for target in nodes:
            in_place = Reach(db, seeds, action).of({target})
            copied = Reach(db, set(nodes[:3] + far), action).of({target})
            assert in_place == copied, (seed, action, target)
    assert seeds.walked == 0
