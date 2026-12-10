"""A bare Mantle restart serves every type definition and persona tool definition from its own
store, before the persona host reconnects.

Both are published to Mantle by the host and stored system-owned. A restart that lost them would
leave every type under the default offer and the persona tools undescribed until the host published
again (B-7080, B-7095). Here a store is opened, both are published into it, and a fresh process's
view of it (a new handle, the in-memory types cleared) reads them back with no publish.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest

from mantle.db import open_lattice
from mantle.services import operator_definitions, type_offers

TYPE = {"content_type": "text/x-wordnet", "offer": {"tags": ["lemmas"]}}
TOOL = {"id": "op.sage.lookup", "kind": "mcp_tool", "offer": {"tool": "lookup"}}


@pytest.fixture()
def store_path(tmp_path):
    with patch("mantle.services.peer_signing.get_system_principal_id", return_value="SYS"):
        yield str(tmp_path / "lattice.db")
    type_offers.set_definitions({})


def test_types_and_tool_definitions_come_back_from_the_store_alone(store_path):
    before = open_lattice(store_path, origin="test")
    type_offers.publish(before, "sage", [TYPE])
    operator_definitions.publish(before, "personas", [TOOL])

    # The restart: what was in memory is gone, and nothing is published again.
    type_offers.set_definitions({})
    assert type_offers.offer_of("text/x-wordnet") == type_offers.offer_of("text/x-none")
    after = open_lattice(store_path, origin="test")

    assert type_offers.load_definitions(after) >= 1
    assert type_offers.offer_of("text/x-wordnet")["tags"] == ("lemmas",)
    assert operator_definitions.definitions(after) == [TOOL]
