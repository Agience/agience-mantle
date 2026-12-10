"""A persona tool's operator definition is stored system-owned, and changes no one's reach.

The persona host created each tool's definition as an artifact in the platform operators'
collection, as the system principal: a creation grant and a containment edge per definition, which
Origin's rules never co-sign for background work. Every fresh install wrote 51 of each with no
receipt, and the ledger then reported this store's reach diverging from Origin's replica (B-7095).
A definition describes a tool; it is not something a person reaches. It is stored as a type
definition is, with no grant and no edge, and persists in this store, so a restart serves it before
the host publishes again.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from mantle.db import open_lattice, reach_journal
from mantle.services import operator_definitions as od

TOOL = {"id": "op.sage.lookup", "kind": "mcp_tool", "offer": {"tool": "lookup"},
        "needs": {}, "spec": {"server": "sage"}}


@pytest.fixture()
def lattice(tmp_path):
    authority = MagicMock(return_value=None)
    reach_journal.install(authority)
    with patch("mantle.services.peer_signing.get_system_principal_id", return_value="SYS"):
        yield tmp_path / "lattice.db", open_lattice(str(tmp_path / "lattice.db"), origin="test"), \
            authority
    reach_journal.uninstall()


def test_a_definition_is_stored_with_no_grant_or_edge(lattice):
    _path, db, authority = lattice
    assert od.publish(db, "sage", [TOOL])["stored"] == 1
    assert od.definitions(db) == [TOOL]
    authority.assert_not_called()
    rows = db.graph.db.read().execute("SELECT count(*) FROM edge").fetchone()[0]
    assert rows == 0


def test_a_restart_serves_what_was_published(lattice):
    path, db, _authority = lattice
    od.publish(db, "sage", [TOOL])
    again = open_lattice(str(path), origin="test")
    assert od.definitions(again, "sage") == [TOOL]


def test_republishing_writes_nothing_and_a_dropped_tool_is_archived(lattice):
    _path, db, _authority = lattice
    od.publish(db, "sage", [TOOL])
    assert od.publish(db, "sage", [TOOL])["unchanged"] == 1
    assert od.publish(db, "sage", [])["archived"] == 1
    assert od.definitions(db) == []


def test_a_definition_with_no_op_id_is_refused(lattice):
    _path, db, _authority = lattice
    result = od.publish(db, "sage", [{"id": "lookup"}])
    assert result["stored"] == 0 and "lookup" in result["refused"]
