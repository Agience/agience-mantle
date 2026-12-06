"""Unit tests for `services.dependencies.check_access` and `require_platform_admin`.

CRUDEASIO lives in Mantle (the lattice grants collection). `check_access` is a
light-cone traversal that reads grants directly from the lattice — no Origin HTTP
calls. Workspace IS A Collection IS An Artifact — all addressed by _key.

  1. Validate action against `_ACTION_FLAG_MAP` (unknown → 400).
  2. Look up the artifact in the lattice (artifacts collection).
  3. Read the caller's grants once, through the light-cone resolver, and look for a direct
     grant on the target.
  4. Otherwise ask the caller's light cone (`diamond.Visible`) at the target: a grant above it
     reaches down `contains` edges whose `propagate` mask carries the action, and a deny that
     reaches it beats every allow.

Mocks here patch the grants the resolver reads of a store with no grant index
(`get_active_grants_for_grantee`) and the store's `contains` edges (`_tree`) — no Origin HTTP
boundary is involved.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from mantle.entities.grant import Grant as GrantEntity
from mantle.services.dependencies import (
    AuthContext,
    _ACTION_FLAG_MAP,
    check_access,
    require_platform_admin,
)

#: The grants the resolver reads of a store that is not a lattice store, as these doubles are.
_STORE_GRANTS = "mantle.db.backend.get_active_grants_for_grantee"
#: The walk lives in `lattice_api.origin_chain` and calls its own module's
#: `get_origin_parent`, so the double aims there. `db.backend` is a facade over the same
#: function; patching the facade would leave the walk reading the real store.
_STORE_PARENT = "mantle.db.lattice_api.get_origin_parent"

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _user(uid: str = "user-1") -> AuthContext:
    return AuthContext(user_id=uid, principal_id=uid, principal_type="user")


def _lattice_with(*docs):
    """Build a MagicMock store_db whose `.collection("artifacts").get(key)`
    returns the matching doc (a dict carrying `_key` and any other fields)."""
    by_key = {d["_key"]: d for d in docs if d}
    db = MagicMock()
    art = MagicMock()
    art.get.side_effect = lambda key: by_key.get(key)
    db.collection.return_value = art

    # The walk reads every `contains` edge into a node (BUG-074). These tests state the shape as
    # `get_origin_parent(db, node)`, patched per test; each such parent is the node's one edge.
    def _edges_in(node, label=None, direction=None):
        from mantle.db import lattice_api
        parent = lattice_api.get_origin_parent(db, node)
        return [{"src": parent[0], "dst": node, "propagate": parent[1]}] if parent else []
    db.graph.edges_of.side_effect = _edges_in
    return db


def _make_grant(resource_id: str, *actions: str, effect: str = "allow", grantee_id: str = "user-1") -> GrantEntity:
    """Create a GrantEntity with exactly the given CRUDEASIO flags set."""
    return GrantEntity(
        resource_id=resource_id,
        grantee_type="user",
        grantee_id=grantee_id,
        granted_by="admin",
        effect=effect,
        can_create="create" in actions,
        can_read="read" in actions,
        can_update="update" in actions,
        can_delete="delete" in actions,
        can_evict="evict" in actions,
        can_invoke="invoke" in actions,
        can_add="add" in actions,
        can_share="share" in actions,
        can_admin="admin" in actions,
    )


def _deny_grant(resource_id: str) -> GrantEntity:
    """A deny-effect grant with all flags set (triggers deny for any action)."""
    return GrantEntity(
        resource_id=resource_id,
        grantee_type="user",
        grantee_id="user-1",
        granted_by="admin",
        effect="deny",
        can_create=True, can_read=True, can_update=True, can_delete=True,
        can_evict=True, can_invoke=True, can_add=True, can_share=True, can_admin=True,
    )


def _grants_side_effect(by_resource: dict):
    """Factory for the resolver's grant read: every grant in *by_resource*.

    by_resource maps resource_id → [GrantEntity, ...], each grant on its own resource.
    """
    def _lookup(db, *, grantee_id, grantee_type="user"):
        return [g for grants in by_resource.values() for g in grants]
    return _lookup


# ---------------------------------------------------------------------------
# Action validation
# ---------------------------------------------------------------------------

class TestActionMapping:
    def test_unknown_action_returns_400(self):
        with pytest.raises(HTTPException) as ei:
            check_access(_user(), "art-1", "transmogrify", MagicMock())
        assert ei.value.status_code == 400
        assert "Unknown action" in ei.value.detail

    def test_action_map_covers_full_crudeasio(self):
        assert set(_ACTION_FLAG_MAP) == {
            "create", "read", "update", "delete", "evict",
            "invoke", "add", "share", "admin",
        }


# ---------------------------------------------------------------------------
# Artifact + auth resolution
# ---------------------------------------------------------------------------

class TestResolution:
    def test_missing_artifact_returns_404(self):
        db = _lattice_with()
        with pytest.raises(HTTPException) as ei:
            check_access(_user(), "ghost", "read", db)
        assert ei.value.status_code == 404

    def test_missing_user_returns_404(self):
        db = _lattice_with({"_key": "art-1", "root_id": "art-1"})
        anon = AuthContext(principal_id=None, principal_type="anonymous")
        with pytest.raises(HTTPException) as ei:
            check_access(anon, "art-1", "read", db)
        assert ei.value.status_code == 404


# ---------------------------------------------------------------------------
# Direct grants
# ---------------------------------------------------------------------------

class TestDirectGrants:
    def test_direct_allow_returns_grant(self):
        db = _lattice_with({"_key": "col-1", "root_id": "col-1"})
        grants = _grants_side_effect({"col-1": [_make_grant("col-1", "read")]})
        with patch(_STORE_GRANTS, side_effect=grants):
            result = check_access(_user(), "col-1", "read", db)
        assert result.can_read is True
        assert result.can_admin is False

    def test_direct_deny_returns_404(self):
        db = _lattice_with({"_key": "col-1", "root_id": "col-1"})
        grants = _grants_side_effect({"col-1": [_deny_grant("col-1")]})
        with patch(_STORE_GRANTS, side_effect=grants):
            with pytest.raises(HTTPException) as ei:
                check_access(_user(), "col-1", "read", db)
        assert ei.value.status_code == 404

    def test_no_grant_anywhere_returns_404(self):
        db = _lattice_with({"_key": "col-1", "root_id": "col-1"})
        with (
            patch(_STORE_GRANTS, return_value=[]),
            patch(_STORE_PARENT, return_value=None),
        ):
            with pytest.raises(HTTPException) as ei:
                check_access(_user(), "col-1", "read", db)
        assert ei.value.status_code == 404

    def test_multiple_action_flags(self):
        """Grant with multiple flags surfaces all of them on the returned entity."""
        db = _lattice_with({"_key": "col-1", "root_id": "col-1"})
        grants = _grants_side_effect({"col-1": [_make_grant("col-1", "read", "update", "share")]})
        with patch(_STORE_GRANTS, side_effect=grants):
            result = check_access(_user(), "col-1", "read", db)
        assert result.can_read is True
        assert result.can_update is True
        assert result.can_share is True
        assert result.can_delete is False


# ---------------------------------------------------------------------------
# Light-cone walk via origin edges
# ---------------------------------------------------------------------------

def _tree(parents: dict, *docs):
    """A store whose `contains` edges are *parents* (`child -> (parent, propagate mask)`), read in
    either direction, as the cone reads them."""
    db = _lattice_with(*docs)

    def _edges(node, label=None, direction=None):
        if direction == "out":
            return [{"src": node, "dst": c, "propagate": m}
                    for c, (p, m) in parents.items() if p == node]
        p = parents.get(node)
        return [{"src": p[0], "dst": node, "propagate": p[1]}] if p else []
    db.graph.edges_of.side_effect = _edges
    db.graph.edges_of_many.side_effect = lambda nodes, label=None, direction=None: {
        n: _edges(n, label, direction) for n in nodes}
    return db


class TestLightConeTraversal:
    def test_grant_on_parent_via_origin_edge(self):
        db = _tree({"art-1": ("col-1", None)}, {"_key": "art-1", "root_id": "art-1"})
        grants = _grants_side_effect({"col-1": [_make_grant("col-1", "read")]})
        with patch(_STORE_GRANTS, side_effect=grants):
            result = check_access(_user(), "art-1", "read", db)
        assert result.can_read is True

    def test_propagate_mask_blocks_traversal(self):
        """An edge whose propagate mask excludes the action does not carry the parent's grant."""
        db = _tree({"art-1": ("col-1", ["create"])}, {"_key": "art-1", "root_id": "art-1"})
        grants = _grants_side_effect({"col-1": [_make_grant("col-1", "read")]})
        with patch(_STORE_GRANTS, side_effect=grants):
            with pytest.raises(HTTPException) as ei:
                check_access(_user(), "art-1", "read", db)
        # The read grant on col-1 does not reach art-1: the edge does not conduct read.
        assert ei.value.status_code == 404

    def test_propagate_mask_allows_listed_action(self):
        """An edge whose propagate mask includes the action carries the parent's grant."""
        db = _tree({"art-1": ("col-1", ["read", "update"])}, {"_key": "art-1", "root_id": "art-1"})
        grants = _grants_side_effect({"col-1": [_make_grant("col-1", "read")]})
        with patch(_STORE_GRANTS, side_effect=grants):
            result = check_access(_user(), "art-1", "read", db)
        assert result.can_read is True

    def test_deny_on_parent_returns_404(self):
        db = _tree({"art-1": ("col-1", None)}, {"_key": "art-1", "root_id": "art-1"})
        grants = _grants_side_effect({"col-1": [_deny_grant("col-1")]})
        with patch(_STORE_GRANTS, side_effect=grants):
            with pytest.raises(HTTPException) as ei:
                check_access(_user(), "art-1", "read", db)
        assert ei.value.status_code == 404

    def test_deny_on_parent_beats_an_allow_above_it(self):
        db = _tree({"art-1": ("col-mid", None), "col-mid": ("col-root", None)},
                   {"_key": "art-1", "root_id": "art-1"})
        grants = _grants_side_effect({"col-mid": [_deny_grant("col-mid")],
                                      "col-root": [_make_grant("col-root", "read")]})
        with patch(_STORE_GRANTS, side_effect=grants):
            with pytest.raises(HTTPException) as ei:
                check_access(_user(), "art-1", "read", db)
        assert ei.value.status_code == 404

    @pytest.mark.parametrize("cut", ["deny on the child", "a link that does not conduct read"])
    def test_the_answer_changes_with_a_deny_on_a_child_or_a_link_that_does_not_conduct(self, cut):
        """A read grant on col-root reaches art-1 through col-mid, until col-mid is denied or the
        link from col-mid to col-root stops conducting read, as diamond's visible_of answers."""
        def answer(cut_it):
            mask = ["create"] if cut_it and cut.startswith("a link") else None
            db = _tree({"art-1": ("col-mid", None), "col-mid": ("col-root", mask)},
                       {"_key": "art-1", "root_id": "art-1"})
            held = {"col-root": [_make_grant("col-root", "read")]}
            if cut_it and cut.startswith("deny"):
                held["col-mid"] = [_deny_grant("col-mid")]
            with patch(_STORE_GRANTS, side_effect=_grants_side_effect(held)):
                try:
                    return check_access(_user(), "art-1", "read", db).can_read
                except HTTPException as exc:
                    return exc.status_code
        assert answer(False) is True
        assert answer(True) == 404

    def test_walk_continues_past_parent_with_no_grant(self):
        """No grant on the first parent: the grandparent's grant still reaches."""
        db = _tree({"art-1": ("col-mid", None), "col-mid": ("col-root", None)},
                   {"_key": "art-1", "root_id": "art-1"})
        grants = _grants_side_effect({"col-mid": [],
                                      "col-root": [_make_grant("col-root", "read")]})
        with patch(_STORE_GRANTS, side_effect=grants):
            result = check_access(_user(), "art-1", "read", db)
        assert result.can_read is True

    def test_deep_chain_still_inherits_the_grant(self):
        """A grant 25 levels up the chain reaches."""
        chain = {"art-1": ("ancestor-1", None)}
        chain.update({f"ancestor-{i}": (f"ancestor-{i + 1}", None) for i in range(1, 25)})
        db = _tree(chain, {"_key": "art-1", "root_id": "art-1"})
        with patch(_STORE_GRANTS, side_effect=_grants_side_effect(
                {"ancestor-25": [_make_grant("ancestor-25", "read")]})):
            result = check_access(_user(), "art-1", "read", db)
        assert result.can_read is True

    def test_cycle_terminates_without_hanging(self):
        """A cycle in the edges ends the walk; it does not reach what nothing grants."""
        db = _tree({"art-1": ("a", None), "a": ("b", None), "b": ("a", None)},
                   {"_key": "art-1", "root_id": "art-1"})
        with patch(_STORE_GRANTS, return_value=[]):
            with pytest.raises(HTTPException) as ei:
                check_access(_user(), "art-1", "read", db)
        assert ei.value.status_code == 404


# ---------------------------------------------------------------------------
# require_platform_admin
# ---------------------------------------------------------------------------

class TestRequirePlatformAdmin:
    def test_no_user_returns_403(self):
        anon = AuthContext(principal_id=None, principal_type="anonymous")
        with pytest.raises(HTTPException) as ei:
            require_platform_admin(anon, MagicMock())
        assert ei.value.status_code == 403

    def test_bootstrap_operator_id_match_passes(self):
        """Matching platform.operator_id bypasses the grant check."""
        fake_settings = SimpleNamespace(get=lambda key: "user-1")
        with patch("mantle.services.platform_settings_service.settings", fake_settings):
            assert require_platform_admin(_user("user-1"), MagicMock()) == "user-1"

    def test_bootstrap_mismatch_falls_through_to_grant_check(self):
        """When operator ID doesn't match, the canonical lattice grant check runs."""
        fake_settings = SimpleNamespace(get=lambda key: "other-operator")
        auth_grant = _make_grant("authority-uuid", "admin")
        with (
            patch("mantle.services.platform_settings_service.settings", fake_settings),
            patch(_STORE_GRANTS, return_value=[auth_grant]),
            patch("mantle.services.dependencies.get_id", return_value="authority-uuid"),
        ):
            assert require_platform_admin(_user("user-1"), MagicMock()) == "user-1"

    def test_can_update_on_the_authority_collection_is_not_platform_admin(self):
        """Editing the authority container must not escalate to appointing admins.

        The gate requires `can_admin`; `can_update` alone must not pass it.
        See tests/test_platform_admin_predicate.py.
        """
        fake_settings = SimpleNamespace(get=lambda key: "other-operator")
        editor_grant = _make_grant("authority-uuid", "read", "update")
        with (
            patch("mantle.services.platform_settings_service.settings", fake_settings),
            patch(_STORE_GRANTS, return_value=[editor_grant]),
            patch("mantle.services.dependencies.get_id", return_value="authority-uuid"),
        ):
            with pytest.raises(HTTPException) as ei:
                require_platform_admin(_user("user-1"), MagicMock())
        assert ei.value.status_code == 403

    def test_no_grant_returns_403(self):
        fake_settings = SimpleNamespace(get=lambda key: None)
        with (
            patch("mantle.services.platform_settings_service.settings", fake_settings),
            patch(_STORE_GRANTS, return_value=[]),
            patch("mantle.services.dependencies.get_id", return_value="authority-uuid"),
        ):
            with pytest.raises(HTTPException) as ei:
                require_platform_admin(_user("user-1"), MagicMock())
        assert ei.value.status_code == 403

    def test_lattice_failure_returns_403(self):
        """the lattice unreachable → fail closed (403)."""
        fake_settings = SimpleNamespace(get=lambda key: None)
        with (
            patch("mantle.services.platform_settings_service.settings", fake_settings),
            patch(_STORE_GRANTS, side_effect=RuntimeError("store down")),
            patch("mantle.services.dependencies.get_id", return_value="authority-uuid"),
        ):
            with pytest.raises(HTTPException) as ei:
                require_platform_admin(_user("user-1"), MagicMock())
        assert ei.value.status_code == 403
