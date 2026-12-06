"""Unit tests for services.workspace_service.

Covers the artifact-lifecycle spine:
  - _safe_parse_context tolerates None / bad JSON
  - Workspace CRUD: create, get/owner-mismatch 404, update, delete
  - Artifact create / list / get with collection-scope guard
  - update_artifact state transitions:
      live → edited in place, on the lineage's newest live row, no second row
      archive toggle, and unarchive back to live
      no-op when nothing dirty
      409 on editing archived
  - delete_artifact removes edges only when no other live versions remain
  - move_workspace_artifact picks a fractional mid_key between neighbours
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from mantle.entities.artifact import Artifact as ArtifactEntity
from mantle.entities.collection import Collection as CollectionEntity, WORKSPACE_CONTENT_TYPE
from mantle.entities.grant import Grant as GrantEntity
from mantle.services import workspace_service as ws_svc


# ---------------------------------------------------------------------------
# Module-level fixtures
# ---------------------------------------------------------------------------

def _reaches_from(grants):
    """`workspace_service._reaches_for` answered from *grants* on the node itself: a deny for the
    action refuses, else an allow for it reaches."""
    from mantle.entities.grant import grant_is_deny

    def reaches(db, user_id, node_id, action):
        flag = "can_" + action
        if any(grant_is_deny(g) and getattr(g, flag, False) is True for g in grants):
            return False
        return any(not grant_is_deny(g) and getattr(g, flag, False) is True for g in grants)
    return reaches


def _reaches_via(seek):
    """`_reaches_from` over the grants *seek* gives for the node, a stand-in for the old
    per-resource grant read."""
    def reaches(db, user_id, node_id, action):
        return _reaches_from(list(seek(db, grantee_id=user_id, resource_id=node_id)))(
            db, user_id, node_id, action)
    return reaches


@pytest.fixture(autouse=True)
def _patch_s3_put():
    """Stub out content_service.put_text_direct so no real S3 calls are made.

    workspace_service._store_content_in_s3 uploads content to S3 on every
    create/update. For small text (< 128 KB) the content is also kept inline;
    for large content it is cleared from the artifact (stored in S3 only).
    """
    with patch("mantle.services.content_service.put_text_direct") as mock_put:
        mock_put.return_value = None
        yield mock_put


@pytest.fixture(autouse=True)
def _patch_grants():
    """Return a permissive full-CRUDEASIO grant for all workspace service tests.

    get_workspace now verifies the caller holds the lattice grant. Most tests
    don't care about the grant check itself — they just need get_workspace to
    return the workspace entity. This fixture makes the grant lookup succeed
    transparently for all tests that don't override it.

    Tests that specifically validate the no-grant 404 path must explicitly
    override this fixture or patch the same target with return_value=[]. `check_access` reads
    the caller's grants through the resolver, which answers the same allow on every resource.
    """
    allow_grant = GrantEntity(
        resource_id="ws-1",
        grantee_type="user",
        grantee_id="user-1",
        granted_by="user-1",
        effect="allow",
        can_read=True,
        can_create=True,
        can_update=True,
        can_delete=True,
        can_evict=True,
        can_invoke=True,
        can_add=True,
        can_share=True,
        can_admin=True,
    )
    class _OnEveryResource(dict):
        """What `check_access` reads of the resolver: the allow, on whatever resource it asks."""

        def get(self, key, default=None):
            return [allow_grant]

    with patch(
        "mantle.services.workspace_service._reaches_for",
                side_effect=_reaches_from([allow_grant]),
    ), patch("mantle.search.mantle.lightcone.LightConeResolver.grants_by_resource",
             lambda self, principal_id, principal_type: _OnEveryResource()):
        yield


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ws(owner: str = "user-1", wid: str = "ws-1") -> CollectionEntity:
    return CollectionEntity(
        id=wid,
        name="My WS",
        created_by=owner,
        content_type=WORKSPACE_CONTENT_TYPE,
        context="",
    )


def _full_grant() -> GrantEntity:
    """A full-CRUDEASIO grant — what a creator gets at creation time."""
    return GrantEntity(
        resource_id="ws-1",
        grantee_type="user",
        grantee_id="user-1",
        granted_by="user-1",
        can_create=True,
        can_read=True,
        can_update=True,
        can_delete=True,
        can_invoke=True,
        can_add=True,
        can_share=True,
        can_admin=True,
        state="active",
    )


def _artifact(
    aid: str = "a-1",
    root_id: str | None = None,
    state: str = ArtifactEntity.STATE_LIVE,
    collection_id: str = "ws-1",
    context: str = '{"content_type":"text/plain"}',
    content: str = "hello",
) -> ArtifactEntity:
    return ArtifactEntity(
        id=aid,
        root_id=root_id or aid,
        collection_id=collection_id,
        context=context,
        content=content,
        state=state,
        created_by="user-1",
        modified_by="user-1",
        created_time="2026-04-07T00:00:00+00:00",
        modified_time="2026-04-07T00:00:00+00:00",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class TestHelpers:
    def test_safe_parse_context_handles_none(self):
        assert ws_svc._safe_parse_context(None) == {}

    def test_safe_parse_context_handles_bad_json(self):
        assert ws_svc._safe_parse_context("not-json") == {}

    def test_safe_parse_context_handles_non_object_json(self):
        assert ws_svc._safe_parse_context("[1,2,3]") == {}

    def test_safe_parse_context_returns_dict(self):
        assert ws_svc._safe_parse_context('{"k":1}') == {"k": 1}

    def test_ensure_json_str_default(self):
        assert ws_svc._ensure_json_str(None) == "{}"

    def test_now_iso_returns_string(self):
        now = ws_svc._now_iso()
        assert isinstance(now, str) and "T" in now


# ---------------------------------------------------------------------------
# Workspace CRUD
# ---------------------------------------------------------------------------

class TestWorkspaceCrud:
    def test_create_workspace_always_generates_uuid(self):
        db = MagicMock()
        with (
            patch("mantle.services.workspace_service.store.create_collection") as create,
            patch("mantle.services.collection_service.ensure_collection_descriptor") as ensure,
            patch("mantle.services.workspace_service.store.upsert_user_collection_grant"),
        ):
            ws = ws_svc.create_workspace(db, "user-1", "Inbox")
        assert ws.id != "user-1"
        assert ws.content_type == WORKSPACE_CONTENT_TYPE
        create.assert_called_once()
        ensure.assert_called_once_with(db, ws)

    def test_create_workspace_generates_uuid_for_normal(self):
        db = MagicMock()
        with (
            patch("mantle.services.workspace_service.store.create_collection"),
            patch("mantle.services.collection_service.ensure_collection_descriptor") as ensure,
            patch("mantle.services.workspace_service.store.upsert_user_collection_grant"),
        ):
            ws = ws_svc.create_workspace(db, "user-1", "Project")
        assert ws.id != "user-1"
        assert ws.created_by == "user-1"
        ensure.assert_called_once_with(db, ws)

    @pytest.mark.parametrize("name", ["", "   ", None])
    def test_create_workspace_without_a_name_gets_the_default(self, name):
        db = MagicMock()
        with (
            patch("mantle.services.workspace_service.store.create_collection"),
            patch("mantle.services.collection_service.ensure_collection_descriptor"),
            patch("mantle.services.workspace_service.store.upsert_user_collection_grant"),
        ):
            ws = ws_svc.create_workspace(db, "user-1", name)
        assert ws.name == ws_svc.DEFAULT_WORKSPACE_NAME == "New workspace"

    def test_get_workspace_missing_404(self):
        db = MagicMock()
        with patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=None):
            with pytest.raises(HTTPException) as ei:
                ws_svc.get_workspace(db, "user-1", "ws-1")
        assert ei.value.status_code == 404

    def test_create_workspace_artifact_grants_owner_directly(self):
        # A child artifact's creator gets a DIRECT owner grant (full CRUDEASIO) on the
        # artifact — ownership is a grant on the artifact, not just edge propagation.
        db = MagicMock()
        with (
            patch("mantle.services.workspace_service.get_workspace"),
            patch("mantle.services.workspace_service.store.create_artifact"),
            patch("mantle.services.workspace_service.store.add_artifact_to_collection"),
            patch("mantle.services.workspace_service._link_to_target_collections"),
            patch("mantle.services.workspace_service._emit_event"),
            patch("mantle.services.workspace_service._holds_owners_rights", return_value=True),
            patch("mantle.services.workspace_service.store.upsert_user_collection_grant") as grant,
        ):
            art = ws_svc.create_workspace_artifact(
                db, "user-1", "ws-1", context="{}", content="", order_key="a0",
                enqueue_index=False,
            )
        grant.assert_called_once()
        kw = grant.call_args.kwargs
        assert kw["user_id"] == "user-1"
        assert kw["collection_id"] == art.root_id
        assert kw["can_admin"] is True and kw["can_read"] is True

    def test_a_creator_without_the_owner_s_rights_gets_update_alone(self):
        """BUG-118: whoever creates an artifact may change it; read still comes from the container."""
        db = MagicMock()
        with (
            patch("mantle.services.workspace_service.get_workspace"),
            patch("mantle.services.workspace_service.store.create_artifact"),
            patch("mantle.services.workspace_service.store.add_artifact_to_collection"),
            patch("mantle.services.workspace_service._link_to_target_collections"),
            patch("mantle.services.workspace_service._emit_event"),
            patch("mantle.services.workspace_service._holds_owners_rights", return_value=False),
            patch("mantle.services.workspace_service.store.upsert_user_collection_grant") as grant,
        ):
            ws_svc.create_workspace_artifact(db, "user-1", "ws-1", context="{}", content="",
                                             order_key="a0", enqueue_index=False)
        grant.assert_called_once()
        kw = grant.call_args.kwargs
        assert kw["can_update"] is True and kw["can_read"] is False
        assert not {k for k, v in kw.items() if k.startswith("can_") and v} - {"can_update"}

    def test_get_workspace_no_grant_404(self):
        """Workspace exists but user has no the lattice grant → 404.

        Overrides the autouse _patch_grants fixture with an empty list so
        get_workspace sees no grants and raises 404.
        """
        db = MagicMock()
        ws = _ws()
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=ws),
            patch(
                "mantle.services.workspace_service._reaches_for",
                side_effect=_reaches_from([]),
            ),
        ):
            with pytest.raises(HTTPException) as ei:
                ws_svc.get_workspace(db, "user-1", "ws-1")
        assert ei.value.status_code == 404

    def test_update_workspace_renames_when_dirty(self):
        db = MagicMock()
        ws = _ws()
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=ws),
            patch("mantle.services.workspace_service.store.update_collection") as update,
            patch("mantle.services.collection_service.ensure_collection_descriptor") as ensure,
        ):
            out = ws_svc.update_workspace(db, "user-1", "ws-1", name="New", description=None)
        assert out.name == "New"
        update.assert_called_once()
        ensure.assert_called_once_with(db, ws)

    def test_update_workspace_noop_when_no_change(self):
        db = MagicMock()
        ws = _ws()
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=ws),
            patch("mantle.services.workspace_service.store.update_collection") as update,
            patch("mantle.services.collection_service.ensure_collection_descriptor") as ensure,
        ):
            ws_svc.update_workspace(db, "user-1", "ws-1", name="My WS", description=None)
        update.assert_not_called()
        ensure.assert_not_called()

    def test_update_workspace_replaces_content(self):
        """A top-level artifact's body can be rewritten, and the rewrite reindexes.

        Every artifact created without a `container_id` is a top-level one carrying content
        (`create_container`'s own `content` parameter), so this is the ordinary edit path for a
        note, a transcript or a captured file — not an exotic case. Without a `content` parameter
        on `update_workspace`, the router's top-level branch would have nothing to hand a new body
        to and would return 200 unchanged. A writer that cannot rewrite an artifact has to create a
        second one, which is how a store ends up holding several copies of the same file with
        nothing marking which is current.
        """
        db = MagicMock()
        ws = _ws()
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=ws),
            patch("mantle.services.workspace_service.store.update_collection") as update,
            patch("mantle.services.collection_service.ensure_collection_descriptor") as ensure,
        ):
            out = ws_svc.update_workspace(
                db, "user-1", "ws-1", name=None, description=None, content="rewritten body",
            )
        assert out.content == "rewritten body"
        update.assert_called_once()
        ensure.assert_called_once_with(db, ws)

    def test_update_workspace_archives_a_top_level_artifact(self):
        """`state: "archived"` on a top-level artifact retires it, and moves its index segment.

        This was a silent no-op: the router's top-level branch never passed `state`, and
        `update_workspace` had no parameter to receive it, so the call returned 200 with the
        row untouched. Archiving is the only remediation that retires a superseded copy
        WITHOUT destroying it — `delete_artifact` was the sole working alternative — so every
        artifact created outside a collection, which is every note, transcript and captured
        file, could only be forgotten by being erased.

        The segment move is half the fix and the half that matters for recall: each state is a
        separately keyed tree, so an archived artifact is not filtered out of a live search, it
        is absent from the tree being searched.
        """
        db = MagicMock()
        ws = _ws()
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=ws),
            patch("mantle.services.workspace_service.store.update_collection") as update,
            patch("mantle.search.ingest.pipeline_unified.enqueue_index_artifact") as enqueue,
        ):
            out = ws_svc.update_workspace(
                db, "user-1", "ws-1", name=None, description=None, state="archived",
            )
        assert out.state == CollectionEntity.STATE_ARCHIVED
        update.assert_called_once()
        enqueue.assert_called_once()
        # The container id is the artifact's OWN id: a top-level artifact is its own
        # container, and passing `collection_id` (empty here) would move nothing.
        assert enqueue.call_args.args[1] == "ws-1"
        assert enqueue.call_args.kwargs["vacate"] == ["live"]

    def test_update_workspace_unarchives_to_live(self):
        """Unarchiving a top-level artifact returns it to `live`, the segment the default recall
        reads, and moves its index entry out of `archived`."""
        db = MagicMock()
        # A retired lineage: the row supersedes nothing and no other version is live.
        db.artifacts.get_artifact.return_value = {}
        db.artifacts.versions_of.return_value = []
        ws = _ws()
        ws.state = CollectionEntity.STATE_ARCHIVED
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=ws),
            patch("mantle.services.workspace_service.store.update_collection"),
            patch("mantle.search.ingest.pipeline_unified.enqueue_index_artifact") as enqueue,
        ):
            out = ws_svc.update_workspace(
                db, "user-1", "ws-1", name=None, description=None, state="live",
            )
        assert out.state == CollectionEntity.STATE_LIVE
        assert enqueue.call_args.kwargs["vacate"] == ["archived"]

    def test_update_workspace_refuses_to_edit_an_archived_artifact(self):
        """Editing an archived top-level artifact is a 409, not a silent revival.

        Matches `update_artifact`'s behaviour for a collection member, for the same reason: an
        archived artifact has been retired, and a write that quietly un-retired it would defeat
        the retirement.
        """
        db = MagicMock()
        ws = _ws()
        ws.state = CollectionEntity.STATE_ARCHIVED
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=ws),
            patch("mantle.services.workspace_service.store.update_collection") as update,
        ):
            with pytest.raises(HTTPException) as exc:
                ws_svc.update_workspace(
                    db, "user-1", "ws-1", name=None, description=None, content="new body",
                )
        assert exc.value.status_code == 409
        update.assert_not_called()

    def test_update_workspace_noop_when_content_unchanged(self):
        """Re-storing an identical body is not an edit — no write, no reindex.

        The hook that captures every Write/Edit re-sends a file's whole content each time, and
        an editor that saves without changing anything is common, so this is the difference
        between a store that grows only when something actually changed and one that churns a
        version per keystroke.
        """
        db = MagicMock()
        ws = _ws()
        ws.content = "same body"
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=ws),
            patch("mantle.services.workspace_service.store.update_collection") as update,
            patch("mantle.services.collection_service.ensure_collection_descriptor") as ensure,
        ):
            ws_svc.update_workspace(
                db, "user-1", "ws-1", name=None, description=None, content="same body",
            )
        update.assert_not_called()
        ensure.assert_not_called()


# ---------------------------------------------------------------------------
# Artifact CRUD
# ---------------------------------------------------------------------------

class TestArtifactCrud:
    def test_get_workspace_artifact_returns_when_in_workspace(self):
        db = MagicMock()
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=_artifact()),
        ):
            out = ws_svc.get_workspace_artifact(db, "user-1", "ws-1", "a-1")
        assert out.id == "a-1"

    def test_get_workspace_artifact_404_when_collection_mismatch(self):
        db = MagicMock()
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch(
                "mantle.services.workspace_service.store.get_artifact",
                return_value=_artifact(collection_id="other-ws"),
            ),
        ):
            with pytest.raises(HTTPException) as ei:
                ws_svc.get_workspace_artifact(db, "user-1", "ws-1", "a-1")
        assert ei.value.status_code == 404


# ---------------------------------------------------------------------------
# update_artifact state machine
# ---------------------------------------------------------------------------

class TestUpdateArtifactStateMachine:
    @pytest.fixture(autouse=True)
    def _silence_side_effects(self):
        # `get_current_in_collection` answers None unless a test says otherwise: the target the
        # caller named is then the one edited. `db` is a MagicMock, so the real lineage read has
        # nothing to read.
        with (
            patch("mantle.services.workspace_service._emit_event"),
            patch("mantle.services.workspace_service.store.get_current_in_collection",
                  return_value=None),
            patch("mantle.services.dependencies.check_access"),
        ):
            yield

    def test_archive_toggle_marks_archived(self):
        db = MagicMock()
        art = _artifact(state=ArtifactEntity.STATE_LIVE)
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=art),
            patch("mantle.services.workspace_service.store.update_artifact") as upd,
        ):
            out = ws_svc.update_artifact(
                db, "user-1", "ws-1", "a-1",
                state=ArtifactEntity.STATE_ARCHIVED, reindex=False,
            )
        assert out.state == ArtifactEntity.STATE_ARCHIVED
        upd.assert_called_once()

    def test_unarchive_lands_in_the_default_recall_segment(self):
        """`state: "live"` on an archived member restores it to `live`, the segment `recall`
        reads by default, and moves its index entry out of `archived`."""
        db = MagicMock()
        # A retired lineage: the row supersedes nothing and no other version is live.
        db.artifacts.get_artifact.return_value = {}
        db.artifacts.versions_of.return_value = []
        art = _artifact(state=ArtifactEntity.STATE_ARCHIVED)
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=art),
            patch("mantle.services.workspace_service.store.update_artifact"),
            patch("mantle.search.ingest.pipeline_unified.enqueue_index_artifact") as idx,
        ):
            out = ws_svc.update_artifact(
                db, "user-1", "ws-1", "a-1", state=ArtifactEntity.STATE_LIVE,
            )
        assert out.state == ArtifactEntity.STATE_LIVE
        assert idx.call_args.kwargs["vacate"] == ["archived"]

    def test_archive_reindexes_and_vacates_live(self):
        """Archiving (re)indexes into the archived segment and, in the same job,
        vacates the segment the root is leaving."""
        db = MagicMock()
        art = _artifact(state=ArtifactEntity.STATE_LIVE)
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=art),
            patch("mantle.services.workspace_service.store.update_artifact"),
            patch("mantle.search.ingest.pipeline_unified.enqueue_index_artifact") as idx,
        ):
            ws_svc.update_artifact(
                db, "user-1", "ws-1", "a-1", state=ArtifactEntity.STATE_ARCHIVED,
            )
        idx.assert_called_once()
        assert idx.call_args.kwargs["vacate"] == ["live"]

    def test_editing_archived_without_unarchive_raises_409(self):
        db = MagicMock()
        art = _artifact(state=ArtifactEntity.STATE_ARCHIVED)
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=art),
        ):
            with pytest.raises(HTTPException) as ei:
                ws_svc.update_artifact(
                    db, "user-1", "ws-1", "a-1", content="new"
                )
        assert ei.value.status_code == 409

    def test_editing_live_writes_it_in_place(self):
        """No second row: the live version itself takes the edit and stays live."""
        db = MagicMock()
        live = _artifact(state=ArtifactEntity.STATE_LIVE)
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=live),
            patch("mantle.services.workspace_service.store.get_current_in_collection",
                  return_value=live),
            patch("mantle.services.workspace_service.store.create_artifact") as create_new,
            patch("mantle.services.workspace_service.store.update_artifact") as upd,
        ):
            out = ws_svc.update_artifact(
                db, "user-1", "ws-1", "a-1", content="edited", reindex=False
            )
        create_new.assert_not_called()
        upd.assert_called_once()
        assert upd.call_args.args[1] is live
        assert out.id == live.id
        assert out.state == ArtifactEntity.STATE_LIVE
        assert out.content == "edited"

    @pytest.mark.real_content_store
    def test_store_content_in_s3_addresses_the_bytes(self):
        """Content goes to the CAS and the caller gets its address back.

        There is no inline/clear split by size: the row never carries a body at any size, so
        there is no threshold to test and no size at which the answer differs.
        """
        content = "x" * 1024
        with patch("mantle.services.content_service.put_bytes_encrypted",
                   return_value="cas/" + "d" * 64) as put_cas:
            key, echoed, ref = ws_svc._store_content_in_s3(
                "a-1", content, '{"content_type":"text/plain"}', owner_id="owner-1")

        assert key == "artifacts/a-1.content"
        assert ref == "cas/" + "d" * 64
        assert echoed == content, "the caller keeps the body for indexing and the API response"
        assert put_cas.call_args.kwargs["cas"] is True
    def test_an_edit_goes_to_the_newest_live_row_of_the_lineage(self):
        """A caller naming an older row of a lineage — a store that has not been migrated
        can hold an older `draft` beside a newer `committed` row, or the reverse — edits the
        newest live row, the one recall hydrates. The edit is an in-place rewrite of the root's
        index entry, and it vacates nothing."""
        db = MagicMock()
        older = _artifact(aid="older-id")
        newest = _artifact(aid="newest-id", root_id=older.root_id)
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=older),
            patch(
                "mantle.services.workspace_service.store.get_current_in_collection",
                return_value=newest,
            ),
            patch("mantle.services.workspace_service.store.create_artifact") as create_new,
            patch("mantle.services.workspace_service.store.update_artifact") as upd,
            patch("mantle.search.ingest.pipeline_unified.enqueue_index_artifact") as idx,
        ):
            out = ws_svc.update_artifact(
                db, "user-1", "ws-1", "older-id", content="x",
            )
        create_new.assert_not_called()
        assert upd.call_args.args[1] is newest
        assert out.id == "newest-id"
        assert out.state == ArtifactEntity.STATE_LIVE
        assert idx.call_args.kwargs.get("vacate") is None
        assert idx.call_args.kwargs["replace"] is True

    def test_an_edit_redirected_to_another_row_checks_update_on_that_row(self):
        """The caller's `update` is checked on the id it named, then on the row actually
        written, and a refusal there writes nothing."""
        db = MagicMock()
        older = _artifact(aid="older-id")
        newest = _artifact(aid="newest-id", root_id=older.root_id)
        checked = []

        def _check(auth, artifact_id, action, _db):
            checked.append((artifact_id, action))
            if artifact_id == "newest-id":
                raise HTTPException(404, "Not found")

        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=older),
            patch("mantle.services.workspace_service.store.get_current_in_collection",
                  return_value=newest),
            patch("mantle.services.dependencies.check_access", side_effect=_check),
            patch("mantle.services.workspace_service.store.update_artifact") as upd,
        ):
            with pytest.raises(HTTPException) as exc:
                ws_svc.update_artifact(db, "user-1", "ws-1", "older-id", content="x",
                                       reindex=False, auth=object())
        assert exc.value.status_code == 404
        assert checked == [("older-id", "update"), ("newest-id", "update")]
        upd.assert_not_called()

    def test_root_id_update_resolves_the_newest_live_version(self):
        db = MagicMock()
        live = _artifact(aid="live-id", root_id="root-1")
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=None),
            patch(
                "mantle.services.workspace_service.store.get_latest_live_artifact",
                return_value=live,
            ) as get_live,
            patch("mantle.services.workspace_service.store.get_current_in_collection",
                  return_value=live),
            patch("mantle.services.workspace_service.store.create_artifact") as create_new,
            patch("mantle.services.workspace_service.store.update_artifact"),
        ):
            out = ws_svc.update_artifact(
                db, "user-1", "ws-1", "root-1", content="edited", reindex=False
            )
        get_live.assert_called_once_with(db, "root-1", "ws-1")
        create_new.assert_not_called()
        assert out.id == "live-id"
        assert out.root_id == "root-1"
        assert out.state == ArtifactEntity.STATE_LIVE
        assert out.content == "edited"

    def test_noop_when_nothing_dirty(self):
        db = MagicMock()
        art = _artifact(content="same", context="same-ctx")
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=art),
            patch("mantle.services.workspace_service.store.update_artifact") as upd,
        ):
            out = ws_svc.update_artifact(
                db, "user-1", "ws-1", "a-1", content="same", context="same-ctx", reindex=False
            )
        upd.assert_not_called()
        assert out is art

    def test_update_content_persists_new_value(self):
        """Editing content stores the new value and marks dirty."""
        db = MagicMock()
        art = _artifact(content="old content")
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=art),
            patch("mantle.services.workspace_service.store.update_artifact") as upd,
        ):
            out = ws_svc.update_artifact(
                db, "user-1", "ws-1", "a-1", content="new content", reindex=False
            )
        upd.assert_called_once()
        assert out.content == "new content"

    def test_update_context_persists_new_value(self):
        """Editing context stores the new value and marks dirty."""
        db = MagicMock()
        art = _artifact(context='{"content_type":"text/plain","title":"old"}')
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=art),
            patch("mantle.services.workspace_service.store.update_artifact") as upd,
        ):
            new_ctx = '{"content_type":"text/plain","title":"new"}'
            out = ws_svc.update_artifact(
                db, "user-1", "ws-1", "a-1", context=new_ctx, reindex=False
            )
        upd.assert_called_once()
        assert out.context == new_ctx

    def test_update_content_and_context_together(self):
        """Both content and context can be updated in a single call."""
        db = MagicMock()
        art = _artifact(content="old", context='{"content_type":"text/plain"}')
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=art),
            patch("mantle.services.workspace_service.store.update_artifact") as upd,
        ):
            out = ws_svc.update_artifact(
                db, "user-1", "ws-1", "a-1",
                content="new", context='{"content_type":"text/markdown"}',
                reindex=False,
            )
        upd.assert_called_once()
        assert out.content == "new"

    def test_live_on_a_live_artifact_is_a_noop(self):
        """PATCH state:live on a live artifact changes nothing and writes nothing."""
        db = MagicMock()
        art = _artifact(state=ArtifactEntity.STATE_LIVE)
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=art),
            patch("mantle.services.workspace_service.store.get_current_in_collection",
                  return_value=art),
            patch("mantle.services.workspace_service.store.update_artifact") as upd,
        ):
            out = ws_svc.update_artifact(
                db, "user-1", "ws-1", "a-1", state=ArtifactEntity.STATE_LIVE
            )
        assert out.state == ArtifactEntity.STATE_LIVE
        upd.assert_not_called()


# ---------------------------------------------------------------------------
# delete_artifact
# ---------------------------------------------------------------------------

class TestDelete:
    @pytest.fixture(autouse=True)
    def _silence(self):
        with (
            patch("mantle.services.workspace_service._emit_event"),
            patch("mantle.search.ingest.pipeline_unified.delete_artifact_from_index"),
            patch("mantle.search.ingest.pipeline_unified.enqueue_index_artifact"),
        ):
            yield

    def test_delete_erases_the_artifact_through_the_one_erase(self):
        """Versions, blobs, edges and index entries go in `artifact_erasure.erase_artifact`; what
        it removes on a real store is `test_an_erased_artifact_leaves_no_byte_of_its_content`'s."""
        db = MagicMock()
        art = _artifact()
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=art),
            patch("mantle.services.workspace_service.store.list_collection_artifacts", return_value=[]),
            patch.object(ws_svc, "erase_artifact", return_value={}) as erase,
            patch.object(ws_svc._erasure, "settle_store"),
        ):
            ws_svc.delete_artifact(db, "user-1", "ws-1", "a-1")
        erase.assert_called_once_with(db, "a-1", collection_id="ws-1", settle=False)

    def test_delete_detaches_a_sub_collections_members_by_default(self):
        """`a-1` is itself a container here, so it has members. Unchecked, the delete removes the
        container's own row and leaves the members' edges pointing at an id that resolves to
        nothing; the default detaches them instead, the same rule `delete_workspace` applies to a
        top-level container."""
        db = MagicMock()
        art = _artifact()
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=art),
            patch("mantle.services.workspace_service.store.list_version_history", return_value=[art]),
            patch("mantle.services.workspace_service.store.list_collection_artifacts",
                  return_value=[{"id": "child-1", "root_id": "child-root-1"}]),
            patch("mantle.services.workspace_service.store.delete_artifact"),
            patch("mantle.services.workspace_service.store.remove_all_edges_for_root"),
            patch("mantle.services.workspace_service.store.delete_artifacts_by_root") as destroy,
            patch("mantle.services.workspace_service.store.remove_artifacts_from_collection") as evict,
            patch("mantle.services.workspace_service.store.count_other_containers_for_root") as shared_check,
        ):
            ws_svc.delete_artifact(db, "user-1", "ws-1", "a-1")
        assert not destroy.called, "a sub-collection's member was destroyed by the default delete"
        assert not shared_check.called, "share-count only matters to the cascade branch"
        evict.assert_called_once_with(db, "a-1", ["child-root-1"])

    def test_delete_cascade_true_destroys_a_sub_collections_exclusive_members(self):
        db = MagicMock()
        art = _artifact()
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=art),
            patch("mantle.services.workspace_service.store.list_version_history", return_value=[art]),
            patch("mantle.services.workspace_service.store.list_collection_artifacts",
                  return_value=[{"id": "child-1", "root_id": "child-root-1"}]),
            patch.object(ws_svc, "erase_artifact", return_value={}) as destroy,
            patch.object(ws_svc._erasure, "settle_store"),
            patch("mantle.services.workspace_service.store.remove_artifacts_from_collection") as evict,
            patch("mantle.services.workspace_service.store.count_other_containers_for_root", return_value=0),
            # A sub-collection's exclusive member is origin-parented in it, so the caller's grant
            # reaches it and the cascade may destroy it. Stated here because `db` is a MagicMock:
            # without it the origin lookup returns a mock that is not this container and the guard
            # fails closed, turning this into a refusal test.
            patch("mantle.services.workspace_service.store.get_origin_parent",
                  return_value=("a-1", 0)),
            patch("mantle.search.ingest.pipeline_unified.delete_artifact_from_index"),
        ):
            ws_svc.delete_artifact(db, "user-1", "ws-1", "a-1", cascade=True)
        assert [c.args[1] for c in destroy.call_args_list] == ["child-root-1", "a-1"]
        evict.assert_not_called()

    def test_delete_refuses_without_the_containing_collection(self):
        """A delete that cannot name its container is refused, not degraded.

        Both cleanup arms — the object-storage content and the search index — are keyed on the
        collection id. Without it the vertex row goes and the artifact's plaintext chunks stay
        searchable, so the call reports a successful delete having left the readable copy in
        place. Raising is the only outcome that does not lie about what happened.
        """
        db = MagicMock()
        with (
            patch("mantle.services.workspace_service.get_workspace_artifact") as fetched,
            patch("mantle.services.workspace_service.store.delete_artifact") as deleted,
        ):
            with pytest.raises(HTTPException) as exc:
                ws_svc.delete_artifact(db, "user-1", "", "a-1")
        assert exc.value.status_code == 400
        fetched.assert_not_called()
        deleted.assert_not_called()

    def test_delete_keeps_edges_when_other_versions_exist(self):
        db = MagicMock()
        art = _artifact(aid="a-1")
        sibling = _artifact(aid="a-2", root_id=art.root_id)
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=art),
            patch(
                "mantle.services.workspace_service.store.list_version_history",
                return_value=[art, sibling],
            ),
            patch("mantle.services.workspace_service.store.delete_artifact"),
            patch("mantle.services.workspace_service.store.remove_all_edges_for_root") as remove_edges,
        ):
            ws_svc.delete_artifact(db, "user-1", "ws-1", "a-1")
        remove_edges.assert_not_called()

    def test_there_is_no_revert(self):
        """Nothing is a draft, so there is no draft delta to discard."""
        assert not hasattr(ws_svc, "revert_artifact")


# ---------------------------------------------------------------------------
# Move / order
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# remove_artifact_from_container
# ---------------------------------------------------------------------------

class TestRemoveArtifactFromWorkspace:
    """Removing never destroys. Held elsewhere, the artifact loses its edge here (and, when homed
    here, its index entry here). Held nowhere else, it is archived in place and keeps its edge, so
    the container's archived listing still finds it; that needs `update` on the artifact, and is
    refused without it rather than orphaning the artifact. 2026-10-14, John: Remove only unlinks.
    """

    @pytest.fixture(autouse=True)
    def _silence(self):
        with patch("mantle.services.workspace_service._emit_event"):
            yield

    def test_404_when_artifact_not_found(self):
        db = MagicMock()
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=None),
            patch("mantle.services.workspace_service.store.get_edge", return_value=None),
            patch("mantle.services.workspace_service.store.get_current_in_collection", return_value=None),
        ):
            with pytest.raises(HTTPException) as ei:
                ws_svc.remove_artifact_from_container(db, "user-1", "ws-1", "missing")
        assert ei.value.status_code == 404

    def _remove(self, *, homed: bool, others: int, may_update, raises=None):
        db = MagicMock()
        art = _artifact(state=ArtifactEntity.STATE_LIVE, collection_id="ws-1" if homed else "other-ws")
        def _check(_auth, _rid, action, _db, **_k):
            if action != "evict" and not may_update:
                raise HTTPException(status_code=404, detail="Not found")

        access = patch("mantle.services.dependencies.check_access", side_effect=_check)
        with (
            patch("mantle.services.workspace_service.store.get_artifact", return_value=art),
            patch("mantle.services.workspace_service.store.get_edge", return_value={"_id": "ws-1/a-1"}),
            patch("mantle.services.workspace_service.store.get_origin_parent", return_value=None),
            patch("mantle.services.workspace_service.store.remove_artifact_from_collection") as rm_edge,
            patch("mantle.services.workspace_service.store.get_current_in_collection",
                  return_value=art if homed else None),
            patch("mantle.services.workspace_service.store.get_latest_live_artifact", return_value=art),
            patch("mantle.services.workspace_service.store.count_other_containers_for_root",
                  return_value=others),
            patch("mantle.services.workspace_service.store.delete_artifacts_by_root") as destroy,
            patch("mantle.services.workspace_service.update_artifact",
                  return_value=_artifact(state=ArtifactEntity.STATE_ARCHIVED)) as archive,
            patch("mantle.search.ingest.pipeline_unified.delete_artifact_from_index") as deindex,
            access,
        ):
            def call():
                return ws_svc.remove_artifact_from_container(
                    db, "user-1", "ws-1", "a-1", auth=object() if may_update is not None else None)
            if raises:
                with pytest.raises(HTTPException) as ei:
                    call()
                assert ei.value.status_code == raises
                result = None
            else:
                result = call()
        destroy.assert_not_called()
        return db, art, rm_edge, deindex, archive, result

    def test_a_member_linked_in_from_elsewhere_loses_only_its_edge(self):
        db, art, rm_edge, deindex, archive, _ = self._remove(homed=False, others=1, may_update=True)
        rm_edge.assert_called_once_with(db, "ws-1", art.root_id)
        deindex.assert_not_called()
        archive.assert_not_called()

    def test_a_homed_member_another_container_holds_loses_its_edge_and_index_entry_here(self):
        db, art, rm_edge, deindex, archive, _ = self._remove(homed=True, others=1, may_update=True)
        rm_edge.assert_called_once_with(db, "ws-1", art.root_id)
        deindex.assert_called_once_with(art.id, art.root_id, collection_id="ws-1")
        archive.assert_not_called()

    def test_an_artifact_held_nowhere_else_is_archived_in_place_not_destroyed(self):
        db, art, rm_edge, _deindex, archive, result = self._remove(homed=True, others=0, may_update=True)
        rm_edge.assert_not_called()
        assert archive.call_args.kwargs["state"] == ArtifactEntity.STATE_ARCHIVED
        assert result.state == ArtifactEntity.STATE_ARCHIVED

    def test_without_update_on_the_artifact_the_removal_is_refused(self):
        """`evict` on the container is not enough to change the artifact itself."""
        _db, _art, rm_edge, _deindex, archive, _ = self._remove(homed=True, others=0, may_update=False, raises=403)
        rm_edge.assert_not_called()
        archive.assert_not_called()

    def test_no_auth_at_all_is_refused(self):
        """Fails CLOSED on the absence of a caller context."""
        _db, _art, rm_edge, _deindex, archive, _ = self._remove(homed=True, others=0, may_update=None, raises=403)
        rm_edge.assert_not_called()
        archive.assert_not_called()


class TestMoveAndOrder:
    @pytest.fixture(autouse=True)
    def _silence(self):
        with patch("mantle.services.workspace_service._emit_event"):
            yield

    def test_move_artifact_404_when_not_found(self):
        db = MagicMock()
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=None),
        ):
            with pytest.raises(HTTPException) as ei:
                ws_svc.move_workspace_artifact(db, "user-1", "ws-1", "missing", None, None)
        assert ei.value.status_code == 404

    def test_move_artifact_picks_mid_key_between_neighbours(self):
        db = MagicMock()
        art = _artifact()
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=_ws()),
            patch("mantle.services.workspace_service.store.get_artifact", return_value=art),
            patch(
                "mantle.services.workspace_service.store.get_edge",
                side_effect=[{"order_key": "a"}, {"order_key": "z"}],
            ),
            patch("mantle.services.workspace_service.store.set_edge_order_key") as set_key,
        ):
            ws_svc.move_workspace_artifact(
                db, "user-1", "ws-1", "a-1", before_id="prev", after_id="next"
            )
        # Whatever mid_key('a','z') returns, it should land between them lexicographically.
        new_key = set_key.call_args[0][3]
        assert "a" < new_key < "z"


# ---------------------------------------------------------------------------
# Binding Resolution
# ---------------------------------------------------------------------------

def _col(owner: str = "user-1", cid: str = "col-1") -> CollectionEntity:
    return CollectionEntity(id=cid, name="Bound Col", created_by=owner)


def _grant(grantee: str = "user-1", resource_id: str = "col-1", can_read: bool = True) -> GrantEntity:
    return GrantEntity(
        resource_id=resource_id,
        grantee_type="user",
        grantee_id=grantee,
        granted_by="admin",
        can_read=can_read,
    )


def _ws_with_bindings(bindings: dict, owner: str = "user-1", wid: str = "ws-1") -> CollectionEntity:
    import json as _json
    ctx = _json.dumps({"collections": [], "bindings": bindings})
    return CollectionEntity(id=wid, name="My WS", created_by=owner, content_type=WORKSPACE_CONTENT_TYPE, context=ctx)


class TestBindingResolution:
    """Tests for resolve_binding() and resolve_all_bindings()."""

    @staticmethod
    def _grants_for_ws_only(ws_id: str = "ws-1"):
        """Return a side_effect that gives a full grant for the workspace
        and an empty list for any other resource (binding targets)."""
        full = GrantEntity(
            resource_id=ws_id,
            grantee_type="user", grantee_id="user-1", granted_by="user-1",
            can_create=True, can_read=True, can_update=True, can_delete=True,
            can_invoke=True, can_add=True, can_share=True, can_admin=True,
            state="active",
        )
        def _side_effect(_db, *, grantee_id, resource_id):
            if resource_id == ws_id:
                return [full]
            return []
        return _side_effect

    @staticmethod
    def _grants_for_all():
        """Return a side_effect that gives a full grant for any resource."""
        def _side_effect(_db, *, grantee_id, resource_id):
            return [GrantEntity(
                resource_id=resource_id,
                grantee_type="user", grantee_id=grantee_id, granted_by=grantee_id,
                can_create=True, can_read=True, can_update=True, can_delete=True,
                can_invoke=True, can_add=True, can_share=True, can_admin=True,
                state="active",
            )]
        return _side_effect

    def test_resolve_workspace_level(self):
        db = MagicMock()
        ws = _ws_with_bindings({"memory": {"artifact_id": "col-1"}})
        col = _col()
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", side_effect=lambda _db, cid: ws if cid == "ws-1" else col),
            patch("mantle.services.workspace_service._reaches_for",
                side_effect=_reaches_via(self._grants_for_all())),
        ):
            result = ws_svc.resolve_binding(db, "user-1", "ws-1", "memory")
        assert result == "col-1"

    def test_resolve_missing_role_returns_none(self):
        db = MagicMock()
        ws = _ws_with_bindings({"memory": {"artifact_id": "col-1"}})
        with patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=ws):
            result = ws_svc.resolve_binding(db, "user-1", "ws-1", "tools")
        assert result is None

    def test_resolve_no_bindings_key_returns_none(self):
        db = MagicMock()
        ws = _ws(owner="user-1")
        with patch("mantle.services.workspace_service.store.get_collection_by_id", return_value=ws):
            result = ws_svc.resolve_binding(db, "user-1", "ws-1", "memory")
        assert result is None

    def test_resolve_access_denied_returns_none(self):
        db = MagicMock()
        ws = _ws_with_bindings({"memory": {"artifact_id": "col-1"}})
        col = _col(owner="other-user")
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", side_effect=lambda _db, cid: ws if cid == "ws-1" else col),
            patch("mantle.services.workspace_service._reaches_for",
                side_effect=_reaches_via(self._grants_for_ws_only())),
        ):
            result = ws_svc.resolve_binding(db, "user-1", "ws-1", "memory")
        assert result is None

    def test_resolve_collection_not_found_returns_none(self):
        db = MagicMock()
        ws = _ws_with_bindings({"memory": {"artifact_id": "col-gone"}})
        with patch("mantle.services.workspace_service.store.get_collection_by_id", side_effect=lambda _db, cid: ws if cid == "ws-1" else None):
            result = ws_svc.resolve_binding(db, "user-1", "ws-1", "memory")
        assert result is None

    def test_transform_overrides_workspace(self):
        db = MagicMock()
        ws = _ws_with_bindings({"tools": {"artifact_id": "col-ws"}})
        col_t = _col(cid="col-transform")
        transform_ctx = {"bindings": {"tools": {"artifact_id": "col-transform"}}}
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", side_effect=lambda _db, cid: ws if cid == "ws-1" else col_t),
            patch("mantle.services.workspace_service._reaches_for",
                side_effect=_reaches_via(self._grants_for_all())),
        ):
            result = ws_svc.resolve_binding(db, "user-1", "ws-1", "tools", transform_context=transform_ctx)
        assert result == "col-transform"

    def test_step_overrides_transform(self):
        db = MagicMock()
        ws = _ws_with_bindings({"tools": {"artifact_id": "col-ws"}})
        col_s = _col(cid="col-step")
        transform_ctx = {"bindings": {"tools": {"artifact_id": "col-transform"}}}
        step_ctx = {"bindings": {"tools": {"artifact_id": "col-step"}}}
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", side_effect=lambda _db, cid: ws if cid == "ws-1" else col_s),
            patch("mantle.services.workspace_service._reaches_for",
                side_effect=_reaches_via(self._grants_for_all())),
        ):
            result = ws_svc.resolve_binding(db, "user-1", "ws-1", "tools", transform_context=transform_ctx, step_context=step_ctx)
        assert result == "col-step"

    def test_cascade_falls_through(self):
        db = MagicMock()
        ws = _ws_with_bindings({"memory": {"artifact_id": "col-1"}})
        col = _col()
        step_ctx = {"bindings": {}}
        transform_ctx = {"bindings": {}}
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", side_effect=lambda _db, cid: ws if cid == "ws-1" else col),
            patch("mantle.services.workspace_service._reaches_for",
                side_effect=_reaches_via(self._grants_for_all())),
        ):
            result = ws_svc.resolve_binding(db, "user-1", "ws-1", "memory", transform_context=transform_ctx, step_context=step_ctx)
        assert result == "col-1"

    def test_resolve_all_returns_all_roles(self):
        db = MagicMock()
        ws = _ws_with_bindings({
            "memory": {"artifact_id": "col-m"},
            "tools": {"artifact_id": "col-t"},
            "data": {"artifact_id": "col-d"},
        })
        def _get_col(_db, cid):
            if cid == "ws-1":
                return ws
            return _col(cid=cid)
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", side_effect=_get_col),
            patch("mantle.services.workspace_service._reaches_for",
                side_effect=_reaches_via(self._grants_for_all())),
        ):
            result = ws_svc.resolve_all_bindings(db, "user-1", "ws-1")
        assert result == {"memory": "col-m", "tools": "col-t", "data": "col-d"}

    def test_resolve_all_omits_inaccessible(self):
        db = MagicMock()
        ws = _ws_with_bindings({
            "memory": {"artifact_id": "col-m"},
            "tools": {"artifact_id": "col-t"},
        })
        col_m = _col(cid="col-m")
        col_t = _col(owner="other-user", cid="col-t")
        def _get_col(_db, cid):
            if cid == "ws-1":
                return ws
            if cid == "col-m":
                return col_m
            if cid == "col-t":
                return col_t
            return None
        # Grant for ws-1 and col-m, but NOT col-t
        def _grants(_db, *, grantee_id, resource_id):
            if resource_id in ("ws-1", "col-m"):
                return [GrantEntity(
                    resource_id=resource_id,
                    grantee_type="user", grantee_id=grantee_id, granted_by=grantee_id,
                    can_read=True, state="active",
                )]
            return []
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", side_effect=_get_col),
            patch("mantle.services.workspace_service._reaches_for",
                side_effect=_reaches_via(_grants)),
        ):
            result = ws_svc.resolve_all_bindings(db, "user-1", "ws-1")
        assert result == {"memory": "col-m"}

    def test_resolve_all_merges_cascade(self):
        db = MagicMock()
        ws = _ws_with_bindings({"memory": {"artifact_id": "col-m"}})
        transform_ctx = {"bindings": {"tools": {"artifact_id": "col-t"}}}
        def _get_col(_db, cid):
            if cid == "ws-1":
                return ws
            return _col(cid=cid)
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", side_effect=_get_col),
            patch("mantle.services.workspace_service._reaches_for",
                side_effect=_reaches_via(self._grants_for_all())),
        ):
            result = ws_svc.resolve_all_bindings(db, "user-1", "ws-1", transform_context=transform_ctx)
        assert result == {"memory": "col-m", "tools": "col-t"}

    def test_resolve_grant_read_allows_access(self):
        db = MagicMock()
        ws = _ws_with_bindings({"memory": {"artifact_id": "col-1"}})
        col = _col(owner="other-user")
        grant = _grant(grantee="user-1", resource_id="col-1", can_read=True)
        # Grant for ws-1 (autouse provides it) and the specific binding target.
        def _grants(_db, *, grantee_id, resource_id):
            if resource_id == "col-1":
                return [grant]
            if resource_id == "ws-1":
                return [GrantEntity(
                    resource_id="ws-1",
                    grantee_type="user", grantee_id="user-1", granted_by="user-1",
                    can_read=True, state="active",
                )]
            return []
        with (
            patch("mantle.services.workspace_service.store.get_collection_by_id", side_effect=lambda _db, cid: ws if cid == "ws-1" else col),
            patch("mantle.services.workspace_service._reaches_for",
                side_effect=_reaches_via(_grants)),
        ):
            result = ws_svc.resolve_binding(db, "user-1", "ws-1", "memory")
        assert result == "col-1"


class TestANamedLineageMaterialisesItsRoot:
    """A supplied `root_id` must become a real vertex, or every edge to it dangles.

    `Artifact` states the contract — "First version of an artifact: id == root_id. The root doc
    persists forever and is the stable target of `collection_artifacts` edges" — and
    `vertex.py::_place` writes the containment edge to `root_id or id`, "The member is the ROOT,
    not the version." `create_workspace_artifact` minted a fresh uuid4 regardless, so a caller
    passing `root_id` (the identity-addressed path, `upsert_identity_member`) created a version
    pointing at a root nothing ever wrote.

    Measured 2026-08-25 on 71/home: the `Claude Code` capture collection held 97 containment edges
    of which 0 pointed at an existing vertex, and 183 captures with 0 materialised roots. Every
    session transcript and file mirror the hooks had written was placed and unreachable, because
    authorization walks edges and every edge ended nowhere.
    """

    @staticmethod
    def _create(root_id, existing_root):
        db = MagicMock()
        with (
            patch("mantle.services.workspace_service.get_workspace"),
            patch("mantle.services.workspace_service.store.create_artifact"),
            patch("mantle.services.workspace_service.store.add_artifact_to_collection"),
            patch("mantle.services.workspace_service._link_to_target_collections"),
            patch("mantle.services.workspace_service._emit_event"),
            patch("mantle.services.workspace_service.store.upsert_user_collection_grant"),
            patch("mantle.services.workspace_service.store.get_raw_artifact",
                  return_value=existing_root),
        ):
            return ws_svc.create_workspace_artifact(
                db, "user-1", "ws-1", context="{}", content="", order_key="a0",
                root_id=root_id, enqueue_index=False,
            )

    def test_the_first_version_becomes_the_root(self):
        art = self._create("root-abc", existing_root=None)
        assert art.id == "root-abc", (
            "the containment edge is written to root_id; if no vertex answers to it, the "
            "artifact is placed nowhere"
        )
        assert art.root_id == "root-abc"

    def test_a_later_version_keeps_its_own_id(self):
        """A rewrite must not collide with the root it is a version of."""
        art = self._create("root-abc", existing_root={"id": "root-abc"})
        assert art.id != "root-abc"
        assert art.root_id == "root-abc"

    def test_no_root_id_is_unchanged(self):
        """The ordinary create still mints its own id and is its own root."""
        art = self._create(None, existing_root=None)
        assert art.id == art.root_id
        assert art.id != "root-abc"
