"""A delete event carries the type and creator of the artifact that went.

A subscriber that filters the change feed by type (an agent directory keeping agents in step, a
view of one kind of artifact) saw every create and update of its type and none of the deletes,
because a delete is announced after its doc is gone and the event carried only the id. Each
delete site reads the type and creator from the doc it held before the delete."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from mantle.events import event_bus
from mantle.services import workspace_service as ws_svc

_AGENT = "application/vnd.agience.agent+json"


def _published():
    seen = []
    return seen, patch.object(event_bus, "publish_event_sync", side_effect=seen.append)


@pytest.mark.parametrize("cascade, others", [(True, 0), (True, 1), (False, 0)])
def test_each_member_delete_names_its_type_and_creator(cascade, others):
    rows = [{"id": "a-1", "root_id": "r-1", "created_by": "u-9",
             "context": json.dumps({"content_type": _AGENT})},
            {"id": "a-2", "root_id": "r-2", "created_by": "u-8", "content_type": "text/plain"}]
    seen, publish = _published()
    with (
        publish,
        patch("mantle.services.workspace_service.store.get_origin_parent",
              return_value=("c-1", 0)),
        patch("mantle.services.workspace_service.store.count_other_containers_for_root",
              return_value=others),
        patch.object(ws_svc, "erase_artifact", return_value={}),
        patch("mantle.services.workspace_service.store.remove_artifacts_from_collection"),
        patch("mantle.services.workspace_service._drop_index_under"),
    ):
        ws_svc._delete_or_detach_members(MagicMock(), "c-1", "u-1", rows, cascade=cascade)

    deleted = {e.artifact_id: e for e in seen if e.name == "artifact.deleted"}
    assert set(deleted) == {"r-1", "r-2"}
    assert deleted["r-1"].content_type == _AGENT
    assert deleted["r-2"].content_type == "text/plain"
    assert deleted["r-1"].payload["created_by"] == "u-9"
    assert deleted["r-2"].payload["created_by"] == "u-8"


def test_a_payload_from_an_entity_reads_its_fields():
    entity = MagicMock()
    entity.to_dict.return_value = {"id": "a-1", "content_type": _AGENT, "created_by": "u-9"}
    assert ws_svc._deleted("r-1", entity) == {
        "artifact_id": "r-1", "content_type": _AGENT, "created_by": "u-9"}


def test_a_doc_the_service_never_read_leaves_them_out():
    assert ws_svc._deleted("r-1") == {"artifact_id": "r-1"}


def test_the_event_takes_its_type_from_a_flat_payload():
    assert event_bus._extract_artifact_fields(
        {"artifact_id": "r-1", "content_type": _AGENT}) == ("r-1", _AGENT)
