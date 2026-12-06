from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from mantle.services import collection_service as svc


@patch("mantle.services.collection_service._attach_committed_collection_ids")
@patch("mantle.services.collection_service.db_get_current_in_collection_many")
def test_by_root_ids_reads_the_whole_set_once_and_keeps_the_caller_order(
    mock_current_many,
    _mock_attach,
):
    """One store call for the page, results in the order the roots were named, repeats collapsed.

    A root the collection does not hold is skipped rather than yielded as a hole, so the result
    can be shorter than the input — which is why it is keyed back through the caller's own list
    instead of being read off the mapping's iteration order."""
    a1 = SimpleNamespace(root_id="root-1", id="v1", is_archived=False)
    a3 = SimpleNamespace(root_id="root-3", id="v3", is_archived=False)
    mock_current_many.return_value = {"root-3": a3, "root-1": a1}

    got = svc.get_collection_artifacts_by_root_ids(
        MagicMock(), "user-1", "col-1", ["root-1", "root-2", "root-3", "root-1"])

    assert got == [a1, a3]
    assert mock_current_many.call_count == 1
    assert mock_current_many.call_args.args[1] == "col-1"
    assert mock_current_many.call_args.args[2] == ["root-1", "root-2", "root-3"]


@patch("mantle.services.collection_service._attach_committed_collection_ids")
@patch("mantle.services.collection_service.db_get_current_in_collection_many")
def test_by_root_ids_omits_archived_versions(mock_current_many, _mock_attach):
    """An archived version is not a current member, whatever the lineage read returned."""
    live = SimpleNamespace(root_id="root-1", id="v1", is_archived=False)
    dead = SimpleNamespace(root_id="root-2", id="v2", is_archived=True)
    mock_current_many.return_value = {"root-1": live, "root-2": dead}

    assert svc.get_collection_artifacts_by_root_ids(
        MagicMock(), "user-1", "col-1", ["root-1", "root-2"]) == [live]


class AnyDbMatcher:
    def __eq__(self, other):
        return True
