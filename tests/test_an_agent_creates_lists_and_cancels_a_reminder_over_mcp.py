"""An agent creates, lists and cancels a reminder with the tools a person's own client uses over MCP
(Pharos design/reminders.md, 'Agents'): a reminder is a schedule whose target is the artifact it is
about, so create_artifact makes one, get_children lists it in its collection, and update_artifact
setting enabled false cancels it, after which it is never due."""
from __future__ import annotations

import json

import pytest

from mantle.services import schedules as S

from . import test_a_write_over_mcp_names_the_session_and_client_that_made_it as mcp

core = mcp.core


@pytest.mark.anyio
async def test_an_agent_creates_lists_and_cancels_a_reminder(client, core):
    session = await mcp._session(client)
    home = await mcp._call(client, session, "create_artifact", content="",
                           context=json.dumps({"title": "Home", "content_type": "application/vnd.agience.collection+json"}),
                           content_type="application/vnd.agience.collection+json")
    todo = await mcp._call(client, session, "create_artifact", container_id=home["id"], content="Change the furnace filter",
                           context=json.dumps({"title": "Furnace filter"}))
    reminder = {"content_type": S.SCHEDULE_CT, "title": "Furnace filter", "target": todo["id"],
                "cron": "0 9 1 * *", "zone": "America/Toronto", "remind": mcp.ANN}
    made = await mcp._call(client, session, "create_artifact", container_id=home["id"], content="",
                           content_type=S.SCHEDULE_CT, context=json.dumps(reminder))

    page = await mcp._call(client, session, "get_children", artifact_id=home["id"])
    listed = [i["id"] for i in page.get("items", []) if i.get("content_type") == S.SCHEDULE_CT]
    assert listed == [made["id"]]

    await mcp._call(client, session, "update_artifact", artifact_id=made["id"],
                    context=json.dumps({**reminder, "enabled": False}))
    got = await mcp._call(client, session, "get_artifact", artifact_id=made["id"])
    ctx = got["context"] if isinstance(got["context"], dict) else json.loads(got["context"])
    assert ctx["enabled"] is False
    assert S.due_at({"context": ctx, "collection_id": home["id"], "created_time": "2026-12-01T00:00:00Z"}) is None


@pytest.mark.anyio
async def test_a_reminder_made_over_mcp_fires_at_its_time_into_the_person_s_inbox(client, core):
    from datetime import datetime, timezone

    from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
    from mantle.services import workflow
    session = await mcp._session(client)
    await mcp._call(client, session, "create_artifact", content="", content_type=WORKSPACE_CONTENT_TYPE,
                    context=json.dumps({"title": "Inbox"}))
    home = await mcp._call(client, session, "create_artifact", content="",
                           content_type="application/vnd.agience.collection+json",
                           context=json.dumps({"title": "Home"}))
    todo = await mcp._call(client, session, "create_artifact", container_id=home["id"], content="",
                           context=json.dumps({"title": "Snow pants"}))
    reminder = {"content_type": S.SCHEDULE_CT, "title": "Pick up the snow pants", "target": todo["id"],
                "at": "2026-12-03T15:15:00", "zone": "America/Toronto", "remind": mcp.ANN}
    made = await mcp._call(client, session, "create_artifact", container_id=home["id"], content="",
                           content_type=S.SCHEDULE_CT, context=json.dumps(reminder))

    assert core.fire_schedules(datetime(2026, 12, 3, 20, 14, tzinfo=timezone.utc)) == 0, "not before its time"
    assert core.fire_schedules(datetime(2026, 12, 3, 20, 15, tzinfo=timezone.utc)) == 1
    assert core.fire_schedules(datetime(2026, 12, 4, tzinfo=timezone.utc)) == 0, "a one-off fires once"

    ann = core.session(mcp.ANN)
    notices = [n for n in core.store.of_type(workflow.NOTICE_CT)]
    assert len(notices) == 1
    assert ann.read(notices[0].id)["context"] == {"title": "Pick up the snow pants", "about": todo["id"],
                                                 "state": "due"}
    ctx = ann.read(made["id"])["context"]
    assert ctx["enabled"] is False and ctx["fired"] == 1 and ctx["last_fired_at"]
    [run] = core.store.of_type(S.RUN_CT)
    assert ann.read(run.id)["context"]["title"] == "Pick up the snow pants", "a firing makes nothing untitled"
