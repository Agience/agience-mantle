"""A workflow's `enters` rule with `notify` tells a person when an artifact enters its state: once the
move commits, one notice (the artifact's id, its title and the state, never its content) goes in the
Inbox of the principal the artifact's own field names, when that principal reads the artifact."""
from __future__ import annotations

import os

import pytest

from mantle.attenuation import Mask
from mantle.core.service import Core
from mantle.core.store import GrantRow, Store
from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.services import type_offers, workflow
from mantle.services.bootstrap_types import TYPE_DEFINITION_CONTENT_TYPE
from mantle.services.seed_provisioning.user_provisioning import INBOX_NAME, inbox_workspace_id

REQUEST = "application/vnd.example.request+json"
FLOW = {
    "field": "state",
    "initial": "new",
    "states": {"new": {}, "accepted": {}},
    "transitions": [{"from": "new", "to": "accepted"}],
    "rules": [{"on": "enters", "state": "accepted", "notify": {"of": "requester"}}],
}


@pytest.fixture
def core(tmp_path):
    type_offers.set_definitions({})
    secret = os.urandom(32)
    c = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    yield c
    c.store.close()


def _intake(core):
    """Ann's intake workspace declaring the request type, and a request in it written by `writer`."""
    ann = core.session("ann")
    space = ann.create(content_type=WORKSPACE_CONTENT_TYPE, context={"title": "Requests"})["id"]
    ann.create(content_type=TYPE_DEFINITION_CONTENT_TYPE, parent=space,
               context={"title": "request", "target_content_type": REQUEST,
                        "definition": {"content_type": REQUEST, "workflow": FLOW}})
    return ann, space


def _inbox(core, person):
    """The person's Inbox, as their first sign-in makes it."""
    core.session(person).create(content_type=WORKSPACE_CONTENT_TYPE, context={"title": INBOX_NAME},
                                node_id=inbox_workspace_id(person))


def _notices(core, person):
    return [n for n in core.session(person).roots(content_type=workflow.NOTICE_CT)] + [
        n for r in core.session(person).roots(content_type=WORKSPACE_CONTENT_TYPE)
        for n in core.session(person).list(r["id"])["items"] if n.get("content_type") == workflow.NOTICE_CT]


def test_the_rule_is_well_formed_and_a_bad_one_is_named():
    assert workflow.validate_workflow(FLOW) == []
    bad = {**FLOW, "rules": [{"on": "enters", "state": "accepted", "notify": {"of": ""}}]}
    assert any("notify" in p for p in workflow.validate_workflow(bad))


def test_entering_the_state_puts_one_notice_in_the_reader_s_inbox(core):
    ann, space = _intake(core)
    core.store.put_grant(GrantRow("g-bo", "bo", space, Mask.of(["read", "create"]).code, "active"))
    _inbox(core, "bo")
    request = core.session("bo").create(content_type=REQUEST, parent=space,
                                        context={"title": "Pick up the snow pants", "requester": "bo"})["id"]
    assert _notices(core, "bo") == [], "entering new tells no one"

    ann.update(request, context={**ann.read(request)["context"], "state": "accepted"})
    notices = _notices(core, "bo")
    assert len(notices) == 1
    assert notices[0]["context"] == {"title": "Pick up the snow pants", "about": request,
                                     "state": "accepted"}
    assert _notices(core, "ann") == [], "only the principal the field names is told"


def test_a_principal_who_cannot_read_the_artifact_gets_none(core):
    ann, space = _intake(core)
    _inbox(core, "cy")
    request = ann.create(content_type=REQUEST, parent=space, context={"title": "Private"})["id"]
    ann.update(request, context={**ann.read(request)["context"], "requester": "cy"})
    ann.update(request, context={**ann.read(request)["context"], "state": "accepted"})
    assert _notices(core, "cy") == []


def test_the_notice_is_pushed_to_each_device_the_person_enrolled(core, monkeypatch, tmp_path):
    from mantle.services import webpush
    from ..test_a_notice_is_pushed_to_each_device_its_person_enrolled import Device
    monkeypatch.setenv("KEYS_DIR", str(tmp_path / "keys"))
    sent = []
    monkeypatch.setattr(webpush, "post", lambda url, body, headers: sent.append(body) or 201)
    ann, space = _intake(core)
    core.store.put_grant(GrantRow("g-bo", "bo", space, Mask.of(["read", "create"]).code, "active"))
    _inbox(core, "bo")
    phone = Device()
    core.session("bo").create(content_type=webpush.SUBSCRIPTION_CT, parent=inbox_workspace_id("bo"),
                              context=phone.subscription("https://push.example.test/send/1"))
    request = core.session("bo").create(content_type=REQUEST, parent=space,
                                        context={"title": "Pick up the snow pants", "requester": "bo"})["id"]
    ann.update(request, context={**ann.read(request)["context"], "state": "accepted"})
    assert [phone.open(b) for b in sent] == [b'{"title": "Pick up the snow pants", "about": "%s"}' % request.encode()]
