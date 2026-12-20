"""Origin's refusal to mint a background delegation is its answer for a minute.

A principal that holds grants but no key Origin knows is refused a delegation every time. Mantle
keeps the refusal for `REFUSAL_TTL_S` per principal and job, as it keeps a minted delegation, so a
pass that wants that key once per item asks Origin once, not once per item (a write on production
asked 82 times, 65 ms apart, and took 5.7 s). After the minute Origin is asked again, so a job
grant made meanwhile is honoured.
"""
from __future__ import annotations

import json

import httpx
import pytest


def _custodian(monkeypatch, seen):
    from mantle.clients import origin_key_share_client as oc

    monkeypatch.setattr(oc.peer_signing, "sign_service_jwt", lambda **kw: "svc")

    def handler(req):
        seen.append((req.url.path, json.loads(req.content or b"{}")["job"]))
        return httpx.Response(403, json={"detail": "background delegation refused: no key Origin knows"})

    return oc, oc.OriginShareCustodian("http://origin.test",
                                       client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_a_refused_delegation_is_asked_for_once_per_job_until_the_refusal_lapses(monkeypatch):
    seen = []
    oc, c = _custodian(monkeypatch, seen)
    clock = [1000.0]
    monkeypatch.setattr(oc.time, "monotonic", lambda: clock[0])
    for _ in range(82):
        with pytest.raises(oc.AuthorityRefused, match="no key Origin knows"):
            c.background_delegation("p-1", "workflow.rule")
    with pytest.raises(oc.AuthorityRefused):
        c.background_delegation("p-1", "platform.reindex")             # another job asks for itself
    assert seen == [("/internal/custody-delegations/p-1", "workflow.rule"),
                    ("/internal/custody-delegations/p-1", "platform.reindex")]

    clock[0] += oc.REFUSAL_TTL_S + 1
    with pytest.raises(oc.AuthorityRefused):
        c.background_delegation("p-1", "workflow.rule")
    assert len(seen) == 3                                              # asked again once it lapsed
