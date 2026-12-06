"""A caller's held grants find their denies in one pass, whatever the number of actions asked.

Listing a page attaches each artifact's allowed actions, so one request asks the held grants for
the deny set of every action. A prod-sized account holds 60,000 grants, and a scan of them takes
about a second on a cold list, so they are scanned once for the deny grants, and each action's
set is read from that short list.
"""
from __future__ import annotations

from mantle.entities import grant as grant_module
from mantle.entities.grant import Grant
from mantle.search.mantle.lightcone import _by_resource
from mantle.attenuation import ACTIONS

USER = "u-1"


def _grant(i: int, resource: str, *, deny: bool = False, **flags) -> Grant:
    return Grant(id="g-%d" % i, resource_id=resource, grantee_type="user", grantee_id=USER,
                 granted_by=USER, effect=Grant.EFFECT_DENY if deny else Grant.EFFECT_ALLOW,
                 **(flags or {"can_read": True}))


def _held():
    grants = [_grant(i, "r-%d" % i) for i in range(200)]
    grants.append(_grant(1000, "r-denied-read", deny=True, can_read=True))
    grants.append(_grant(1001, "r-denied-update", deny=True, can_read=False, can_update=True))
    return _by_resource(grants), len(grants)


def test_every_action_s_deny_set_reads_each_grant_once(monkeypatch):
    held, count = _held()
    seen = []
    real = grant_module.grant_is_deny
    monkeypatch.setattr(grant_module, "grant_is_deny", lambda g: seen.append(g) or real(g))
    for action in ACTIONS:
        held.denies(action)
    assert len(seen) == count


def test_each_action_denies_only_the_resources_its_denies_carry():
    held, _ = _held()
    assert held.denies("read") == frozenset({"r-denied-read"})
    assert held.denies("update") == frozenset({"r-denied-update"})
    assert held.denies("delete") == frozenset()
