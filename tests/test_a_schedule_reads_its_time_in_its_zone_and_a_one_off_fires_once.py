"""A schedule reads its time on its zone's wall clock, and a one-off fires once.

A reminder is a schedule whose target is the artifact it is about. Its `zone` (IANA) is the clock
its cron is read on, so a monthly 09:00 stays 09:00 local across daylight saving; its `at` is one
time, and a schedule with `at` fires then and is disabled.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from mantle.services import schedules as S
from mantle.system import cron
from . import test_a_schedule_fires_its_target_on_its_cron_and_records_each_firing as base

db = base.db
TORONTO = ZoneInfo("America/Toronto")


def _utc(y, mo, d, h, mi=0):
    return datetime(y, mo, d, h, mi, tzinfo=timezone.utc)


def test_a_monthly_schedule_fires_at_nine_local_before_and_after_daylight_saving():
    monthly = cron.parse("0 9 1 * *")
    # 1 Oct is daylight time (UTC-4); 1 Dec is standard time (UTC-5).
    oct1 = monthly.next_after(_utc(2026, 9, 15, 0), TORONTO)
    dec1 = monthly.next_after(_utc(2026, 11, 15, 0), TORONTO)
    assert oct1 == _utc(2026, 10, 1, 13)
    assert dec1 == _utc(2026, 12, 1, 14)
    assert oct1.astimezone(TORONTO).hour == dec1.astimezone(TORONTO).hour == 9


def test_a_wall_time_the_zone_skips_does_not_fire():
    # 02:30 does not exist in Toronto on 8 Mar 2026 (clocks go from 02:00 to 03:00).
    assert cron.parse("30 2 * * *").next_after(_utc(2026, 3, 8, 5), TORONTO) == _utc(2026, 3, 9, 6, 30)


def test_a_zoned_schedule_fires_at_its_local_time(db):
    base._schedule(db, "sched-local", "0 9 * * *", zone="America/Toronto")
    assert S.fire_due(db, _utc(2026, 12, 3, 13, 59)) == []
    [item] = S.fire_due(db, _utc(2026, 12, 3, 14, 0))
    assert json.loads(item["context"])["due_at"] == "2026-12-03T14:00:00Z"


def test_a_schedule_with_at_fires_once_and_is_disabled(db):
    base._schedule(db, "sched-once", "", at="2026-12-03T15:15:00", zone="America/Toronto")
    assert S.fire_due(db, _utc(2026, 12, 3, 20, 14)) == []
    [item] = S.fire_due(db, _utc(2026, 12, 3, 20, 15))
    assert json.loads(item["context"])["due_at"] == "2026-12-03T20:15:00Z"
    head = base._head(db, "sched-once")
    assert json.loads(head["context"])["enabled"] is False
    assert S.fire_due(db, _utc(2026, 12, 4, 20, 15)) == [], "a one-off never fires again"


def test_an_unknown_zone_is_skipped_and_others_still_fire(db):
    base._schedule(db, "sched-nozone", "0 9 * * *", zone="Mars/Olympus")
    base._schedule(db, "sched-utc", "0 9 * * *")
    assert [json.loads(i["context"])["schedule"] for i in S.fire_due(db, _utc(2026, 12, 3, 9))] == ["sched-utc"]
    with pytest.raises(cron.CronError):
        S.due_at(base._head(db, "sched-nozone"))
