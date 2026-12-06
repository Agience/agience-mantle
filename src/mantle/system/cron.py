"""Five-field cron expressions: `minute hour day-of-month month day-of-week`, in UTC.

Each field takes `*`, a number, a range `a-b`, a step `*/n` or `a-b/n`, or a comma list of those.
Day of week runs 0-6 from Sunday, and 7 is Sunday too. When both day fields are restricted, a day
matching either one fires, as in cron. Standard library only: the base install depends on
`cryptography` alone.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_BOUNDS = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))
_NAMES = ("minute", "hour", "day of month", "month", "day of week")


class CronError(ValueError):
    pass


def _field(text: str, lo: int, hi: int, name: str) -> frozenset:
    got = set()
    for part in text.split(","):
        rng, _, step = part.partition("/")
        try:
            n = int(step) if step else 1
            if rng == "*":
                a, b = lo, hi
            elif "-" in rng:
                a, b = (int(x) for x in rng.split("-", 1))
            else:
                a = b = int(rng)
        except ValueError:
            raise CronError(f"{name}: {part!r} is not a number, range or step") from None
        if n < 1 or not (lo <= a <= b <= hi):
            raise CronError(f"{name}: {part!r} is outside {lo}-{hi}")
        got.update(range(a, b + 1, n))
    return frozenset(got)


@dataclass(frozen=True)
class Cron:
    minutes: frozenset
    hours: frozenset
    days: frozenset
    months: frozenset
    weekdays: frozenset
    days_any: bool
    weekdays_any: bool

    def _day(self, t: datetime) -> bool:
        dom = t.day in self.days
        dow = (t.isoweekday() % 7) in self.weekdays
        if self.days_any or self.weekdays_any:
            return dom and dow
        return dom or dow

    def next_after(self, t: datetime) -> datetime:
        """The first time after `t` (to the minute, UTC) the expression fires."""
        t = t.astimezone(timezone.utc).replace(second=0, microsecond=0) + timedelta(minutes=1)
        end = t + timedelta(days=366 * 5)
        while t < end:
            if t.month not in self.months:
                t = (t.replace(day=1, hour=0, minute=0) + timedelta(days=32)).replace(day=1)
            elif not self._day(t):
                t = t.replace(hour=0, minute=0) + timedelta(days=1)
            elif t.hour not in self.hours:
                t = t.replace(minute=0) + timedelta(hours=1)
            elif t.minute not in self.minutes:
                t += timedelta(minutes=1)
            else:
                return t
        raise CronError("the expression never fires")


def parse(expr: str) -> Cron:
    parts = (expr or "").split()
    if len(parts) != 5:
        raise CronError(f"a cron expression has five fields, not {len(parts)}: {expr!r}")
    f = [_field(p, lo, hi, n) for p, (lo, hi), n in zip(parts, _BOUNDS, _NAMES)]
    weekdays = frozenset(d % 7 for d in f[4])
    return Cron(f[0], f[1], f[2], f[3], weekdays, parts[2] == "*", parts[4] == "*")
