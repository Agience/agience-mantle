"""The pace of a release job that writes to production: a rate, back-off on a transient error, and
a health probe that slows the job while the service it loads answers slowly.

Every job a release runs against production data (the ledger seed, and each migration in the
release manifest) goes through one `Pace`:

- Rate. `tick(n)` holds the job to `rate` items a second (`MANTLE_JOB_RATE`, or the job's
  `--rate`; 0 is unpaced). A row, an entry or a chunk's entries are the items.
- Back-off. `call(fn)` runs one write and, on a transient error (Origin unreachable, or a 5xx such
  as a 502 under load), waits and tries again: `BACKOFF_S` doubling to `BACKOFF_CAP_S`, at most
  `TRIES` tries. Each one also halves the job's speed. A refusal is not transient and is raised
  at once, as before.
- Probe. Every `PROBE_EVERY_S` the probe times Origin's health route (`ORIGIN_HEALTH`, at
  `ORIGIN_URI`); an answer slower than `MANTLE_JOB_SLOW_MS`, or none, halves the speed, down to
  `MIN_FACTOR` of the rate, and a fast one doubles it back. With no rate set, a slow probe paces the job at `SLOW_RATE`.

A migration paces every write it makes to the store with `writes(db)`: each artifact written or
deleted is one item, and one that fails on a transient error is rolled back by the store (its
reach changes are co-signed at commit) and tried again.

So a 502 slows a job and does not stop it, and the people using the service keep their latency
while it runs. A new job that writes to production takes a `Pace` (`Pace.from_env()`) and calls
`tick` per item and `call` per write, or runs inside `writes(db)`.
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from typing import Callable, Optional

logger = logging.getLogger("mantle.system.pace")

RATE_ENV = "MANTLE_JOB_RATE"
SLOW_ENV = "MANTLE_JOB_SLOW_MS"
#: Items a second while the probe reads slow and no rate was set.
SLOW_RATE = 50.0
SLOW_MS = 1000.0
PROBE_EVERY_S = 10.0
BACKOFF_S = 2.0
BACKOFF_CAP_S = 60.0
TRIES = 8
MIN_FACTOR = 1 / 16


def transient(exc: BaseException) -> bool:
    """Whether exc, or an error it was raised from, is Origin unreachable or answering 5xx: worth a
    wait and another try. A refusal (4xx) is not."""
    from mantle.clients.origin_key_share_client import AuthorityRefused, CustodianUnavailable

    seen = set()
    e: Optional[BaseException] = exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, AuthorityRefused):
            if int(getattr(e, "status", 0) or 0) >= 500:
                return True
        elif isinstance(e, CustodianUnavailable):
            return True
        e = e.__cause__ or e.__context__
    return False


#: The route Origin answers its health check on (`origin/main.py`). A route it does not serve
#: answers 404, which reads as no answer, and every paced job slows to its floor (B-7457).
ORIGIN_HEALTH = "/healthz"


def origin_health(timeout: float = 5.0) -> Optional[float]:
    """Seconds Origin's `ORIGIN_HEALTH` took to answer 200, or None when it did not."""
    import httpx

    from mantle import config

    base = (getattr(config, "ORIGIN_URI", "") or "").strip().rstrip("/")
    if not base:
        return 0.0
    start = time.monotonic()
    try:
        ok = httpx.get(f"{base}{ORIGIN_HEALTH}", timeout=timeout).status_code == 200
    except httpx.HTTPError:
        return None
    return time.monotonic() - start if ok else None


class Pace:
    def __init__(self, rate: float = 0.0, *, probe: Optional[Callable[[], Optional[float]]] = None,
                 slow_s: float = SLOW_MS / 1000, probe_every_s: float = PROBE_EVERY_S,
                 backoff_s: float = BACKOFF_S, backoff_cap_s: float = BACKOFF_CAP_S,
                 tries: int = TRIES, is_transient: Callable[[BaseException], bool] = transient,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 name: str = "job"):
        self.rate, self.probe, self.slow_s = max(float(rate or 0), 0.0), probe, slow_s
        self.probe_every_s, self.backoff_s, self.backoff_cap_s = probe_every_s, backoff_s, backoff_cap_s
        self.tries, self.is_transient, self.sleep, self.clock = max(int(tries), 1), is_transient, sleep, clock
        self.name = name
        self.factor = 1.0
        self.retries = 0
        self.waited_s = 0.0
        self._next = clock()
        self._probed = clock()

    @classmethod
    def from_env(cls, name: str, rate: Optional[float] = None, **kw) -> "Pace":
        """A pace from `MANTLE_JOB_RATE` (or rate) and `MANTLE_JOB_SLOW_MS`, probing Origin."""
        if rate is None:
            rate = float(os.getenv(RATE_ENV) or 0)
        slow = float(os.getenv(SLOW_ENV) or SLOW_MS) / 1000
        kw.setdefault("probe", origin_health)
        return cls(rate, slow_s=slow, name=name, **kw)

    def _wait(self, s: float) -> None:
        if s > 0:
            self.waited_s += s
            self.sleep(s)

    def _slower(self, why: str) -> None:
        was, self.factor = self.factor, max(self.factor / 2, MIN_FACTOR)
        if self.factor != was:
            logger.warning("%s: %s; slowing to %.0f%% of its rate", self.name, why, 100 * self.factor)

    def _check(self) -> None:
        now = self.clock()
        if self.probe is None or now - self._probed < self.probe_every_s:
            return
        self._probed = now
        took = self.probe()
        if took is None or took > self.slow_s:
            self._slower("Origin answers its health check in %s" %
                         ("no time it waited" if took is None else "%.2fs" % took))
        elif self.factor < 1:
            self.factor = min(self.factor * 2, 1.0)

    def _rate(self) -> float:
        if self.rate:
            return self.rate * self.factor
        return SLOW_RATE * self.factor * 2 if self.factor < 1 else 0.0

    def tick(self, n: int = 1) -> None:
        """Before n items: wait until the rate allows them."""
        self._check()
        rate = self._rate()
        if not rate:
            return
        now = self.clock()
        self._wait(self._next - now)
        self._next = max(self._next, now) + n / rate

    def call(self, fn: Callable, *args, **kwargs):
        """fn(*args, **kwargs), again after a back-off on a transient error, at most `tries` times."""
        delay = self.backoff_s
        for attempt in range(1, self.tries + 1):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                if attempt == self.tries or not self.is_transient(exc):
                    raise
                self.retries += 1
                self._slower(f"{exc} (try {attempt} of {self.tries})")
                logger.warning("%s: waiting %.0fs before trying again", self.name, delay)
                self._wait(delay)
                delay = min(delay * 2, self.backoff_cap_s)

    #: The store's writes `writes` paces: each one is a transaction of its own.
    WRITES = ("put_artifact", "delete_artifact")

    @contextmanager
    def writes(self, db):
        """Every artifact write and delete made on db's store inside the block, paced: a tick, and
        a back-off on a transient error."""
        store = getattr(db, "artifacts", None)
        kept = {}
        for name in self.WRITES if store is not None else ():
            fn = getattr(store, name, None)
            if fn is None:
                continue
            kept[name] = store.__dict__.get(name)

            def paced(*a, _fn=fn, **kw):
                self.tick()
                return self.call(_fn, *a, **kw)
            setattr(store, name, paced)
        try:
            yield self
        finally:
            for name, was in kept.items():
                if was is None:
                    delattr(store, name)
                else:
                    setattr(store, name, was)
