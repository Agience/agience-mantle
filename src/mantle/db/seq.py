"""Proper time — the `(_origin, _seq)` allocator — and the write-lock discipline.

    _origin   the authoring observer — immutable across replication
    _seq      that observer's proper time — monotonic, gap-free, local,
              incremented once per authored event

A wall clock cannot serve as a cursor field: it is not injective (two events can
tie), and a fixture or clock skewed into the future can pin a cursor beyond every
real row, silently starving every reader behind it.

Allocating from the store buys two properties a clock cannot give:

  1. **Injective.** One event, one value. `_seq > :cursor` is a correct cursor
     with no group-completion dance.
  2. **Gap-free.** Allocation happens inside the same transaction as the write it
     versions, so a rolled-back write rolls back its seq. That is what makes the
     accounting identity exact — `live_rows + vacated == last_seq` — which is how
     a row lost outside the write path is detected at all.

Two consequences that catch people out, both load-bearing:

  * **Gap-freeness is a property of the union, not of either table.** Vertex seqs
    may legitimately read `{1,3,7}` while edge seqs read `{2,4,5,6}`. Any
    per-table contiguity assertion produces false failures — check `vertex ∪ edge`.
  * **There must be exactly one `SeqAllocator` per `(LatticeConn, origin)`.** Two
    instances over one durable row both cache in-transaction — which is precisely
    what makes allocation gap-free and cheap — so they can each read
    `last_seq = N` and both hand out `N`. `allocator_for()` is therefore the only
    sanctioned way to obtain one: it reuses by default, and a conflicting second
    instance raises rather than silently overwriting the registry.
"""
from __future__ import annotations

import contextvars
import json
import sqlite3
import threading
import time
import weakref
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional, Tuple

from .. import atomic_file as _atomic
from . import reach_journal as _journal
from . import schema as _schema

_BUSY_TIMEOUT_MS = 30_000
_BEGIN_RETRIES = 60
_BEGIN_BACKOFF_S = 0.05

#: How long a write started inside `bounded_write_wait` waits for the store's write lock: None
#: (the default, every background job) waits for as long as it takes.
_WRITE_WAIT: "contextvars.ContextVar[Optional[float]]" = contextvars.ContextVar(
    "mantle_write_wait", default=None)


class StoreBusy(sqlite3.OperationalError):
    """A write that could not take the store's write lock in the time it was allowed: another
    write holds it. Nothing was written, so the write may be sent again after `retry_after_s`."""

    def __init__(self, message: str, retry_after_s: int = 1) -> None:
        super().__init__(message)
        self.retry_after_s = max(1, int(retry_after_s))


@contextmanager
def bounded_write_wait(seconds: Optional[float]):
    """Inside it, a write waits at most `seconds` for the write lock and then raises `StoreBusy`
    (the request path: a busy store answers 503 with `Retry-After` rather than holding the
    caller). None waits without limit."""
    token = _WRITE_WAIT.set(seconds)
    try:
        yield
    finally:
        _WRITE_WAIT.reset(token)


class UncosignedReachChange(RuntimeError):
    """An outermost write block changed reach without being a co-signed store call
    (`cosigned`, `lattice_api.cosigned_write`); it was rolled back and nothing was written. A fault
    in the caller: the block must be run through `cosigned_write`."""


class ReachChangeConflict(_journal.ReachChangeRefused):
    """Something the transaction depended on changed while Origin was asked; the co-signed
    entries were withdrawn and nothing was written. Safe to run the change again."""


def _receipt_seq(c, key: str):
    """The seq of the co-signed change the row ``key`` names carries (`reach_journal.put_receipt`),
    or None."""
    r = _journal.receipt_of_row(c, key)
    return r["seq"] if r is not None else None


class _Reserved(BaseException):
    """Ends the first run of a `cosigned` store call once it has recorded its changes."""


#: How many times a `cosigned` store call is run again when what it depends on changed while
#: Origin was asked.
COSIGN_ATTEMPTS = 5


def cosigned(conn_of):
    """For a store method that may change reach, when it is the outermost write: run it once to
    learn its changes and roll that back (holding the write lock only for the run), have Origin
    co-sign them with no lock held, then run it again under the lock and commit only if it makes
    exactly the changes Origin co-signed. Otherwise those are withdrawn and it is tried again, up
    to `COSIGN_ATTEMPTS`; then `ReachChangeConflict`. A call that changes no reach commits on its
    first run. `conn_of(args)` gives the `LatticeConn`."""
    import functools

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            conn = conn_of(args)
            if conn._depth() > 0 or not _journal.installed() or _journal.is_suspended():
                return fn(*args, **kwargs)
            for attempt in range(COSIGN_ATTEMPTS):
                conn._local.cosign_mode = "reserve"
                try:
                    return fn(*args, **kwargs)            # changed no reach: committed
                except _Reserved:
                    pending = conn._local.cosign_reserved
                    basis = conn._local.cosign_basis
                finally:
                    conn._local.cosign_mode = None
                    conn._local.cosign_reserved = None
                    conn._local.cosign_basis = None
                c = conn.conn()
                if _journal.due(c):                       # retried first, no lock held
                    _journal.retry_due(c)
                    if _journal.required() and _journal.due(c):
                        raise _journal.ReachChangeRefused(
                            "a withdrawal the authority has not taken is outstanding; under "
                            "threshold custody no change to reach is written until it clears")
                done = _journal.cosign(pending, c)        # no lock held
                conn._local.cosign_mode, conn._local.cosign_expect = "expect", done
                conn._local.cosign_basis = basis
                try:
                    return fn(*args, **kwargs)
                except ReachChangeConflict:
                    if attempt == COSIGN_ATTEMPTS - 1:
                        raise
                finally:
                    conn._local.cosign_mode = None
                    conn._local.cosign_expect = None
                    conn._local.cosign_basis = None
        return wrapper
    return deco


def _run_after_commit(fns) -> None:
    import logging
    for fn in fns:
        try:
            fn()
        except Exception:  # noqa: BLE001 — the write landed; what follows it is logged
            logging.getLogger(__name__).warning("an after-commit step failed", exc_info=True)


def _run_before_commit(fns) -> None:
    import logging
    for fn in fns:
        try:
            fn()
        except Exception:  # noqa: BLE001 — the write is the fact; a step riding on it is logged
            logging.getLogger(__name__).warning("a before-commit step failed", exc_info=True)


class HeldConnection:
    """One thread's connection, in a form a weak set can hold (`sqlite3.Connection` cannot be
    weakly referenced). The thread's own `threading.local` keeps it alive, so it goes with the
    thread."""

    __slots__ = ("c", "__weakref__")

    def __init__(self, c):
        self.c = c

    def close(self) -> None:
        c, self.c = self.c, None
        if c is not None:
            c.close()


class LatticeConn:
    """One SQLite database, one connection per thread, one explicit write lock.

    Autocommit (`isolation_level=None`) so transactions are ours to demarcate —
    the stdlib's implicit-BEGIN behaviour would open a DEFERRED transaction that
    upgrades to a write lock mid-statement, which is precisely how you get
    SQLITE_BUSY on a statement that already did half its work."""

    def __init__(self, path: str):
        self.path = path
        self._local = threading.local()
        # Serializes writers within THIS process so they queue on a cheap mutex
        # rather than on SQLITE_BUSY retries. Cross-process writers still
        # contend at the file lock, which `busy_timeout` + the retry loop handle.
        self._wlock = threading.RLock()
        # THE allocator registry, keyed by origin, held ON THE CONNECTION.
        # It lives here rather than in a module-level dict keyed on `id(db)`
        # because `id()` is recycled after garbage collection, so a global
        # registry can hand a new connection the dead one's allocator — a second
        # way to produce duplicate `(_origin, _seq)`. Instance state has the
        # exact lifetime we want and cannot leak.
        self._allocators: "dict[str, SeqAllocator]" = {}
        self._alloc_lock = threading.Lock()
        # Every connection this handle has open, across threads, so `close()` reaches the ones a
        # thread pool's long-lived workers hold and not only the calling thread's. Weak, so a
        # connection whose thread has ended closes with it rather than being kept open here.
        self._opened: "weakref.WeakSet[HeldConnection]" = weakref.WeakSet()
        self._epoch = 0
        self._open_lock = threading.Lock()
        with self.write() as cur:
            _schema.ensure_schema(cur)

    # ── connections ──────────────────────────────────────────────────────────
    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "c", None)
        if c is None or getattr(self._local, "epoch", None) != self._epoch:
            # `check_same_thread=False` only so `close()` can close it from another thread; each
            # connection is still used by the one thread that opened it.
            c = sqlite3.connect(self.path, timeout=_BUSY_TIMEOUT_MS / 1000.0,
                                isolation_level=None, check_same_thread=False)
            c.row_factory = sqlite3.Row
            _schema.apply_pragmas(c)
            c.execute("PRAGMA busy_timeout=%d" % _BUSY_TIMEOUT_MS)
            held = HeldConnection(c)
            with self._open_lock:
                self._opened.add(held)
                self._local.epoch = self._epoch
            self._local.held = held
            self._local.c = c
            self._local.depth = 0
        return c

    def _depth(self) -> int:
        return getattr(self._local, "depth", 0)

    def after_commit(self, fn) -> None:
        """Run `fn` once the write transaction open on this thread commits, or now when none is
        open (review 27, L3). A transaction that rolls back drops it: what `fn` tells another
        party (Origin that a key is active) is told only of a write that landed. `fn` never fails
        the write; an error is logged."""
        if self._depth() > 0 and getattr(self._local, "after_commit", None) is not None:
            self._local.after_commit.append(fn)
            return
        _run_after_commit([fn])

    def before_commit(self, fn) -> None:
        """Run `fn` inside the write transaction open on this thread, just before it commits, or in
        a write of its own when none is open. What `fn` writes commits with the transaction or not
        at all, under the same lock, so of two transactions the one that commits first runs its
        steps first. A run that is rolled back to be co-signed drops nothing: the steps run once,
        in the run that commits. `fn` never fails the write; an error is logged."""
        if self._depth() > 0 and getattr(self._local, "before_commit", None) is not None:
            self._local.before_commit.append(fn)
            return
        with self.write():
            _run_before_commit([fn])

    def _commit(self, c) -> None:
        """Run the steps waiting on this transaction (`before_commit`), then COMMIT."""
        steps, self._local.before_commit = getattr(self._local, "before_commit", None), []
        while steps:                              # a step may add a step of its own
            _run_before_commit(steps)
            steps, self._local.before_commit = self._local.before_commit, []
        c.execute("COMMIT")

    def read(self) -> sqlite3.Cursor:
        """A cursor for read-only work. No transaction is opened."""
        return self.conn().cursor()

    # ── the write lock ───────────────────────────────────────────────────────
    @contextmanager
    def write(self) -> Iterator[sqlite3.Cursor]:
        """`BEGIN IMMEDIATE` … `COMMIT`. Reentrant: a nested `write()` joins the
        outer transaction rather than opening a second one, so a store method may
        freely call another store method without deadlocking itself or —
        far worse — committing half of a caller's atomic unit."""
        c = self.conn()
        if self._depth() > 0:                     # already inside a write txn
            self._local.depth += 1
            try:
                yield c.cursor()
            finally:
                self._local.depth -= 1
            return

        # Changes to reach this transaction makes are recorded as it makes them
        # (`reach_journal`). With an authority installed, an outermost transaction that changes
        # reach must be a co-signed store call (`cosigned`, or `lattice_api.cosigned_write` for a
        # caller's own block): its first run hands back what it would change and rolls back, Origin
        # is asked with no lock held, and its second run commits only if it makes exactly what
        # Origin co-signed. Any other outermost block that changes reach is refused with
        # `UncosignedReachChange` and writes nothing: it cannot be run again, so a change landing
        # while Origin was asked could never be told apart from one it depends on.
        allocs = self.allocators()
        wait = _WRITE_WAIT.get()
        if not self._wlock.acquire(timeout=-1 if wait is None else max(0.0, wait)):
            raise StoreBusy("the store is busy with another write; nothing was written. "
                            "Send it again shortly.", retry_after_s=min(30, max(1, (wait or 0) / 2)))
        committed = False
        self._local.after_commit = []
        self._local.before_commit = []
        _journal.begin()
        # A file a store call writes is published at once and fsync'd once the lock is released,
        # so a disk slow to flush holds up no other writer (`atomic_file`).
        syncs = _atomic.defer_syncs()
        try:
            self._begin_immediate(c)
            self._local.depth = 1
            # Every allocator on this connection is driven together, not just one.
            # Driving a single allocator's lifecycle would leave any other store's
            # allocator un-begun and un-flushed, so its cache would persist across
            # transactions while its counter never reaches disk.
            for a in allocs:
                a.begin()
            journaled = _journal.installed()
            try:
                cur = c.cursor()
                yield cur
                for a in allocs:
                    a.flush(cur)
                pending = _journal.take_pending() if journaled else []
                mode = getattr(self._local, "cosign_mode", None)
                self._local.cosign_mode = None            # one transaction's worth
                if mode == "expect":
                    # The second run of a `cosigned` store call: written only if it makes exactly
                    # the changes Origin co-signed for the first.
                    expected = self._local.cosign_expect
                    self._local.cosign_withdraw = expected    # withdrawn if not committed
                    basis = getattr(self._local, "cosign_basis", None) or {}
                    if [(e, k) for e, _r, k in expected] != pending or any(
                            _receipt_seq(c, k) != seq_ for k, seq_ in basis.items()):
                        raise ReachChangeConflict(
                            "what this change depends on changed while Origin was asked")
                    _journal.write_receipts(cur, expected)
                    self._commit(c)
                    committed = True
                    self._local.to_confirm = expected
                    self._local.cosign_withdraw = None
                    return
                if not pending:
                    _journal.flush(cur)
                    self._commit(c)
                    committed = True
                    return
                if mode == "reserve":
                    # The first run of a `cosigned` store call: hand back what it would change.
                    self._local.cosign_reserved = pending
                    # What the change is made against: the co-signed change each row had then.
                    self._local.cosign_basis = {k: _receipt_seq(c, k) for _e, k in pending}
                    raise _Reserved()
                raise UncosignedReachChange(
                    "this write block changes reach (%s) but is not a co-signed store call; "
                    "nothing was written. Run it through `lattice_api.cosigned_write` so Origin is "
                    "asked with no lock held and the block runs again when what it depends on "
                    "changed meanwhile" % ", ".join(sorted({k for _e, k in pending})))
            except BaseException:
                try:
                    c.execute("ROLLBACK")
                except Exception:
                    pass
                for a in allocs:                  # a rolled-back write consumes no proper time
                    a.discard()
                _journal.abort(c)
                withdraw = getattr(self._local, "cosign_withdraw", None)
                if withdraw:
                    self._local.cosign_withdraw = None
                    _journal.compensate([(e, r) for e, r, _k in withdraw], c)
                raise
        finally:
            self._local.before_commit = None
            _journal.end()
            self._local.depth = 0
            for a in allocs:
                a.end()
            self._wlock.release()
            if syncs:
                _atomic.sync_deferred()
            # Committed: tell the authority, with no lock held, so the entries can no longer be
            # withdrawn. One it does not hear is recorded and told again (`confirm`).
            confirmed = getattr(self._local, "to_confirm", None)
            if confirmed:
                self._local.to_confirm = None
                _journal.confirm(confirmed, c)
            after, self._local.after_commit = getattr(self._local, "after_commit", None), None
            if committed and after:
                _run_after_commit(after)

    def allocators(self) -> "list[SeqAllocator]":
        with self._alloc_lock:
            return list(self._allocators.values())

    @staticmethod
    def _begin_immediate(c: sqlite3.Connection) -> None:
        """Take the write lock up front. Retried explicitly because a `timeout=`
        alone does not cover the BEGIN itself on every platform/build."""
        last: Optional[Exception] = None
        for attempt in range(_BEGIN_RETRIES):
            try:
                c.execute("BEGIN IMMEDIATE")
                return
            except sqlite3.OperationalError as e:
                if "locked" not in str(e) and "busy" not in str(e):
                    raise
                last = e
                time.sleep(_BEGIN_BACKOFF_S * min(8, attempt + 1))
        raise StoreBusy(
            "could not acquire the lattice write lock after %d attempts (another process is "
            "writing): %s" % (_BEGIN_RETRIES, last), retry_after_s=5)

    def close(self) -> None:
        """Closes every connection this handle has open, in every thread. A thread that uses the
        handle afterwards opens a fresh connection."""
        with self._open_lock:
            opened = list(self._opened)
            self._opened = weakref.WeakSet()
            self._epoch += 1
        for held in opened:
            held.close()
        self._local.c = None
        self._local.held = None


# ── proper-time allocation ───────────────────────────────────────────────────

class SeqAllocator:
    """Allocates `_seq` for one origin, inside a `LatticeConn.write()` block.

    The in-transaction cache is what makes this gap-free and cheap: the counter
    row is read once per transaction and written back once at commit, while
    individual allocations are pure Python increments. A rollback discards the
    cache, so the next transaction re-reads the durable value and reissues the
    seqs the rolled-back one had taken. No gap."""

    def __init__(self, db: LatticeConn, origin: str):
        self.db = db
        self.origin = origin
        self._local = threading.local()

    # -- transaction lifecycle (driven by LatticeConn.write) ------------------
    def begin(self) -> None:
        self._local.cache = None
        self._local.dirty = False

    def discard(self) -> None:
        self._local.cache = None
        self._local.dirty = False

    def end(self) -> None:
        self._local.cache = None
        self._local.dirty = False

    def flush(self, cur: sqlite3.Cursor) -> None:
        if not getattr(self._local, "dirty", False):
            return
        # MAX, never a bare assignment. For a single correct allocator the cache is
        # always >= the durable value, so MAX is a no-op — but it makes the
        # high-water mark structurally incapable of moving backwards, which is the
        # property the whole scheme rests on. A plain `= excluded.last_seq` would
        # let any future bug that lowers a cache silently re-issue live seqs.
        cur.execute(
            "INSERT INTO seq_counter(origin, last_seq, is_local) VALUES(?,?,1) "
            "ON CONFLICT(origin) DO UPDATE SET "
            "last_seq = MAX(last_seq, excluded.last_seq), is_local = 1",
            (self.origin, int(self._local.cache)))
        self._local.dirty = False

    # -- allocation ----------------------------------------------------------
    def allocate(self, cur: sqlite3.Cursor) -> int:
        """The next `_seq` for the local origin. Must be called inside `write()`.

        Monotonic and gap-free: values are handed out 1, 2, 3, … with no holes
        and no repeats, for the lifetime of the store, across threads and
        processes."""
        if getattr(self._local, "cache", None) is None:
            self._local.cache = self._load(cur)
        self._local.cache += 1
        self._local.dirty = True
        return int(self._local.cache)

    def mark(self) -> Any:
        """Snapshot the in-transaction cache so a savepoint rollback can restore
        it. Without this, a per-document savepoint that rolls back a failed write
        leaves the Python counter advanced while the durable row did not change —
        which is a gap, and a gap breaks `local_max() - cursor` as an exact
        backlog. `put_many` uses this on every doc."""
        return getattr(self._local, "cache", None)

    def restore(self, snapshot: Any) -> None:
        self._local.cache = snapshot

    def _load(self, cur: sqlite3.Cursor) -> int:
        row = cur.execute("SELECT last_seq FROM seq_counter WHERE origin = ?",
                          (self.origin,)).fetchone()
        if row is not None:
            return int(row[0])
        return self._recover(cur)

    def _recover(self, cur: sqlite3.Cursor) -> int:
        """Bootstrap the counter for an origin that has rows but no counter row —
        a store file restored from backup, or one written before this table
        existed. `MAX(_seq)` over `ix_v_origin` is an index-only seek to the end
        of one origin's range: it is O(log n) and touches one row. It is not a
        `count(*)` and must never be replaced by one.

        Scans BOTH tables and takes the max, because one counter is shared across
        `vertex` and `edge` (RESOLVED-5) — recovering from `vertex` alone would
        re-issue every seq an edge already holds.
        `check_tail()` exists to detect the discrepancy when both survive."""
        best = 0
        for table in ("vertex", "edge"):
            r = cur.execute(
                "SELECT _seq FROM %s WHERE _origin = ? ORDER BY _origin DESC, _seq DESC LIMIT 1"
                % table, (self.origin,)).fetchone()
            if r is not None and isinstance(r[0], int):
                best = max(best, int(r[0]))
        return best

    # -- read-side -----------------------------------------------------------
    def local_max(self) -> int:
        """Highest `_seq` this observer has ALLOCATED. Gap-free, so
        `local_max() - cursor` is the exact publish backlog — O(1)."""
        r = self.db.read().execute(
            "SELECT last_seq FROM seq_counter WHERE origin = ?", (self.origin,)).fetchone()
        return int(r[0]) if r else 0


def observe_seq(cur: sqlite3.Cursor, origin: str, seq: Any) -> None:
    """Record a FOREIGN origin's seq as a high-water mark.
    an allocator and hand out a seq some peer already used."""
    if not isinstance(seq, int):
        return
    cur.execute(
        "INSERT INTO seq_counter(origin, last_seq, is_local) VALUES(?,?,0) "
        "ON CONFLICT(origin) DO UPDATE SET last_seq = MAX(last_seq, excluded.last_seq)",
        (origin, int(seq)))


def high_water(db: LatticeConn, origin: str) -> int:
    """Highest `_seq` SEEN for `origin`, local or foreign. May have holes below
    it for foreign origins — see `observe_seq`.

    This is the PERSISTED per-origin high-water mark. It is written on every
    commit and is monotonically non-decreasing by construction (`flush` uses MAX),
    which is what lets `check_tail` see losses that the data alone cannot show."""
    r = db.read().execute("SELECT last_seq FROM seq_counter WHERE origin = ?",
                          (origin,)).fetchone()
    return int(r[0]) if r else 0


def write_mark(db: LatticeConn) -> Tuple[Tuple[str, int], ...]:
    """Every origin's `last_seq`, sorted — the store's whole-of-store write mark.

    `high_water` answers for one origin, which is the wrong question for a reader
    holding a derived cache and asking "has anything under me changed since I last
    looked?". This answers exactly that question, and it answers it from bookkeeping
    the writer already has to maintain in order to write at all:

      · **`seq_counter.last_seq`, per origin** — every INSERT and every UPDATE allocates
        a fresh `_seq`, over `vertex` and `edge`, because contract §4 RESOLVED-5 gives
        one counter per observer spanning both tables. A replicated row `observe_seq`s
        its foreign origin, so a change arriving from a peer moves this too, and `flush`
        uses MAX, so it is monotonically non-decreasing and cannot be walked backwards.
      · **the `vertex` and `edge` row totals** —

    Those two counters are the same incremental counters the store already maintains in
    the write transaction (`_recount`), never a `count(*)`.

    The reading a cache actually wants is the negative one. Unchanged mark means nothing
    in this store was written, so every derivation built from it is still the derivation of
    what is in it — one indexed read over a table with one row per observer, and it is the
    only read a warm cache needs to make. A mark that has moved says only that *something*
    changed — attributing it to a particular artifact is `version_of`'s job, not this one's."""
    # One round trip, not three: this is polled on every public entry into `ember.ontology.
    # wn_store`, and a warm cache can only afford to take the gate every time if the union
    # costs one round trip rather than several separate `execute()`s.
    # `'#' ||` namespaces the counters so a counter name can never collide with an origin.
    rows = db.read().execute(
        "SELECT origin AS k, last_seq AS v FROM seq_counter "
        "UNION ALL "
        "SELECT '#' || name, n FROM counter WHERE name IN (?, ?)",
        (_schema.c_vertex_total(), _schema.c_edge_total())).fetchall()
    return tuple(sorted((str(r[0]), int(r[1])) for r in rows))


def max_observed(db: LatticeConn, origin: str) -> int:
    """Highest `_seq` actually present in `vertex ∪ edge ∪ tombstone` for `origin`. Three
    index-only seeks; never a scan, never a `count(*)`."""
    best = 0
    cur = db.read()
    for table in ("vertex", "edge", "tombstone"):
        r = cur.execute(
            "SELECT _seq FROM %s WHERE _origin = ? ORDER BY _origin DESC, _seq DESC LIMIT 1"
            % table, (origin,)).fetchone()
        if r is not None and isinstance(r[0], int):
            best = max(best, int(r[0]))
    return best


def check_tail(db: LatticeConn, origin: str, *, scan: bool = False) -> Dict[str, Any]:
    """Endpoint health for one origin's proper time. A verdict, not a boolean.

    Returns `{"origin", "last_seq", "max_observed", "vacated", "live_rows",
    "local_only", "rows_lost", "verdict", "method"}` where `verdict` is one of:

        "intact"        fully accounted: no rows lost anywhere. (scan only)
        "tail_intact"   the endpoint is consistent. Does not rule out interior
                        loss — see below. (cheap, insert-only stores only)
        "loss_detected" `rows_lost` rows are gone outside the write path.
        "undecidable"   this call cannot answer. Not a pass — report skip.

    The verdict is derived from accounting, never from subtraction: a removal
    that went through the store increments `vacated`; one that did not, does
    not. That difference is the entire signal, which is why this function has
    no cheap universal mode:

      * `vacated == 0` (insert-only — the post-migration case this was written for)
        the endpoint is exact: every allocated seq must still have a row, so
        `last_seq - max_observed` is a true count of lost tail rows. Two index
        seeks. Verdict `tail_intact` deliberately does not claim `intact`, because
        an interior row could still be missing.
      * `scan=True` — defer to `seq_accounting`, which counts rows and is
        vacancy-correct. This detects loss anywhere, tail or interior, and is the
        authoritative answer.
      * otherwise — `undecidable`. Call with `scan=True`.

    A foreign origin is always `undecidable`: its seqs are observed, not allocated,
    so a gap below the high-water is replication lag, not loss."""
    acc = seq_accounting(db, origin, scan=scan)
    obs = max_observed(db, origin)
    base = {"origin": origin, "last_seq": acc["last_seq"], "max_observed": obs,
            "vacated": acc["vacated"], "live_rows": acc["live_rows"],
            "local_only": acc["local_only"]}

    if not acc["local_only"]:
        return dict(base, rows_lost=None, verdict="undecidable", method="none",
                    reason="foreign origin: seqs are observed, not allocated, so a "
                           "gap below the high-water is replication lag, not loss")
    if scan:
        lost = max(0, acc["unaccounted"])
        return dict(base, rows_lost=lost, method="accounting_scan",
                    verdict="loss_detected" if lost else "intact")
    if acc["vacated"] == 0:
        lost = max(0, acc["last_seq"] - obs)
        return dict(base, rows_lost=lost, method="endpoint_insert_only",
                    verdict="loss_detected" if lost else "tail_intact")
    return dict(base, rows_lost=None, verdict="undecidable", method="none",
                reason="vacated=%d: a vacated endpoint is indistinguishable from a "
                       "lost one without a per-seq vacancy record. Call with "
                       "scan=True for the authoritative answer." % acc["vacated"])


def allocator_for(db: LatticeConn, origin: str, *,
                  override: Optional[SeqAllocator] = None) -> SeqAllocator:
    """The only sanctioned way to obtain a `SeqAllocator`. Reuses by default.

    There must be exactly one allocator per `(LatticeConn, origin)`, because
    `(_origin, _seq)` is required to be a globally unique version identity and one
    counter per observer is shared across `vertex` and `edge` (contract §4
    RESOLVED-5). Two allocator instances over one durable `seq_counter` row both
    cache in-transaction, so each can read `last_seq = N` and both hand out `N`,
    producing duplicate `(_origin, _seq)` pairs.

    The safe path is the default: constructing the two stores the obvious way
    shares one allocator automatically:

        db    = LatticeConn(path)
        arts  = LatticeArtifactStore(db, origin="71")
        graph = LatticeGraphStore(db, origin="71")     # reuses arts' allocator

    `override` exists for unusual cases (a caller that built its own allocator).
    Passing an allocator that conflicts with one already registered raises,
    rather than silently overwriting the registry."""
    if override is not None and override.origin != origin:
        raise ValueError(
            "allocator_for: override allocator is for origin %r, not %r. An "
            "allocator is bound to one observer's proper time and cannot be "
            "reused across origins." % (override.origin, origin))
    with db._alloc_lock:
        existing = db._allocators.get(origin)
        if override is not None:
            if existing is not None and existing is not override:
                raise ValueError(
                    "allocator_for: a DIFFERENT SeqAllocator is already registered "
                    "for origin %r on this connection. Two allocators over one "
                    "seq_counter row both cache in-transaction and will hand out "
                    "the same _seq, producing duplicate (_origin, _seq) — which "
                    "breaks the uniqueness of the version identity the mesh relies "
                    "on. Pass the existing allocator, or omit `allocator=` and let "
                    "it be reused." % (origin,))
            db._allocators[origin] = override
            return override
        if existing is None:
            existing = SeqAllocator(db, origin)
            db._allocators[origin] = existing
        return existing


def register_allocator(db: LatticeConn, alloc: SeqAllocator) -> SeqAllocator:
    """Back-compat shim for `allocator_for(db, alloc.origin, override=alloc)`.
    Raises on a conflicting registration rather than overwriting."""
    return allocator_for(db, alloc.origin, override=alloc)


# ── incremental counters — the only way this store answers "how many" ────────

def bump(cur: sqlite3.Cursor, name: str, delta: int) -> None:
    """Adjust a counter inside the caller's write transaction.

    Never call `count(*)` to "fix up" a counter. On the live corpus EXPLAIN shows
    `count(*)` loading 6M records to produce one integer — it is a query defect,
    not a heap shortage, and at that scale it can OOM the process serving the
    request. If a counter is wrong, the write path that failed to maintain it is
    the bug."""
    if not delta:
        return
    cur.execute(
        "INSERT INTO counter(name, n) VALUES(?,?) "
        "ON CONFLICT(name) DO UPDATE SET n = n + excluded.n", (name, int(delta)))


#: Steps of the reach generation kept in `reach_change`. A cone held further back walks again.
REACH_LOG_KEEP = 4096


def reach_moved(cur: sqlite3.Cursor, kind: str, src: Optional[str] = None,
                dst: Optional[str] = None, *, mask: Any = None, origin: bool = False) -> None:
    """Move the reach generation one step and log what moved it, in the caller's write
    transaction (`schema.reach_change` names the kinds). Rows older than `REACH_LOG_KEEP`
    steps are dropped as the log passes each multiple of 256."""
    bump(cur, _schema.c_reach_gen(), 1)
    gen = int(cur.execute("SELECT n FROM counter WHERE name = ?",
                          (_schema.c_reach_gen(),)).fetchone()[0])
    cur.execute("INSERT OR REPLACE INTO reach_change(gen, kind, src, dst, mask, origin) "
                "VALUES(?,?,?,?,?,?)",
                (gen, kind, src, dst, mask if mask is None or isinstance(mask, str) else json.dumps(mask),
                 1 if origin else 0))
    if gen % 256 == 0:
        cur.execute("DELETE FROM reach_change WHERE gen <= ?", (gen - REACH_LOG_KEEP,))
    # The writing request's held grants, seeds and verdicts no longer describe the store.
    from mantle.search.mantle import request_scope
    request_scope.reach_moved()


#: The named event the writes in this context are made for, stamped on each row they write.
_CAUSE: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar("write_cause",
                                                                         default=None)


@contextmanager
def caused(name: str) -> Iterator[None]:
    """Write the rows inside this block for the named event `name` (`workspace.binding.set`,
    `access.changed`, ...): each vertex, edge and tombstone row they write records it in its
    `cause`, so the change feed, which reads rows, names the event as the write did."""
    token = _CAUSE.set(name)
    try:
        yield
    finally:
        _CAUSE.reset(token)


def cause() -> Optional[str]:
    """The named event the current write is made for, or None for a plain write."""
    return _CAUSE.get()


def tombstone(cur: sqlite3.Cursor, alloc: "SeqAllocator", kind: str, row_id: str, *,
              root_id: Optional[str] = None, container: Optional[str] = None,
              src: Optional[str] = None, dst: Optional[str] = None,
              label: Optional[str] = None, is_origin: bool = False,
              parent: Optional[Tuple[Any, Any]] = None,
              at: Optional[Tuple[str, int]] = None) -> int:
    """Leave the tombstone of an accounted delete, in the deleting transaction: the row's identity
    at a fresh seq from `alloc`, as an update takes one, with no content (`schema.TOMBSTONE_DDL`),
    and ``parent``, the ``(_origin, _seq)`` of the version it deleted. `is_origin` marks a creation
    edge's. ``at`` is a peer's tombstone applied here: it keeps the deleting node's
    ``(_origin, _seq)`` rather than taking a seq of this node's. The tombstone it replaces, from an
    earlier delete of the same id, vacates its seq. Answers the tombstone's seq."""
    prev = cur.execute("SELECT _origin FROM tombstone WHERE kind = ? AND id = ?",
                       (kind, row_id)).fetchone()
    if prev is not None:
        vacate(cur, prev[0])
    if at is None:
        origin, seq = alloc.origin, alloc.allocate(cur)
    else:
        origin, seq = str(at[0]), int(at[1])
        observe_seq(cur, origin, seq)
    p_origin, p_seq = parent if parent is not None else (None, None)
    cur.execute(
        "INSERT INTO tombstone(kind, id, root_id, container, src, dst, label, _origin, _seq,"
        " deleted_at, cause, is_origin, parent_origin, parent_seq)"
        " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(kind, id) DO"
        " UPDATE SET root_id=excluded.root_id, container=excluded.container, src=excluded.src,"
        " dst=excluded.dst, label=excluded.label, _origin=excluded._origin, _seq=excluded._seq,"
        " deleted_at=excluded.deleted_at, cause=excluded.cause, is_origin=excluded.is_origin,"
        " parent_origin=excluded.parent_origin, parent_seq=excluded.parent_seq",
        (kind, row_id, root_id, container, src, dst, label, origin, seq, time.time(),
         cause(), 1 if is_origin else 0, p_origin, p_seq))
    bump(cur, _schema.c_rows(origin), 1)
    return seq


def vacate(cur: sqlite3.Cursor, origin: Any, *, rows_delta: int = -1) -> None:
    """Record that one seq belonging to `origin` has been vacated.

    Called in the writing transaction whenever an existing row's `_seq` is
    superseded (an update allocates a fresh seq and abandons the old one) or
    removed (a delete). Both are accounted removals; a row that disappears any
    other way is not counted here, which is exactly what makes the imbalance
    visible."""
    if not isinstance(origin, str) or not origin:
        return
    bump(cur, _schema.c_rows(origin), rows_delta)
    bump(cur, _schema.c_vacated(origin), 1)


def compact_tombstones(db: LatticeConn, acked: Optional[Dict[str, int]]) -> int:
    """Remove the tombstones every reader of this store has acknowledged, each vacating its seq, so
    `live_rows + vacated == last_seq` still balances. ``acked`` is the reader floor, per origin:
    the seq every reader has taken, an origin it does not name at 0, so a tombstone at
    ``(_origin, _seq)`` goes once ``acked[_origin] >= _seq``; ``None`` is no reader at all, and
    every tombstone goes. A creation edge's tombstone (`is_origin`) is kept whatever the floor: the
    reach digest reads it as a member deleted at Origin (`authority_ledger._gone_nodes`). Answers
    how many went."""
    gone = 0
    with db.write() as cur:
        rows = cur.execute(
            "SELECT kind, id, _origin, _seq FROM tombstone WHERE is_origin = 0").fetchall()
        for kind, row_id, origin, seq in rows:
            if acked is not None and int(acked.get(str(origin), 0)) < int(seq):
                continue
            cur.execute("DELETE FROM tombstone WHERE kind = ? AND id = ?", (kind, row_id))
            vacate(cur, origin)
            gone += 1
    return gone


def seq_accounting(db: LatticeConn, origin: str, *, scan: bool = False) -> Dict[str, Any]:
    """The allocation-accounting invariant. Read this instead of doing the
    arithmetic — the terms are easy to get subtly wrong.

        live_rows + vacated == last_seq        (per origin, over vertex ∪ edge)

    This is what "the allocator never skips" actually means. Row contiguity is
    not the invariant, and asserting it produces false failures: an update
    allocates a fresh `_seq` and vacates the old one, so
    `put(a)->1, put(b)->2, put(a')->3` leaves rows at seqs `{2, 3}` — perfectly
    correct, and not contiguous from 1.

    Returns::

        {"origin", "last_seq", "live_rows", "vacated", "accounted",
         "unaccounted", "balanced", "insert_only", "source"}

    `unaccounted = last_seq - (live_rows + vacated)`. Non-zero means rows went
    missing outside the write path — a bad migration, a truncated file — because
    every accounted removal increments `vacated`. `balanced` is the assertion.

    `insert_only` is `vacated == 0`. In that case the store has never taken an
    update or delete, and strict row contiguity `1..last_seq` is exactly valid —
    it is a strictly stronger assertion and worth making in that specific case
    (the post-migration check).

    `scan=False` (default) reads the incremental counter: O(1), safe on every
    health tick. `scan=True` recomputes `live_rows` from the rows themselves,
    which is the mode that can actually see a row lost outside the write path —
    the counter cannot, since it was decremented only by accounted removals.
    node-repair should use `scan=True`; anything on a request path must not.

        local_only=True    `balanced` is the equality. `unaccounted > 0` means rows
                           are lost. `unaccounted_means == "lost"`.
        local_only=False   a peer's seqs are observed, not allocated: `last_seq` is
                           a high-water mark learned from whatever arrived while
                           the rows behind it are still in flight. `balanced` is
                           the inequality, and `unaccounted` is replication lag —
                           `unaccounted_means == "not_yet_received"`.

    A sweep that asserted the equality across every origin would flag every healthy
    peer on every pass; that is the same false-failure class as asserting row
    contiguity, one level up. Assert `balanced`, and read `unaccounted` through
    `unaccounted_means`."""
    hw = high_water(db, origin)
    vac = counter_of(db, _schema.c_vacated(origin))
    if scan:
        # COUNT over a UNION of two indexed ranges. This is not the banned
        # `count(*)`: the ban exists because `count(*)` dereferences every record
        # (EXPLAIN shows 6M records loaded for one integer). `_seq` is the second
        # column of `ix_v_origin`/`ix_e_origin`, so this is served entirely from
        # the index for one origin's range and touches no record at all. UNION
        # (not UNION ALL) dedupes across the two tables, so a seq duplicated
        # between vertex and edge is caught rather than double-counted.
        r = db.read().execute(
            "SELECT COUNT(_seq) FROM ("
            "  SELECT _seq FROM vertex WHERE _origin = ?"
            "  UNION"
            "  SELECT _seq FROM edge   WHERE _origin = ?"
            "  UNION"
            "  SELECT _seq FROM tombstone WHERE _origin = ?)", (origin, origin, origin)).fetchone()
        live = int(r[0]) if r else 0
        source = "scan"
    else:
        live = counter_of(db, _schema.c_rows(origin))
        source = "counter"
    accounted = live + vac
    unaccounted = hw - accounted
    local = _is_local(db, origin)
    return {"origin": origin, "last_seq": hw, "live_rows": live, "vacated": vac,
            "accounted": accounted, "unaccounted": unaccounted,
            "balanced": (unaccounted == 0) if local else (unaccounted >= 0),
            "unaccounted_means": "lost" if local else "not_yet_received",
            "insert_only": vac == 0, "local_only": local, "source": source}


def _is_local(db: LatticeConn, origin: str) -> bool:
    r = db.read().execute("SELECT is_local FROM seq_counter WHERE origin = ?",
                          (origin,)).fetchone()
    return bool(r[0]) if r else False


def counter_of(db: LatticeConn, name: str) -> int:
    r = db.read().execute("SELECT n FROM counter WHERE name = ?", (name,)).fetchone()
    return int(r[0]) if r else 0


# ── incremental merkle leaves ────────────────────────────────────────────────

def recorded_leaves(cur: sqlite3.Cursor, current: int) -> int:
    """The store's operating leaf count, read from `meta merkle.leaves` in the caller's transaction,
    or `current` when none is recorded. Every process sharing a file stamps `_leaf` and XORs
    `leaf_digest` at this one modulus: a reshard in one process (the mesh daemon) is seen by the
    next write in another (the API), which would otherwise go on writing at the count it opened with
    and land its rows in leaves the tree no longer reads."""
    row = cur.execute("SELECT v FROM meta WHERE k = 'merkle.leaves'").fetchone()
    return int(row[0]) if row and row[0] is not None else int(current)


#: The leaf of a row that never leaves this node (B-9120): a row of a collection this node keeps local, and an edge
#: that touches one. `xor_leaf` adds nothing for it, so it is in no digest, and no leaf lists it, so it is in no leaf
#: object and no resolve answer. Which collections are local is this box's own record (`LOCAL_KEY` in `meta`), never
#: replicated: a node keeps local what it holds for itself, as home keeps Ember's curriculum.
LOCAL_LEAF = -1
LOCAL_KEY = "local.collections"


def local_collections(cur: sqlite3.Cursor) -> frozenset:
    """The ids of the collections this node keeps local: one key read."""
    row = cur.execute("SELECT v FROM meta WHERE k = ?", (LOCAL_KEY,)).fetchone()
    try:
        return frozenset(json.loads(row[0])) if row and row[0] else frozenset()
    except (TypeError, ValueError):
        return frozenset()


def is_local(cur: sqlite3.Cursor, doc: dict) -> bool:
    """Whether a row stays on this node: its collection (`collection_id`, or one of `collections`) is kept local."""
    return is_local_in(local_collections(cur), doc)


def is_local_in(local, doc: dict) -> bool:
    """Whether doc's collection (`collection_id`, or one of `collections`) is in the set local."""
    if not local:
        return False
    named = [doc.get("collection_id")] + list(doc.get("collections") or [])
    return any(str(c) in local for c in named if c)


def xor_leaf(cur: sqlite3.Cursor, leaf: int, value: int) -> None:
    """XOR `value` into leaf `leaf`. XOR is its own inverse, so a row UPDATE is
    `xor_leaf(old_hash)` then `xor_leaf(new_hash)` and a DELETE is just
    `xor_leaf(old_hash)` — which is exactly why XOR-of-row-hashes was chosen over
    a sorted hash. Digests are stored as 8 RAW BYTES, never as INTEGER: row
    hashes are unsigned 64-bit and SQLite INTEGER is signed, so an integer column
    wraps half the key space negative and breaks the XOR round-trip. A local row's
    leaf (`LOCAL_LEAF`) is in no tree."""
    if not value or leaf == LOCAL_LEAF:
        return
    r = cur.execute("SELECT digest FROM leaf_digest WHERE leaf = ?", (leaf,)).fetchone()
    old = int.from_bytes(r[0], "big") if r else 0
    new = old ^ (value & 0xFFFFFFFFFFFFFFFF)
    cur.execute(
        "INSERT INTO leaf_digest(leaf, digest) VALUES(?,?) "
        "ON CONFLICT(leaf) DO UPDATE SET digest = excluded.digest",
        (int(leaf), new.to_bytes(8, "big")))
