"""The open-descriptor check: the suite fails when a test process comes to hold more descriptors
than it held after its first test, by more than `LIMIT`.

A test that opens a store, an event log or a socket and never closes it leaves the descriptor open
for the rest of the process. One such test is invisible; a few hundred of them run a process into
its descriptor limit (1024 by default), and the tests that happen to run last fail with "Too many
open files" though nothing is wrong with them. This check names the leak where it starts instead.

The count is read from `/proc/self/fd`, so the check runs where that exists (Linux, where the suite
gates) and stands down elsewhere. The baseline is taken after the first test, so a process-wide
cache that opens once (a pool, a lazily opened log) is counted in the baseline, not as growth.
"""
import gc
import os
from collections import Counter

#: Growth past the baseline that a test process may end with. A process opens a few descriptors
#: of its own over a run (an import that opens a file it keeps, a second pool); a leak in a fixture
#: that many tests use grows by hundreds.
LIMIT = 32

_FD_DIR = "/proc/self/fd"

#: (growth, nodeid) for each test that ended with more descriptors open than it started with.
GROWTH: list = []
_baseline = None
_reported = False


def available() -> bool:
    return os.path.isdir(_FD_DIR)


def count():
    """The open descriptor count, or None when the process has none left to list them with."""
    try:
        return len(os.listdir(_FD_DIR))
    except OSError:
        return None


def kinds() -> Counter:
    """What the open descriptors point at: a file's directory, or the kind of a socket, pipe or
    anonymous inode, so a report says what is leaking and not only how much."""
    out = Counter()
    try:
        fds = os.listdir(_FD_DIR)
    except OSError:
        return out
    for fd in fds:
        try:
            target = os.readlink(os.path.join(_FD_DIR, fd))
        except OSError:
            continue
        if target.startswith("/"):
            target = os.path.dirname(target) or target
        else:
            target = target.split(":")[0]
        out[target] += 1
    return out


def record(nodeid: str, before, after) -> None:
    global _baseline
    if before is None or after is None:
        return
    if _baseline is None:
        _baseline = after
    if after > before:
        GROWTH.append((after - before, nodeid))


def verdict(stores=()):
    """None while the process holds within `LIMIT` of its baseline; the report that fails it the
    first time it holds more. Once per process: the tests after it are not failed for the same leak.
    `stores` are the live store handles, listed in the report with the connections each holds."""
    global _reported
    if _baseline is None or _reported:
        return None
    now = count()
    if now is not None and now - _baseline <= LIMIT:
        return None
    before_gc = now
    gc.collect()
    now = count()
    if now is not None and now - _baseline <= LIMIT:
        return None
    _reported = True
    held = Counter()
    for s in list(stores):
        held[str(getattr(s, "path", "?"))] += len(getattr(s, "_opened", ()))
    by_file = Counter()
    for d, nodeid in GROWTH:
        by_file[nodeid.split("::")[0]] += d
    if now is None:
        head = ("this test process ran out of descriptors (%d after the first test; the limit is "
                "%d past that). A test opened something and did not close it." % (_baseline, LIMIT))
    else:
        head = ("open descriptors grew by %d across this test process (%d after the first test, "
                "%d now; the limit is %d). A test opened something and did not close it." % (
                    now - _baseline, _baseline, now, LIMIT))
    lines = [head, "", "tests that ended with more open than they started with, most first:"]
    lines += ["  %+4d  %s" % (d, n) for d, n in sorted(GROWTH, key=lambda r: -r[0])[:30]]
    lines += ["", "by test file:"]
    lines += ["  %+5d  %s" % (d, f) for f, d in by_file.most_common(20)]
    lines += ["", "what is open now:"]
    lines += ["  %5d  %s" % (n, k) for k, n in kinds().most_common(15)]
    lines += ["", "%s before a garbage collection; live store handles and the connections each holds:"
              % before_gc]
    lines += ["  %5d  %s" % (n, p) for p, n in sorted(held.items(), key=lambda r: -r[1])[:20]]
    return "\n".join(lines)
