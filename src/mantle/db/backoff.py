"""Work that failed, held back from being tried again at once.

A background loop or a read that meets a thing it cannot do yet (a withdrawal Origin will not
co-sign, a body whose key is not on this node) would otherwise try it, fail and log it on every
pass. `Backoff` remembers each failed thing: it is tried again after a wait that doubles from
`first` to `most` seconds, and its failure is said once each time its reason changes.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Hashable, Optional


class Backoff:
    """Failed things, by key: when each may be tried again, and why it failed last."""

    def __init__(self, first: float = 30.0, most: float = 3600.0, size: int = 10_000) -> None:
        self.first, self.most, self.size = first, most, size
        self._held: "OrderedDict[Hashable, tuple]" = OrderedDict()   # key: (until, delay, why)
        self._lock = threading.Lock()

    def waiting(self, key: Hashable, now: Optional[float] = None) -> Optional[str]:
        """Why `key` failed last, while its wait runs; None once it may be tried."""
        clock = time.monotonic() if now is None else now
        with self._lock:
            held = self._held.get(key)
        return held[2] if held and clock < held[0] else None

    def failed(self, key: Hashable, why: str, now: Optional[float] = None) -> bool:
        """`key` failed for `why`: its wait doubles. True when `why` is new for it, to be said."""
        clock = time.monotonic() if now is None else now
        with self._lock:
            _, delay, said = self._held.pop(key, (0.0, 0.0, None))
            delay = min(max(delay * 2, self.first), self.most)
            self._held[key] = (clock + delay, delay, why)
            while len(self._held) > self.size:
                self._held.popitem(last=False)
        return why != said

    def cleared(self, key: Hashable) -> None:
        """`key` worked: nothing is held for it."""
        with self._lock:
            self._held.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._held.clear()

    def delay(self, key: Hashable) -> float:
        """The wait `key` is held for now, 0 when it is not held."""
        with self._lock:
            held = self._held.get(key)
        return held[1] if held else 0.0

    def __contains__(self, key: Hashable) -> bool:
        with self._lock:
            return key in self._held
