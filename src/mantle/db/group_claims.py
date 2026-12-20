"""The provider groups a principal belongs to, as its latest verified token stated them.

A grant can name a provider group as its grantee (`grantee_type="group"`). Mantle copies no
membership: a trusted external issuer's token carries a `groups` claim, and each name in it, taken
within the issuer's tenant, is one group principal id (`group_id`). When a token is verified the
principal's groups are recorded here until that token's expiry (`record`); a grant lookup for the
principal also matches the group grants of those ids (`of`).

So membership follows the provider. Someone removed from a group keeps it only until the token
that stated it expires, or until their next token, which states the groups again and replaces the
record. A process that never saw the principal's token holds no groups for it, and a group grant
reaches nothing there: the record fails closed.

Held per process, in memory, at most `MAX_PRINCIPALS` principals, the least recently recorded out
first. Group ids, never the names, are kept.
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from typing import Iterable, Optional

#: The namespace of group principal ids: a group's id is uuid5 of its tenant and name.
GROUP_NS = uuid.UUID("5f0c2a3e-7d4b-4c61-9a8e-2b6f1d0e9c47")
#: Principals whose groups are held at once.
MAX_PRINCIPALS = 4096
#: The most groups one token's claim is read for; a longer claim is cut, never failed open.
MAX_GROUPS = 256

_held: "OrderedDict[str, tuple[tuple, float]]" = OrderedDict()
_lock = threading.Lock()


def group_id(tenant: str, name: str) -> str:
    """The principal id of the provider group `name` in issuer tenant `tenant`."""
    return str(uuid.uuid5(GROUP_NS, f"{tenant}\n{name}"))


def ids_from_claim(tenant: Optional[str], claim) -> tuple:
    """The group ids a token's `groups` claim names, sorted: each string name within `tenant`.
    No tenant, or a claim that is not a list of names, names none."""
    if not tenant or not isinstance(claim, (list, tuple)):
        return ()
    names = [str(n).strip() for n in claim[:MAX_GROUPS] if isinstance(n, str) and n.strip()]
    return tuple(sorted({group_id(tenant, n) for n in names}))


def record(principal_id: str, groups: Iterable[str], exp: Optional[float]) -> None:
    """The principal's groups, as a token valid until `exp` (epoch seconds) states them; they
    replace what an earlier token stated. No groups, or no expiry, clears the principal."""
    if not principal_id:
        return
    groups = tuple(sorted(set(groups)))
    with _lock:
        _held.pop(principal_id, None)
        if groups and exp:
            _held[principal_id] = (groups, float(exp))
            while len(_held) > MAX_PRINCIPALS:
                _held.popitem(last=False)


def of(principal_id: Optional[str], now: Optional[float] = None) -> tuple:
    """The group ids recorded for the principal, sorted; () when none is recorded or the token
    that stated them has expired."""
    if not principal_id:
        return ()
    with _lock:
        got = _held.get(principal_id)
        if got is None:
            return ()
        groups, exp = got
        if (time.time() if now is None else now) >= exp:
            _held.pop(principal_id, None)
            return ()
        return groups



def members(group: str, now: Optional[float] = None) -> tuple:
    """The principals whose recorded groups, unexpired, include `group`, sorted: the members this
    process knows of, as their tokens stated them."""
    t = time.time() if now is None else now
    with _lock:
        return tuple(sorted(p for p, (groups, exp) in _held.items() if t < exp and group in groups))

def clear() -> None:
    """Forget every principal's groups (tests)."""
    with _lock:
        _held.clear()
