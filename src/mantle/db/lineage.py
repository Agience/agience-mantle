"""A version's lineage: the version it was written over, and what it descends from on each origin.

`(_origin, _seq)` orders the versions one origin writes and no others: two origins' versions are
unordered (`constants.compare_version`), and no clock may order them. What can order them is the
history each version carries. A version written here over another names that one as `_parent`, and
`_seen` maps each origin to the newest of its versions this one descends from. A version that also
settles a fork names the fork's version as `_merged`, and its `_seen` covers both lines.

Two versions of one artifact are then one of three things to each other:

- `NEWER`: the incoming version descends from the local one (it has seen it), so it applies.
- `OLDER`: the local version descends from the incoming one, which is already part of it.
- `FORK`: neither has seen the other. They were written apart, and both are kept.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

PARENT = "_parent"
MERGED = "_merged"
SEEN = "_seen"

NEWER = "newer"
OLDER = "older"
FORK = "fork"


def _version(doc: Dict[str, Any]) -> Optional[Tuple[str, int]]:
    origin, seq = doc.get("_origin"), doc.get("_seq")
    if isinstance(origin, str) and origin and isinstance(seq, int):
        return origin, seq
    return None


def _seen(doc: Dict[str, Any]) -> Dict[str, int]:
    seen = doc.get(SEEN)
    return {str(k): v for k, v in seen.items() if isinstance(v, int)} if isinstance(seen, dict) else {}


def _raise(seen: Dict[str, int], origin: str, seq: int) -> None:
    if seq > seen.get(origin, -1):
        seen[origin] = seq


def written_over(doc: Dict[str, Any], prior: Dict[str, Any]) -> None:
    """Stamp `doc`, a version this node writes in place of `prior`, with its lineage: `prior` is its
    parent, and it descends from all `prior` descends from. A `_merged` version `doc` names anew
    (one `prior` did not carry) is its second parent, and `doc`'s `_seen` for it is kept; a
    `_merged` or `_seen` carried over from a read of `prior` is not the writer's claim, and is
    recomputed."""
    was = _version(prior)
    if was is None:
        return
    seen = _seen(prior)
    _raise(seen, *was)
    merged = doc.get(MERGED)
    if (isinstance(merged, (list, tuple)) and len(merged) == 2 and merged != prior.get(MERGED)
            and isinstance(merged[1], int)):
        _raise(seen, str(merged[0]), merged[1])
        for origin, seq in _seen(doc).items():
            _raise(seen, origin, seq)
        doc[MERGED] = [str(merged[0]), merged[1]]
    else:
        doc.pop(MERGED, None)
    doc[PARENT] = [was[0], was[1]]
    doc[SEEN] = seen


def order(incoming: Dict[str, Any], local: Dict[str, Any]) -> Optional[str]:
    """`NEWER`, `OLDER` or `FORK` for two versions of one artifact from different origins, or None
    when either carries no version."""
    a, b = _version(incoming), _version(local)
    if a is None or b is None:
        return None
    if _seen(incoming).get(b[0], -1) >= b[1]:
        return NEWER
    if _seen(local).get(a[0], -1) >= a[1]:
        return OLDER
    return FORK


def covers(doc: Dict[str, Any], origin: str, seq: int) -> bool:
    """Does `doc` descend from version `(origin, seq)`, or is it that version?"""
    return _version(doc) == (origin, seq) or _seen(doc).get(origin, -1) >= seq


__all__ = ["FORK", "MERGED", "NEWER", "OLDER", "PARENT", "SEEN", "covers", "order", "written_over"]
