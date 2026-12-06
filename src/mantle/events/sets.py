"""A subscription to a set: the artifacts a `where` filter selects, and what each change means for it.

A subscriber that asks for `where: "context.role:dev context.state:open"` wants to know when an
artifact comes into that set, changes while in it, and goes out of it. A change event says what an
artifact is now, not what it was, so whether it entered or changed, and whether it left, is a
question about the set as this subscriber last knew it. That membership is kept per subscription
(`SetView.members`): seeded when the subscription starts (`seed`), and stored beside a durable
subscription's cursor, so a resume judges what it missed against the set as it stood at its cursor.

`where` is the recall filter syntax (`search.query_parser` reads it, `search.field_filters`
compiles it), so a set means the same thing here as in a search. It selects; it never authorizes:
the router judges an event only once the subscriber may read the artifact it names. The feed carries
no sealed field (`event_bus.redacted_artifact`), so the set is judged on the artifact as the store
holds it now, read once per change and opened as a search opens it.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Iterable, Optional

ENTERED = "set.entered"
CHANGED = "set.changed"
LEFT = "set.left"

#: The change events a set is judged on. Any other event says nothing about membership.
_CREATED, _UPDATED, _DELETED = "artifact.created", "artifact.updated", "artifact.deleted"


class WhereError(ValueError):
    """A `where` that names no filter, or one the recall path would refuse."""


def compile_where(where: str) -> Callable[[dict], bool]:
    """The predicate `where` compiles to over an artifact doc. Raises WhereError when it holds no
    filter (a bare word is a search term, which a set cannot judge) or a filter that cannot be read."""
    from mantle.search.field_filters import QueryFilterError, compile_filters
    from mantle.search.query_parser import parse_query

    parsed = parse_query(str(where or ""))
    if parsed.terms:
        raise WhereError("where takes filters only (field:value); %r is a search term"
                         % " ".join(t.text for t in parsed.terms))
    try:
        predicate = compile_filters(parsed.filters)
    except QueryFilterError as exc:
        raise WhereError(str(exc)) from exc
    if predicate is None:
        raise WhereError("where names no filter")
    return predicate


class SetView:
    """One subscription's set: its predicate and the ids it holds now."""

    __slots__ = ("predicate", "members")

    def __init__(self, predicate: Callable[[dict], bool], members: Iterable[str] = ()):
        self.predicate = predicate
        self.members = set(str(m) for m in members)

    def judge(self, event: Any, read: Callable[[str], Optional[dict]]) -> Optional[Any]:
        """The set event `event` makes, with the membership moved, or None when it makes none: an
        artifact that comes in is `set.entered`, one that changes while in is `set.changed`, one
        that goes out (or is deleted) is `set.left`. Events of any other name make none. read(id)
        is the artifact's doc as the store holds it now, or None."""
        if event.name not in (_CREATED, _UPDATED, _DELETED) or not event.artifact_id:
            return None
        doc = read(str(event.artifact_id)) if event.name != _DELETED else None
        inside = isinstance(doc, dict) and _holds(self.predicate, doc)
        aid = str(event.artifact_id)
        was = aid in self.members
        if inside:
            self.members.add(aid)
        else:
            self.members.discard(aid)
        if inside:
            return replace(event, name=CHANGED if was else ENTERED)
        return replace(event, name=LEFT) if was else None


def _holds(predicate: Callable[[dict], bool], doc: dict) -> bool:
    try:
        return bool(predicate(doc))
    except Exception:  # noqa: BLE001 — a doc the predicate cannot read is not in the set
        return False


def seed(store_db: Any, principal_id: str, predicate: Callable[[dict], bool], *,
         container_id: Optional[str] = None, principal_type: str = "user") -> set:
    """The ids `predicate` selects now among the artifacts principal may read (the light cone,
    `resolve_authorized_scope`), in `container_id` when given."""
    from mantle.search.mantle.lightcone import LightConeResolver, resolve_authorized_scope

    def wanted(doc: dict) -> bool:
        if container_id and container_id not in (doc.get("collection_id"), doc.get("root_id")):
            return False
        return _holds(predicate, doc)

    scope = resolve_authorized_scope(store_db, principal_id, lightcone=LightConeResolver(store_db),
                                     principal_type=principal_type, artifact_predicate=wanted)
    return set(str(a) for a in scope.artifact_ids)
