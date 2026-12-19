"""A collection explains itself to any agent with a grant (architecture section 58).

A collection names its instructions artifact, Markdown saying what the collection is for and how
to act in it, in its own context's ``instructions`` field: at most one per collection, set by
whoever may update the collection, and carried by every read of the collection as its context is.
The grant decides what an agent may do; the instructions only say how, and never widen it.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

#: The collection context field that names its instructions artifact.
FIELD = "instructions"


def instructions_id(store_db: Any, collection_id: str) -> Optional[str]:
    """The id ``collection_id``'s context names under `FIELD`, else None. Read on the server, so a
    grant that may only add to the collection still finds it; it names an artifact and reveals
    nothing the grant may not read."""
    from mantle.services.artifact_tokens import current_document, context_of
    doc = current_document(store_db, collection_id) if collection_id else None
    named = context_of(doc).get(FIELD) if doc else None
    return named.strip() if isinstance(named, str) and named.strip() else None


def check_names_a_member(store: Any, collection_id: str, context: Dict[str, Any]) -> None:
    """Refuse (422) a collection context whose `FIELD` names anything but one of the collection's
    own members: its instructions are part of it, and an empty field names none."""
    named = context.get(FIELD)
    if named in (None, ""):
        return
    if not isinstance(named, str) or not any(
            e.src == collection_id for e in store.parents(named.strip())):
        from mantle.services.on_create import CreateRefused
        raise CreateRefused(422, f"{FIELD} names this collection's instructions artifact, one of "
                                 "its own members; nothing was written")


def scoped_collection(auth: Any) -> Optional[str]:
    """The one collection a token reaches, when it reaches one: a Key's reach, or a grant key's
    grants; None for a person's own token or a token that reaches more than one."""
    reach = {str(i) for i in (getattr(auth, "job_reach", None) or ()) if i}
    if not reach and getattr(auth, "principal_type", None) == "grant_key":
        reach = {str(g.resource_id) for g in (getattr(auth, "grants", None) or ()) if g.resource_id}
    return next(iter(reach)) if len(reach) == 1 else None
