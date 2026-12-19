"""Observation events — a read is an observation, and it is recorded as one.

A query is an observation. `db/edge.py` defines one: *"an edge is an observation: it records that
some observer looked and found a relation."* A `recall` is exactly that — an observer looked, and
found. This module records the looking in the artifact universe's own terms rather than in a
separate audit vocabulary.

Why this is an EVENT and not an edge
------------------------------------
The two halves of "observation" pull apart, and only one of them is an edge.

* **The standing fact** — *this observer has seen this artifact* — is idempotent. Seeing a thing
  twice does not make it twice-seen. That is an edge, and `db/edge.py` keys one by
  `blake2b(src || dst || label)` precisely so a replay collapses to one row.
* **The occurrence** — *at 13:44:58 this observer looked, having asked X, and got back Y* — must
  NOT collapse. Every occurrence is a distinct fact and the whole content of an audit.

So the occurrence is kept as its own node on the core (`record_on_core`), one per look, and
published live to the observer's container. Nothing here forecloses the standing
edge: when one is wanted, it is derived from these, and the two agree by construction because one
is the fold of the other.

Why the container is a per-principal `Observations`, and not the artifacts that matched
--------------------------------------------------------------------------------------
Addressing this at the matched artifacts would leak the query. `routers/events_router.
_event_visible_to` decides visibility as *"would the ordinary read path serve the artifact this
event is about"*:

    subject = event.artifact_id
    if subject and access.known(subject):  return access.may_read(subject)
    if subject and access.denies(subject): return False
    return access.may_read(event.container_id)          # ← an event naming no artifact

An observation naming one of its own hits would therefore be visible to everyone holding a grant
on that hit — which publishes one agent's search terms to every other reader of whatever happened
to match. The query text is the observer's, not the observed's.

Naming no artifact at all drops to `container_id`, so THAT is the subject, and it is a container
the observer owns. `Observations` is provisioned per principal through
`workspace_service.create_container`, which "grants the creator full CRUDEASIO" — the same
mechanism and the same owner-grant side effect as the `Inbox` that
`seed_provisioning/user_provisioning._ensure_inbox_workspace` provisions, and provisioned in the
same place for the same reason. A separate container rather than the Inbox because an observation
is not mail: it is a log the observer owns, and filing it into the workspace a person actually
reads would bury the one in the other.

The container is provisioned elsewhere. The recording path only looks it up — see
:func:`_lookup_container` for why the read path carries no write.

The result is the property that was asked for: an agent's queries are visible to the principal who
made them and to anyone that principal grants, and to nobody else.

The result set goes under `artifacts`, and the key is load-bearing. `event_bus.redact_content`
strips `FEED_BODY_FIELDS = ("content", "content_encrypted")` by name, at the payload top level and
inside `artifact` / `artifacts`, and nowhere else. `recall` hits carry a `content` field, so under
any other key (`hits`, `results`, …) the redaction does not reach them and artifact plaintext lands
in the durable log permanently. The
descriptors built here carry no body anyway; the key name is the second line of that defence, and
the one that survives someone later passing raw hits through.

Best-effort, always. An observation that cannot be recorded must never turn a successful read into
a failed one — the read is the fact, this is the announcement of it.
"""
from __future__ import annotations

import logging
import threading
import uuid
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

#: The container's content type. Opaque to the store, like every other content type — it exists so
#: a client can find "my observations" without walking every container the principal owns.
OBSERVATIONS_CONTENT_TYPE = "application/vnd.agience.observations+json"

#: The container's name. Human-facing only; lookup is by content type, never by this.
OBSERVATIONS_NAME = "Observations"

#: The event name. `artifact.observed` sits in the same dotted vocabulary as `artifact.created` /
#: `artifact.updated` / `artifact.deleted` deliberately: an observation is a thing that happened to
#: an artifact, and a subscriber filtering `artifact.*` should see it without being taught a second
#: namespace. `EventFilter` supports fnmatch globs, so `artifact.observed` is selectable alone.
OBSERVED = "artifact.observed"

#: One observation on the core: a node of its own under the observer's Observations root.
OBSERVATION_CONTENT_TYPE = "application/vnd.agience.observation+json"

#: How long the core keeps an observation, in days, unless its Observations root's context sets
#: `retention_days` (`Core.purge_expired`).
RETENTION_DAYS = 30

#: principal_id -> container id. A lookup per query would put a store round-trip on the hot read
#: path to answer a question whose answer does not change. Losing this costs one extra lookup and
#: never a duplicate container, because nothing on this path creates one.
_container_cache: Dict[str, str] = {}
_cache_lock = threading.Lock()


def observations_container_id(principal_id: str) -> str:
    """Deterministic id for a principal's `Observations` container.

    Derived, not minted, so two racing provisioning calls converge on one row instead of
    leaving the principal owning two containers of the same content type.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"agience://observations/{principal_id}"))


def core_root_id(principal_id: str) -> str:
    """The id of the principal's Observations root on the core: derived, so two racing first
    observations make one root."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"agience://observations/core/{principal_id}"))


def record_on_core(core, principal_id: str, payload: Dict[str, Any]) -> str:
    """Write one observation as a node of its own under the principal's Observations root on the
    core, making the root on the first one; the node's id.

    The root is the principal's own, held under the shard root by an edge that conducts nothing
    (`mantle.core.shard`), so the observation reaches its observer and whoever they grant, and
    no reader of what it found. Its payload is JSON content, which the core does not index, so a
    search never finds the queries it records. A core write is local and asks Origin nothing,
    so recording costs the read no round trip."""
    s = core.session(principal_id)
    root = core_root_id(principal_id)
    if core.store.node(root) is None:
        try:
            s.create(content_type=OBSERVATIONS_CONTENT_TYPE, node_id=root,
                     context={"title": OBSERVATIONS_NAME, "retention_days": RETENTION_DAYS})
        except Exception:
            if core.store.node(root) is None:
                raise                                # not a racing first observation
    return s.create(content_type=OBSERVATION_CONTENT_TYPE, parent=root,
                    context={"tool": payload.get("tool")}, content=payload)["id"]


def _lookup_container(store_db, principal_id: str) -> Optional[str]:
    """The principal's existing `Observations` container id. **Never creates one.**

    The observation path does not write, which is why this is split from
    :func:`ensure_observations_container`. Creating the container here would put a store write on
    the path of every read:

    * the first observation for each principal would pay a container create — measured at ~11s on
      this stack — and pay it inside the tool call the user is waiting on;
    * it would emit a spurious `artifact.created` on the change feed, announcing a side effect of
      looking rather than a thing anyone did;
    * and it entangles the audit path with the tools' own write path. `tests/
      test_mcp_can_write_and_find.py` caught exactly that: it asserts `create_artifact` reaches
      `workspace_service.create_container` with the caller's arguments, and an observation calling
      the same function during the same request made the *observation's* call the one the
      assertion saw.

    A read that cannot be recorded is a gap in the log; a read that writes is a gap in the design.
    So provisioning is done once, out of band, by
    `seed_provisioning/user_provisioning._ensure_observations_container`, and the hot path only
    ever looks.
    """
    with _cache_lock:
        hit = _container_cache.get(principal_id)
    if hit:
        return hit

    try:
        import mantle.db.backend as _store
        existing = _store.get_collections_by_owner_and_type(
            store_db, principal_id, OBSERVATIONS_CONTENT_TYPE)
    except Exception:
        logger.debug("observation container lookup failed for %s", principal_id, exc_info=True)
        return None
    if not existing:
        # Not provisioned yet. Nothing is recorded, and nothing is created to fix that here — the
        # next provisioning run does it. Logged at debug rather than warning because on a node
        # mid-rollout this is the ordinary state, not a fault.
        logger.debug("no observations container for %s; not recording", principal_id)
        return None

    # Oldest wins, on the same rule `_ensure_inbox_workspace` uses to pick a primary workspace:
    # whichever exists first is the one everything else already references.
    container_id = min(existing, key=lambda c: getattr(c, "created_time", "") or "").id
    with _cache_lock:
        _container_cache[principal_id] = container_id
    return container_id


def ensure_observations_container(store_db, principal_id: str) -> Optional[str]:
    """Provision the principal's `Observations` container, returning its id.

    Called from provisioning, never from a read. `create_container` "grants the creator full
    CRUDEASIO", which is the owner grant the visibility rule then depends on — see the module
    docstring on why the container, and not the matched artifacts, is what an observation names.

    The id is derived rather than minted. This is check-then-act and nothing makes it atomic, so
    find-then-create is the race rather than a guard against it: both racers see no container and
    both create one, and with a minted UUID each the principal ends up owning two containers of the
    same content type with nothing to say which is theirs.

    Pinning the id makes both writes address the same row. See
    :func:`seed_provisioning.user_provisioning.inbox_workspace_id`, the same approach on the
    first-login path, for the measurement this rests on: a duplicate create upserts rather than
    raising, so this converges. It is not an arbiter, and must not be read as one.
    """
    existing = _lookup_container(store_db, principal_id)
    if existing:
        return existing
    try:
        from mantle.services import workspace_service
        container_id = workspace_service.create_container(
            store_db,
            user_id=principal_id,
            content_type=OBSERVATIONS_CONTENT_TYPE,
            name=OBSERVATIONS_NAME,
            description="Queries and reads made by this principal, newest last.",
            artifact_id=observations_container_id(principal_id),
        ).id
    except Exception:
        logger.debug("observations container not provisioned for %s", principal_id, exc_info=True)
        return None
    with _cache_lock:
        _container_cache[principal_id] = container_id
    return container_id


def descriptors(hits: Sequence[Any]) -> List[Dict[str, Any]]:
    """Result descriptors for the payload: id, score, content type and collection, never a body
    nor a sealed field such as a title (Pharos §24: everything content-related is sealed).

    Takes hits in either shape the tools produce — a mapping (`recall`) or an entity with
    attributes — because this is called from the one funnel every tool passes through and that
    funnel sees both.
    """
    out: List[Dict[str, Any]] = []
    for h in hits or ():
        if isinstance(h, dict):
            get = h.get
        else:
            def get(k, _h=h):  # noqa: E306
                return getattr(_h, k, None)
        d = {"id": get("id")}
        for field in ("score", "content_type", "collection_id"):
            v = get(field)
            if v is not None:
                d[field] = v
        if d["id"]:
            out.append(d)
    return out


def record_observation(
    *,
    store_db,
    principal_id: Optional[str],
    tool: str,
    result: str = "allowed",
    query_text: Optional[str] = None,
    hits: Optional[Sequence[Any]] = None,
    actor: Optional[str] = None,
    via: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Record one observation. Never raises, never blocks the read that caused it.

    `actor` is WHICH MACHINE looked, where `principal_id` is whose authority it looked with — the
    same distinction `services/dependencies` draws when it fills the audit context, and the one
    that makes "which agent" answerable at all. Recorded, never consulted: nothing here decides
    access.
    """
    if not principal_id:
        # An unauthenticated read has no observer to attribute and no container to address. The
        # HTTP layer has already refused or allowed it; there is no third thing to say here.
        return
    try:
        payload: Dict[str, Any] = {
            "tool": tool,
            "result": result,
            "principal_id": principal_id,
            "actor": actor,
            "via": via,
            # See the module note: this key is what `redact_content` reaches into.
            "artifacts": descriptors(hits or ()),
        }
        payload["count"] = len(payload["artifacts"])
        if query_text is not None:
            payload["query"] = query_text
        if extra:
            payload.update(extra)
    except Exception:  # observing must never break the read
        logger.debug("observation not recorded for tool=%s", tool, exc_info=True)
        return
    try:
        from mantle.core import router as core_router
        core = core_router.open_core()
        if core is not None:
            record_on_core(core, principal_id, payload)
    except Exception:  # observing must never break the read
        logger.debug("observation not kept on the core for tool=%s", tool, exc_info=True)
    try:
        container_id = _lookup_container(store_db, principal_id)
        if not container_id:
            return
        from mantle.events import event_bus

        event_bus.publish_event_sync(event_bus.Event(
            name=OBSERVED,
            payload=payload,
            # artifact_id stays None. See the module docstring: naming a matched artifact hands
            # this observer's query to everyone who can read that artifact.
            artifact_id=None,
            container_id=container_id,
            containers=(container_id,),
            actor_id=actor or principal_id,
        ))
    except Exception:  # observing must never break the read
        logger.debug("observation not recorded for tool=%s", tool, exc_info=True)


__all__ = [
    "OBSERVATIONS_CONTENT_TYPE", "OBSERVATIONS_NAME", "OBSERVED",
    "descriptors", "record_observation",
]
