"""A durable subscription — an artifact carrying a filter and a cursor.

Everything is an artifact, and a subscription is no exception. It is not a row in a side table and
it has no endpoints of its own: it is created, read, updated and deleted through `/artifacts` like
anything else, which means it is light-cone authorized by the machinery that already exists and
inherits versioning, grants, sharing and the change feed without a line of bespoke code. A consumer
outside this repo can therefore subscribe and resume with zero coupling — it needs the artifact API
and nothing more.

The same reasoning as `entities/collection.py`'s `Collection = Artifact`: the data model is uniform,
so a new *kind* of thing is a new `content_type`, not a new plane. This module is the codec for
that content type —:class:`Subscription` is a typed view over an `Artifact`, never a second
storage shape.

    content_type = application/vnd.agience.subscription+json
    context      = {"content_type": …, "filter": {…}, "cursor": "origin:seq,…",
                    "delivery": "at_least_once"}

Why the body is `context` and not `content`
-------------------------------------------
`content` is envelope-encrypted at the persistence boundary, keyed to the collection's origin root.
That is exactly right for a document and exactly wrong for this: a subscription holds no secret —
a filter and a position — and putting it behind the content key would mean a node could not read
its own subscriptions without content-key custody, so a cursor could become unreadable while the
subscription it belongs to is perfectly authorized. `context` is the artifact's metadata plane, it
is not encrypted, and it is where the content-type discriminator already lives.

Why the cursor lives on the artifact
------------------------------------
Because the artifact is the only thing both sides can already reach. A cursor held only in the
subscriber's memory is lost on the crash it exists to survive; a cursor held in a server-side table
needs an endpoint, an authorization rule and a migration. On the artifact it is a normal update,
authorized by the normal `update` permission on the normal resource — a subscriber that may advance
its own cursor is exactly a subscriber that holds `update` on its own subscription.

Advancing the cursor is the **ack** of the at-least-once contract. A consumer reads forward from
the cursor, takes responsibility for what it read, and only then writes the cursor back. A crash
between those two steps redelivers, which is why durable consumers must be idempotent on
`event_id`; a crash before them delivers nothing twice and loses nothing.
"""
from __future__ import annotations

import json
from typing import Any, List, Optional

from mantle.entities.artifact import Artifact
from mantle.events.event_bus import DELIVERY_DURABLE, DELIVERY_LIVE, Cursor, EventFilter

__all__ = [
    "SUBSCRIPTION_CONTENT_TYPE",
    "Subscription",
    "is_subscription",
    "load_subscription",
    "list_subscriptions",
    "save_subscription",
    "advance_cursor",
]

#: The one discriminator. A subscription IS an artifact; this is what makes it a subscription.
SUBSCRIPTION_CONTENT_TYPE = "application/vnd.agience.subscription+json"


class Subscription:
    """A durable subscription: a filter, a cursor, and a delivery class.

    Constructed from and rendered back to an `Artifact`; nothing here persists anything itself.
    The helpers at the bottom of the module do that, through the ordinary store functions, so a
    subscription write is indistinguishable from any other artifact write — including to the change
    feed, which sees `artifact.updated` when a cursor advances.
    """

    __slots__ = ("id", "name", "filter", "cursor", "delivery", "container_id",
                 "owner_id", "batch_limit", "members")

    #: A batch bound rather than an unbounded drain. A durable read that returned everything since
    #: the cursor would hand a long-disconnected consumer an unbounded response; the consumer
    #: advances its cursor and asks again, which is the same total work in bounded pieces.
    DEFAULT_BATCH_LIMIT = 500

    def __init__(self, *, id: Optional[str] = None, name: Optional[str] = None,
                 filter: Optional[EventFilter] = None, cursor: Any = "",
                 delivery: str = DELIVERY_DURABLE, container_id: str = "",
                 owner_id: Optional[str] = None,
                 batch_limit: int = DEFAULT_BATCH_LIMIT,
                 members: Optional[List[str]] = None):
        self.id = id
        self.name = name
        self.filter = filter if isinstance(filter, EventFilter) else EventFilter.from_dict(filter)
        self.cursor = Cursor.parse(cursor)
        # Only the two classes the bus actually implements. An unrecognized value reads as durable
        # rather than as live: a subscription artifact exists in order to survive a disconnect, so
        # the fail-safe direction for a typo is the stronger guarantee, not the weaker one.
        self.delivery = delivery if delivery in (DELIVERY_DURABLE, DELIVERY_LIVE) \
            else DELIVERY_DURABLE
        self.container_id = container_id
        self.owner_id = owner_id
        self.batch_limit = max(1, int(batch_limit or self.DEFAULT_BATCH_LIMIT))
        #: For a set subscription (`filter.where`), the ids in the set at `cursor`, so a resume
        #: judges what it missed against the set as it stood there (`events.sets`). None: no set,
        #: or none stored yet.
        self.members = [str(m) for m in members] if isinstance(members, (list, tuple)) else None

    # -- codec ---------------------------------------------------------------------

    def to_context(self) -> str:
        """The artifact's `context` — the whole subscription, as one JSON document.

        `content_type` is repeated inside it because the store's typed reads look on both sides:
        `list_live_artifacts_by_context_content_type` narrows on the indexed column and then
        confirms against the context, so a subscription that set only one of the two would be
        findable by exactly one of the two paths.
        """
        return json.dumps({
            "content_type": SUBSCRIPTION_CONTENT_TYPE,
            "filter": self.filter.to_dict(),
            "cursor": str(self.cursor),
            "delivery": self.delivery,
            "batch_limit": self.batch_limit,
            **({"members": self.members} if self.members is not None else {}),
        }, separators=(",", ":"), ensure_ascii=False)

    #: The artifact fields a subscription OWNS — the only ones it may write.
    #:
    #: Everything else on an `Artifact` belongs to the store or to the artifact's identity, and a
    #: subscription that wrote those would be writing a value it never read. `_overlay_onto` uses
    #: this list on the update path; see `save_subscription` for why the update starts from the
    #: stored artifact rather than from a fresh one.
    OWNED_FIELDS = ("collection_id", "name", "content_type", "context", "state")

    def to_artifact(self) -> Artifact:
        """Render to the artifact that will be stored. **For a CREATE, not for an update.**

        This constructs from eight fields, and an artifact has more than eight. On a create that
        is right — there is nothing to preserve — and `lattice_api.create_artifact` stamps
        `origin_root` on the way through. On an update it is not: writing this over a stored
        subscription drops `root_id`, `origin_root`, `content_ref` and `description`, because
        `update_artifact` puts the whole document and `to_lattice_doc` strips the Nones on the way
        in, so the absent fields are absent in the row afterwards.

        `origin_root` is the one that hurts. `entities/artifact.py` states the invariant verbatim
        where it declares the field: it must SURVIVE the storage round trip, because it is the key
        principal the artifact's content was encrypted under — "a key root that a `from_dict`
        silently dropped would be recomputed, or defaulted, on the next save, re-keying content
        whose ciphertext was written under the old value."

        And a durable subscription is acked constantly, so this ran on every ack
        (`ack` → `advance_cursor` → `save_subscription`). Use:meth:`_overlay_onto` for an update.
        """
        return Artifact(
            id=self.id,
            collection_id=self.container_id or "",
            name=self.name,
            content_type=SUBSCRIPTION_CONTENT_TYPE,
            context=self.to_context(),
            content="",
            created_by=self.owner_id,
            state=Artifact.STATE_LIVE,
        )

    def _overlay_onto(self, existing: Any) -> Any:
        """Write this subscription's own fields onto the STORED artifact and return it.

        The inverse of the shape that broke: instead of building a fresh artifact and copying a
        couple of survivors back onto it, start from what is stored and change only what a
        subscription owns (:data:`OWNED_FIELDS`). Nothing else has to be enumerated, so a field
        added to `Artifact` tomorrow is preserved here without anyone remembering to come back —
        which is the property the two hand-copied fields did not have.

        The context is the subscription's keys over the stored server-owned facets
        (`mint_context.with_client_keys`), so the facets the store recorded survive the save.
        """
        from mantle.services import mint_context as _mc
        stored = getattr(existing, "context", None)
        mine = self.to_artifact()
        for field in self.OWNED_FIELDS:
            setattr(existing, field, getattr(mine, field))
        existing.context = _mc.with_client_keys(stored, json.loads(mine.context))
        return existing

    @classmethod
    def from_artifact(cls, artifact: Any) -> Optional["Subscription"]:
        """Read a subscription off an artifact, or `None` if it is not one.

        `None` rather than an exception, because callers ask this of artifacts they did not choose
        — a listing, a light-cone walk — and "not a subscription" is an ordinary answer there. A
        subscription whose body will not parse is also `None`: a filter that cannot be read must
        not degrade to the empty filter, which selects everything.
        """
        if not is_subscription(artifact):
            return None
        raw = artifact.get("context") if isinstance(artifact, dict) \
            else getattr(artifact, "context", None)
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", "replace")
        try:
            body = json.loads(raw or "{}")
        except Exception:
            return None
        if not isinstance(body, dict):
            return None
        get = artifact.get if isinstance(artifact, dict) else \
            (lambda key, default=None: getattr(artifact, key, default))
        return cls(
            id=get("id"),
            name=get("name"),
            filter=body.get("filter"),
            cursor=body.get("cursor") or "",
            delivery=str(body.get("delivery") or DELIVERY_DURABLE),
            container_id=get("collection_id", "") or "",
            owner_id=get("created_by"),
            batch_limit=int(body.get("batch_limit") or cls.DEFAULT_BATCH_LIMIT),
            members=body.get("members"),
        )

    # -- reading forward ------------------------------------------------------------

    def read(self, log: Any, *, limit: Optional[int] = None) -> List[Any]:
        """The next batch this subscription is owed, from *log*, honouring its own filter.

        Does not advance the cursor. Reading and acking are separate calls because they are
        separate decisions: the consumer decides when it has taken responsibility, and only it
        knows.
        """
        return log.read_since(self.cursor, event_filter=self.filter,
                              limit=int(limit or self.batch_limit))

    def ack(self, events: Any) -> Cursor:
        """Advance this subscription's cursor over *events* and return the new position.

        Monotone by way of `Cursor.advanced`, so acking an out-of-order or replayed batch cannot
        walk the position backwards and set up unbounded redelivery. The batch `read` returned
        carries how far its read went (`scanned`), and acking it moves past the rows the filter
        dropped as well, so the next read starts after them.
        """
        cursor = self.cursor
        for event in events or ():
            origin, seq = getattr(event, "origin", None), getattr(event, "seq", None)
            if origin and isinstance(seq, int):
                cursor = cursor.advanced(origin, seq)
        scanned = getattr(events, "scanned", None)
        if scanned is not None:
            cursor = cursor.joined(scanned)
        self.cursor = cursor
        return cursor


def is_subscription(artifact: Any) -> bool:
    """Is this artifact a subscription? The content type, on the artifact or in its context.

    Duck-typed like the grant predicates, and for the same reason: artifact-shaped objects reach
    this from several producers (entities, raw docs, test doubles) and the answer must not depend
    on which one built it.
    """
    if artifact is None:
        return False
    get = artifact.get if isinstance(artifact, dict) else \
        (lambda key, default=None: getattr(artifact, key, default))
    if get("content_type") == SUBSCRIPTION_CONTENT_TYPE:
        return True
    ctx = get("context")
    if isinstance(ctx, str):
        try:
            ctx = json.loads(ctx)
        except Exception:
            return False
    return isinstance(ctx, dict) and ctx.get("content_type") == SUBSCRIPTION_CONTENT_TYPE


# ---------------------------------------------------------------------------
# Store helpers — the ordinary artifact path, never a private one
# ---------------------------------------------------------------------------

def load_subscription(db: Any, subscription_id: str) -> Optional[Subscription]:
    """Read one subscription by id, or `None` if it is absent or is not a subscription.

    Goes through `db.backend.get_artifact`, so the read is the same read any artifact gets: same
    decryption boundary, same store adapter, same absence semantics. Authorization is the caller's
    — the router that already checks `read` on an artifact id has checked it on this one.
    """
    from mantle.db import backend as store

    artifact = store.get_artifact(db, subscription_id)
    return Subscription.from_artifact(artifact)


def list_subscriptions(db: Any, *, owner_id: Optional[str] = None) -> List[Subscription]:
    """Every subscription artifact this store holds, optionally narrowed to one creator.

    Provided for an operator view and for the resume path; it is not an authorization boundary and
    performs no light-cone walk. A router surfacing this must narrow it the way it narrows any
    other listing.
    """
    from mantle.db import backend as store

    out: List[Subscription] = []
    for doc in store.list_live_artifacts_by_context_content_type(
            db, SUBSCRIPTION_CONTENT_TYPE, created_by=owner_id):
        sub = Subscription.from_artifact(doc)
        if sub is not None:
            out.append(sub)
    return out


def save_subscription(db: Any, subscription: Subscription) -> Subscription:
    """Create or update the subscription's artifact.

    One function for both, because the store already distinguishes them and a caller holding a
    `Subscription` should not have to. A subscription with no id is new; one with an id that the
    store does not hold is also new, which is what makes a client-chosen id work.

    The update starts from the stored artifact rather than from a fresh one. `update_artifact` puts
    the
    whole document — there is no field-level update on this store, and there should not be, because
    an artifact is one versioned object — so a writer holding a partial view must read the whole
    before it writes. This function used to build a fresh 8-field artifact and hand-copy
    `created_time` and `created_by` back onto it, which is the same idea applied to two fields and
    forgotten for four: `root_id`, `origin_root`, `content_ref` and `description` were dropped on
    every save.

    `origin_root` is the key principal the artifact's content is encrypted under, and a durable
    subscription is saved on every ack — so the ack loop was destroying the subscription's key
    root at whatever rate its consumer ran. `Subscription._overlay_onto` inverts the shape so the
    preserved set is "everything not named", which is the only version of this that stays correct
    when `Artifact` grows a field.
    """
    from mantle.db import backend as store

    existing = store.get_artifact(db, subscription.id) if subscription.id else None
    if existing is None:
        artifact = subscription.to_artifact()
        store.create_artifact(db, artifact)
    else:
        #: NO `or existing` FALLBACK. `store.update_artifact` has
        #: one `return entity` and no error path, so the right-hand side was never evaluated.
        #:
        #: The ninth instance, and nobody knew it was here. The C-4 sweep counted eight across
        #: four files; this one is in `entities/`, spelled as an `or` rather than an `if`, so a
        #: sweep that walked `ast.If` tests could not see it at all. It surfaced the moment the
        #: guard test learned to read `BoolOp` — the widening found a real instance on its first
        #: run, which is the argument for widening an instrument over re-running it.
        artifact = store.update_artifact(db, subscription._overlay_onto(existing))
    subscription.id = artifact.id
    return subscription


def advance_cursor(db: Any, subscription_id: str, cursor: Any,
                   members: Optional[List[str]] = None) -> Optional[Subscription]:
    """Persist an acknowledged cursor. Returns the stored subscription, or `None` if it is gone.

    Read-modify-write through the ordinary path rather than a targeted field update, because a
    subscription is an artifact and artifacts are written whole. The cursor is merged rather than
    replaced (`Cursor.advanced`), so two acks racing cannot move the position backwards —
    the later write wins on value, and the value only ever increases. members, given, is a set
    subscription's membership at that cursor, stored with it.
    """
    subscription = load_subscription(db, subscription_id)
    if subscription is None:
        return None
    merged = subscription.cursor
    for origin, seq in Cursor.parse(cursor).marks:
        merged = merged.advanced(origin, seq)
    subscription.cursor = merged
    if members is not None:
        subscription.members = list(members)
    return save_subscription(db, subscription)
