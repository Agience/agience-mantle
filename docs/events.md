# Events and subscriptions

Agience Mantle announces each change to an artifact as an event, so a client follows what changes without polling.
This page covers the two kinds of subscription, cursors, how an event reaches the collections above its artifact,
and what each subscriber is sent.

## An event

An event has a dotted name (`artifact.created`, `artifact.updated`, `artifact.deleted`), the artifact it is about,
the collection that holds it, the content type, who acted, a time and a payload.

## Live and durable

A subscription is one of two kinds, chosen when it is made.

A live subscription is best effort. It gets what happens while it is attached, in order, with no replay and no
acknowledgement. Its queue is bounded: when it fills, the oldest event is dropped (or, if the subscription asked,
the newest, or the connection is closed), and the subscription is told how many it lost. A slow subscriber never
slows a write. Live suits a screen, where the next event replaces the last.

A durable subscription reads the store's change feed with a cursor: each write's row in the order it was written,
and the events of writes that have no row in the store from a log the feed keeps for them. It reads forward from
its cursor and moves the cursor on only once it has handled what it read, so a disconnect resumes exactly where it stopped. An event read
but not yet acknowledged when a consumer stops is sent again, so a durable consumer handles each `event_id` once.
The cursor is kept on a subscription artifact, so it outlives the connection, the process and the node.

## Cursors

A cursor marks, for each node that wrote events, the last event read from it. Reading is strictly after the
cursor, so resuming from an acknowledged cursor never repeats what it covers. A read returns how far it looked as
well as what matched: a reader resumes from that point, and is caught up when a read looks at no events at all.

## Events reach the collections above

An event on an artifact is addressed to its own collection, that collection's collection, and so on up to the
root. One subscription on a collection hears everything inside it, at any depth, and one on the root hears the
whole store.

Addressing is not access. Each subscriber is sent an event only when it may read the artifact the event is about,
judged from its own grants, so watching a collection never shows an artifact inside it that the subscriber cannot
read.

## Filters

A subscription's filter selects events by collection, artifact, content type or name (with `*` patterns such as
`artifact.*`). A filter only selects: an empty one asks for everything and still receives only what the
subscriber may read.

A filter can also name a set, written in the search filter syntax (`context.state:open`). The subscription then
hears `set.entered`, `set.changed` and `set.left` as artifacts come into, change in and leave that set.

## Subscribing over the API

A client opens the `/events` WebSocket and sends `subscribe` messages, each with its own id and filter. A
`subscribe` with nothing else is live; one that carries `since` (a cursor) or `durable` (a subscription artifact)
is durable, replays what it is owed and then continues live, and the client sends `ack` with a cursor as it
handles events.

## An example

A durable reader resumes from its cursor and sees only what came after it; a live subscriber gets the events its
filter selects as they happen.

```python example
import asyncio
import os
import tempfile

from mantle.core.store import Store
from mantle.events.event_bus import (Event, EventFilter, publish_event, subscribe_live,
                                     unsubscribe_filtered)
from mantle.events.row_feed import KeptLog

# Durable: the feed's kept log, read forward from a cursor.
log = KeptLog(Store(os.path.join(tempfile.mkdtemp(), "events.db")), "node-a")
log.append(Event("artifact.created", {}, container_id="desk", artifact_id="plan"))
log.append(Event("artifact.updated", {}, container_id="desk", artifact_id="plan"))
log.append(Event("artifact.created", {}, container_id="shelf", artifact_id="memo"))

desk = EventFilter(container_id="desk")
first = log.read_since(None, event_filter=desk)
assert [e.name for e in first] == ["artifact.created", "artifact.updated"]

log.append(Event("artifact.deleted", {}, container_id="desk", artifact_id="plan"))
later = log.read_since(first.scanned, event_filter=desk)
assert [e.name for e in later] == ["artifact.deleted"]
assert log.read_since(later.scanned).rows == 0  # caught up


# Live: what the filter selects, as it happens.
async def watch():
    sub = await subscribe_live(EventFilter(container_id="desk", event_names=["artifact.*"]))
    await publish_event(Event("artifact.updated", {}, container_id="desk", artifact_id="plan"))
    await publish_event(Event("artifact.updated", {}, container_id="shelf", artifact_id="memo"))
    got = await asyncio.wait_for(sub.queue.get(), 1)
    assert got.artifact_id == "plan" and sub.queue.empty() and sub.dropped == 0
    await unsubscribe_filtered(sub.queue)

asyncio.run(watch())
```
