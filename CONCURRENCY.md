# Concurrent writers

## How a node writes

A Mantle node keeps its store in one SQLite database. SQLite allows one writer at a time, so each
write is one transaction that takes the database's write lock first (`BEGIN IMMEDIATE`) and holds
it until it commits. Reads do not wait for writes: the database runs in WAL mode, and a reader sees
the last committed state.

Inside one server process, writers queue on an in-process lock and take the database lock in turn.
Another process writing to the same file (a script, a second server) is a writer as well. The
database lock makes them take turns too.

Most writes hold the lock for milliseconds, so many concurrent writers simply take turns. A long
write, such as a large import or a bulk update, holds it for as long as it runs, and every other
write waits behind it.

## A busy store answers 503

A write made for a request waits at most `MANTLE_WRITE_WAIT_S` seconds (10 by default) for the
write lock. If the lock is still held then, the request writes nothing and answers:

    HTTP/1.1 503 Service Unavailable
    Retry-After: 5

    {"detail": "the store is busy with another write; nothing was written. Send it again shortly."}

Nothing was written, so the client can send the same request again after `Retry-After` seconds.
The same answer comes when another process holds the database lock for longer than its retries
allow. `MANTLE_WRITE_WAIT_S=0` makes a request wait as long as it takes instead.

Background work (migrations, sync, the work-queue sweep) is not bounded: it waits for the lock
however long it takes.

A client that writes in bulk should send writes one at a time, or a few at a time, and honour
`Retry-After`, rather than sending many writes at once and retrying them all together.

## When one node is not enough: shards

One node writes one transaction at a time. When writes queue behind each other for too long, split
the data across nodes (shards). Each node has its own store and its own write lock, so writes to
different shards never wait for each other.

Split by what the writes have in common:

- **By type.** Put each artifact type, or each group of types, on its own node: for example,
  transcripts on one node and notes on another. A client writes an artifact to the node for its
  type. This suits data where a type's writes come from one source, such as an ingest job.
- **By time.** Put each period (a month, a quarter) on its own node, and write new artifacts to
  the current period's node. Older periods take no new writes and stay fast to read. This suits
  logs, transcripts and other data that arrives in time order.

Routing is the client's: Mantle does not forward a write to another node. Keep a small routing
table in the client, mapping a type or a period to a node's address, and write to the node it
names. A search across shards asks each node in the table and merges the answers by score. Each
node checks its own grants, so a person sees on each node only what they can open there.

Keep an artifact and the artifacts it links to on the same node where you can. A link between
artifacts on two nodes is a reference the client follows, not one either node can check.
