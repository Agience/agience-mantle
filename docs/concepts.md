# Concepts

Agience Mantle keeps context as a lattice of artifacts joined by edges, and decides who sees what by grants.
This page names each part and shows it working on one node's core.

## The lattice

The lattice is the store's whole structure: artifacts (its nodes), the edges between them, and the grants on
them. One node keeps its lattice in one SQLite file. The store reads structure only (ids, types, times, edges
and grants); what an artifact says is sealed, so the store never reads it.

Every list pages by keyset: a page names the last id it returned, and the next page starts after it. Nothing
counts rows to page.

## Artifacts

An artifact is one thing a person or an agent keeps: a note, a file, a conversation, a collection. Each has an
id, a content type, a context (its title and other fields) and a body. The context and body are sealed together
under the key of the person who owns the artifact's root, so a copy of the file reveals nothing without that
key.

A collection is an artifact that holds others. An artifact made with no container is a root, and its maker
holds its one grant.

Every write makes a version. Each version is signed by its writer and names the digest of the version it
replaces, so an artifact's history verifies back to its first version.

Archive keeps an artifact out of every live list and search until it is unarchived. Trash does the same, but
only its owner sees it there, and it is deleted for good after a set number of days.

## Edges

An edge joins two artifacts. There are two kinds:

- A containment edge puts an artifact inside a collection. It conducts authority: a grant on the collection
  reaches what the collection holds. An artifact may sit in more than one collection, but never in one of its
  own members.
- A named link points from one artifact to another under a label. It conducts nothing, so linking to an
  artifact never shares it.

## Grants

All access is by an explicit grant: a grantee, a resource and a mask. The mask names the actions allowed, from
the nine of CRUDEASIO (create, read, update, delete, evict, add, share, invoke, admin), or marks the grant
a deny. A deny wins over any allow.

A grant on a collection reaches its members through containment edges, so one grant shares a whole tree. A
request's reach is computed once from the person's grants and the edges below them.

An artifact the person does not reach answers exactly as one that does not exist. Nobody learns that something
is there by being refused it.

## Events

Every write raises an event. An event reaches the artifact's own subscribers and every collection above it, up
to the root, so a subscription on one collection follows everything inside it. Each subscriber gets an event
only if it can read the artifact the event is about.

There are two ways to subscribe. A live subscription is best effort: it gets what happens while it is attached,
which suits a screen. A durable one reads forward from a cursor and moves it on only when it has handled what
it read, so nothing is lost across a disconnect. A durable subscriber can see an event twice and must handle
that.

## An example

One person makes a collection and a note inside it. A second person cannot find the note until a read grant on
the collection reaches it. Each update adds a signed version to the note's history.

```python example
import os
import tempfile
import uuid

from mantle.attenuation import Mask
from mantle.core.service import Core, NotFound
from mantle.core.store import GrantRow, Store

secret = os.urandom(32)
core = Core(Store(os.path.join(tempfile.mkdtemp(), "core.db")), lambda: secret)

ann = core.session("ann")
desk = ann.create(content_type="application/vnd.agience.collection+json", context={"title": "Desk"})
note = ann.create(content_type="text/markdown", context={"title": "Plan"},
                  content="Ship on Friday.", parent=desk["id"])
assert [item["id"] for item in ann.list(desk["id"])["items"]] == [note["id"]]

# Unreached reads as absent.
try:
    core.session("bob").read(note["id"])
    raise AssertionError("bob reached the note without a grant")
except NotFound:
    pass

# A read grant on the collection reaches the note through its containment edge.
core.store.put_grant(GrantRow(str(uuid.uuid4()), "bob", desk["id"], Mask.of(["read"]).code, "active"))
assert core.session("bob").read(note["id"])["content"] == "Ship on Friday."

# Each write is a signed version that names the one before it.
ann.update(note["id"], content="Ship on Monday.")
assert len(ann.chain(note["id"])) == 2
assert ann.read(note["id"])["content"] == "Ship on Monday."
```
