# Grants and sharing

Agience Mantle shares nothing by default. Every access is by an explicit grant, and a grant on a collection shares
everything inside it. This page covers what a grant holds, how it travels down a tree, how a deny narrows it and
how revoking it takes access away.

## What a grant holds

A grant names a grantee, a resource (an artifact) and a mask. The mask is a set of actions from CRUDEASIO:

| action | lets the grantee |
|---|---|
| create | make artifacts inside the resource, or place an existing one there (with read on that one) |
| read | read it |
| update | change it, archive it, or link from it |
| delete | delete it, or move it to Trash |
| evict | take out of it an artifact that was placed there |
| add | add to it, for a collection that takes additions |
| share | grant others what the grantee holds on it |
| invoke | run it, for an artifact that runs |
| admin | manage its grants |

Each action stands alone: read does not carry update, and update does not carry delete. A mask is either an
allow or a deny.

The person who makes a root artifact holds its one grant. An artifact made inside a collection gets no grant of
its own: it is reached through the collection.

## Grants travel down containment

A grant on a collection reaches every artifact the collection holds, and every artifact those hold, through the
containment edges between them. One grant on a top collection shares a whole tree, and an artifact added to that
tree later is shared the moment it is placed there.

Two actions travel only along the edge an artifact was made on: share and admin. An artifact placed into a second
collection is readable through it, but a person who may share that collection cannot share the placed artifact
on.

A named link between two artifacts carries no access at all.

## Deny before allow

A deny grant carries the actions it refuses. A deny on an artifact, or on any collection above it, beats every
allow the grantee holds, whatever the distance. Deny is how one artifact is kept out of a shared tree.

## Refused reads as absent

An artifact the grantee does not reach answers exactly as one that does not exist, for every action. A refused
read, a refused update and an unknown id give the same answer, so nobody learns that something is there by being
refused it.

## Revoke

Revoking a grant removes it. Access is decided for each request from the grants held then, so the next request
after a revoke no longer reaches anything the grant reached.

## An example

One person keeps a team collection with plans inside it. A read grant on the team collection lets a second person
read every plan, a deny keeps one plan private, and revoking the grant takes the rest away.

```python example
import os
import tempfile
import uuid

from mantle.attenuation import Mask
from mantle.core.service import Core, NotFound
from mantle.core.store import GrantRow, Store

secret = os.urandom(32)
core = Core(Store(os.path.join(tempfile.mkdtemp(), "core.db")), lambda: secret)
COLLECTION = "application/vnd.agience.collection+json"

ann = core.session("ann")
team = ann.create(content_type=COLLECTION, context={"title": "Team"})
plans = ann.create(content_type=COLLECTION, context={"title": "Plans"}, parent=team["id"])
budget = ann.create(content_type="text/markdown", context={"title": "Budget"}, content="Q1: 40k",
                    parent=plans["id"])
salaries = ann.create(content_type="text/markdown", context={"title": "Salaries"}, content="private",
                      parent=plans["id"])


def grant(grantee, resource, actions, allow=True):
    row = GrantRow(str(uuid.uuid4()), grantee, resource["id"], Mask.of(actions, allow=allow).code, "active")
    core.store.put_grant(row)
    return row


def reads(person, artifact):
    try:
        core.session(person).read(artifact["id"])
        return True
    except NotFound:
        return False


# One read grant on the top collection reaches everything below it.
shared = grant("bob", team, ["read"])
assert reads("bob", budget) and reads("bob", salaries)

# Read does not carry update, and the refusal reads as absent.
try:
    core.session("bob").update(budget["id"], content="Q1: 90k")
    raise AssertionError("a read grant allowed an update")
except NotFound:
    pass

# A deny on one artifact beats the allow above it.
grant("bob", salaries, ["read"], allow=False)
assert reads("bob", budget) and not reads("bob", salaries)

# Revoking the grant takes the whole tree away at the next request.
core.store.drop_grants([shared.id])
assert not reads("bob", budget)
```
