# MCP tools

Agience Mantle serves its store as Model Context Protocol tools at `/mcp` (Streamable HTTP, JSON-RPC 2.0), so any MCP client can read, write, search and share artifacts with no integration of its own. `mantle-mcp --data-dir DIR` serves the same tools over stdio for a desktop client. Each tool runs the same handler as its HTTP route, with the same grants and the same errors, and answers only with what the caller may read. This page is generated from the tool list the server answers `tools/list` with.

The core answers the artifact tools in process, so they run without a server:

```python example
import os
import tempfile

from mantle.core.artifacts import call
from mantle.core.service import Core
from mantle.core.store import Store

secret = os.urandom(32)
core = Core(Store(os.path.join(tempfile.mkdtemp(), "core.db")), lambda: secret)
me = core.session("ann")
COLLECTION = "application/vnd.agience.collection+json"

# create_artifact: a collection, a note inside it, and a log that grows.
desk = call(me, "create_artifact", {"content_type": COLLECTION, "context": {"title": "Desk"}})
note = call(me, "create_artifact", {"content_type": "text/markdown", "context": {"title": "Plan"},
                                    "content": "Ship on Friday.", "container_id": desk["id"]})
log = call(me, "create_artifact", {"content_type": "text/plain", "context": {"title": "Log"},
                                   "container_id": desk["id"]})

# get_artifact, then update_artifact naming the version it read.
got = call(me, "get_artifact", {"artifact_id": note["id"]})
assert got["content"] == "Ship on Friday."
call(me, "update_artifact", {"artifact_id": note["id"], "content": "Ship on Monday.",
                             "if_match": got["version"]})

# get_children and list_artifacts: what a collection holds, and the caller's top artifacts.
assert {a["id"] for a in call(me, "get_children", {"artifact_id": desk["id"]})["items"]} == {note["id"], log["id"]}
assert [a["id"] for a in call(me, "list_artifacts", {})["items"]] == [desk["id"]]

# append_to_artifact: text added to the end, searchable as it grows.
call(me, "append_to_artifact", {"artifact_id": log["id"], "text": "started"})
assert call(me, "get_artifact", {"artifact_id": log["id"]})["content"] == "started"

# search: what the caller can read that matches.
assert note["id"] in [hit["id"] for hit in call(me, "search", {"query": "Monday"})["results"]]

# A named link (create_artifact with a relationship), list_links and remove_links.
call(me, "create_artifact", {"container_id": note["id"], "relationship": "depends_on",
                             "source_artifact_id": log["id"]})
assert [k["id"] for k in call(me, "list_links", {"artifact_id": note["id"]})["items"]] == [log["id"]]
assert call(me, "remove_links", {"artifact_id": note["id"], "relationship": "depends_on"})["removed"] == 1

# delete_artifact: gone for good.
assert call(me, "delete_artifact", {"artifact_id": note["id"]})["deleted"] is True
```

The node answers whoami and the grant, queue and fork tools over `/mcp`. This example starts one from the package's own commands (`mantle-init-keys`, `mantle-token`, `mantle-serve`) and calls each. A bare node holds no queue type and no second shard, so the queue and fork tools are shown on an empty queue and an artifact with no fork:

```python example
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

bin_ = Path(sys.executable).parent
data = tempfile.mkdtemp()
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
url = "http://127.0.0.1:%d" % port
subprocess.run([bin_ / "mantle-init-keys", "--issuer", "http://localhost:%d" % port], cwd=data,
               check=True, capture_output=True)
token = subprocess.run([bin_ / "mantle-token", "--token-only", "--url", url], cwd=data, check=True,
                       capture_output=True, text=True).stdout.strip()
node = subprocess.Popen([bin_ / "mantle-serve", "--port", str(port)], cwd=data,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def http(method, path, body=None):
    req = urllib.request.Request(url + path, method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + token,
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read() or b"null")


def tool(name, arguments):
    # One MCP tools/call over HTTP: a result, or an error the tool answered with.
    out = http("POST", "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                "params": {"name": name, "arguments": arguments}})["result"]
    return out.get("isError", False), out.get("structuredContent", out)


try:
    for _ in range(120):
        try:
            urllib.request.urlopen(url + "/health", timeout=5)
            break
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.5)
    desk = http("POST", "/artifacts", {"name": "Desk",
                                       "content_type": "application/vnd.agience.collection+json"})

    # whoami: the caller's own ids.
    failed, me = tool("whoami", {})
    assert not failed and me["principal_type"] == "user" and me["user_id"]

    # issue_grant, list_grants, revoke_grant: read on the Desk for another person, then taken back.
    failed, grant = tool("issue_grant", {"resource_id": desk["id"], "grantee_type": "user",
                                         "grantee_id": "bea", "can_read": True})
    assert not failed, grant
    failed, listed = tool("list_grants", {"resource_id": desk["id"]})
    assert not failed and any(g.get("grantee_id") == "bea" for g in listed["result"]), listed
    failed, revoked = tool("revoke_grant", {"grant_id": grant["id"]})
    assert not failed and revoked["state"] == "revoked", revoked

    # claim_next: the Desk holds no work item, so there is nothing to claim. renew_lease,
    # release_claim and settle_claim act only on an item the caller holds, and refuse any other.
    failed, claimed = tool("claim_next", {"collection_id": desk["id"], "runtime": "docs"})
    assert not failed and not claimed.get("artifact"), claimed
    for name, extra in (("renew_lease", {}), ("release_claim", {}),
                        ("settle_claim", {"outcome": "done"})):
        failed, answer = tool(name, {"artifact_id": desk["id"], "runtime": "docs", **extra})
        assert failed, (name, answer)

    # list_forks: one node made every edit, so the Desk has no fork, and settle_fork refuses one
    # it does not hold.
    failed, forks = tool("list_forks", {"artifact_id": desk["id"]})
    assert not failed and forks["forks"] == [], forks
    failed, answer = tool("settle_fork", {"artifact_id": desk["id"], "origin": "elsewhere", "seq": 1})
    assert failed, answer
finally:
    node.terminate()
    node.wait(30)
```

## Tools

### list_artifacts

List artifacts the caller may act on, in id order — NOT newest first, and not by relevance to anything. This tool matches on nothing; use `search` to find something. Returns only what the caller's grants reach, so an artifact absent from this list may exist and simply not be visible.

| input | type | required | description |
|---|---|---|---|
| `content_type` | string | no | Exact MIME content_type filter. Omit for all. |
| `action` | string | no | CRUDEASIO action to filter by (read, create, update, …). |
| `limit` | integer | no | Page size. |
| `offset` | integer | no | How many authorized artifacts to skip. |

### get_artifact

Read one artifact by id, including its context and provenance. `version` is the tag `update_artifact` takes as `if_match` to write only over this version.

| input | type | required | description |
|---|---|---|---|
| `artifact_id` | string | yes |  |

### get_children

List the artifacts contained by a collection artifact. A page with more after it carries `next_cursor`: send it as `cursor` for the next page.

| input | type | required | description |
|---|---|---|---|
| `artifact_id` | string | yes |  |
| `content_type` | string | no | Exact MIME filter. |
| `limit` | integer | no | Page size. |
| `offset` | integer | no | How many children to skip. |
| `cursor` | string | no | The `next_cursor` of the page before: the next page starts right after the last member it showed, and costs what the first page does however deep it is. Not with `offset`. |
| `state` | string | no | `live` lists the members a reader works with; `archived` lists only the archived ones. A live listing skips archived members before any per-member work, so archiving finished members keeps it fast. |
| `with_links` | boolean | no | Give each item `links`: the typed links it holds, each `{relationship, id}`, leaving out any whose other end you may not read. |

### create_artifact

Store something in the lattice — a conversation, a note, a document — and get the stored artifact back, including the `id` to read it by. The creator receives an owner grant on it, so what you write here you can read and search for afterwards.
Omit `container_id` for a top-level artifact; supply it to file the artifact inside that collection instead — the caller needs create permission on it. Either way the artifact is live and immediately searchable, and later edits through `update_artifact` stay searchable: they rewrite the live version in place.
PASS `identity` WHEN THIS THING MAY BE STORED AGAIN — a file you will re-capture, a session you will extend, a note you will revise. It makes the write idempotent, so the second call updates the first artifact rather than leaving two copies with nothing marking which is current.

| input | type | required | description |
|---|---|---|---|
| `content` | string | no | The body to store. A whole conversation transcript is an ordinary value here, encrypted at rest. `search` matches every word of a `text/*` body. |
| `name` | string | no | Short human-readable label. |
| `description` | string | no | One-line summary, kept as the context's `description`. `search` matches its words. |
| `content_type` | string | no | MIME label for the content, e.g. `text/markdown`, the default. An opaque label — Mantle resolves it to no schema, and each `search` result carries it. A collection, a thing other artifacts are filed inside, is `application/vnd.agience.collection+json`. |
| `context` | string | no | Metadata beside the content, as a JSON OBJECT ENCODED IN A STRING — a string, not an object. Its `title`, `description` and `tags` entries are what `search` matches, with a text body. |
| `identity` | string | no | A stable name for the THING this artifact is of — `file:/repo/README.md`, `session:7c7bcb7b`, `decision:retry-policy`. Supplying it makes this call IDEMPOTENT: the id is derived from the name, so storing the same thing again updates that one artifact instead of creating a second copy, and you never have to remember an id to update it later. SUPPLY IT WHENEVER THE SAME THING WILL BE STORED MORE THAN ONCE. Without it every write mints a new artifact, and a store holding several copies of one document answers `search` with whichever copy scored best — which may be any of them, including a stale one. Scoped to you: the same name from a different principal is a different artifact. VALID WITH `container_id`, AND WORTH COMBINING. Filing your artifacts in one collection makes them share an origin root, which is the unit the encrypted index is keyed on, so a search reads one owner instead of one per artifact. Top-level artifacts are each their own root, which is correct for a collection itself and expensive for a hundred notes. |
| `container_id` | string | no | Artifact id of a collection to file this inside. Omit for a top-level artifact. |
| `source_artifact_id` | string | no | Link this existing artifact into `container_id` instead of writing a new one. The result is the linked artifact; nothing is created. |
| `relationship` | string | no | With `source_artifact_id`: the typed link's name, what the linked artifact is to `container_id`. A typed link is not a member and grants nothing. |
| `vector` | array | no | The semantic arm's ingress. Mantle NEVER EMBEDS, so the only way a vector reaches the vector arm is a writer handing one over on the write that produced the content it describes. Shape is validated (finite, bounded dimension, non-zero norm); quality never is — that would be a claim about someone else's model. Requires `space_id`. Omit both and the artifact is lexical-only, which is what every write did before. |
| `space_id` | string | no | Names the embedding space `vector` lives in — required whenever it is present, and it must equal the seeded AnchorSet's `model_id`. One node serves exactly one space; a vector in any other is refused with a 400 naming both. |
| `generation` | object | no | How this version was made, as its writer states it (model, tokens, wall time, effort, acting agent), each optional. Kept with this version only, and returned on its read. Fields: model, tokens_in, tokens_out, tokens_cache_read, tokens_cache_write, wall_ms (whole numbers, 0 or more), effort, agent; no other. |
| `model_id` | string | no | The model that made `vector`, kept with it and named on each `search` result it ranks. Omitted, the space names it. |

### append_to_artifact

Add text to the end of an artifact that grows as it is written, such as a transcript or a log. One call may carry many `chunks`. Each append is found by `search` once it returns, and is not a new version: History keeps one version when the artifact is finalised. `finalise: true` joins what was appended into the artifact's content and stops further appends; an append to a finalised artifact is refused.

| input | type | required | description |
|---|---|---|---|
| `artifact_id` | string | yes |  |
| `text` | string | no | The text to add after the last append. |
| `chunks` | array | no | Several texts to add in order, in one call. A stream sends what it buffered in about a second as one append, so a fast transcript stays well inside the request limit. |
| `finalise` | boolean | no | Join the appends into the content and stop further appends. |

### update_artifact

Partial update of an artifact or collection by id — only the fields you supply change, everything else is left as it was. Re-supply `vector` + `space_id` when the content the vector describes has changed: the semantic arm reindexes with the rest of the write, and omitting it leaves the old vector describing new content.
An edit rewrites the live version in place, so `search` finds the new content with no further step.

| input | type | required | description |
|---|---|---|---|
| `artifact_id` | string | yes |  |
| `content` | string | no | Replacement body. Re-indexed the same way a create is. |
| `state` | string | no | New lifecycle state: `"archived"` to retire an artifact, `"live"` to restore one. `"committed"` is a deprecated alias of `"live"`. |
| `context` | string | no | Metadata beside the content, as a JSON OBJECT ENCODED IN A STRING — same shape as `create_artifact`'s `context`. Immutable fields the schema protects are silently dropped from this update rather than refused. |
| `vector` | array | no | Replacement embedding. Requires `space_id` alongside it. |
| `space_id` | string | no |  |
| `model_id` | string | no | The model that made `vector`. |
| `generation` | object | no | How this version was made, as its writer states it (model, tokens, wall time, effort, acting agent), each optional. Kept with this version only, and returned on its read. Fields: model, tokens_in, tokens_out, tokens_cache_read, tokens_cache_write, wall_ms (whole numbers, 0 or more), effort, agent; no other. |
| `if_match` | string | no | Write only if the artifact is still at this `version` (from `get_artifact` or an earlier update), else the call fails 412 naming the current version and nothing is written. Of two writers holding one version, exactly one wins. `*` matches any stored artifact. |

### claim_next

Take the top pending item of a collection that you may work (first by its type's queue `order`, else highest `priority`; then oldest) and hold it under a lease. `where` narrows the claim to items whose context holds each field at its value (a field the type's queue names in its `filter`, such as a role). Needs update on the collection; an item whose `operator` names a Role artifact needs a grant on the collection named for that Role. Returns `{artifact, lease}`, or `{"claimed": null}` when there is no item for you. Of concurrent claimers exactly one takes each item. Renew with `renew_lease` every `lease.renew_every_s` seconds; a lease that ends puts the item back on the queue.

| input | type | required | description |
|---|---|---|---|
| `collection_id` | string | yes |  |
| `where` | object | no | Take only an item whose context holds each of these fields at its value, for example {"role": "reviewer"}. |
| `runtime` | string | no | Your runtime's name for itself (letters, digits, ._:-); a claim taken under it is renewed, released and settled only under it. |

### claim_item

Take this item of the collection's queue and hold it under a lease, as `claim_next` does. Fails 404 when it is not a work item of the collection, and 409 when it may not be taken now; the detail's `reason` says why: `claimed` (naming the holder and its lease), `not_pending`, `retry` or `role`. Of concurrent claimers of one item exactly one wins.

| input | type | required | description |
|---|---|---|---|
| `collection_id` | string | yes |  |
| `artifact_id` | string | yes | The item to claim, a member of the collection. |
| `runtime` | string | no | Your runtime's name for itself (letters, digits, ._:-); a claim taken under it is renewed, released and settled only under it. |

### renew_lease

Move your lease on an item you claimed forward. Fails 409 when you no longer hold it: the lease lapsed, and the item may now be someone else's.

| input | type | required | description |
|---|---|---|---|
| `artifact_id` | string | yes |  |
| `runtime` | string | no | Your runtime's name for itself (letters, digits, ._:-); a claim taken under it is renewed, released and settled only under it. |

### release_claim

Return an item you hold to `pending`, so the next claim may take it. Fails 409 when you do not hold it.

| input | type | required | description |
|---|---|---|---|
| `artifact_id` | string | yes |  |
| `runtime` | string | no | Your runtime's name for itself (letters, digits, ._:-); a claim taken under it is renewed, released and settled only under it. |

### settle_claim

Finish an item you hold, inside its lease. `done` marks it done and keeps `result` on it; `failed` returns it to `pending`, claimable again after `retry_after_s` seconds, and keeps `result` as its `last_error`. Fails 409 when you do not hold it or its lease ran out. A handler may run again for the same item (delivery is at least once), so make its effects idempotent per item id.

| input | type | required | description |
|---|---|---|---|
| `outcome` | string | yes | done: the item is finished; failed: back on its queue for another try. |
| `result` | any | no | done: the item's result, kept on it; failed: why, kept as its `last_error`. |
| `retry_after_s` | number | no | failed only: seconds before the item may be claimed again; at once when none. |
| `artifact_id` | string | yes |  |
| `runtime` | string | no | Your runtime's name for itself (letters, digits, ._:-); a claim taken under it is renewed, released and settled only under it. |

### delete_artifact

Delete an artifact or collection by id. There is no undo: its content, every earlier version, its links and its search entries are erased (content another artifact shares is kept). The answer names what was deleted and what was kept.
If this is a collection with members, a member reachable only through it is deleted with it; one another collection still holds is kept there.

| input | type | required | description |
|---|---|---|---|
| `artifact_id` | string | yes |  |

### list_forks

The versions of an artifact another shard wrote apart from this one and not yet settled: each with `origin` and `seq`, who wrote it and when, the version it was written over (`parent`), and its context and content. Needs read on the artifact.

| input | type | required | description |
|---|---|---|---|
| `artifact_id` | string | yes |  |

### settle_fork

Write the version that settles the fork `origin`/`seq` of an artifact: the current version with `content` and `context` as given (each kept when absent), naming both versions as its parents, so every shard applies it. Needs update on the artifact.

| input | type | required | description |
|---|---|---|---|
| `origin` | string | yes | The fork's origin, from the forks list. |
| `seq` | integer | yes | The fork's seq, from the forks list. |
| `content` | string | no | The settled body; the current one when absent. |
| `context` | object | no | The settled context; the current one when absent. |
| `artifact_id` | string | yes |  |

### list_links

The typed links at an artifact: `out` the links it holds, `in` the links that point at it, `both` (the default) the two. Each item is the artifact at the other end, with `relationship` and `direction`. Only what you may read is listed.

| input | type | required | description |
|---|---|---|---|
| `artifact_id` | string | yes |  |
| `direction` | string | no |  |
| `relationship` | string | no | Only links with this name (and its `name.` sub-names), or `*` for every link. |
| `limit` | integer | no |  |
| `offset` | integer | no |  |

### remove_links

Remove the typed links the artifact holds with this relationship (and its `name.` sub-names). No member is detached and nothing linked is archived. Needs evict on the artifact.

| input | type | required | description |
|---|---|---|---|
| `artifact_id` | string | yes |  |
| `relationship` | string | yes |  |

### search

Find the artifacts you can read, your own and those shared with you, that match a plain query, best first, each with its text, type, collection, author, last change and, when a query `vector` ranked it, its embedding's model.

| input | type | required | description |
|---|---|---|---|
| `query` | string | yes | What to look for, in plain words. |
| `size` | integer | no | The most results to answer. |
| `vector` | array | no | The query embedded by your own model, in `space_id` (Mantle never embeds). The artifacts nearest it join those the words find, and it orders every one with an embedding in that space; the rest follow. |
| `space_id` | string | no | The space `vector` is in: only embeddings of the same space are compared. |

### whoami

The caller's own ids: the principal it acts as, that principal's kind, and the person behind it (none for a grant key, which is its own principal). The same answer as GET /credentials/whoami.

### list_grants

With `resource_id`: every grant on that artifact or collection (user, group, invite and key grants, active or revoked, each with its grantee and its actions); needs admin on it (its creator holds it). Without it: what is shared with you, the active grants that reach you or your groups, made by someone else, newest first, each with the resource and who granted it.

| input | type | required | description |
|---|---|---|---|
| `resource_id` | string | no |  |

### list_read_receipts

The reads others made of a collection's content through a grant, newest first: who read which artifact, and when, with nothing of what they asked. Needs admin on the collection (its creator holds it). Page back with `before`, the last id.

| input | type | required | description |
|---|---|---|---|
| `resource_id` | string | yes |  |
| `limit` | integer | no |  |
| `before` | integer | no |  |

### issue_grant

Grant a person, a provider group or an invite access to an artifact or collection. A user or group grant needs admin on the resource and is narrowed to what you hold; an invite needs share or admin and answers with its claim link. Name the actions with `role` (see GET /grants/roles) or the `can_*` flags. The grantee reaches the resource from the next check on. Made by an agent for a person, it goes through only on their signed `permission_slip` for this request; without one it is asked in their Inbox and refused with `slip_required`.

| input | type | required | description |
|---|---|---|---|
| `resource_id` | string | yes |  |
| `can_create` | boolean | no |  |
| `can_read` | boolean | no |  |
| `can_update` | boolean | no |  |
| `can_delete` | boolean | no |  |
| `can_invoke` | boolean | no |  |
| `can_add` | boolean | no |  |
| `can_share` | boolean | no |  |
| `can_admin` | boolean | no |  |
| `can_evict` | boolean | no |  |
| `effect` | string | no |  |
| `grantee_type` | string | no | `user`, `group` or `invite`. |
| `grantee_id` | string | no | The user id, or the provider group's name. Omitted for an invite. |
| `grantee_issuer` | string | no | A person's issuer; grantee_id is then their email or subject there. |
| `group_authority` | string | no | A group's issuer tenant; yours when omitted. |
| `target_entity` | string | no | An invite's target, such as an email address. |
| `target_entity_type` | string | no |  |
| `target_digest` | string | no |  |
| `max_claims` | integer | no | How many times an invite may be claimed; once when omitted. |
| `requires_identity` | boolean | no |  |
| `name` | string | no |  |
| `notes` | string | no |  |
| `expires_at` | string | no | ISO 8601; never when omitted. |
| `state` | string | no |  |
| `role` | string | no |  |
| `grant_id` | string | no |  |
| `proof` | string | no |  |
| `permission_slip` | string | no | An agent's share: the person's signed permission slip for this request, as JSON. |
| `via_person` | string | no | A share to a person: the person artifact. |
| `via_link` | string | no | A share to a person: the caller's own same-as link that joins this grantee's verified sign-in to the person. |
| `preview` | string | no |  |
| `message` | string | no | A personal note for the invite mail, at most 500 characters. It arrives as plain text: anything in it shaped like a link is rewritten so no mail client links it. |

### revoke_grant

Revoke a grant, grant key or bundle member by id. Needs admin on its resource, or only that you made it for a pending invite. The grantee loses the access from the next check on.

| input | type | required | description |
|---|---|---|---|
| `grant_id` | string | yes |  |
