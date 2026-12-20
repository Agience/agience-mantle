# HTTP API

Every operation Agience Mantle serves over HTTP, generated from the schema it serves at `/openapi.json`. A request carries an OAuth bearer token, or a DPoP-bound one, in its Authorization header. A request with no credentials is answered as an anonymous person, so an artifact the caller cannot read answers 404, exactly as one that does not exist.

The schema itself is the machine-readable form of this page:

```python example
from fastapi.testclient import TestClient

from mantle.main import app

schema = TestClient(app).get("/openapi.json").json()
assert "/artifacts/trash" in schema["paths"]
```

## Artifacts

### POST /artifacts

Create an artifact.

One create path for everything, because a collection is just an artifact with child edges. Omit `container_id` for a top-level artifact; supply it to also edge the new artifact into that collection. A `vector` + `space_id` pair rides the write into the semantic arm.

Body: application/json, `CreateArtifactRequest`.

Responses: `200` `ArtifactResponse`, `201` `ArtifactResponse`, `400`, `401`, `403`, `404`, `409`, `413`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/batch

Batch Fetch Artifacts.

Batch fetch artifacts by IDs across all containers.

Body: application/json, `BatchFetchRequest`.

Responses: `200` `PageResponse`, `401`, `404`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/memberships

Read or change where artifacts are held.

Put the artifacts in each `add` container and take them out of each `remove` container,
then answer where they are held. `held` (with `cleared`) states the end result instead, as a
picker does. With none of these, it only answers.

Each change is checked as its own call would be: adding links the artifact as
`POST /artifacts` with `source_artifact_id` does, removing detaches it as
`DELETE /artifacts/{container}/children/{member}` does. A refused change is listed in
`failed` and the rest go ahead. An artifact the caller may not read is left out.

Body: application/json, `MembershipRequest`.

Responses: `200` `MembershipResponse`, `401`, `422` `HTTPValidationError`, `500`.

### GET /artifacts/platform-operators

Which operators the platform provides.

Every operator the platform provides, by id and slug, with the persona tool it runs and whether the caller may invoke it. They are derived on this node, not read from any card, so an operator someone shares cannot pass for the platform's by what it says about itself; and a persona tool one of them runs is reached directly only by a caller who may invoke it (Crystal reads this to decide).

Responses: `200` `PlatformOperatorsResponse`, `401`.

### POST /artifacts/recall

Recall artifacts.

The one retrieval surface. Ordered and hydrated by default; `candidates: true` returns the same narrowed candidate set instead, unordered and unhydrated, for an external flavor to rank within. Both modes share this handler so authorization AND narrowing resolve identically. `query_text` NARROWS — its terms select which artifacts carry them — and `vector` + `space_id` RANKS what survives, by cosine. Either alone is a complete request. Text with no vector returns the narrowed set ordered by how much of the query each hit matched, with `ordering: "coverage"` and an integer stem count as each `score`; a cosine also needs a provisioned AnchorSet, so a node without one answers the same way. `field:value` in `query_text` narrows the result before retrieval, for a known filterable field only — any other word searches as an ordinary term. A known field carrying an operator it cannot take is a 400 naming it.

Body: application/json, `ArtifactRecallRequest`.

Responses: `200` `object`, `400`, `401`, `403`, `422` `HTTPValidationError`, `500`, `503`.

### GET /artifacts/store-keys

Store Keys.

The context keys the store owns: the mint's record, the rung, the content address and the
upload bookkeeping. An editor shows them read-only. Declared before `/{artifact_id}` so the
path is not read as an id.

Responses: `200` `StoreKeysResponse`, `401`, `500`.

### GET /artifacts/trash

List the caller's Trash.

Every artifact the caller moved to Trash, most recently trashed first, each with `purge_after`: when it is deleted for good. Restore one with `POST /{id}/untrash`; delete one now with `DELETE`.

Responses: `200` `PageResponse`, `401`.

### GET /artifacts/visible

List artifacts the caller may act on.

The flat-list affordance: everything reachable through the caller's light cone, without needing a parent id. Paginated over the authorized set in id order, and hydrated a page at a time — an unbounded list here grows with the caller's whole grant reach. An absent artifact may exist and simply not be visible.

| parameter | in | required | description |
|---|---|---|---|
| `content_type` | query | no | Filter by exact content_type (MIME); repeat it to list artifacts of any of several types in one answer. Omit to list every accessible artifact. The filter is applied before the page is taken, so `items` is a page of the filtered set and `total` is the filtered count. Decide whether to continue from `has_more` rather than from the number of items, since `total` is `null` where the count is genuinely unknown. |
| `action` | query | no | CRUDEASIO action to filter by. Returns only artifacts the caller may perform this action on. Defaults to 'read' (everything visible). Use 'create' to list collections an artifact may be assigned into — read-only platform collections are excluded. Permitted values, published as this parameter's enum: create, read, update, delete, evict, invoke, add, share, admin. |
| `order` | query | no | `id` pages in id order. `created` pages oldest first, and needs `content_type`: the typed index carries the time, so nothing is hydrated to sort. `changed` is the feed: what changed in the signed-in person's light cone, newest first, across every collection they reach, each item with `why`, the collection that brings it in; page on with `cursor` (the `next_cursor` before), with no `content_type` needed (Pharos design/feed.md). |
| `sort` | query | no | A field to page by, lowest first, then oldest first, then by id: the artifact's own field, else its context's. `-field` pages it highest first. An artifact without the field comes last. Needs `content_type`, and wins over `order`. |
| `limit` | query | no | Page size. |
| `offset` | query | no | How many authorized artifacts to skip. |
| `cursor` | query | no | Page by cursor: empty for the first page, then the `next_cursor` the page before answered. Needs `content_type`, and wins over `offset`. The page is read from the type's index onward and only it is authorized, so a deep page costs what the first does; `total` is null. |
| `bodies` | query | no | `false` lists each artifact without its stored body: no body is read or opened, and `content` comes back empty. For a caller that reads names and context only. |

Responses: `200` `PageResponse`, `400`, `401`, `422` `HTTPValidationError`.

### GET /artifacts/{artifact_id}

Read Artifact.

Read a single artifact by ID.

The first authorized read can index the artifact: under `MANTLE_LAZY_INDEX` a latent vertex is
materialized on first genuine access, so the read that finds it is the write that makes it
searchable. A no-op once materialized, and a no-op with lazy indexing off.

The response also carries two computed fields that are not stored: `has_children` and
`child_count`, resolved per read from the containment index.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |

Responses: `200` `ArtifactDetailResponse`, `401`, `404`, `422` `HTTPValidationError`, `500`.

### PATCH /artifacts/{artifact_id}

Update an artifact.

Partial update. Re-supply `vector` + `space_id` when the content the vector describes has changed — the vector arm reindexes with the rest of the write.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |
| `If-Match` | header | no | Write only if the artifact is still at this `ETag` (from a read or an earlier update); 412 otherwise. |

Body: application/json, `UpdateArtifactRequest`.

Responses: `200` `ArtifactResponse`, `400`, `401`, `404`, `412`, `413`, `422` `HTTPValidationError`, `500`.

### DELETE /artifacts/{artifact_id}

Delete Artifact.

Delete an artifact — destroying or detaching what it contains.

The artifact is erased, not hidden: its current version and every earlier one, the content
blob each held, its embeddings, its edges and its search-index entries
(`services/artifact_erasure`). A blob another artifact still references is kept and counted
in `kept.shared_blobs`. What stays is named in `remains` and holds no content.

This route does not archive. `STATE_ARCHIVED` is set in exactly one place,
`update_workspace`, so archiving an artifact is `PATCH {"state": "archived"}`.

If this artifact is a collection (top-level or nested) with members, those members are
DETACHED — evicted, not destroyed — unless ``cascade=true`` is passed, in which case a
member reachable only through this collection is destroyed outright and one still reachable
through another collection is evicted from this one only. Same rule either way: `rmdir`
refuses a non-empty directory by default, `rm -r` does not.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |
| `cascade` | query | no | Destroy members instead of detaching them. Defaults to `false`, which evicts the members of a collection — they survive, detached. With `true`, a member reachable only through this collection is destroyed outright, while one also reachable through another collection is evicted from this one. `rmdir` refuses a non-empty directory by default; `rm -r` does not. |

Responses: `200` `DeleteArtifactResponse`, `401`, `404`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/{artifact_id}/adopt

Adopt the numbers in a collection's titles.

For an import into a collection numbered by this provider: each artifact whose ruled field is empty and whose title matches `pattern` takes the number in its title, and the provider's `last` becomes the highest. Two artifacts with one number refuse the whole run (409, listing them). `dry_run` (the default) returns the changes and writes nothing. Needs `update` on the provider and on the collection.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |

Body: application/json, `AdoptNumbersRequest`.

Responses: `200` `AdoptNumbersResult`, `400`, `401`, `404`, `409`, `422` `HTTPValidationError`, `500`.

### GET /artifacts/{artifact_id}/children

List a container's members.

Universal container model: any artifact may have children. Paginated — a collection has no bounded size, and the per-child membership enrichment below costs a query each. `total` is always `null` here. The authorized count is knowable only by authorizing every member, and each authorization is several queries, so reporting a number would make one page of an N-member collection cost N of them whatever `limit` said. Page with `has_more` rather than by arithmetic on `total`. Cost scales with how much of this container you may read rather than with its size: members are authorized a page at a time until the page is full. `has_more` means another member you may read exists, rather than merely that more members exist, so a page is short only when it is genuinely the last one. Both follow from the same rule: a short page would let you count, by arithmetic, the members you are not permitted to see. Order is the container's own child order — the ascending `order_key` on each membership edge, which is what `PATCH /artifacts/{artifact_id}/children/order` writes. It is stable across calls while nobody reorders. There is no `sort` parameter because the order is a property of the container rather than of the query. Page by `cursor`: each page of members returns `next_cursor`, and sending it back starts the next page right after the last member shown, so a page deep in a large container costs what the first one does. `offset` still works and costs every member before it.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The CONTAINER this operation acts on — every artifact can hold others, so this is an ordinary artifact id. The operation applies to what it holds, not to the artifact itself. Accepts a version id or a root id. |
| `content_type` | query | no | Filter the children by exact content_type (MIME). Omit to list every child. The filter is applied before the page is taken, so `items` is a page of the filtered set and `total` is the filtered count. Decide whether to continue from `has_more` rather than from the number of items, since `total` is `null` where the count is genuinely unknown. |
| `workspace_id` | query | no | Deprecated and ignored: there are no draft children to include. Accepted so a client that still sends it gets the same listing. |
| `state` | query | no | `live` (the default) lists the members a reader works with. `archived` lists only the archived ones, homed here or linked in, so they can be found and restored: default views and recall read past them. |
| `limit` | query | no | Page size. |
| `offset` | query | no | How many children to skip. |
| `cursor` | query | no | The `next_cursor` of the page before: the next page starts right after the last member that page showed. Not with `offset` or `links`. |
| `links` | query | no | Deprecated: use `GET /artifacts/{artifact_id}/links?direction=out`, which returns the same items. List the artifact's typed links instead of its members: `*` for every link, or a relationship's name (a name followed by `.` matches its sub-names, so `step1` lists `step1.collection_id`). Each item carries its `relationship`. Each linked artifact is shown only to a reader who may read it. |
| `with_links` | query | no | Give each item `links`: the typed links it holds, each `{relationship, id}` with the id of the artifact at the other end. A link whose other end the reader may not read is left out. One read for the page, so a client that follows links across a collection lists it once. |

Responses: `200` `PageResponse`, `401`, `404`, `422` `HTTPValidationError`, `500`.

### PATCH /artifacts/{artifact_id}/children/order

Reorder Children.

Reorder children of any artifact (any container).

To move members, send `move_ids` and `before_id`: the named members move, in the order
given, to sit just before `before_id` (last when it is omitted), and no other member's key
changes. To restate the order, send the complete membership as `ordered_ids`, which is applied as a sequence rather than as a
specification of the whole order: `reorder_collection_artifacts` assigns monotonically
increasing `order_key`s along the ids you send, starting at `after_key(None)` (`"U"`), and a
member you do not name keeps the key it already has. The listing sorts by `order_key`, so a
partial list gives the named ids a fresh ascending run and lets the result interleave with
the rest. That is deterministic, and it is not predictable without reading the key
arithmetic — a partial list means neither "move these and leave the rest alone" nor "these
first, the rest after".

Authorization is container-level: `update` on the container, with no per-child check,
because reordering touches only the membership edges' sort keys and reads no member content.
A cascade delete asks the stronger question, because the same grant would destroy members.

The route does not become an existence oracle: its refusal says ids "do not exist or are not
members of this container" without saying which.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The CONTAINER this operation acts on — every artifact can hold others, so this is an ordinary artifact id. The operation applies to what it holds, not to the artifact itself. Accepts a version id or a root id. |

Body: application/json, `ReorderRequest`.

Responses: `200` `ReorderResponse`, `401`, `404`, `409`, `422` `HTTPValidationError`, `500`.

### DELETE /artifacts/{artifact_id}/children/{child_id}

Remove a member from a container.

Detach a member from a container without hard-deleting the root.

Both ids are in the path, container first, so the request carries no body. HTTP gives a
`DELETE` body no defined semantics and intermediaries are permitted to drop it, so naming the
container in the body would put a required field on a carrier that may not arrive.

Authorizes `evict` on the container rather than `delete` on the member for a secondary edge:
detaching is a container operation and the member survives it. Detaching a member from the
container it was created in removes its creation edge, which deletes it at Origin, so that asks
`delete` on the member (or Admin on the container), as a cascade delete does. The check is the
write's own (`workspace_service.remove_artifact_from_container`).

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The CONTAINER this operation acts on — every artifact can hold others, so this is an ordinary artifact id. The operation applies to what it holds, not to the artifact itself. Accepts a version id or a root id. |
| `child_id` | path | yes | The artifact to DETACH — the member. The container it is detached FROM is the first path segment, and `evict` is checked against that container rather than against this id: detaching is a container operation and the member survives it. Accepts a version id or a root id. |

Responses: `200` `RemoveItemResponse`, `401`, `404`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/{artifact_id}/claim

Claim the next item of a collection's queue.

Take the top pending item of the collection the caller may work (highest `priority`, then oldest) and hold it under a lease. Needs `update` on the collection; an item whose `operator` names a Role artifact needs a grant on the collection, allowing update, named for that Role. Answers the item and its lease, or 204 when there is none. Of concurrent claimers exactly one takes each item, on the node that holds the collection. Renew the lease with `POST /{id}/lease` before it ends; one that ends returns the item to the queue and announces `queue.lease_lapsed`.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The CONTAINER this operation acts on — every artifact can hold others, so this is an ordinary artifact id. The operation applies to what it holds, not to the artifact itself. Accepts a version id or a root id. |
| `X-Agience-Runtime` | header | no | The caller's runtime: letters, digits and ._:- (at most 80). A claim taken under it is renewed, released and settled only under it. |

Responses: `200` `QueueClaim`, `204`, `401`, `404`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/{artifact_id}/claim/{item_id}

Claim one named item of a collection's queue.

Take this item of the collection's queue, the one the caller was shown, and hold it under a lease. Needs what `POST /{id}/claim` needs. 404 when the item is not a work item of the collection. 409 when it may not be taken now; the detail says why (`reason`): `claimed` names the holder and its lease, `not_pending`, `retry` or `role`. Of concurrent claimers of one item exactly one wins.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The CONTAINER this operation acts on — every artifact can hold others, so this is an ordinary artifact id. The operation applies to what it holds, not to the artifact itself. Accepts a version id or a root id. |
| `item_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |
| `X-Agience-Runtime` | header | no | The caller's runtime: letters, digits and ._:- (at most 80). A claim taken under it is renewed, released and settled only under it. |

Responses: `200` `QueueClaim`, `401`, `404`, `409`, `422` `HTTPValidationError`, `500`.

### GET /artifacts/{artifact_id}/content

Get Artifact Content.

Proxied content download — Mantle streams the artifact's stored bytes,
**decrypting on the byte path**. The object store never yields plaintext and is
invisible to callers (no presigned S3 URL). Requires read access.

Local CAS first, object store behind it — the one tiered path, so this finds what a write on
a node with no object store stored, and still pulls through and sha256-verifies against the
mirror on a node that has one.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |
| `disposition` | query | no | How a browser should treat the body when the artifact carries a filename. `attachment` downloads it; `inline` renders it in place. Ignored when there is no filename, because `Content-Disposition` is only sent with one. |
| `check_source` | query | no | For an artifact held by reference: fetch the source once and report whether its bytes still hash to `source_sha256`, as `reference_state`. The check changes nothing the artifact holds. Ignored for an artifact with stored bytes. |

Responses: `200`, `304`, `401`, `404`, `422` `HTTPValidationError`, `500`.

### PUT /artifacts/{artifact_id}/content

Put Artifact Content.

Proxied content upload — Mantle receives the bytes and **encrypts them on the
byte path** before storing them (no presigned S3 PUT; storage never receives plaintext).
Requires update access. This is the target of `upload-initiate`. A credential takes no bytes:
its secret is sent as its `content` on PATCH, which seals it to its personas.

**Local first, mirror second.** The bytes land in this node's own encrypted CAS — the same
`TieredContentStore` the ingest path writes and `shard/content_tier.py` drains — and then, on a
node that has one, in the object store as well. A node with no object store is a complete
configuration: the write succeeds, nothing warns, and nothing queues waiting for a mirror that
does not exist.

**A mirror this node has and cannot reach is the middle case, and it is recorded.** The
response is unchanged — the bytes are local, verified and readable, and the request has
genuinely succeeded — but the mirror leg is still owed, and without a durable note of that the
content stays reachable here and nowhere else, forever. `_record_mirror_pending` puts that note
on the store's own work pool. A permanent refusal (the store answered, and said no) is logged
rather than queued: a retry of a byte-identical request gets a byte-identical answer.

**Idempotent by content address.** A re-upload of identical bytes is decided against
`sha256(body)`, so it re-encrypts nothing, writes nothing and creates no duplicate.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |

Body: application/octet-stream, `string`.

Responses: `200` `PutContentResponse`, `400`, `401`, `404`, `413`, `422` `HTTPValidationError`, `500`.

### GET /artifacts/{artifact_id}/content-url

Whether this artifact has content, and the path that serves it.

Where this artifact's bytes can be fetched from — a path on THIS node, not a signed URL.

Nothing here is signed and nothing here is an absolute URL: the value returned is the
caller's own `GET /artifacts/{id}/content` path.

Signing is not possible on this design. Object storage holds ciphertext only, so a presigned
link would hand out bytes no client can read — the decrypt happens on the byte path inside
this node, which is why the download is proxied rather than redirected.

The one fact this endpoint carries that a caller could not construct for itself is whether
content exists at all, reported as `200` versus `404`.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |

Responses: `200` `ContentUrlResponse`, `401`, `404`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/{artifact_id}/finalise

Finalise a stream.

Join the stream's segments, in append order, into its content, and fix its hash:
`context.stream` becomes `{state: "final", segments: N, sha256}`, the SHA-256 of that
content, and is returned with the stream's id. Finalising a finalised stream changes
nothing and returns the same.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |

Body: application/json, `FinaliseStreamRequest`.

Responses: `200` `StreamFinalised`, `401`, `403`, `404`, `422` `HTTPValidationError`, `500`.

### GET /artifacts/{artifact_id}/forks

List an artifact's forks.

The versions of this artifact another shard wrote apart from this one, not yet settled: each with its origin and seq, who wrote it and when, the version it was written over (`parent`), and its context and content. Needs `read` on the artifact.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |

Responses: `200` `ForksResponse`, `401`, `404`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/{artifact_id}/forks/settle

Settle a fork.

Writes the version that settles the fork `origin`/`seq`: the current version with `content` and `context` as given, naming both versions as its parents, so every shard applies it over either. Its content is sealed as any edit is. Needs `update`; 404 when the artifact has no such fork.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |

Body: application/json, `SettleForkRequest`.

Responses: `200` `ArtifactResponse`, `401`, `404`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/{artifact_id}/lease

Renew the caller's lease on a claimed item.

Move the lease the caller holds on this item forward. 409 when the caller does not hold it (it lapsed, or another claimer holds it). A renewal does not change the item's version and is not announced.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |
| `X-Agience-Runtime` | header | no | The caller's runtime: letters, digits and ._:- (at most 80). A claim taken under it is renewed, released and settled only under it. |

Responses: `200` `QueueRenewal`, `401`, `404`, `409`, `422` `HTTPValidationError`, `500`.

### GET /artifacts/{artifact_id}/links

List an artifact's links, both ways.

The typed links at an artifact: `out` lists the links it holds, `in` the links that point at it, `both` (the default) the two. Each item is the artifact at the other end, with `relationship` (the link's name) and `direction` (`in` or `out`). Containment and `context` are not links and are not listed; archived and trashed ends are not listed. Results are filtered by read: an artifact you may not read is neither shown nor counted, so `total` is always `null` and the page is filled as `children` fills it; page with `has_more`. A link grants nothing: listing one gives no access to the artifact at its other end. Ordered by direction, then relationship, then id, so pages are stable.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |
| `direction` | query | no | `out`: links this artifact holds. `in`: links that point at it. `both`: the two. |
| `relationship` | query | no | Only links with this name, or `*` (the default) for every link. A name followed by `.` matches its sub-names, so `step1` lists `step1.collection_id`. |
| `limit` | query | no | Page size. |
| `offset` | query | no | How many links to skip. |

Responses: `200` `PageResponse`, `401`, `404`, `422` `HTTPValidationError`, `500`.

### DELETE /artifacts/{artifact_id}/links/{relationship}

Remove an artifact's typed links.

Removes the artifact's links named `relationship`, and those under it (`step1` removes `step1.collection_id`). Only links: no member is detached and nothing linked is archived, since a link is not a home. Needs `evict` on the artifact, as detaching a member does.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact the links hang from. |
| `relationship` | path | yes | The links' relationship, or a prefix of their names. |

Responses: `200` `LinksRemovedResponse`, `401`, `404`, `422` `HTTPValidationError`.

### POST /artifacts/{artifact_id}/move-check

Ask whether a workflow move would be allowed.

Answers whether `PATCH /artifacts/{artifact_id}` setting the type's workflow field to `to` would be allowed, and the refusal it would answer when not, from the same guard code the write runs. Nothing is written and no event is sent. Asked with the same rights the write needs (update on the artifact).

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |

Body: application/json, `MoveCheckRequest`.

Responses: `200` `MoveCheckResponse`, `401`, `403`, `404`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/{artifact_id}/release

Give a claimed item back to its queue.

Return the item the caller holds to `pending`, so the next claim may take it. 409 when the caller does not hold it.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |
| `X-Agience-Runtime` | header | no | The caller's runtime: letters, digits and ._:- (at most 80). A claim taken under it is renewed, released and settled only under it. |

Responses: `200` `QueueRelease`, `401`, `404`, `409`, `422` `HTTPValidationError`, `500`.

### PUT /artifacts/{artifact_id}/retention

Set when an artifact expires.

Sets the time the expiry run erases the artifact, as a delete erases it: every version, its content blobs, embeddings, edges and index entries. The run goes hourly, so an expired artifact is erased within the hour. `expires_at: null` clears it. Needs `delete` on the artifact, since an expiry is a delete set for later.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |

Body: application/json, `RetentionRequest`.

Responses: `200` `RetentionResponse`, `401`, `403`, `404`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/{artifact_id}/segments

Append a segment to a stream.

Append to the stream `artifact_id`: a segment holding `text`, its times and its own vector,
or the `chunks`, each a segment, in order. The stream itself is not rewritten; the first append
marks it `context.stream.state: "open"`. A finalised stream refuses appends (409). A node only
the core holds keeps its segments on itself (`core.service.Session.append_many`).

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |

Body: application/json, `AppendSegmentRequest`.

Responses: `201` `ArtifactResponse`, `400`, `401`, `403`, `404`, `409`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/{artifact_id}/settle

Finish a claimed item: done, or failed back to its queue.

The holder finishes its claim, inside its lease. `done` marks the item done and keeps its `result`; `failed` returns it to `pending`, claimable again after `retry_after_s`, and keeps the `result` as its `last_error`. Both move the item's version and announce `artifact.updated`. 409 when the caller does not hold the claim, or its lease ran out.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |
| `X-Agience-Runtime` | header | no | The caller's runtime: letters, digits and ._:- (at most 80). A claim taken under it is renewed, released and settled only under it. |

Body: application/json, `QueueSettle`.

Responses: `200` `QueueSettled`, `400`, `401`, `404`, `409`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/{artifact_id}/trash

Move an artifact to Trash.

Archive the artifact and put it in the caller's Trash, where it stays for `RETENTION_DAYS` (30) and is then deleted. Needs `delete`. An artifact that is already archived goes to Trash as it is, and its restore returns it archived. Restore it with `POST /{id}/untrash`.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |

Responses: `200` `ArtifactResponse`, `401`, `404`, `409`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/{artifact_id}/untrash

Restore an artifact from Trash.

Undo a move to Trash: the artifact returns to the state it had before, live or archived, and leaves the Trash. Needs `update`. 409 when it is not in Trash.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |

Responses: `200` `ArtifactResponse`, `401`, `404`, `409`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/{artifact_id}/upload-initiate

Upload Initiate.

Initiate an S3 upload for an artifact.

The artifact_id here is the *container* (workspace) the upload belongs to.
Delegates to workspace_service.initiate_upload_and_create_artifact.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |

Body: application/json, `UploadInitiateRequest`.

Responses: `200` `UploadInitiateResponse`, `401`, `404`, `422` `HTTPValidationError`, `500`.

### PATCH /artifacts/{artifact_id}/upload-status

Upload Status.

Update upload progress or mark complete/failed.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |

Body: application/json, `UploadStatusRequest`.

Responses: `200` `ArtifactResponse`, `400`, `401`, `404`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/{artifact_id}/use

Use Credential.

A credential's secret, handed to the persona that will use it, sealed to that persona's key.

Use is Invoke, and it takes two ordinary grants:

- **The caller holds Invoke** on the credential (and on the card it is used for). Invoke
  releases no key.
- **The persona's own principal holds Read** on its credential, granted by the collection's
  Admin when the credential is shared with the persona.

The secret was sealed to the persona's enrolled key when it was written (`persona_sealed`),
bound to the credential's id. Mantle hands that sealed copy over without opening anything: it
checks both grants by grant alone, reads the card and the credential as stored for their type
and id only, acts as no persona, mints no delegation for one, and opens no key. The persona
opens it with its own key; which card it serves, and that the card names this credential, is
the persona's own reading of the card.

The request is the persona's own: a delegation it obtained signing with its own enrolled key
(`act.iss`), whose subject is the caller. A person's own token, a grant key, an MCP client, or
a delegation the shared `chorus` identity asked for is refused.

Mantle's checks are its own word, and a persona opens nothing on that alone (review 21, F1):
the answer also carries Origin's signed verdict (`verdict`), which Origin gives after its own
walk of its replica, on the persona's delegation as the acting credential. It binds the persona,
the subject, the delegation's `jti`, the credential, the card and the grants that decided it
(`prism.trust.use_verdict`). No Origin, or Origin's refusal, and no sealed copy is returned.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |

Body: application/json, `CredentialUseRequest`.

Responses: `200` `CredentialUseResponse`, `401`, `403`, `404`, `422` `HTTPValidationError`, `500`.

### GET /artifacts/{artifact_id}/versions

List an artifact's versions.

The versions on this artifact's line, newest first: the current one, then each version it was made from, by `parent_id`. Only the versions the caller can read are listed (a version is an artifact, and the access check answers for its own id), and the walk continues past one it leaves out.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |

Responses: `200` `VersionsResponse`, `401`, `404`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/{artifact_id}/versions/prune

Erase earlier versions beyond a count.

Keeps the newest `keep` earlier versions and erases the rest, as a delete erases: the row, its edges and each content blob no version still references. The artifact and its current version stay. Needs `delete` on the artifact.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |

Body: application/json, `PruneVersionsRequest`.

Responses: `200` `PruneVersionsResponse`, `401`, `403`, `404`, `422` `HTTPValidationError`, `500`.

### GET /artifacts/{artifact_id}/versions/{version_id}

Read one version of an artifact.

An earlier version as it was: its content and title. It must be on this artifact's line, and the caller must be able to read that version; a grant on that one version is enough.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |
| `version_id` | path | yes | The version's id, from the versions list. |

Responses: `200` `ArtifactResponse`, `401`, `404`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/{artifact_id}/versions/{version_id}/restore

Restore an earlier version.

Writes the version's content and title as the artifact's current content. It is an ordinary edit, so the version it replaces is kept and the restored one names it as its parent: nothing is lost. Needs `update` on the artifact and `read` on the version, and is refused (409) when it would show the version to someone that version is denied to.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The artifact this operation acts on. Accepts a version id or a root id — a root id resolves to the current version. |
| `version_id` | path | yes | The version's id, from the versions list. |

Responses: `200` `ArtifactResponse`, `401`, `404`, `409`, `422` `HTTPValidationError`, `500`.

### POST /artifacts/{artifact_id}/warm

Warm Collection Endpoint.

Warm-sweep guardrail: materialize every latent artifact in a collection so
it is searchable up front, rather than waiting for each to be accessed. For
corpora that must be searchable immediately.

Requires `update` on the container rather than `read`. This is a write sweep: it materializes
every latent member, enqueueing an index job for each, and the number of them is the
container's size, chosen by the caller when they choose the container. Gating it on `read`
would let a read grant buy an unbounded number of writes.

Synchronous, and bounded rather than backgrounded. The sweep only enqueues — the indexing is
already asynchronous — so what the request holds a worker for is one `is_materialized` read
plus one enqueue per member, capped at `WARM_SWEEP_LIMIT`. A sweep that stops there reports
`truncated: true`. Backgrounding the route itself would need a job handle this service does
not have, and would trade a bounded wait for an unfinishable one.

Re-running continues the sweep only once the enqueued work has been indexed. A member counts
as materialized when its index job completes rather than when it is enqueued, so an immediate
re-run examines the same members and reaches no further.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes | The CONTAINER this operation acts on — every artifact can hold others, so this is an ordinary artifact id. The operation applies to what it holds, not to the artifact itself. Accepts a version id or a root id. |

Responses: `200` `WarmResponse`, `401`, `404`, `422` `HTTPValidationError`, `500`.

## Core

### POST /core/batch

Batch.

Body: application/json, `BatchIn`.

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /core/memberships

Memberships.

Read or change where nodes are held, as `/artifacts/memberships` does.

Body: application/json, `MembershipIn`.

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /core/nodes

Create Node.

Body: application/json, `NodeIn`.

Responses: `201` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### GET /core/nodes/{node_id}

Read Node.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### PUT /core/nodes/{node_id}

Update Node.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |
| `if-match` | header | no | The version a read answered; a node no longer at it is 412, unchanged. |

Body: application/json, `NodeUpdate`.

Responses: `200` `object`, `401`, `403`, `404`, `412`, `422` `HTTPValidationError`.

### DELETE /core/nodes/{node_id}

Delete Node.

Erase the node and every member reached only through it, every version and every file
blob no other row names; needs Delete. Answers the ids `deleted`, the `blobs` removed and the
`shared_blobs` kept because another row names them.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /core/nodes/{node_id}/archive

Archive Node.

Keep the node archived for good, listed under its container's archived members and never
purged; needs Update (and Delete when it is in Trash).

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### GET /core/nodes/{node_id}/children

List Children.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |
| `after` | query | no |  |
| `limit` | query | no |  |
| `state` | query | no | live members, or archived: those kept archived (Trash is listed by GET /trash). |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /core/nodes/{node_id}/children

Place.

Hold ``body.node`` in this container as well; needs Create here and Read on it.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |

Body: application/json, `PlaceIn`.

Responses: `201` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### PUT /core/nodes/{node_id}/children/order

Move.

Move members, in the order given, to sit just before ``body.before`` (last when absent);
needs Update on the container. Answers the order version a later move names.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |

Body: application/json, `OrderIn`.

Responses: `200` `object`, `401`, `403`, `404`, `412`, `422` `HTTPValidationError`.

### DELETE /core/nodes/{node_id}/children/{child_id}

Unplace.

Take the member out of this container: Evict here, or Delete on it for the container it
was made in, where it goes to Trash when nothing else holds it.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |
| `child_id` | path | yes |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### GET /core/nodes/{node_id}/content

Read File.

The node's file, opened on this node; needs Read. A node read that holds no file is 404,
as one not read is.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |
| `disposition` | query | no |  |

Responses: `200`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### PUT /core/nodes/{node_id}/content

Put File.

The node's file, as the raw body: sealed under its root and held by content address, which
completes its upload. Needs Update.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |

Responses: `200` `object`, `401`, `403`, `404`, `413`, `422` `HTTPValidationError`.

### GET /core/nodes/{node_id}/content-url

File Url.

Where the node's file is read from: a path on this node, never a signed link. 404 when the
node holds no file, or is not read.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /core/nodes/{node_id}/finalise

Finalise Stream.

Join a stream's segments into its content, as one version, and stop its appends:
``stream`` answers ``{state: "final", segments, sha256}``. A finalised stream answers as it
is; a node never appended to has no stream, and is refused.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |

Responses: `200` `object`, `401`, `403`, `404`, `409`, `422` `HTTPValidationError`.

### GET /core/nodes/{node_id}/links

Links.

The node's named links whose other end the person reads.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |
| `direction` | query | no |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /core/nodes/{node_id}/links

Link.

Link ``target`` from the node under ``relationship``; needs Update here, Read there.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |

Body: application/json, `LinkIn`.

Responses: `201` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### DELETE /core/nodes/{node_id}/links/{relationship}

Unlink.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |
| `relationship` | path | yes |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /core/nodes/{node_id}/segments

Append Segment.

Add segments to the end of a node (Update): ``text``, or ``chunks`` in order in one
request. Each is sealed, searchable at once, and kept apart from the node, so an append writes
no version. A read joins the segments in order.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |

Body: application/json, `SegmentIn`.

Responses: `201` `object`, `401`, `403`, `404`, `409`, `422` `HTTPValidationError`.

### POST /core/nodes/{node_id}/trash

Trash Node.

Put the node in the person's Trash (archived); needs Delete.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /core/nodes/{node_id}/unarchive

Unarchive Node.

Make a kept-archived node live again; needs Update.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /core/nodes/{node_id}/untrash

Untrash Node.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### PATCH /core/nodes/{node_id}/upload

Upload Status.

Record an upload's progress or its end; needs Update.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |

Body: application/json, `UploadStatusIn`.

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /core/nodes/{node_id}/uploads

Upload.

Make a file's node inside ``node_id`` (needs Create there), its upload pending: the
answer names where its bytes go, a ``PUT`` of them to ``url``.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |

Body: application/json, `UploadIn`.

Responses: `201` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### GET /core/nodes/{node_id}/versions

Versions.

The node's earlier versions, newest first: what History lists.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### GET /core/nodes/{node_id}/versions/{version}

Read Version.

The node as it was at ``version``.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |
| `version` | path | yes |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /core/nodes/{node_id}/versions/{version}/restore

Restore Version.

Write ``version`` back as the node's newest version; needs Update on it.

| parameter | in | required | description |
|---|---|---|---|
| `node_id` | path | yes |  |
| `version` | path | yes |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /core/peer/{root_id}/apply

Peer Apply.

The rows the caller wrote under this root on a node of its own, applied here as its own
writes (`mantle.core.peer.owners_writes`): a node it may update, or a new node of the root
where it may create, with its versions, segments, stream, edges and links. A grant, a root's
owner and a row outside the root are refused and counted.

| parameter | in | required | description |
|---|---|---|---|
| `root_id` | path | yes |  |

Body: application/json, `RowsApply`.

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### GET /core/peer/{root_id}/digest

Peer Digest.

The digest of the root's rows: per bucket, the XOR of its rows' marks, in hex.

| parameter | in | required | description |
|---|---|---|---|
| `root_id` | path | yes |  |
| `buckets` | query | no |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### GET /core/peer/{root_id}/keys/{bucket}

Peer Keys.

The keys and fingerprints of the root's rows in one bucket.

| parameter | in | required | description |
|---|---|---|---|
| `bucket` | path | yes |  |
| `root_id` | path | yes |  |
| `buckets` | query | no |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /core/peer/{root_id}/rows

Peer Rows.

The root's rows by key, sealed as they are kept.

| parameter | in | required | description |
|---|---|---|---|
| `root_id` | path | yes |  |

Body: application/json, `RowsIn`.

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### GET /core/peer/{root_id}/wait

Peer Wait.

This core's change mark: at once with no ``mark``, else once it is no longer ``mark``, or
after ``timeout`` seconds.

| parameter | in | required | description |
|---|---|---|---|
| `root_id` | path | yes |  |
| `mark` | query | no |  |
| `timeout` | query | no |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### GET /core/roots

Roots.

| parameter | in | required | description |
|---|---|---|---|
| `content_type` | query | no |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### GET /core/search

Search.

| parameter | in | required | description |
|---|---|---|---|
| `q` | query | yes |  |
| `limit` | query | no |  |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /core/search

Search By.

`GET /search` with a query vector: the union of the two arms (`Session.search`).

Body: application/json, `SearchIn`.

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### GET /core/store-keys

Store Keys.

The context keys the store owns: a client's write never sets one, and an update keeps the
stored value. An editor shows them read-only.

Responses: `200` `object`, `401`, `403`, `404`.

### GET /core/trash

Trash.

Responses: `200` `object`, `401`, `403`, `404`.

### GET /core/visible

Visible.

| parameter | in | required | description |
|---|---|---|---|
| `content_type` | query | yes |  |
| `action` | query | no | The action the person may do to each node listed: create, read, update, delete, evict, invoke, add, share, admin. |
| `named` | query | no | Only the nodes whose title holds this text, case aside. |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /core/vouches

Record Vouch.

Record a vouch the caller's own passkey signed (architecture section 59). It is no grant.

Body: application/json, `VouchIn`.

Responses: `201` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### GET /core/vouches/distance

Trust Distance.

How far ``of`` is from the caller, read from the vouches the caller can read: 1, 2 or null
(unknown).

| parameter | in | required | description |
|---|---|---|---|
| `of` | query | yes | The sign-in principal to place in the caller's graph. |

Responses: `200` `object`, `401`, `403`, `404`, `422` `HTTPValidationError`.

## Credentials

### GET /credentials/self

What this artifact token is.

The bounds of the artifact token the caller presented; 404 for any other credential.

Responses: `200` `object`, `401`, `404`.

### GET /credentials/whoami

Who the caller is.

The caller's own principal id, its kind and its user id, for any credential.

Responses: `200` `object`, `401`.

## Device seal

### POST /device-seal

Arm.

Seal the keys you open on this device from now on, under `passphrase`. Once sealed, you
unseal them after a restart with the same passphrase, and read your content while Origin
cannot be reached.

Body: application/json, `Passphrase`.

Responses: `200` `object`, `401`, `403`, `409`, `422` `HTTPValidationError`.

### POST /device-seal/unseal

Unseal.

Open the keys you sealed to this device, after a restart, with your passphrase.

Body: application/json, `Passphrase`.

Responses: `200` `object`, `401`, `403`, `409`, `422` `HTTPValidationError`.

## Grant requests

### GET /grants/requests

List Waiting.

The grant requests waiting for the caller's answer, oldest first: each on a resource they
administer, with `entry`, the grant its approval writes, which their proof names.

Responses: `200`, `401`.

### POST /grants/requests

File Request.

File a grant or revoke request; it waits, `requested`, for an admin of the resource.

Body: application/json, `GrantRequestBody`.

Responses: `201`, `400`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /grants/requests/{request_id}/approve

Approve Request.

Apply a request, as an admin of its resource: the grant made, or the grant revoked.

| parameter | in | required | description |
|---|---|---|---|
| `request_id` | path | yes | The request's id. |
| `X-Grant-Proof` | header | no |  |

Responses: `200`, `401`, `403`, `404`, `409`, `422` `HTTPValidationError`.

### POST /grants/requests/{request_id}/refuse

Refuse Request.

Drop a request, as an admin of its resource or the one who asked; nothing else changes.

| parameter | in | required | description |
|---|---|---|---|
| `request_id` | path | yes | The request's id. |

Responses: `200`, `401`, `404`, `409`, `422` `HTTPValidationError`.

## Grants

### GET /grants

List Grants Endpoint.

List grants, one page at a time: those on a resource (`resource_id`), which only its
creator or an admin of it may list, or those naming a grantee (`grantee`), each on a resource
the caller administers; a caller who administers none of them is refused. Oldest first. The
caller naming themselves as `grantee` gets what is shared with them instead: the active grants
that reach them, their groups' included, made by someone else, newest first, each with its
`granted_by`. When more remain, the `Link` header names the next page (`rel="next"`, its
`after`).

| parameter | in | required | description |
|---|---|---|---|
| `resource_id` | query | no | List the grants on this resource |
| `grantee` | query | no | Or list the grants naming this grantee |
| `grantee_type` | query | no | The grantee's type, with `grantee` |
| `limit` | query | no | Grants per page |
| `after` | query | no | The last grant id of the page before |

Responses: `200` list of `GrantResponse`, `400`, `401`, `403`, `422` `HTTPValidationError`.

### POST /grants

Create Grant Endpoint.

Create a new grant or invite.

- Invite grants (``grantee_type == "invite"``) need can_share OR can_admin.
- Direct user→user grants need can_admin (they bypass the claim/identity flow).

Body: application/json, `CreateGrantRequest`.

Responses: `201` `GrantWithClaimResponse`, `400`, `401`, `403`, `422` `HTTPValidationError`.

### POST /grants/claim

Claim Invite Endpoint.

Claim an invite grant by presenting the raw invite token.

Body: application/json, `ClaimInviteRequest`.

Responses: `201` `GrantResponse`, `401`, `403`, `404`, `410`, `422` `HTTPValidationError`.

### POST /grants/claim/origin

Claim For Origin Endpoint.

A claim Origin hands over for an invite it keeps as a record about the person: the
claimant's principal and the digest of their verified address, as Origin vouches for them,
and the invite's hash, with the token when the claimant came by the mailed link. The invite
and its reach are Mantle's: the hash finds Mantle's own invite and the grant is written
here, never at Origin. Origin's service identity only.

Body: application/json, `OriginClaimRequest`.

Responses: `201` `GrantResponse`, `401`, `403`, `404`, `410`, `422` `HTTPValidationError`.

### GET /grants/keys

List Grant Keys Endpoint.

List the grant keys the caller has minted (token hashes never exposed).

| parameter | in | required | description |
|---|---|---|---|
| `include_revoked` | query | no | Include revoked keys. |

Responses: `200` list of `GrantResponse`, `401`, `422` `HTTPValidationError`.

### POST /grants/keys

Create Grant Key Endpoint.

Mint a grant key. The raw token is returned EXACTLY once.

With `resource_id`, the key carries that one resource at the given permissions —
which requires can_admin on it. Without, it is an empty bundle; add resources with
`POST /grants/keys/{id}/members`, each of which is admin-checked in its own right.

Body: application/json, `CreateGrantKeyRequest`.

Responses: `201` `GrantKeyCreatedResponse`, `400`, `401`, `403`, `422` `HTTPValidationError`.

### GET /grants/keys/{key_id}

Read Grant Key Endpoint.

Read one key and its direct members.

| parameter | in | required | description |
|---|---|---|---|
| `key_id` | path | yes | The grant KEY — the shareable credential itself, not the grant it was minted from and not a member hanging off it. |

Responses: `200` `GrantKeyResponse`, `401`, `404`, `422` `HTTPValidationError`.

### DELETE /grants/keys/{key_id}

Revoke Grant Key Endpoint.

Revoke a key. Members are left in place — with the bundle carrying them revoked,
they resolve to nothing, and the key can be reconstructed if it was revoked in error.

| parameter | in | required | description |
|---|---|---|---|
| `key_id` | path | yes | The grant KEY — the shareable credential itself, not the grant it was minted from and not a member hanging off it. |

Responses: `200` `RevokedResponse`, `401`, `404`, `422` `HTTPValidationError`.

### POST /grants/keys/{key_id}/members

Add Bundle Member Endpoint.

Attach a resource to the bundle with its own permissions.

The key's owner may put on it anything they hold there: the member is clamped to what they
hold (`clamp_to_issuer`), and narrowed again at every use to what they hold then
(`grant_key_service.resolve`), so a key carries its owner's authority and never more. A
timer's key reaches the operators its workflow runs, which an account holds as read and
invoke, not admin. With nothing held there, it is refused.

| parameter | in | required | description |
|---|---|---|---|
| `key_id` | path | yes | The grant KEY — the shareable credential itself, not the grant it was minted from and not a member hanging off it. |

Body: application/json, `AddBundleMemberRequest`.

Responses: `201` `GrantResponse`, `400`, `401`, `404`, `422` `HTTPValidationError`.

### DELETE /grants/keys/{key_id}/members/{member_id}

Remove Bundle Member Endpoint.

Detach a resource from the bundle.

| parameter | in | required | description |
|---|---|---|---|
| `key_id` | path | yes | The grant KEY — the shareable credential itself, not the grant it was minted from and not a member hanging off it. |
| `member_id` | path | yes | The member within the key named by `key_id`. Removing a member is a soft revoke that leaves the row in place: the bundle it hangs off is what stops resolving, so the member stays where it is rather than being deleted. |

Responses: `200` `RevokedResponse`, `401`, `404`, `422` `HTTPValidationError`.

### GET /grants/mine-sent

List Invites Sent Endpoint.

List invite grants the caller has created (claim tokens never exposed).

| parameter | in | required | description |
|---|---|---|---|
| `include_revoked` | query | no | Include revoked / exhausted invites. |

Responses: `200` list of `GrantResponse`, `401`, `422` `HTTPValidationError`.

### GET /grants/my-access

My Access Endpoint.

The caller's effective verdict for ONE action on ONE resource — server-derived.

Serves crystal's op-level `requires_grant` gate: the gateway needs to ask "may the CALLER do X
here", and grant listing alone can't answer it (it's admin-only, and effective access is a
light-cone computation that must never be re-derived client-side). This delegates to
`check_access` — the same chokepoint every enforcing route uses, so the verdict here can never
drift from the verdict at the data path. Denial and nonexistence both return allowed=false — no
existence oracle.

| parameter | in | required | description |
|---|---|---|---|
| `resource_id` | query | yes | Resource to evaluate |
| `action` | query | yes | CRUDEASIO action to evaluate. Permitted values, published as this parameter's enum: create, read, update, delete, evict, invoke, add, share, admin. |

Responses: `200` `MyAccessResponse`, `422` `HTTPValidationError`.

### POST /grants/prepare

Prepare Grant Endpoint.

The entry a direct grant or an invite would make, and its id, with nothing written. The
person proves that entry in their Origin session (`POST /auth/me/authority/grant-proof`) and
sends the grant again with `grant_id` and `proof`. An invite's claim token comes from its id
(`grant_service.prepared_claim_token`), so it is shown only once the invite is made.

Body: application/json, `CreateGrantRequest`.

Responses: `200` `PreparedGrantResponse`, `400`, `401`, `403`, `422` `HTTPValidationError`.

### POST /grants/preview

Preview Endpoint.

What the owner of a node only the core holds is shown before sharing it: its parents, the
active grants on it and on them, and the digest a make names (`core/share_preview.py`), in the
shape Origin answers for an item its replica holds. 404 for any other item: Origin answers
those.

Body: application/json, `PreviewRequest`.

Responses: `200` `PreviewResponse`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### GET /grants/receipts

List Read Receipts Endpoint.

The reads others made of a collection's content through a grant, newest first: who read
which artifact, and when, with nothing of what they asked. Only the collection's creator or an
admin of it may list them.

| parameter | in | required | description |
|---|---|---|---|
| `resource_id` | query | yes | The collection whose reads to list |
| `limit` | query | no | Receipts per page |
| `before` | query | no | The last receipt id of the page before |

Responses: `200` list of `ReadReceiptResponse`, `401`, `403`, `422` `HTTPValidationError`.

### POST /grants/require-slip

Require Slip Endpoint.

Whether a write that leaves the person's store (a send) may go: always in their own session;
for an agent acting for them, only on their permission slip for this request
(`services.agent_slip`). Without one the request is put in their Inbox to sign and this answers
403 `slip_required`, naming it. A service asks this before such a write, and writes only on 204.

Body: application/json, `RequireSlipRequest`.

Responses: `204`, `401`, `403`, `422` `HTTPValidationError`.

### GET /grants/roles

List Roles.

The role presets a share or invite offers, each with the actions it grants. A client
names a grant by the role whose actions it holds exactly, and sends the role's actions.

Responses: `200` `RolesResponse`, `401`.

### GET /grants/to-person/{person_id}

To Person Endpoint.

Whom a share to this person reaches: each principal a verified sign-in handle names
through the caller's own same-as links, with that link, and each unverified handle an invite
can go to. The web makes one grant to each
(`POST /grants` with `via_person` and `via_link`), on the person's proof as for any grant, and
makes each owed grant the same way: a sign-in joined after a share extends it.

| parameter | in | required | description |
|---|---|---|---|
| `person_id` | path | yes | The person artifact a share is made to. |

Responses: `200` `ToPersonResponse`, `401`, `404`, `422` `HTTPValidationError`.

### GET /grants/{grant_id}

Read Grant.

Read a single grant. Visible to the grantee, the granter, or a resource admin.

| parameter | in | required | description |
|---|---|---|---|
| `grant_id` | path | yes | The grant to act on. Accepts three kinds of id: an ordinary user grant, a grant key, or a bundle member — revocation reaches all three by the same path. A `404` here therefore means 'no grant, key or member with this id that you may see'. |

Responses: `200` `GrantResponse`, `401`, `404`, `422` `HTTPValidationError`.

### PATCH /grants/{grant_id}

Change Grant Endpoint.

Change a grant's actions or expiry on the person's proof for the entry `prepare-change`
gave. A later expiry widens the grant, so Origin co-signs it as it does a new action.

| parameter | in | required | description |
|---|---|---|---|
| `grant_id` | path | yes | The grant to act on. Accepts three kinds of id: an ordinary user grant, a grant key, or a bundle member — revocation reaches all three by the same path. A `404` here therefore means 'no grant, key or member with this id that you may see'. |
| `X-Grant-Proof` | header | no |  |

Body: application/json, `ChangeGrantRequest`.

Responses: `200` `GrantResponse`, `401`, `403`, `404`, `409`, `422` `HTTPValidationError`.

### DELETE /grants/{grant_id}

Revoke Grant.

Revoke a grant (soft-delete → state=revoked). A revoke of anything but the caller's own
pending invite carries the person's proof for it (`POST /grants/{id}/prepare-revoke`).

| parameter | in | required | description |
|---|---|---|---|
| `grant_id` | path | yes | The grant to act on. Accepts three kinds of id: an ordinary user grant, a grant key, or a bundle member — revocation reaches all three by the same path. A `404` here therefore means 'no grant, key or member with this id that you may see'. |
| `X-Grant-Proof` | header | no |  |

Responses: `200` `RevokedResponse`, `401`, `404`, `422` `HTTPValidationError`.

### POST /grants/{grant_id}/accept

Accept Grant.

Accept a pending_accept direct grant (grantee only).

| parameter | in | required | description |
|---|---|---|---|
| `grant_id` | path | yes | The grant to act on. Accepts three kinds of id: an ordinary user grant, a grant key, or a bundle member — revocation reaches all three by the same path. A `404` here therefore means 'no grant, key or member with this id that you may see'. |

Responses: `200` `GrantResponse`, `400`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /grants/{grant_id}/prepare-change

Prepare Change Endpoint.

The entry changing a grant's actions or expiry would make, with nothing written: proved as for a
grant, then sent as `PATCH /grants/{grant_id}` with the same body and the proof in
`X-Grant-Proof`.

| parameter | in | required | description |
|---|---|---|---|
| `grant_id` | path | yes | The grant to act on. Accepts three kinds of id: an ordinary user grant, a grant key, or a bundle member — revocation reaches all three by the same path. A `404` here therefore means 'no grant, key or member with this id that you may see'. |

Body: application/json, `ChangeGrantRequest`.

Responses: `200` `PreparedGrantResponse`, `401`, `403`, `404`, `409`, `422` `HTTPValidationError`.

### POST /grants/{grant_id}/prepare-revoke

Prepare Revoke Endpoint.

The entry revoking a grant would make, with nothing written: proved as for a grant, then
sent as `DELETE /grants/{grant_id}` with the proof in `X-Grant-Proof`.

| parameter | in | required | description |
|---|---|---|---|
| `grant_id` | path | yes | The grant to act on. Accepts three kinds of id: an ordinary user grant, a grant key, or a bundle member — revocation reaches all three by the same path. A `404` here therefore means 'no grant, key or member with this id that you may see'. |

Responses: `200` `PreparedGrantResponse`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /grants/{grant_id}/resend

Resend Invite.

Send a pending invite again, with a new claim link; the link sent before stops working.

Who may revoke an invite may resend it: its granter, or an admin of its resource. Only the
store's hash of a link is kept, so a resend is a new link, returned once here like a new
invite's, with `email_sent` saying whether it was mailed.

| parameter | in | required | description |
|---|---|---|---|
| `grant_id` | path | yes | The grant to act on. Accepts three kinds of id: an ordinary user grant, a grant key, or a bundle member — revocation reaches all three by the same path. A `404` here therefore means 'no grant, key or member with this id that you may see'. |

Responses: `200` `GrantWithClaimResponse`, `401`, `403`, `404`, `410`, `422` `HTTPValidationError`.

### GET /held-reach

List Held Reach.

The held widenings on resources the caller manages.

Responses: `200` `HeldReachList`, `401`.

### POST /held-reach/{held_id}/accept

Accept Held Reach.

Write a held widening as the caller. Origin co-signs it or refuses; refused, it stays.

| parameter | in | required | description |
|---|---|---|---|
| `held_id` | path | yes |  |

Responses: `200` `HeldReachAccepted`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### POST /held-reach/{held_id}/reject

Reject Held Reach.

Drop a held widening; nothing is written.

| parameter | in | required | description |
|---|---|---|---|
| `held_id` | path | yes |  |

Responses: `200` `HeldReachRejected`, `401`, `404`, `422` `HTTPValidationError`.

## Key custody

### POST /custody/close

Close Key.

Close your key for this sign-in: its requests are not served it from now on.

Responses: `200` `object`, `401`, `403`.

### POST /custody/delegation

Open For Delegation.

Open your key, open for this sign-in, for an agent's delegation you issued, named by its
`jti`, until `for_s` seconds from now and never past this sign-in's own open; closing this
sign-in closes it too. The delegation's requests are served it while they act for you, so a
delegation someone else issued is never served it, and a delegation whose token has ended is
refused before it reaches the key.

Body: application/json, `DelegationRequest`.

Responses: `200` `object`, `401`, `403`, `409`, `422` `HTTPValidationError`.

### POST /custody/job

Approve Job.

Approve a job on your job grant to run on this node: its own key is made here, sealed to
this device, and the newest key of each collection the grant reaches is wrapped to it through
your open key. Its firings open those keys with the job's key alone, until the grant ends. On
the operator's hosted node it is refused unless `approve_hosted` says the operator's node may
hold the job's key. Returns the job's principal and the collections wrapped to it.

Body: application/json, `JobRequest`.

Responses: `200` `object`, `401`, `403`, `409`, `422` `HTTPValidationError`.

### POST /custody/open

Open Key.

Open your key for this sign-in until `for_s` seconds from now: every request of the same
sign-in (the Origin session its token names), and no other, is served it. `existed` is false for a person
with no key yet: their first write mints one, wrapped under this secret. With `add_secret`, the
opened key is also wrapped under that secret, so a second device or a recovery secret opens it
once this one is lost. `secrets` is how many secrets now open the key: with one alone, its loss
loses the key, so the app asks the person for a recovery secret.

Body: application/json, `OpenRequest`.

Responses: `200` `object`, `401`, `403`, `409`, `422` `HTTPValidationError`.

### GET /custody/remaining

Still With Node.

How many principals' keys the node still opens, for a platform admin: `node`, not yet
opened by their principal, and `moving`, kept with the node until a second sign-in confirms
the principal's secret. Counts only; no one is named.

Responses: `200` `object`, `401`, `403`, `409`.

## Keys

### POST /keys/home-enrol

Seal the owner's keys to their home node.

The caller's own keys, sealed to `recipient`; 403 for any credential but a person's own.

Body: application/json, `Body_home_enrol_keys_home_enrol_post`.

Responses: `200` `object`, `401`, `403`, `422` `HTTPValidationError`.

### GET /mesh/plane/{key}

A lane for the caller's home node.

| parameter | in | required | description |
|---|---|---|---|
| `key` | path | yes |  |

Responses: `200`, `401`, `403`, `422` `HTTPValidationError`.

### PUT /mesh/plane/{key}

The caller's home node's lane up.

| parameter | in | required | description |
|---|---|---|---|
| `key` | path | yes |  |

Responses: `204`, `401`, `403`, `422` `HTTPValidationError`.

## MCP

### GET /mcp

No server-initiated stream.

405 with `Allow: POST`, which is the spec's own answer for a server that offers no GET stream. A 200 stream that never emits would leave the client waiting forever.

Responses: `405`.

Needs no credentials.

### POST /mcp

MCP JSON-RPC endpoint.

Streamable HTTP transport. Accepts one JSON-RPC 2.0 message or a batch; a batch of nothing but notifications answers 202 with no body. Every tool dispatches into the REST handler that owns it, with the caller's own principal, so MCP reaches nothing the API would not.

Responses: `200` `JsonRpcResponse`, `202`, `400`.

## Operators

### GET /operator-definitions

List the published operator definitions.

Every stored operator definition, or only `server`'s. The persona host only.

| parameter | in | required | description |
|---|---|---|---|
| `server` | query | no |  |

Responses: `200` `OperatorDefinitionsResponse`, `401`, `403`, `422` `HTTPValidationError`.

### PUT /operator-definitions/{server}

Publish a server's operator definitions.

Store every operator definition `server`'s personas declare as a system-owned artifact, with no grant or edge, replacing what it published before; one it no longer sends is archived. The persona host only.

| parameter | in | required | description |
|---|---|---|---|
| `server` | path | yes |  |

Body: application/json, `OperatorsPublishRequest`.

Responses: `200` `OperatorsPublishResponse`, `401`, `403`, `422` `HTTPValidationError`, `500`, `503`.

## Push

### GET /push/key

The key a device subscribes to push with.

This node's web push (VAPID) public key, base64url: the `applicationServerKey` a browser subscribes with.

Responses: `200` `object`, `401`.

## System

### GET /system/backup

Download a consistent copy of the store.

Admin-only. A copy of the node's store taken with SQLite's `VACUUM INTO` while it runs: the store as of one moment, never a copy of the live database file, and writers are not held. Sealed fields stay sealed. The keys are not in it; back them up apart. The content blobs (`cas/`, or the bucket) are files a backup copies as they are.

Responses: `200`, `401`, `403`.

### GET /system/backup/core

Download a consistent copy of the core's store.

Admin-only. A copy of the core's store (`mantle-core.db`: its nodes, versions, grants and search index) taken with SQLite's `VACUUM INTO` while it runs, recording a check value for `core.key` and `content.key` so a restore can tell its keys. Sealed fields stay sealed and the keys are not in it. 404 on a node with no core. `python -m mantle.scripts.restore --core FILE` puts it back beside the store's copy.

Responses: `200`, `401`, `403`, `404`.

### POST /system/erasure

Inventory or erase one artifact, or every artifact of one type in a collection.

Name `artifact_id`, or `collection_id` with `content_type`. A dry run unless `apply=true`, with the inventory in the same shape either way. In a collection, only members homed there are taken; a member linked in from elsewhere, and a container, are listed under `refused` with why. Each artifact goes as `DELETE /artifacts/{id}` erases it: every version, its content blobs, edges and index entries. It runs in the server, under the store's write lock, while other requests are answered. Admin-only.

| parameter | in | required | description |
|---|---|---|---|
| `apply` | query | no | Execute the erasure. Omitted or false, this reports only. |
| `artifact_id` | query | no | Erase this one artifact. |
| `collection_id` | query | no | With `content_type`: the collection whose members of that type are erased. |
| `content_type` | query | no | With `collection_id`: the type erased. |

Responses: `200` `object`, `400`, `401`, `403`, `422` `HTTPValidationError`.

### POST /system/erasure/{person_id}

Inventory or erase everything grounded at one person.

A dry run unless `apply=true`. The inventory comes back in the same shape either way, so a dry run can be diffed against the real one. Admin-only.

| parameter | in | required | description |
|---|---|---|---|
| `person_id` | path | yes |  |
| `apply` | query | no | Execute the erasure. Omitted or false, this reports only. |
| `include_identity` | query | no | Also remove the person artifact and, when applying, the identity record. Off means RESET: the person stays, everything they made goes. |

Responses: `200` `object`, `400`, `401`, `403`, `422` `HTTPValidationError`.

### GET /system/issuers

List trusted issuers.

Every issuer this node accepts tokens from, with the admin who authorized it. Admin-only.

Responses: `200` `IssuerListResponse`, `401`, `403`.

### DELETE /system/issuers/{artifact_id}

Revoke trust in an issuer.

Takes effect immediately; tokens from this issuer stop verifying. Admin-only.

| parameter | in | required | description |
|---|---|---|---|
| `artifact_id` | path | yes |  |

Responses: `200` `IssuerRevokedResponse`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### GET /system/metrics

Each route's latency, as Prometheus text.

Admin-only. One histogram series per route template, method and status class, with buckets from 50 ms to 30 s (`services.route_metrics`). It names no id, principal or query text. The counts are this process's, from its start.

Responses: `200`, `401`, `403`.

### POST /system/seed

Start applying the platform seed corpus.

Admin-only. Idempotent. Answers 202 at once with the run and its `follow` path (also the `Location` header); the seed runs on, and `GET /system/seed/{run_id}` reports it until `state` is `done` or `failed`. While a run is going, a second call answers with that run and starts nothing. 409 when this node is bare (no seed corpus mounted).

Responses: `202` `SeedResponse`, `401`, `403`, `409`.

### GET /system/seed/{run_id}

Follow a seed run.

Admin-only. The run `POST /system/seed` started: `running`, then `done` or `failed`.

| parameter | in | required | description |
|---|---|---|---|
| `run_id` | path | yes |  |

Responses: `200` `SeedResponse`, `401`, `403`, `404`, `422` `HTTPValidationError`.

### GET /system/users

List platform users.

Origin's person records, each with its platform-admin status on this node. Paginated at Origin. Origin lists them only for a platform admin, decided on its own replica from the caller's own credential; 503 when no Origin is configured.

| parameter | in | required | description |
|---|---|---|---|
| `limit` | query | no | Page size. |
| `offset` | query | no | How many users to skip. |

Responses: `200` `PlatformUserListResponse`, `401`, `403`, `422` `HTTPValidationError`.

### POST /system/users/{user_id}/grant-admin

Grant a user platform admin.

Writes an admin grant on the authority collection. Also persists the bootstrap operator as a real admin first, so the fast-path can close without locking them out. Admin-only.

| parameter | in | required | description |
|---|---|---|---|
| `user_id` | path | yes |  |

Responses: `200` `AdminChangeResponse`, `401`, `403`, `422` `HTTPValidationError`.

### DELETE /system/users/{user_id}/revoke-admin

Revoke a user's platform admin.

Downgrades them to read on the authority collection. Refuses to revoke the caller themselves or the platform operator — the lockout guards. 404 when the user holds no grant on the authority collection, and nothing is written. Admin-only.

| parameter | in | required | description |
|---|---|---|---|
| `user_id` | path | yes |  |

Responses: `200` `AdminChangeResponse`, `400`, `401`, `403`, `404`, `422` `HTTPValidationError`.

## Types

### GET /type-definitions

List the types and who each is for.

Every type this node has a definition for, with its label and its `audience`. The create list and the Type filter read `audience: person` from here, as recall does, so none keeps a list of its own.

Responses: `200` `TypeOffersResponse`, `401`.

### PUT /type-definitions/{server}

Publish a server's type definitions.

Store every type definition `server` owns as a system-owned type artifact, replacing what it published before; a type it no longer sends is archived. A type's `offer` says which fields give its artifacts their title, description and tags, and the artifacts of a type whose offer changed are indexed again. Crystal only.

| parameter | in | required | description |
|---|---|---|---|
| `server` | path | yes |  |

Body: application/json, `TypesPublishRequest`.

Responses: `200` `TypesPublishResponse`, `401`, `403`, `422` `HTTPValidationError`, `500`, `503`.
