# Changelog

All notable changes to `agience-mantle` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.3.10] - 2026-12-20

### Added

- `GET /grants/requests` lists the grant requests waiting for the caller's answer: each on a resource they administer, oldest first, with the entry its approval writes, which the approver's grant proof names.
- `docs/what-the-server-can-see.md` lists each kind of thing a node stores and whether the node and its operator can read it, under principal custody with everyone signed out, and what differs under lattice and threshold custody.
- A test runs a node under `MANTLE_MASTER_KEY_CUSTODY=principal` over HTTP and takes everything the server side holds once the person has signed out (every store row, the index, the node's key-encryption key and device secret, what the oracle and custody store keep in memory): no key in it, nor anything those keys open, opens the person's content, which the person, signed in with their secret, and an agent's delegation they opened their key for, still read. The one thing the node opens alone is a job's collection, whose key the person approved the operator's node to hold. A grantee, with their own secret, reads what was shared, and a new person writes their first collection.
- `POST /custody/open` answers a secret that opens no key with 409 and `detail: {error: "secret_refused", message}`, so the app tells it from a node that keeps no keys in the principal's custody (409, plain detail) and can ask for a recovery code.
- `POST /custody/open` answers `secrets`, how many of the person's secrets open their key (the node's copy of a key still moving is not one), so the app can ask a person whose key opens under one secret alone for a recovery secret.
- Under `MANTLE_MASTER_KEY_CUSTODY=principal`, a job a person approves runs on a key of its own. `POST /custody/job {job_grant, approve_hosted}`, called by the person on their own sign-in with their key open, makes the job's key on this node, sealed under the device's own secret, and wraps to it the newest key of each collection its job grant reaches. A request under a job delegation (its `job_grant` claim) opens keys with that job's key alone, never the person's, and only while the job grant is live. Mantle now keeps job grants from Origin's ledger; one that ends deletes the job's key, and the next open of each collection drops the job's wraps and starts the next key version. With `MANTLE_HOSTED_NODE` set (off by default), the route refuses unless `approve_hosted` is true.
- `python -m mantle.core.migrate` prints one line per committed batch (the person, the nodes done so far and the nodes in all), so a run stopped at a time limit shows how far it got.
- Under `MANTLE_MASTER_KEY_CUSTODY=principal`, a collection key has versions. When a grant ends, the next open of the collection removes the wraps of whom it no longer reaches from every version and starts a new version wrapped only to those it still reaches: content written from then on is under it (`MEC4`, which names its version), and the collection's Add seal moves to it, so a drop added after the revoke opens only under the new version. Stored content keeps the version it was written under and is not re-encrypted. A reader opens content under the version it names, and a drop under whichever version sealed it. Search index entries (vector cells, lexical tokens, postings, manifests and collection digests) are written under the newest version; a search opens them under every version the reader holds, and an entry written again moves to the newest. Under any other custody a collection has one key version and content is written as `MEC3`, as before.
- Under `MANTLE_MASTER_KEY_CUSTODY=principal`, a grant's name and notes are sealed to the custody keys of its grantor and grantee, and open only for a request whose own key is open; the node's keys alone do not open them. An invite, or a grant to a party with no custody key, stays under the node's seal. A grant re-applied from Origin's ledger without a name keeps the sealed name and notes it held.
- `POST /custody/delegation`, under `MANTLE_MASTER_KEY_CUSTODY=principal`: a person whose key is open on their sign-in opens it for an agent's delegation they issued, named by its `jti`, for no longer than their own open; closing the sign-in closes it. The delegation's requests are then served the key within its grant's reach. An opened key is served only to requests acting for its own principal, so a delegation another person issued is never served it.
- `GET /custody/remaining`, for a platform admin under `MANTLE_MASTER_KEY_CUSTODY=principal`: how many principals' master keys the node still opens, as two counts naming no one: `node` (their principal has not opened it yet) and `moving` (wrapped to the principal too, kept with the node until a separate open confirms their secret).

### Changed

- Under `MANTLE_MASTER_KEY_CUSTODY=principal`, a person's opened key is served only to the sign-in that opened it (the `sid` its tokens carry, kept through renewal) or to the delegation that opened it (its own token's `jti`): another sign-in of the same person, or a request with neither, answers `KeyClosed`. `/custody/open` and `/custody/close` take the holder from the request; the body's `holder` is gone. A key moving from node custody keeps the node's copy until a later, separate open confirms the secret, and `add_secret` on `/custody/open` wraps the key under a second device's or a recovery secret.

### Fixed

- The `/events` WebSocket is accepted before it is authenticated, so each refusal reaches the client as its own close code and reason (a missing or refused key, a busy lane, a store that would not open) instead of a bare HTTP 403.
- Mantle signs each service token with its private key as parsed once, not by parsing the key again on every call; a write that asks Origin to co-sign no longer spends seconds on key parsing.
- The platform mail seed no longer writes the persona's Read on its client secret and refresh token, which Origin refused on the admin's credential. It files one grant request for each (`/grants/requests`), as the platform OAuth seed does, and an Admin of the secret approves it.
- The platform OAuth seed no longer writes the persona's Read on a client's secret, which Origin refused on the admin's credential. It files one grant request for it (`/grants/requests`), once while none waits, and an Admin of the secret approves it. Until then, a secret use names the waiting request instead of a bare refusal.
- Under `MANTLE_MASTER_KEY_CUSTODY=principal`, the store behind `/core` keeps nothing of a person's under the node's own `core.key`: a record is sealed under its owner's own key, a write while that key is closed answers 409 `key_closed`, and search tokens are keyed from the person's own key, so the node cannot make the token of a word it guesses. A search there finds the searcher's own records; records copied from a peer are indexed at their owner's next write, and `index_core_bodies` refuses to run. Other custody kinds are unchanged.
- A node with no Mantle signing key no longer logs an ALARM and rewrites a collection's Add seal on every open of its key: a seal that matches what the key derives stands unsigned there, and the missing key is said once.
- Under `MANTLE_MASTER_KEY_CUSTODY=principal`, a person who may read a collection through a grant on a collection above it, or through a group their token names, is wrapped its key too, so they open it with their own secret; a member who leaves the group loses the wrap at the next open. The key is wrapped to whom the grant check admits, however it admits them.
- Under `MANTLE_MASTER_KEY_CUSTODY=principal`, a person a collection is shared with reads it: each open of a collection's key wraps it to every principal the collection's grants name who holds a custody key and whom the grant check admits (the same rule that removes a wrap when a grant ends), and a grant made through `/grants` wraps it then if the grantor's key is open. A grantee with no custody key yet is wrapped at the next open after they have one. A person new to the node writes their first collection: their master key is minted then, under the secret they opened with, as a key is minted only while its principal is here.
- `mantle-login`'s sign-in, narrowed to `mantle:home`, enrols a home node (the key export included) and runs its upstream round: it reaches `GET /core/roots` and the `/core/peer/{root}` routes the round calls, and no other route.
- A node set up the standard way runs its lane round: the round reads `content.key` where the node keeps it (beside the store, or in `KEYS_DIR`, where setup writes it), as every other reader of content does, and never mints one.
- Two processes sharing one kept `mantle-login` sign-in no longer fail when both refresh it: the one the issuer refuses, because the other refreshed first, takes the token the other kept.
- A write no longer waits on Origin refusing the same background key delegation over and over: Origin's refusal for a principal and job is kept for a minute, as a delegation it mints is kept, so a pass that wants a refused principal's key once per item asks Origin once.

## [0.3.9] - 2026-12-18

### Added
- A type's workflow queue may say how its items are taken, read from the items themselves: `order` (`{"field", "values"}`) takes them by a context field, its values first to last (priority `P0` before `P1`); `filter` names the context fields a claimer narrows a claim by, as `where` on `claim_next` (`{"role": "reviewer"}`); `lease_s` sets how long a claim on its items lasts, in place of the server's lease, renewed every `lease_s` over the lease factor. The order and filter fields stay unsealed, as the state field does, and a type reordered after its items were written reorders them. Neither grants anything: who may claim is decided by the grants as before. The `claim_item` MCP tool claims one named item, as `POST /artifacts/{id}/claim/{item_id}` does.
- `mantle-service` on Linux (a server, WSL, a Raspberry Pi): `install --data-dir DIR` writes a systemd user unit that runs the shard on 127.0.0.1, starts it again after a failure and keeps it up with no one signed in (`loginctl enable-linger`). `start`, `stop`, `status` and `remove` act on it as on macOS and Windows, and an install whose node does not answer is removed.
- A home node keeps its core in step with the node its owner enrolled it from, over HTTPS on the owner's sign-in, with no plane or store between them: each round it pulls every root the owner reaches there and sends back what the owner wrote on the home node, which that node applies as the owner's own writes (`POST /core/peer/{root}/apply`: a node the owner may update or a new one where they may create, with its versions, segments, edges and links; a grant, a root's owner or a row outside the root is refused). Mantle runs the round itself, at start, after each write and every 30 seconds.
- `mantle-import session`, a Claude Code `Stop` hook a repo opts in to in its own `.claude/settings.json`: each turn of its sessions, the person's and the assistant's text and the tools used by name, is appended to one stream per session, its words searchable as soon as the turn ends. A repo without the entry is never captured.
- Read receipts: each read of someone else's content through a grant leaves a receipt (reader, artifact, collection, time; nothing of what was asked), written once per request, and a collection's admins list them with `GET /grants/receipts` or the `list_read_receipts` tool.
- A permission slip (`mantle.slip`): a person signs what someone may do, on what, until when and how often; whoever acts on it checks the signature from public keys alone, offline, and a holder may hand on only a narrower slip, held to its parent by the one authorization meet.
- A write may send one vector per passage of its content (`passages`, each with `start` and `end`) instead of one for the whole; each passage is indexed as its own chunk under the artifact's grants and encryption, and a recall hit names the passage that matched (`passage`). `bench_recall` writes passages by default (`--per-file` for the old shape).
- A person lists what is shared with them: `GET /grants?grantee=` naming themselves, or the `list_grants` MCP tool with no resource, answers the active grants that reach them or their provider groups, made by someone else, newest first, each with its resource and `granted_by`.
- `mantle-login` signs a person in through the OIDC issuer the node trusts, in their browser (authorization code with PKCE, as the public client `agience-cli`, called back on `127.0.0.1:53134`): it keeps the issuer's token and refresh token owner-only, `mantle-import` uses it when given no token, and `--print` prints a current one for an HTTP MCP client. It names no provider.
- A mesh node's tree summary says what it has reconciled: `pub_seq`, its store's seq when it read its tree, and `acked`, the `pub_seq` of each peer's summary whose differing leaves it applied in full. `mesh_acknowledgements` reads each enrolled peer's acknowledgement (a peer whose summary is older than `MANTLE_TOMBSTONE_HORIZON_DAYS`, default 30, is not enrolled), and a node refuses rows from a peer acknowledged below its tombstone floor, which must rejoin empty.
- A direct grant names a person by their issuer identity: `grantee_issuer` with `grantee_id` their address or subject there. The node derives the id that person's own sign-in derives, so it needs no identity service and reaches someone who has never signed in.
- A node's one object store can be an S3-compatible bucket that serves presigned links and CORS itself, with no MinIO: name it in the edge settings, and leave the durable setting empty or name the same bucket at the same endpoint. Uploads and downloads go by presigned links on that bucket, and nothing is copied to, hydrated from or deleted from a second store.
- A home node with no Crystal beside it knows the types its source knows: the enrolment bundle of a home node (`enrol_home --node`) carries every type definition stored on the source, by the server that published it, and the home node stores and loads them. A local shard enrolled from its hosted node can then issue its owner a device credential, whose Key type it learns this way.
- A write over MCP or the API may say how its version was made, as `generation`: the model, input and output tokens, prompt-cache reads and writes, wall time in milliseconds, effort and the acting agent, each optional. They are kept in that version's signed record and returned on its read, and a later version carries only its own write's. A field not among these, or one of the wrong type, is refused with 422 and nothing is written. On an artifact the current store holds, `POST` and `PATCH /artifacts` keep it on the version they write, the same way.
- A type's `token` stamp may name a `seals_to` field: a create naming a persona there is also answered the token sealed to that persona's enrolled key, bound to the artifact, under `issued.sealed`, so a person hands it to that persona's host unread on the way.
- docs/mcp.md: a runnable example that starts a node from the package's own commands and calls whoami and the grant, queue and fork tools over `/mcp`.

- Each MCP tool's `inputSchema` is derived from its op's parameters: the core's own model for a tool the core answers, else the route's request model with the route's path parameters, so `issue_grant` takes every field `POST /grants` takes, and `settle_claim` and `settle_fork` describe their inputs as their routes do. One map turns an op's error into the status and message its route answers, for every tool, and `initialize` names the release that serves `/openapi.json` as the server's version. `max_claims` on a grant is at least 1 over HTTP too.
- The mesh daemon runs the core's peer round on its plane: each node publishes its core's digest and the buckets that moved, and pulls from each other node's published copy the rows that differ, grants signed by the mesh authority key and verified on arrival. A core write wakes the next round.
- A tombstone goes once every reader of the store has acknowledged it: an hourly pass removes each one every durable subscription's cursor is past, and vacates its seq. While the store knows a mesh peer, every tombstone is kept; with no reader at all, every one goes. A creation edge's tombstone is always kept.
- A delete reaches the mesh: each tombstone names the version it deleted, a published leaf carries its tombstones, and a peer that reads one removes its copy while it still holds that version, keeping the tombstone at the deleting node's `(_origin, _seq)`. A copy the peer has changed since is kept, as versions from two origins have no order. A tombstone never removes a grant or a key row. Schema step 8 adds the two columns to a store's tombstone table.
- A core peer follows a shard by its events: it reads the node's event log from its cursor, keeps the events addressed to the shard root, pulls only the rows those events name and moves its cursor, with no digest compared. A peer that was away catches up from the cursor it held, and a write whose event the log lost is found by the next digest round.
- The change feed is read from the store's own rows: a durable subscriber reads each artifact and edge write and each tombstone after its cursor, in `(_origin, _seq)` order, with no body in any event. A write made for a named reason (a workspace binding, an invite, an access change, a lapsed lease) records that name on its row, so a subscriber filtering by it gets the event after it reconnects. A live artifact event carries its row's place, so one cursor serves the live stream and the replay. A write on the core, which has no row in the store, is kept on the feed under its own origin, so a peer following the core from its cursor reads it.
- Each search or read a person makes is kept as an observation of its own on the core, under their Observations root: they and whoever they grant read it, no reader of what it found does, and a search never finds the query it records. An observation is kept for 30 days unless the root's `retention_days` says otherwise, then erased by the purge.
- A delete on the store leaves a tombstone: the deleted artifact or edge's identity at a fresh `(_origin, _seq)`, with no content and no content address, so a reader of the change feed sees which row went. Tombstones sit in their own table, so no read of artifacts, edges, search or reach returns one, and `live_rows + vacated == last_seq` counts each as a row. An eviction of a cached copy leaves none.
- `mantle-follow --source URL --root ID` keeps this shard's core in step with one root on another node, such as a team's board, by events: it pulls that root's rows, then waits on the source's change mark (`GET /core/peer/{root}/wait`), which answers as soon as the source commits a write, and pulls again, so a write there is found by search here within about a second. The source serves a root's digest, a bucket's keys and its rows under `/core/peer/{root}/` to a signed-in person who reaches it; the shard indexes what it applies under its own search key.

### Changed
- Read receipts and the change feed's kept events are kept for the Trash window (30 days) and no longer: the hourly Trash pass deletes older receipts, and older kept events once every durable subscription has read past them, so a subscriber resuming from its cursor misses none. Access log lines keep no client address and no id: the address is `-`, the query is dropped and each id in the path reads `:id`.
- A recall that names its `size` or page (`from`) gets the top of the cosine order, that many; the vector arm's beacon cut decides the count only when the caller leaves it to the recall. Before, the cut kept 1 to 8 hits on a corpus of similar files and dropped the file cosine ranked 2nd.
- `AUTHORITY.md` replaces `ORIGIN.md`: a node runs with no authority by default; two-party control is the optional authority service (`agience-authority`, named by `MANTLE_AUTHORITY_SERVICE_URI`), and how to add it, its threshold custody, what it holds and where Origin fits.
- A credential held to a reach archives and restores over MCP what it may update inside that reach, as its person does, and reads a page by its `state`: a state filter on a read is no longer refused as an archive. Outside its reach, or without Update, an archive is still refused.
- A store keeps no `authority_receipt` table. Every receipt the authority co-signs rides in the row it signs: a grant's document, a containment edge's props, and, for a key principal's origin root, the document of its key artifact. A schema step moves an older store's remaining receipts there, keeps each removal it recorded as a local tombstone, and drops the table.
- `mantle.core.migrate` leaves a node whose body is kept in bytes this node cannot reach, as it does one sealed under a key it lacks, and the run stays ok.
- `mantle.core.migrate` moves a node whose body a list read left sealed but a single read opens, instead of counting it unopened; a node that opens neither way logs why.
- A body read that no key owner opens reports the first, authoritative owner's failure, not the last one tried, so a key missing on a restored copy is named as missing.
- `mantle.core.migrate` leaves a node the person holds no grant to open, such as one reached by a link, counted under `nodes_left` with those it holds no key or bytes for, and the run stays ok.

- A store keeps no `event_log` table. The change feed reads every write from the store's rows, and a core write's event, which has no row in the store, from the feed's own `kept_event` table. On its next open a store that held `event_log` copies its core events into `kept_event` and drops the table, so a reader resumes from the cursor it held.

### Fixed
- The scale tests stretch a budget by the node's load all through the timed work, read in a process of its own, not only by the reading just before it: load that starts while a timing runs, such as a scheduled job on the node, no longer turns a run red with nothing in the code changed. The budgets are unchanged.
- A body a reader holds no grant to open costs one walk of the grant cone per memo TTL and one log line, not a walk and a traceback per candidate on every listing: busy listings were taking 12 s.
- A peer that receives a delete over the mesh erases the artifact as the deleting node did: its row, the blobs no row still names, its search entries and its kept events' payloads, so a delete leaves no copy on any shard it synced to.

- A clean stop of `mantle-serve` checkpoints the store's write-ahead log and resets it, as it is meant to; it had been skipped with a warning on every stop.
- `mantle-import` with no shard answering at its `--url` ends with one line naming that URL and how to start or name the shard, and a non-zero exit, not a traceback.
- `python -m mantle.core.migrate` leaves a node whose body is sealed under a key this node does not hold where it is, counted under `nodes_left`, and the person's run is ok; a node that fails to open for any other reason still fails the run.
- `python -m mantle.core.migrate` leaves a file whose bytes the node holds neither in its content tier nor at an object-store address where it is, counted under `files_left`, and the person's run is ok; it no longer fails the run.
- A node seals what a person writes under their own key from its first write: the core's custody of people's keys starts the key oracle itself, where it read only one something else had started. A record sealed under the node's own key opens on no other node, so a fresh node's first writes did not open on the person's home node after a peer round.
- An account made before the Inbox existed gets an Inbox workspace at its next sign-in, with the starter artifacts linked there. Its own workspaces stay as they are.

- A write on the core (create, update, append, finalise, place and unplace, trash and archive, delete) raises one event on the change feed, as a write on the current store does: it names the node, its root and type, never its record, and is addressed up the core's own containers. The feed sends it only to a person who reads the node on the core, so what the web writes reaches a subscriber.
- The owner-grant collapse pass decides an account in time linear in its grants: each decision reads the person's grants where they are rather than copying them, so a dry run of a 60,000-grant account takes seconds where it took most of an hour.
- The wheel holds the product only. The 14 test modules that sat inside `src/mantle` (`db`, `shard`, `tests`) live under `tests/`, `testpaths` is `tests` alone, and a test fails when a test module or conftest comes back into the package tree.

### Added

- Two cores peer (`mantle.core.peer`): each node's digest of its core rows is compared, and only the rows that differ move, still sealed. A node, its version chain and stream segments, a root's owner, edges, named links and grants travel. Grants are signed by the node holding the mesh authority key and applied only when the signature verifies against the authority public key, as on the lattice path. Of two differing rows both nodes keep the same one: the newer node record, else the greater fingerprint. A round is called in process; rows are added and changed, never taken away, and a file's bytes do not travel yet.
- The core seals each root under its owner's own master key and signs each version with its writer's own key, where the node holds a custody of that person, so a core row copied to another node holding the same person opens and verifies there as theirs. Rows sealed under the node's `core.key` keep opening. The release migration `mantle.system.reseal_core_under_owners` (`--dry-run` counts and writes nothing) reseals existing rows, versions and stream segments under their owners' keys and signs each chain again; it is idempotent. Files and vector cells stay under `core.key` for now.
- An event reaches every container above its artifact, up to the shard root, nearest first, so one subscription on the root hears the whole shard and one on any container hears what is inside it. Each subscriber is still sent only the events whose artifact it may read.
- Each shard has one root node on its core, above every root there, made when the node opens its core and after a migration or a peer round, so a walk up from anything on the shard ends at one place. It is owned by the node itself, which holds its only grant, and its edge to each root conducts nothing: a grant or a deny on it reaches no root and nothing inside one. It stays on its shard and never crosses in a peer round, and a share preview never names it.

- `mantle-import` brings a person's first sources onto a running shard over its core API. `mantle-import folder DIR` makes a node of one workspace per Markdown and text file, found again by its path on a rerun: an unchanged file is left alone and a changed one rewritten in place. `mantle-import transcript --title T [FILE]` appends a transcript line by line, about once a second, so its words are searchable while it grows.

- The README's quickstart has Windows steps in PowerShell: install, keys kept in the Credential Manager, serve on 127.0.0.1, a 30-day token for Claude Code, and `mantle-doctor`. A test holds their commands and flags to the CLI.
- A home node issues its owner a device credential: `python -m mantle.system.device_credential --out PATH [--days 90]` makes the owner's own Key on the node's core, reaching every root they hold there, and writes its `agk_` token to a file only its owner reads. Every client on the machine signs in with it: the node checks it from the Key's stored hash on the core with no network call, so it reads and writes over MCP while Origin is unreachable, as the owner the node was enrolled for. An altered token, or one whose Key is archived, is refused.
- Every word of a text body finds its node on the core. The core's search indexes a `text/*` node's body beside its title, description and tags, as blind tokens under the content field, at each create and write; a rewrite of the body drops the words it no longer holds, and a body that is not text, or is held by reference, is not read as words. The release migration `mantle.system.index_core_bodies` (`--dry-run` counts and writes nothing) indexes the bodies the core already holds; it is idempotent.

### Fixed
- A node moved to another home opens its file, and each kept version's file, under its new home: the files are resealed there with the rest of the node, and the copies sealed under the old home are erased once nothing names them.
- A core version whose stored row was changed reads as tampered wherever it is read (History, a version, the chain): a whole row or a delta that does not open, a delta whose base is gone or was changed, and a delta that does not rebuild a record on its base. Before, a changed base or delta could surface as a decompression or JSON error.
- A finalised stream is searched as its content is now: finalising drops its segments and indexes its content in their place, and each later update indexes it again, so a sentence edited out no longer finds it and one written in does.
- Every write that keeps a version prunes the node's History, a rule's change to another node (a counter that numbers each item made) included, so no node's History grows without bound. A node keeps the number of versions its context's `keep_versions` sets (0 keeps every one); a node that sets none keeps `MANTLE_CORE_VERSIONS_KEEP`.

### Changed

- `mantle.system.manage_content_tier` reads and writes each artifact as its maker, so one run addresses every person's stored content with no principal named, and its writes are paced like the other release jobs.

- A creation edge removed from a store is marked on its tombstone, and the store's digest of reach reads a deleted member from there, with no separate receipt row. A store migration moves the existing marks onto their tombstones.

- The authority ledger's head and the feed's cursors are kept in `seq_counter`, each with the hash of the entry it stands on, so the feed's chain is verified on from that entry. A store's existing cursors move there at the next start.
- Each receipt the authority co-signs for a grant or a containment edge is kept in that row: the grant's `authority` field, or the edge's `authority` prop, holding its seq, entry hash, signature and key id. The receipt travels with the row and verifies with the authority's public keys. A store's existing receipts move into their rows at the next start; the receipts table keeps the ledger head and the feed cursors.
- A confirmation Origin did not hear and a withdrawal it did not take are kept in the process, retried before the next change to reach, and found again after a restart: at startup and on the feed interval Mantle reads Origin's list of its own unconfirmed entries (`/internal/authority/entries/unconfirmed`) and settles each by its row here. A write that landed is confirmed, a widening that never landed is withdrawn, and an entry under two minutes old is left to the write that may still be landing. The `authority_compensation_due` and `authority_confirm_due` tables are dropped by a schema step.

## [0.3.8] - 2026-12-12

### Fixed
- An account's Inbox is found among the workspaces the person made, oldest first, not by opening every workspace they reach, so the first request of a person who reaches many workspaces no longer holds other requests behind it.

## [0.3.7] - 2026-12-12

### Added
- Each write on the core is a version signed by its writer that names the digest of the version it replaces, so a node's versions verify back to its first and a version changed by anyone but its writer is refused. The release migration `mantle.system.sign_core_versions` signs each record the core held before, in place, as its node's first version.
- An agent's one search joins the vector arm to the words': the MCP `search` tool and `POST /core/search` take the query's `vector` and its `space_id`. Both arms give candidates; the vector orders every one with an embedding in that space, and the words' hits with none follow, with no weight blending the two. Each result the vector ranks names its embedding's model, dimension and space and its distance. `create_artifact` and `update_artifact` take the `model_id` that made a supplied `vector`.
- A local shard's owner reads their encrypted content while Origin cannot be reached, across a restart: `POST /device-seal` with a passphrase seals each key their own sign-in opens to the device (under the passphrase, stretched with scrypt, and the device's own `device-seal.key`), and after a restart `POST /device-seal/unseal` opens them again. Offline, only the owner who unsealed is served, on their own credential, and only a key that matches the key check stored with this node's share; an answer from Origin is never overridden, and a copy of the sealed files without the device's key opens nothing.
- The core's store has its own backup and restore: `GET /system/backup/core` (platform admin) and `python -m mantle.scripts.backup --core --to FILE` take a consistent copy of `mantle-core.db` that records the check values of `core.key` and `content.key`, and `python -m mantle.scripts.restore --core FILE` puts it back beside the restored store, refusing keys it was not taken under. A shard restored this way finds by search what the shard it came from found. The route answers 404 on a node with no core.
- `GET /credentials/whoami`, and the MCP tool `whoami`, answer any caller its own ids: the principal it acts as, that principal's kind, and its user id. A grant key is its own principal and has no user id, so a client holding one can learn the id it acts with; a person's token names its user id. Nothing but the caller's own ids is answered.
- `python -m mantle.system.collapse_grants --as PERSON | --all [--dry-run]` drops each owner grant a person's grants on containers already cover: an active allow the person issued themselves, on a node they reach for every action it carries from the grants they keep. Every deny and every share is kept, grants are decided parents first, and each revocation is journaled to Origin as a narrowing by the system principal. It is resumable (a rerun finds the revoked grants gone), and `--dry-run` decides and counts and writes nothing. Its report is the check: what the person, and each person they shared with, reaches before and after, action by action; it exits 1 when that changes.

### Changed
- A create inside a workspace or collection whose owner's rights the creator holds writes no grant on the new artifact: the creator reaches it through its creation edge (ownership comes from containment), so a person's grants no longer grow with everything they make. A creator without those rights (an Inbox's create-only sender) still gets one update-only grant, and a create inside another artifact that holds members (a stream's segments) keeps its grant, which puts that home in its creator's recall. Archiving decides by reach on the container, not by a grant on it alone. The commit mirror copies a person's allow to the core only where reach does not already give its actions from above, as the migration does; denies and shares are copied as before.
- The MCP tool for finding artifacts is `search`: `{"query": "..."}`, with an optional `size` (10, at most 50). It answers `results`, best first, each with the artifact's `id`, `title`, `content_type`, `text`, the `collection_id` it was made in (when the caller may read that collection), `created_by`, `modified_time` and `score`, and `total`. It replaces the `recall` tool, whose `query_text`, filters, vector, sort and paging arguments the node's search never read. `POST /artifacts/recall` is unchanged.
- Share and admin conduct down creation edges. A root's owner shares and administers what was made inside it through the root's grant, with no grant on each artifact: `can_share`, `can_admin`, `effective_flags` and the core's reach count share and admin held on a node above the artifact on its creation chain, each creation edge carrying the action. A secondary containment edge or a link never conducts them, so placing an artifact in someone's container gives them no authority over its grants. The other actions an invite may hand on from an artifact are the ones the person reaches it with. Origin co-signs by the same rule (agience-prism-py `prism.trust.reach`).

### Fixed
- Under `MANTLE_KEY_PROVIDER=keychain`, a key store that cannot keep a key is refused, never read as one with no keys: on Linux the node stores a probe item through `secret-tool` and reads it back, so a keyring that is locked or has no D-Bus session stops the start with its reason, where a lookup that failed in silence read as a missing key and could lead to new keys. `mantle-init-keys` refuses, even with `--force`, to write a keyset into the store while secret files are still in `KEYS_DIR`. A key the node mints at first start is stored once when two processes mint it at the same moment. `python -m mantle.scripts.keys_to_keychain` moves a keyset into this machine's own store, the Windows Credential Manager and the Secret Service included, where it used the macOS Keychain on every platform.
- Under `MANTLE_KEY_PROVIDER=keychain`, each secret is stored as an entry of its keyset, named by the resolved `KEYS_DIR`, so a second keyset on the machine (another shard, or `mantle-init-keys --keys-dir` elsewhere) neither overwrites the first's keys nor reads them as its own, and a restore's key check reads the keyset it is given. Entries stored by bare name stay with the first keyset that reads them.
- `GET /core/visible` takes `named`: only the nodes whose title holds that text, case aside, so a picker finds a collection from part of a word ("Boar" finds "Board"), which search's whole-word matching cannot.
- `GET /core/search` reads its query in the search language: field filters such as `type:`, `tag:` and `title:` keep the nodes that meet them, `!` before one excludes them, and a filter that cannot be resolved answers 400. A filter was searched as words, so a picker's query for one collection by name found other nodes whose titles held those words and showed no results.
- A delete on the core erases what the node held from the shard's files: each file blob of the node and of every kept version is removed from the content store when no other row names it, a blob another row still names is kept and listed under `shared_blobs`, and the core's store zeroes the freed pages (`secure_delete`) and checkpoints them out of the WAL. `DELETE /core/nodes/{id}` answers `deleted`, `blobs` and `shared_blobs`.
- `POST /artifacts` into a workspace on the core keeps the `tags` it is given, as the node's tags, where it dropped them.
- A search over many collections reads the posting store about half as much. A token with no entries is looked up in the legacy layout only for owners that still hold legacy postings, and an owner's tokens are read in key order. The narrowing's log line splits the prefetch into `tokens`, `entries` and `legacy`.
- A node's start-up warm-up takes less time per grant holder. It resolves each holder's read cone before the collections the holder keeps keys for, so that step asks the held cone which collections the holder reads, where it walked up from every collection in the store; and it lists the store's collection ids once, by id, for every holder, where each holder's step read and parsed every collection.
- A workflow run's step can list what it may see. On a run's or a timer's delegation, `GET /artifacts/visible` and the core's `/core/visible` and `/core/roots` answer only inside the reach the person approved, so Run now no longer fails with 403 on a step such as "List my collections".
- A signed-in search over thousands of collections takes its own time while the node does other work. Its read of the query's postings came back one row at a time, and beside another busy thread in the process each row waited for its turn at the interpreter, so a search that takes about a second alone took several on a busy node. The read now comes back in one row, and the search's time limit stops a read from a watchdog thread.
- The pace probes Origin's health check on `/healthz`, the route Origin serves. It asked `/health`, which Origin answers 404, so every probe read as no answer and every paced job (a promote's ledger co-sign among them) ran at its slowest rate.

## [0.3.6] - 2026-12-09

### Added
- The core keeps an archived node for good. `POST /core/nodes/{id}/archive` (Update) archives it: it leaves live lists and search, `GET /core/nodes/{id}/children?state=archived` lists it, and the Trash purge never deletes it. `POST /core/nodes/{id}/unarchive` (Update) makes it live again. Only a delete puts a node in Trash, and a node deleted from the archive starts its 30 days then. An artifact update to `state: archived` on a core node archives it this way; `children?state=archived` no longer lists Trash, which `GET /core/trash` lists.
- Sharing a node only the core holds needs nothing from Origin's replica. `POST /grants/preview {resource_id}` answers the owner's preview from the core in Origin's preview shape (parents, the active grants on it and on them, and a digest). `POST /grants` takes that digest as `preview` and refuses a make on a picture that changed (409). `POST /grants/claim/origin {token, principal_id, address_digest}`, for Origin's service identity only, claims an invite Origin keeps as a record about the person: the token's hash and the address digest are checked against Mantle's own invite, and the grant is written here.
- `PUT /operator-definitions/{server}` stores the persona tools' operator definitions system-owned, with no grant and no edge, as type definitions are stored; a definition the server no longer sends is archived. `GET /operator-definitions` lists them. The persona host only. They persist in the store, so a restart serves them before the host publishes again.
- A workflow guard `signed` (`{field, binds}`): the field must be a token the node's authority signed for this artifact, and each bound field must equal its claim, so a transition only the authority decides (an approval's) is refused without it.
- An agent's exchanged token (`act.sub`, RFC 8693) takes only the actions its scopes name, one scope per action (`agience:read`, `agience:update` and so on), and never more than the person in `sub` holds. A token whose scopes do not name `agience:read` is refused with 401; any other action it leaves out answers 404. `EXTERNAL-ISSUERS.md` lists the scopes.
- The core (`/core`): one store of nodes, edges and grants that a person's reads, lists, searches and writes go through, with its one-way migration from the current store, `python -m mantle.core.migrate --as PERSON [--dry-run]`, resumable and checked by counts.
- Every node `/core` answers (a root, a list member, a search hit, a write) names the actions the person holds on it (`allowed_actions`), so a workspace from the roots shows what the person can do in it.
- `python -m mantle.scripts.grant_census --path LATTICE [--json]` counts a node's grants, read-only: by grantee type, state and effect; the grantees holding the most; duplicates; orphans (a grant whose resource is gone); grants on containers and on members; member grants that the creator's admin grant on the origin container already covers; and the origin containers whose members carry the most grants. Ids show as their first eight characters, and no name or content is read.
- A node names its identity provider in its protected resource metadata (RFC 9728). `IDP_PROVIDER` names the kind of prism adapter, and `IDP_ORG`, `IDP_AUTHORIZATION_SERVER` and `IDP_ISSUER` describe the provider, as Origin's settings do. The issuer the adapter derives is listed after any other authorization server. A provider the adapter refuses is left out and logged.
- A token the node's identity provider issues for the node's resource (`MANTLE_URI` as its audience), such as one a gateway in front of its MCP endpoint obtains, is accepted, with the provider's own keys. A token the provider issues for another audience is refused, as is any token on a node with no declared `MANTLE_URI`. An `AGIENCE_TRUSTED_ISSUERS` entry for the same issuer takes precedence.
- Grant and revoke requests: `POST /grants/requests` files a request for a grant (a role or actions on a resource, for the caller or a person or group they name) or to revoke a grant (`revokes`), by whoever holds something on the resource or holds the grant. It waits in the new `requested` state, conferring nothing, until an admin of the resource approves it (`POST /grants/requests/{id}/approve`: the grant becomes active, narrowed to what the approver holds, or the named grant is revoked and the request `applied`) or an admin or the asker refuses it (`/refuse`: `refused`). Each step is a grant entry in the authority ledger.
- `GET /grants` lists by grantee as well as by resource: `grantee` (with `grantee_type`, `user` by default) lists the grants naming that grantee on the resources the caller administers, and is refused (403) when the caller administers none of them. Name one of `resource_id` or `grantee` (400 otherwise). A list comes a page at a time, oldest first: `limit` grants (50, at most 200), and `after` a grant id starts the page after it. While more remain, the `Link` header names the next page with `rel="next"`.

### Fixed
- A grant or containment edge on a node only the core holds is decided by the core alone: it is not sent to Origin to co-sign, and the comparison with Origin's replica of reach leaves it out. An invite to a workspace made on the core is no longer refused as unknown to Origin's replica.
- A key reset (`mantle-init-keys`) into a new store leaves its `.data/` directory 0700 and the server lock 0600 whatever the shell's umask: the lock check, its first write there, made them group-readable (775 and 664) under umask 002.
- A search has a time limit: 30 seconds from when it is asked, its wait for a search thread included (`MANTLE_SEARCH_LIMIT_S`). Past it the search stops between its stages, or inside the posting read it is in, and `POST /artifacts/recall` answers 503 with `Retry-After`. A search over thousands of collections ran for minutes and held the store reads every other request was waiting on.

## [0.3.6] - 2026-12-07

### Fixed
- A signed-in request walks the caller's visible set once per action, whatever access paths it takes. Each MCP message is one read: access checks, allowed actions and the oracle's visibility answers reuse one walk and each target's answer, where each built its own walk again. With many grants, an MCP call held a request lane for minutes; every verdict is unchanged, and a grant or link written during the request answers its next check.
- The authority ledger seed goes on past a row Origin already holds from an ordinary entry, counting it as held at Origin, where it stopped the whole pass and left the rows after it unsent.
- The authority ledger seed sends an edge whose member Origin has not seen, even when its collection is one Origin holds, so a collection made before the ledger comes into Origin's replica and takes new edges.

## [0.3.5] - 2026-12-06

### Fixed
- A listing page walks the caller's visible set once, not once per member. Inside one read, the oracle keeps each target's answer and asks about the collection before the member, so a page of one collection resolves access once. With many grants, a signed-in listing held every request lane for minutes; every verdict is unchanged.

## [0.3.4] - 2026-12-06

### Added
- `POST /artifacts` and the MCP `create_artifact` tool take an optional `create_key`, a UUID the client picks, so a retried create makes no second artifact. The id is derived from the caller and the key, so another caller's key never reaches it. A create whose key already made an artifact the caller may read answers 200 with it, unchanged; the first is titled as a keyless create is. The same key still being created, or naming an artifact the caller may not read, answers 409. A key that is not a UUID, or one sent with `identity` or `source_artifact_id`, answers 422.
- A workflow rule `{on: due, due: {field: F, to: S}}` moves an artifact to `S` once the ISO time in its own field `F` has passed, as the platform and through the workflow's transitions and guards, and clears `F`. Each write arms it at the time the field holds; the queue's lease sweep runs it. A move no transition allows leaves the artifact where it is.
- A workflow guard `unique: FIELD`: the write is refused (409) when another item of the same type, made in the same collection and not done, holds the same value of that field, compared trimmed and case-folded. The refusal names the live item. Done is the queue's `done` state, else each `closes` state. A workflow's `create: {guard: {...}}` is a guard every create of the type must meet, so `unique` there refuses a duplicate create.
- A workflow rule `{on: stays, stays: {state: S, seconds: N, set: {...}}}` writes its fields on an artifact that has been in `S` for `N` seconds, as the platform and through the workflow's check, once per entry into `S`: it is written again only after the artifact leaves `S` and comes back. The queue's lease sweep runs it. An artifact already in `S` when its type takes the rule counts from then.
- A workflow's `queue` may set `per_holder`: the most items one holder (its principal, machine and runtime) holds at once in a collection. A claim past it, by name or by the next item, is refused 409 naming the items held, decided in the claim's own write. A settled, released or lapsed item frees the holder. A queue with no `per_holder` is unchanged.
- `GET /artifacts/{id}/children` and the MCP `get_children` tool page by cursor: a page with more after it carries `next_cursor`, and sending it back as `cursor` starts the next page right after the last member shown. A page is read by a seek on a new index of each container's members in order (`ix_e_order`, built when the store opens), so a page deep in a large container costs what the first one does, and paging the whole container reads each member about once. `offset` still works, and still costs every member before it.
- A `/events` subscription can follow a set: its filter's `where` names artifacts in the recall filter syntax, and each change to one the caller may read arrives as `set.entered`, `set.changed` or `set.left`. The set starts as what the filter selects now among what the caller may read, and a durable subscription stores it with its cursor, so a resume hears what it missed. A filter also takes `artifact_ids`. A recall or set filter reads any context key as `context.<key>:value`, opened as `title:` is.
- A create, update or upload is refused with 507, before it writes, when the disk under the store or the CAS has less free space than `storage.reserve_mb` (default 512 MB); reads, recall and erase still work. A write whose row fails after its body was stored removes that body.
- `POST /artifacts/{id}/move-check` asks whether a workflow move would be allowed without making it. It takes `to` (the state) and, optionally, the `context` and `content` the write would send, and answers `allowed`, the state field, the stored state, and the refusal and status the write would answer, from the same guard code. Nothing is written and no event is sent. It needs update on the artifact, as the write does.
- `GET /system/metrics` (platform admins) serves each route's latency as a Prometheus histogram, by route template, method and status class, with buckets from 50 ms to 30 s. It names no id, principal or query text, and a path no route matches counts as `unmatched`. The counts are the running process's.
- `mantle-service` runs a local shard on macOS as a per-user launchd agent. `install --data-dir DIR [--port P]` writes the agent into `~/Library/LaunchAgents` and loads it: it starts at login, serves the directory on 127.0.0.1 only, logs to `DIR/.data/logs/mantle-service.log`, and launchd starts it again after it exits non-zero, within seconds. A clean `stop` leaves it stopped. A second agent for the same directory is refused. `start`, `stop`, `status` and `remove` act on it, and `remove` keeps the data.
- A started node warms the access resolver for the principals its access log names in the last day, newest use first and as many as the resolver holds, on a thread of its own: their grants, the collections they hold keys for and their read cones. `/health` answers 503 `warming` until that is done or `MANTLE_WARM_BOUND_S` (60 s) has passed, so a node is put in service warm and a slow warm-up never keeps it out. A store with no access history is ready at once.
- A workflow guard `within: {field: NAME, seconds: N}`: the move is made only while now is at most N seconds after the ISO time in that field of the artifact's context as stored before the write. A missing or unparsable time fails it, and the refusal (409) names the guard.
- A workflow guard `holder: FIELD`: the move is made only by the principal whose id is that field's value in the artifact's context as stored before the write. Another principal with the same grants is refused 409 naming the guard, and a write that names itself holder does not move in the same step. A rule's own write is not held to it, as with `grant`.
- `python -m mantle.scripts.restore` puts a node back from its backup into an empty data directory: the store copy, the key files, the content blobs and the search indexes. A backup now records a check value for each key the store is sealed under (`encryption.key`, `content.key`), a keyed hash that reveals nothing of the key, and a restore under keys that do not match those values writes nothing. A backup that records none restores only with `--unverified`. The README states that restoring a backup brings back what was erased after it was taken.
- A workspace defines a content type for itself alone: a type artifact (`application/vnd.agience.type+json`) created in the workspace, its context naming `target_content_type` and the `definition`. Its `workflow` guards that type's artifacts created in the workspace or in a collection under it, the nearest definition first, and leaves the same type in any other workspace alone. Only a person who holds admin on the workspace writes one (403); a malformed workflow is refused (422), and so is a type the platform defines, builtin or a persona's (409).
- A grant to an artifact (`grantee_type` `artifact`: the parent artifact holds actions on the child) is made at `POST /grants` on the person's proof, through `POST /grants/prepare` like any direct grant. It asks what the ledger's rule asks: allow only, of create, read, update, invoke or add, with each held on the child and update on the parent; admin on the child is not needed. The parent is never a principal: no one granted on it reaches the child through it.
- An invite is made here on the person's proof, as a direct grant is: `POST /grants/prepare` takes `grantee_type: invite` and returns the entry and its id with nothing written, and the invite is sent again with `grant_id` and `proof`. Its claim token is derived from its id under the node's key and is shown once the invite is made. It is closed through `prepare-revoke` the same way.
- `MANTLE_AUTHORITY_SERVICE_URI` names an authority service in Origin's place as the node's co-signer and holder of share 2. The ledger and share calls go there by the same contract, signed for audience `authority`, and so do the reach comparison and closing a bootstrap window. Feed entries then verify under the authority manifest's `authority` anchor. Reach verdicts, delegations and people still come from Origin. Unset, nothing changes, and a node with no authority named sends nothing.

### Changed
- A recall with a scope and no query text (vector-only, filter-only or fused) reads only the scope: its collections and their members are asked of the light cone and read, not every document the caller can see.
- A context update from a writer that could not open the artifact's sealed keys (a narrowed delegation, such as a persona writing for the person) keeps the stored sealed blob, so the write's seal merges into it or refuses. Such a writer can no longer erase the title and other sealed keys by writing back the context it read.
- `services/grant_store.py` is removed: grants are read and written through `db.backend` only.
- Reading an artifact takes one count of its members; `has_children` is that count above zero, so a read with members asks the containment index once instead of twice.
- An `X-Agience-Challenge` for a key flagged `requires_nonce` works once: the store spends each valid challenge (`spent_challenge`, kept until its window closes) and a second use is refused 403. A challenge stamped more than 60 seconds ahead of the node's clock is refused. A stamp may carry a random part after the time (`{ts}.{random}`), so two challenges issued in the same second are each good once. `POST /artifacts` no longer checks the challenge a second time: `get_auth` checks it for every route.
- Raw recall candidates take each artifact's collection from the light-cone resolve and its cell principal from the authorized contexts, so a candidate costs no store read and a larger candidate budget reads no more.
- Deleting a workspace detaches its members in one write: `remove_artifacts_from_collection` (the store's `delete_members`) unlinks them together and moves the reach generation by one `remove_all` step, so a large workspace no longer pushes held light cones out of the reach log. A held cone that does not hold the workspace is carried over that step; one that holds it is read again.
- A grant key's authority is worked out once per reach generation: requests with the same key read the issuer's grants again only after a grant or containment write, or once a grant the answer was read from expires.
- `DELETE /system/users/{id}/revoke-admin` answers 404 and writes nothing when the user holds no admin grant on the authority collection; it no longer mints a read grant for a mistyped id.
- `DELETE /system/users/{id}/revoke-admin` answers 404 and writes nothing when the user holds no grant on the authority collection; it no longer mints a read grant for a mistyped id.
- A mesh node accepts a pulled shard only for the region it asked for and only when it is newer than the copy it holds, and keeps only the items the shard's manifest signs. A peer can no longer answer with another region's shard, roll a region back to an older version, or slip in an unsigned item a cell read would then be served.
- Using a grant key writes nothing to the store: a request no longer records the key's last use, so a busy key takes no write lock, no new seq and no move of the reach generation.
- The content cache keeps its disk floor with one eviction routine, for writes and for the drain alike: least recently used first, and never the only copy. A pass that frees nothing is not repeated for 60 seconds, or until a promotion makes an object evictable, so writes below the floor with nothing durable no longer each read the whole cache and ask the remote about every object.
- An MCP tool call is refused with INVALID_PARAMS, before its handler runs, when an argument breaks a bound the tool's schema declares (`minimum`, `maximum`, `enum`, `pattern`, and the length and item counts). A list tool's `limit` and `offset` are kept to the page bounds the HTTP routes keep, and `list_links` to its direction and relationship values.
- A workflow transition is checked inside the write that makes it, under the store's write lock. Of two writers moving one item without If-Match, the second is checked against what the first committed and refused 409 when no transition leads from there. Before, it was checked on the state it had read and could write over the other's move.
- A durable subscriber's ack stores the cursor it names, not the furthest position the socket sent, so what was sent and not yet handled comes again after a crash. An origin the ack leaves out keeps its stored position, and an older ack never moves the stored cursor back.
- A vector search finds what a write indexed a moment before, and nothing of what an erase removed: the opened-cell cache serves a cell only while the sealed cell as stored is the one it was opened from, checked on each search, from any worker. Before, a re-indexed or erased cell kept serving its old chunks for up to 60 s. The cache also drops expired entries and holds at most 4096 cells, so plaintext does not outlive the TTL in memory.
- The expiry run reads an artifact's expiry from its head (its live version, or its newest when archived whole), and erases the head with its whole lineage. Before, an earlier version snapshotted with an old `expires_at` was judged on its own: an artifact whose expiry the person extended or cleared lost that version, and the run counted it erased.
- A `none_linked` guard reads the items it links to in one batched read, takes each state from the context as stored (a queued type keeps its state field in the clear), opens only an item whose state field is sealed, and resolves each linked type's workflow once. Before, it made two reads, a decryption and a workflow resolution per linked item.
- Editing or reading back one artifact's vectors opens the search cells that hold it, not every cell of its collection. Each artifact has a sealed record of its cells beside them, named by a keyed hash so no file name reveals an artifact. An artifact indexed before records existed is found by opening every cell once, on its next edit or erase, and that pass writes its record.
- Erasing an artifact purges its search index entries under every collection that links it in, whatever the link's label. Before, only `contains` links were read, and only a bounded peek of them, so a collection linking it by a named relation kept its entries.
- A vector search reads and decrypts its cells side by side, at most 16 at once (`CELL_LOAD_CONCURRENCY`), and scores each in the same order as before, so its hits are the same. A search over many collections costs about its slowest cell reads, not their sum.
- The bootstrap window, the bootstrap tool and the version-restore check ask `LightConeResolver.holders` who holds a grant on one resource, read by the reach index; the bootstrap tool closes the window only on an admin grant, as the window does.
- A listing finds the caller's deny grants in one pass over their grants, whatever the number of actions it attaches. Before, each action scanned every grant, which cost a 60,000-grant account about four seconds on a cold list.
- An agent's change to reach on a grant key goes to Origin's authority ledger on the key itself: Origin checks it against the key entry it holds and co-signs what the key's members reach, and a refusal is not written. Before, record mode wrote it on without a receipt, with an alarm. A key Origin did not mint (answered 401) is written with the alarm in record mode and refused under enforce. The key's token is held for the ledger alone and never opens a key share.
- Share and admin checks (creating an invite or a grant, revoking one, and the ceiling a new grant is clamped to) refuse under a deny that reaches the item from a container: up its creation chain whatever each edge conducts, or down an edge that carries the action. Before, only a deny on the item itself refused them.
- Where a vector recall stops, and which windows of a body make a hit's excerpt, are read by Entroptics: `entroptics-context` (`cut.select`, `lock.top_break`) on `entroptics`. The `[semantic]` extra takes `entroptics>=0.2.13` and `entroptics-context>=0.4.0`, both Apache-2.0, and needs numpy 2. Mantle's own copies (`search/beacon/engine.py`, `cut.py`, `instrument.py`) are gone. `MANTLE_SEARCH_CUT=beacon` still names the cut, and `none` still turns it off.
- One access rule answers listing, search and a collection key. An item linked into a collection by someone who held Share on it now lists and appears in search for that collection's readers, as opening it already did. A deny on a collection holds against everything created under it, whatever each edge carries, and against what is linked into it by an edge that carries the action. It beats every allow.
- `POST /artifacts` refuses an unknown field with 422 naming it (`extra_forbidden`), as the MCP tools do, instead of answering 201 and dropping it.
- `mantle-serve` listens on `127.0.0.1` unless `--host` names another address, so a local shard is not reachable from the network by default. `--host 0.0.0.0` listens on every interface, as the default did before.

### Fixed

- A grant that expires while its holder's grants are being read stops authorizing at its expiry. The memo's expiry cap is read before the answer it bounds, so a slow read no longer holds an expired grant for the whole memo TTL.

### Added
- `recall` takes `with_links`: each hit carries the typed links its artifact holds, each `{relationship, id}`, with any end the caller may not read left out. With `artifacts`, each artifact read whole carries them too. The MCP `recall` tool takes the same argument.
- A direct grant takes `effect` (`allow` or `deny`) and `can_evict`. `POST /grants/{id}/prepare-change` returns the entry a change of a grant's actions would make, with nothing written, and `PATCH /grants/{id}` makes it on the person's proof in `X-Grant-Proof`, as a create and a revoke do. Both need admin on the resource, and an allow is narrowed to what the caller holds, proof or not. An invite is always an allow.
- `ENCRYPTION.md`: which stored bytes are encrypted (content blobs, artifact rows, grants, settings, the lexical and vector indexes, backups), under which key, where each key lives, and what stays in the clear. The README and KEYS.md link it.
- `POST /system/erasure` erases one artifact (`artifact_id`), or every artifact of one type homed in a collection (`collection_id` and `content_type`), in the running server and under its write lock, while other requests are answered. It is a dry run unless `apply=true`, reports in the person erasure's shape (`found`, `total`, `removed`, `failed`, `destroyed`, `kept`, `complete`), and lists a container or a member linked in from another collection under `refused` with why. Admin-only.
- Retention: `PUT /artifacts/{id}/retention {"expires_at": TIME}` (needs `delete`) sets when an artifact expires, and a type's definition can declare `retention_days`. An hourly expiry run erases each expired artifact through the erase a delete runs, so no version, blob, embedding, edge or index entry is left.
- The README names the supported Python versions (3.11, 3.12, 3.13, as pyproject declares) and how releases and their changes are published, and SECURITY.md says how to report a vulnerability privately.
- Create takes `tags`, the ids of group artifacts to file the new artifact in as well (REST and MCP): one membership edge from each, sharing it with no one, and nothing is created when any group refuses the caller's add (403, 404, naming it). Recall's `tag:<group id>` finds an artifact by any membership edge, not only its origin parent.
- A recall filter `owner_id:me` names the caller, so a person's recall can leave out what the platform seeded and others shared (`!owner_id:me` keeps only those). A recall hit's title is never null: `Untitled` when the artifact has no title or name the caller can open. Every count a DELETE answers carries a description in the schema.
- A recall of nothing but filters (`type:application/pdf`, `tag:budget`, REST and MCP) lists the artifacts the caller can read that the filters name, newest first, with `ordering: "recency"` and no score, instead of answering 400. `candidates: true` still refuses one.
- `ORIGIN.md`: running a node without Origin, adding Origin later (`cosign_authority`, then threshold custody where it applies), getting Origin and its licence, where it runs, what the node does while Origin cannot be reached, and what Origin holds.
- `POST /artifacts/{id}/versions/prune` with `{"keep": N}` keeps the newest N earlier versions and erases the rest as a delete erases: each pruned version's row, its edges and each content blob no version still references. The artifact and its current version stay. It needs `delete` on the artifact and answers the counts a delete answers, with `kept_versions`.
- A stream grows by segments: `POST /artifacts/{id}/segments` appends one, a member of the stream with its text, its `start` and `end` seconds and its own optional `vector`, so each is recalled on its own and the stream is never rewritten by an append. The first append marks the stream `context.stream.state: "open"`, so a client that stops mid-way leaves it readable. `POST /artifacts/{id}/finalise` joins the segments in order into the stream's content and records `segments` and its `sha256`; a finalised stream refuses appends (409).
- A node serves several embedding spaces side by side, one AnchorSet per `space_id`, up to `MANTLE_MAX_SPACES` (default 2). A write and a recall pick the set by their `space_id`, and a call that names none reads `MANTLE_DEFAULT_SPACE`, else the first set. Replacing an artifact's vector in one space leaves its vectors in the others, so a client re-embeds with no downtime; an erase strips every space. `manage_anchors --action drop --space S` stops serving a space and deletes its cells, `--action inspect` lists every space, and `/status` reports them under `anchorset.spaces`. Mesh queries route in the query's space.
- Recall takes `sort: "fused"` (REST and MCP), which ranks by both the query's terms and its `vector` by reciprocal rank fusion of the coverage order and the cosine order. The cosine half ranks everything the caller can read within the filters and scope, so a hit near the vector can come back without the terms. Each hit's `score` is the fused value, with `rank_lexical` and `rank_vector` beside it, and the response says `ordering: "fused"`. It needs both terms and a vector. The default order is unchanged.
- `/health` answers readiness with no token: 200 when the store answers, 503 with `Retry-After` when it does not. `GET /system/backup` (platform admins) downloads a consistent copy of the running store, and `python -m mantle.scripts.backup --to FILE` writes one on the node; both use `VACUUM INTO`, never a copy of the database file. A second `mantle-serve` on the same store prints one `already running` line and exits with status 3. `/openapi.json` names the release it describes. `OUTBOUND.md` lists every connection the node may open and how to turn each off.
- A recall hit carries `source_uri`, `source_sha256` and `content_locator` when the artifact holds its content by reference, so a client can fetch the content from where it lives. Each stored vector records its `dimension` beside `model_id`, the embedding model that produced it.
- A write made for a request waits at most `MANTLE_WRITE_WAIT_S` seconds (10 by default) for the store's write lock. A write that cannot take it in that time writes nothing and answers 503 with `Retry-After`, as does a write that another process holds the database lock against. Background work still waits for as long as it takes. `CONCURRENCY.md` describes the single-writer model and how to shard by type or by time.
- `MANTLE_KEY_PROVIDER=keychain` keeps a node's secret keys in the macOS login Keychain instead of files in `KEYS_DIR`: the content key and its earlier keys, `encryption.key`, `mantle.private.pem`, `inbound_nonce.secret` and `principal.secret`. `python -m mantle.scripts.keys_to_keychain` moves a keyset there, removing each file only once its key reads back whole. `KEYS.md` says how each key is replaced under each provider.
- An artifact may hold its content by reference: with no body, its context names `source_uri` (where the content lives), and optionally `source_sha256` (the SHA-256 of the bytes there) and `content_locator` (a URI to fetch them by). Each URI must be absolute and the hash 64 hex digits, or the write answers 422. Such an artifact is recalled by its metadata and by a vector its writer supplies, and `GET /artifacts/{id}/content` answers with an `application/vnd.agience.content-reference+json` document naming the reference, never with a redirect.
- `MANTLE_LEXICAL_BODY=full` makes keyword recall find a body by any word it holds, a long transcript included. The default, `offer`, indexes the body's densest spans, so a word outside them is found only by the title, the description or a vector. Bodies already written keep what they were indexed with until a reindex.
- `/artifacts/visible` and MCP `list_artifacts` take `sort=FIELD`: a typed listing pages by that field (the artifact's own, else its context's), lowest first, then oldest first; `-FIELD` pages it highest first, and an artifact without it comes last.
- Schedules: an `application/vnd.agience.schedule+json` artifact names a cron expression (five fields, UTC), the operator or run it fires, the grant key the firing runs under, and optionally a role and `enabled`. Each minute, every schedule that is due fires once. The firing is a pending `scheduled-run` work item in the schedule's collection, naming the schedule, the target, the grant key and when it was due, which a runtime holding the role takes from the queue. The schedule records `last_fired_at` and `fired`. Times missed while the service was down fire as one firing.
- A grant can name an identity provider's group as its grantee (`grantee_type: "group"`, the group's name, and `group_authority`, its issuer tenant, the granting person's own by default). A person whose token from that issuer names the group in its `groups` claim reaches what the grant allows, by its actions, until that token expires; the next token states the groups again. Mantle copies no membership.
- A collection is a work queue. `POST /artifacts/{artifact_id}/claim` on a collection (MCP `claim_next`) takes the top pending item the caller may work (highest `priority`, then oldest) under a lease, or answers 204 when there is none; `POST /artifacts/{id}/lease` (`renew_lease`) renews the caller's lease and `POST /artifacts/{id}/release` (`release_claim`) gives the item back. An item whose `operator` names a Role artifact goes only to a caller holding a grant on the collection, allowing update, named for that Role. Of concurrent claimers exactly one takes each item. A claim, a release and a lapse move the item's `ETag` and announce `artifact.updated`; a renewal does neither. A lease lasts the renew interval (`AGIENCE_LEASE_RENEW_S`, 20 s) times the lease factor (`AGIENCE_LEASE_FACTOR`, 6), and one that ends returns its item to the queue and announces `queue.lease_lapsed` to the collection.
- A type can declare a workflow: its states, the transitions between them and a guard on each (fields it needs, a pattern a field matches, a role the mover holds). Every write, through the API or MCP, moves the state only by a transition whose guard holds, and a refused one answers 409 with the reason. A rule runs when an artifact closes: what waits on it by a named edge has fields set, so it wakes.
- A trusted issuer is a provider of the shared identity contract in `agience-prism`. Its block may name its kind (`provider`) and a provider's own fields in place of an issuer, and a verified token's principal (person or agent, and its groups from the provider's groups claim) is read through it. Origin and generic OIDC tokens verify as before, and each person keeps the same user id.
- A request that takes 5 seconds or more (`MANTLE_SLOW_REQUEST_S`) is logged with its path, its thread lane and how many bulk-lane threads were busy, so a slow call can be read as queueing or as its own work.

### Removed
- The `SEED_COLLECTION_SLUGS` setting (and its `platform.seed_collection_slugs` row), which took a value and changed nothing. Seeding reads `INBOX_SEEDS_COLLECTION_SLUG`.
- `shard/curate.py`, an unused second way to file an artifact into a collection that wrote a `collections` field around access checks and `contains` edges. Membership is the `contains` edge alone.

### Fixed
- A file a store write publishes (a note's bytes in the local content tier, an index record) is fsync'd once the store's write lock is released, before the write returns, so a disk slow to flush no longer holds every other write behind it until they answer 503.
- The mesh demand cache gives no entry to a row this node authored, so its eviction sweep can never shed one.
- `CONTENT_EDGE_ACCESS_KEY_ID` and `CONTENT_EDGE_SECRET_ACCESS_KEY` take effect after boot: the edge store's credentials come from one place at startup and at every client reset, and a MinIO stack's user is no longer assumed to be `agience` when `MINIO_ROOT_USER` is unset.
- A link's mask is one rule wherever it is written: a person's link and the operator's restatement of an existing link both conduct the writer's actions less Share and Admin, and nothing without Share.
- A link made on a narrowed delegation (Crystal's, a persona's, Ember's) conducts nothing, so Origin co-signs it. An owner's drop of their own artifact on their own collection, which Crystal files on its delegation, was answered 403 and filed nothing.
- An upload's content PUT finishes the upload itself, so an upload whose client never sends `complete` (a reload, a closed tab, a lost answer) no longer stays `uploading`. A finished upload stays finished: a late progress report, `complete` or `failed` answers with the artifact and changes nothing.
- `HEAD /v2/<name>/blobs/<digest>` and `/manifests/<digest>` answer `Content-Length` from the stored object's size, with nothing read or decrypted, when the local content tier holds the blob; otherwise the blob is read once, as before. OCI ingest reads each blob up to `MANTLE_MAX_CONTENT_BYTES` and refuses a larger one with `BlobTooLarge` (413) naming the cap, and asks the store whether it holds a blob once, without hiding the store's errors.
- A listing or recall with no token narrowing reads its candidates in one batched read, inside the request's one grant read, by the same loop as a narrowed recall. It read each candidate's document on its own.
- `GET /artifacts/{id}/links` and `children?links=` open only the bodies on the page they show, after it is authorized and cut, so a page of 100 out of 5,500 links opens 100, and never an end the caller cannot read. Each links row carries `allowed_actions`, as a `children` row does.
- The seed loader writes every collection before any artifact, whatever their files' order: an artifact whose file sorts before its collection's (22 in the platform tree, the agents, servers, docs and tool catalogs) was refused its collection's key and not created on a fresh install.
- The admin user list reads the authority collection's admins once a page, and reads a listed user's grants only when they hold an admin grant there.
- A second server on a store a live server holds refuses to start on every plane, not only production; `MANTLE_SERVER_LOCK=shared` is the one override. `mantle-serve` holds the lock from before uvicorn starts, so a second `mantle-serve` cannot race it, and its workers start under the lock it holds. `mantle-init-keys` refuses to write a keyset while a server holds the store. `MANTLE_SERVER_LOCK_PATH` places the lock elsewhere than beside the lattice.
- A cached collection key opens a collection's artifacts on one verdict from Origin for the collection. A requester Origin refuses for the collection is asked about each artifact once. Expired verdicts are dropped as new ones are kept.
- A key the oracle holds goes once its TTL passes, at the next key it remembers, whoever's key that is, and it holds at most 4,096 keys (`KEY_CACHE_MAX`), oldest first out. The grant verifier's memo holds at most 8,192 decisions (`VERDICT_CACHE_MAX`) and drops the expired from its oldest end.
- A persona's edit of a document body is sealed to the collection's drop key and saved. It was refused with 503, so no typed Markdown body saved.
- Adopting numbers (`on_create.adopt`) and settling a lineage in `manage_state_collapse` are co-signed as one store call: with an authority installed, a change to reach they make is asked of Origin with no lock held, and another write landing anywhere in the store meanwhile no longer refuses them with 409. A caller's own write block that changes reach and is not co-signed (`lattice_api.cosigned_write`) is refused with nothing written, rather than replayed only when nothing else was written while Origin was asked.
- A backup leaves no copy of the store behind. A snapshot that fails removes its copy, and a download removes it when the stream ends, fails or is dropped.
- Erasing a person takes the grants issued to them, by anyone, and the collections they created once all they hold goes too. A collection of theirs that holds anything else is refused with why, and the erasure reads not complete.
- Settling a queue item into a state that closes runs that state's rules, as the same move by PATCH does, so what waits on it wakes.
- A batch index resolves its collection's cell principal once and shares one lexical indexer per segment; each artifact that indexed is marked whatever the others did; and an index job that reports failure counts as failed in the queue's status.
- One artifact's index jobs run one at a time, newest last, so an older version never stays in the index after a newer one; a waiting job is replaced by a newer one, so repeated enqueues of one artifact (reads, collection warm-ups) make at most one more run. A state move is never replaced.
- An erase cuts the change feed's rows about the erased artifact to its id and root id; they named each version's content address, a hash of its plaintext, which stayed in the store file after the erase.
- Caps opentelemetry-api below 1.46, whose keyword-only `get_logger` breaks every request through fastapi's request telemetry.
- A search settles once, from the access resolver, which collections its reader may open, and each collection's key check answers from that set. Each key check walked up its collection's chain for a grant and again for a deny, so a reader of thousands of collections paid thousands of walks before the first result. A collection outside the set, and a reader who holds a deny, are still checked by the walk. On an account holding 5,000 collections and 60,000 grants a first search answers in under 2 s and finds a hit in the oldest collection.
- A search opens the key of every collection its reader reaches with what those key checks read of the store (the reader's grants, each collection's root and containment edges, its key row and its Add seal) fetched in a few batched statements first, and without checking the Add seal, which only a writer's drop uses. Each check read them one collection at a time, so a reader of thousands of collections spent a first search's budget opening keys. Every grant, deny and revocation decides each key as before.
- A node whose named Origin does not answer logs one line when the authority ledger's feed or its check of reach stops reaching Origin and one when it answers again. It logged a traceback every 5 seconds. A first sign-in that cannot reach Origin to grant the platform's operators says so in one line.
- What a reader may reach is read from `grant_reach`, one narrow row per grant (its grantee, resource, effect, actions, state and expiry) that the store keeps in the same write as the grant, through any path. Before, each signed-in read parsed every grant the reader held, and a person holds one for every artifact they made, so an account with tens of thousands of grants waited seconds on each list and get. Measured on an account holding 5,000 collections and 60,000 grants: a typed listing went from 5.7 s to 0.2 s, a collection's children from 2.9 s to under 0.01 s, an artifact's read from 1.5 s to under 0.01 s, and the visible list from 12 s to 2 s. A search reads the reader's grants once. A store that held grants before this release fills the index once when it opens.
- A search's keyword narrowing reads the reader's postings in a few batched statements, whatever the number of collections it reaches. It read one token at a time, per collection, field and term, so a search by an account reaching thousands of collections made tens of thousands of reads and did not answer for minutes.
- A node that names no authority (no `ORIGIN_URI` or `AUTHORITY_ISSUER` in its environment, no stored `branding.origin_uri`) calls none. It took the `http://localhost:8080` default for one, so a standalone node recorded every change to reach for it and polled it every 5 seconds.
- A node signs people in with tokens from an external OIDC issuer configured by its URL and audience alone, its keys found by discovery. Such an issuer is now kept as an issuer artifact at startup, so it stays trusted once the node reads its store. Each issuer can name the person by `sub` (the default) or by a verified `email` (`subject_claim`). A trusted issuer's token that names no one by that claim is refused. An exchanged token's `act.sub` (RFC 8693) is recorded as the request's actor. `EXTERNAL-ISSUERS.md` covers the configuration, what the node checks, who the person is, token lifetimes and refresh, and delegation.
- Every secret key file is its owner's alone. `mantle-init-keys` writes `content.key` with the rest of the keyset, each secret 0600, in a keys directory it makes 0700 along with each directory it creates on the way. A key the node mints (the first `content.key`, `principal.secret`) is created 0600, and `mantle-serve` runs under umask 077, so the lattice, its WAL and `cas/` are owner-only. The server refuses to start while the group or the world can read or write a secret key file, naming each file and the `chmod` that fixes it; `MANTLE_KEY_MODES=warn` starts it with a warning instead. `minio.pass`, which the platform installer makes readable for the object store's own container, is not checked. `KEYS.md` names what each key protects, what a leak of it exposes and how to replace it.
- A content key check for one collection reads the reader's grants on that collection's chain, node by node, never every grant the reader holds. An operator holding tens of thousands of grants read all of them, twice, for each artifact it opened, which held its workspace for minutes. A revoked grant now stops opening content on the next request.
- A principal holding more grants than the grant seek's ceiling (an operator who owns every artifact) is read by the same index seek with no limit, never by reading every grant on the platform. That read ran on each of its requests and held a workspace list for tens of seconds.
- A reader's light cone is the set their grants authorize, read once. The resolve no longer walks the context lattice inside that set, a walk that could add nothing and had no size bound, so a cold resolve for an account with a large granted set no longer takes tens of seconds and a workspace list answers before the client gives up.
- `cosign_authority --ids-stdin` plans only what touches the listed ids: the containment edges with a listed end, read by the edge indexes, the roots of listed principals and the grants naming a listed id. It read and walked the whole store before posting, so on a large store each bootstrap window lapsed while the run was still planning.
- A claimed mirror task left by a stopped process returns to the queue when its lease lapses, through the same lease sweep every queue uses. Before, only a claim under the same process id was returned.
- An update through the API keeps an artifact's work-item fields (`status`, `priority`, `operator` and its claim); it dropped them, which took the artifact off its queue.

## [0.3.3] - 2026-12-02

### Fixed
- A link conducts no more than its writer holds on what it links, less Share and Admin, and nothing unless the writer holds Share. A link written with no mask carried every action to everyone who reached the container. A scheduled run is written as made in its queue, never as a link.
- A search's first run reads its collections' postings and origins in a few batched statements, opens their keys side by side where each is a round trip, logs the seconds of each stage (counts only, never the query), and its key checks read the reader's grants once, through the grant reach index.
- A home node syncs only its owner's collections. It takes its lane, which now carries the edges among the lane's rows, and pulls no peer leaves.
- The access-log flusher writes from its own thread, never from the event loop. While a long write held the store, each flush stopped every request, and a stop of 30 seconds restarted the service.
- An MCP call gives way to REST calls once, before it starts, and never inside a store statement. Under steady REST traffic a long statement paused every few thousand steps, so MCP calls took tens of seconds and held up REST calls waiting on the same locks.
- The local encrypted-search index opens once per file for the life of the process. Each index write, remove and search opened it again, with a new connection and a schema transaction, and under steady writes that cost was most of the service's CPU.
- Deleting an artifact erases what it holds: every version's content blob, the earlier versions an update kept, its edges and its search-index entries. It removed the live row only, so every version's blob stayed on disk. A blob another artifact still references is kept, and the answer counts what was destroyed and kept and names what remains. A person's erasure runs the same erase.

## [0.3.2] - 2026-11-29

### Added
- An artifact update takes an `If-Match` version. When the artifact has changed since that version was read, the update writes nothing and answers 412 with the current `ETag`.
- Artifact reads and writes answer the artifact's version as an `ETag`, and the MCP `update_artifact` tool takes `if_match` and its reads return the version.

### Fixed
- An artifact update sent without an `If-Match` version takes no lock of its own, so it never holds the store's write lock while Origin co-signs a change of reach.
- `seal_titles --unseal` tries each key once and asks each way of opening it once. Rows under a key that will not unwrap on this node stay sealed and are counted.
- `seal_titles --unseal` logs its progress, reports the rows left sealed and the time taken, and exits 0 when the only rows left are under a key that will not unwrap on this node.

## [0.3.1] - 2026-11-18

### Added
- Create and update answers carry the actions the caller is allowed on the artifact, and artifact reads answer them too.
- Roles are artifacts that Mantle reads, and Mantle answers its role presets.
- Mantle answers memberships, orders new members, and moves a member before another (`before_id`).
- A picker search finds containers by name, and an exact title match leads recall.
- Collections that share a name, workspaces, the inbox and search panel filters are marked in answers.
- A create can charge a budget, as a bounded add declared on create.
- A key artifact issues its token on create or on first fill, and answers it once.
- Applied grants are announced as `access.changed` events.

### Changed
- Mantle stores names as given and names new and blank-titled artifacts; a workspace made without a name is called New workspace.
- Mantle reads; the search artifact ranks. Recall runs the query text as sent.
- Readable types are a type flag, and a type filter takes a family such as `text/*`.
- The new-account ceiling is an edge.
- A parent is listed once however it was linked, and the home count reads only `contains` edges.
- Mantle no longer holds inbox rules, display marks or `context_add`.

### Fixed
- Mantle refuses trashing the caller's inbox.
- A platform principal is not provisioned as an account.
- A reach conducts each id's own actions, and a job's delegation is held to its reach on every event.
- The reach check with Origin runs on its own thread, so the feed never waits on it.
- Thumbprint JSON is canonical; key ids, manifest rereads and CORS ordering are fixed.
- A file that vanishes during a walk is skipped.

## [0.3.0] - 2026-11-16

### Breaking
- `POST /system/seed` now answers `202` at once with a run object (`run_id`, `state`, `follow`, `started_at`, `finished_at`) and a `Location` header, and applies the seed in the background. A second call while a run is going returns that run and starts nothing. Callers that read `applied` and `summary` from the first response must now poll `GET /system/seed/{run_id}`.
- Grants and reads now flow up every `contains` edge, not only the creation edge. Each edge conducts according to its `propagate` mask, and a deny cuts only the paths through the node it sits on. Access through `check_access`, the light-cone search scope, the oracle grant verifier and job reach follows this rule.
- `POST /artifacts` can now answer `409` or `403` for artifact types that set fields on create (`on_create`). It answers `403` when the caller lacks Invoke on the artifact the collection is edged to. It answers `409` when no such artifact is found or the values are allocated on another node.
- Linking an artifact into a container now conducts access when the linker holds Share on the source and the link names no relationship. Otherwise the link is listed but conducts nothing, as before. Links that name a relationship stay blocked.

### Added
- `GET /artifacts/{artifact_id}/links` lists an artifact's typed links in both directions, or one with `direction=in|out|both`. It also takes `relationship`, `limit` and `offset`. Results are filtered by read, `total` is `null`, and paging uses `has_more`.
- `POST /artifacts/{artifact_id}/adopt` gives the artifacts in a collection the numbers their titles already carry, for an import into a collection numbered by a number provider. It defaults to `dry_run`, and duplicate numbers refuse the whole run with `409`.
- `GET /system/seed/{run_id}` reports a seed run as `running` until it finishes.
- Artifact types can declare field rules applied on create (`services.on_create`), taking values from the artifact the collection is edged to, such as numbers from a provider. The part such a create makes is keyed under its own key.
- `application/vnd.agience.number-provider+json` artifacts are readable configuration, as are artifacts whose type declares what it does on create.
- New accounts receive the grants Origin lists under "New accounts receive". Origin records them as the operator's own ledger entries, and the store applies them from the ledger through `OriginShareCustodian.new_person_grants`. Ledger entries of kind `edge.add` can restate the mask on an existing link.

### Changed
- The `links` parameter on `GET /artifacts/{artifact_id}/children` is deprecated in favour of `GET /artifacts/{artifact_id}/links?direction=out`, which returns the same items.
- Fields a type sets on create keep their value on update, and its `on_update` stamps are written.
- Trashing an artifact is authorized as a delete. Removing a member from a container checks access inside `workspace_service`, with the same rules as before.
- Package version is `0.3.0`.

## [0.3.0] - 2026-11-15

### Breaking
- Access checks (`check_access`), search scoping (`lightcone`), the oracle grant verifier and job reach now follow every `contains` edge upward, not only the creation edge. A grant on a container now reaches anything added to it by a link, and each edge conducts according to its stored `propagate` mask (no mask propagates, a list narrows, an empty list blocks).
- A deny on an artifact itself refuses access by every path. A deny on a container above it cuts only the paths through that container, so another path can still reach.
- Links made through `_link_source_artifact` in `artifacts_router` are written with no mask when the caller holds Share on the source, and blocked (`propagate=[]`) otherwise. Links that name a relationship stay blocked.

### Added
- `light_cone` in `lattice_api` yields every resource a grant could sit on to reach an artifact for an action, nearest first. It cuts paths at denied nodes and raises `OriginChainUnterminated` if the walk does not close.
- `set_edge_propagate` in `lattice_api` restates the `propagate` mask on one membership edge while keeping its order, kind and other attributes.
- Authority ledger entries of kind `edge.add` from the operator are applied by `authority_ledger`: an existing link has its mask restated and keeps its place and kind. An entry for a missing link changes nothing.

### Changed
- Content keys still follow the creation parent. An artifact moved into another collection stays under its creation parent's key, and readers of the move target now reach and open it.

## [0.2.1] - 2026-11-14

### Fixed
- `authority_ledger`: in record mode (`MANTLE_AUTHORITY_LEDGER=record`), a change that Origin refuses (for example a 403 or 409 response) is no longer written. It raises `ReachChangeRefused`, as it already does in enforce mode, so grants, roots and edges that Origin refuses no longer take effect.

### Changed
- `authority_ledger`: in record mode, when Origin cannot be asked (unreachable, a 5xx response, or no credential), the change is still written without a receipt. Every such write is now logged at error level with an `ALARM` prefix, rather than a warning once per entry kind.

## [0.2.0] - 2026-11-14

### Breaking
- When the authority ledger is installed, the grant-key routes `POST /keys`, `DELETE /keys/{key_id}`, `POST /keys/{key_id}/members` and `DELETE /keys/{key_id}/members/{member_id}` in `grants_router` return 409. Keys are minted and revoked at Origin (`POST /auth/me/keys`) in the person's Origin session, and this node applies them from Origin's ledger.

### Added
- `authority_ledger` applies `key` entries from Origin's ledger. A key minted at Origin authenticates here by its token hash, resolves to its own principal with the actions its members carry, and stops authenticating once Origin revokes it.
- An operator's revocation of a key by id applies only to keys this node holds. A key this node does not hold, such as one minted before the ledger, is left unchanged.

## [0.1.28] - 2026-11-14

### Fixed
- An artifact is never removed from the container it was made in while another container still holds it. Removing it there took its creation edge, which Origin reads as deleting it, so it stayed listed elsewhere and opened for no one. That removal is refused (409): "This was made here. Remove it everywhere, or keep it here and also show it there."

### Added
- The authority ledger applies the operator's restored creation edge (an operator `edge.add` with `origin`), as it was, mask included.

## [0.1.27] - 2026-11-13

### Changed
- `authority_ledger` now reads Origin's feed every 5 seconds instead of every 15, so a person who accepts an invite at Origin can open the shared workspace within seconds.
- Grants and revocations applied from Origin's feed take effect immediately: `authority_ledger` drops the grant memo as soon as a pass applies changes, rather than waiting for the memo's TTL.
- The `authority ledger: applied N change(s) from Origin` log line now counts every change applied in the pass.

## [0.1.26] - 2026-11-13

### Fixed
- A collection with many items lists again within the app's wait. Mantle checked a collection's Add seal on every read of its key, and since 0.1.25 each check parsed Mantle's signing key afresh, which takes tens to hundreds of milliseconds; a ninety-item collection took longer than ten seconds and showed as empty. The key is parsed once per process, and a seal already verified is not verified again.

## [0.1.25] - 2026-11-12

### Fixed
- The admin seed route (`POST /system/seed`) also provisions the platform operators on the calling admin's own credential, and grants them to every account, as the operator, only when this call creates them. A later call converges them and grants nothing, so a withheld grant stays withheld. On a fresh node, Mantle's startup ran before Origin answered and found no operator, so no account had operators. Its command-line migration holds no credential, and under custody gets no key. A failure here is listed in the response's `errors` and never fails the seed (the home node is seeded through the admin route, with no job grant).
- The seed command (`mantle.system.manage_seed`) loads the platform encryption key first, as the server does at startup. Without it every sealed field was refused, and a fresh store's seeded servers and operators were left without their forms and wiring.

## [0.1.24] - 2026-11-11

### Fixed
- A request refused by the rate limiter reaches the web app as a 429, not a CORS failure: the limiter answers outside the CORS middleware, so its answer now carries the CORS headers for an allowed origin itself, as the catch-all error handler does. On staging, a fast acceptance run read it as "blocked by CORS policy".
- A run that links a collection answers from the notes it holds. Sage lists a linked collection's children, and a narrowed Sage delegation was refused that route, so the collection read as empty and the run had no evidence. Sage may now list children. Each child is still decided by the caller's access and, on a run, by the job's reach.

### Changed
- The home node holds test custody while it is the test gate: with `AGIENCE_PLANE=home`, an issuer under `home.agience.ai`, no peers (`EMBER_PEERS`) and its own keys folder, `custody_plane` lets it hold custody over its own keys, so runs, timers and their approvals can be accepted there before promote. Every other plane but production is still refused, and production's own rule is unchanged.

## [0.1.23] - 2026-11-11

### Fixed
- A list of artifacts answers when a body in it can't be read: `/artifacts/visible` dropped the unreadable body and then decrypted the same row again, strictly, in `_normalize_artifact_doc`, so the page failed with a 500 after all. A list page now stays non-strict throughout, and a single read still refuses. On staging, which holds none of production's bodies, every typed listing failed, so the pickers read "No results".
- A note filed in a collection links as a workflow step's evidence. The link loaded the artifact strictly, so a body the caller holds no key to (Lumen's Add step runs on the persona's delegation) failed the call with a 500. A link writes an edge and needs no body, so it reads the artifact without refusing over it. A container's children list is non-strict, as every list is.
- A run that links a collection reads the notes it holds. A job delegation opens the key of an artifact its grant lists, or of one held under a listed artifact along edges that conduct a read, the walk access already decides a job's reach by. Writes still go to the drop key.

## [0.1.22] - 2026-11-10

### Changed
- The operators the platform seeds are readable platform configuration: their input form, wiring and description are kept in the open, and their title alone is sealed. A reader that can't open the title is shown the title of the operator's definition in the platform's catalogue. A row sealed before this moves into the open on its next write. A person's own operator is unchanged and stays sealed, since its wiring may name a private server. On the release candidate, which holds none of production's keys, the seeder converges a copied operator it can't seal with nothing sealed, instead of failing, so staging shows every operator's form.
- "Answer from my notes" and "Read an item" take a note, a text file, a PDF, a collection or a workspace: the field names those types, so the picker offers single items as well as collections.

### Fixed
- A server error reaches the web app as itself, not as a CORS failure: the catch-all handler answers outside the CORS middleware, so it now adds the CORS headers for an allowed origin itself. A refusal to seal (Mantle never writes plaintext) is a 503 that says the collection's key isn't available on this server, not a bare 500.

## [0.1.21] - 2026-11-10

### Changed
- "Answer from my notes" is served by Sage's grounded `ask` and answers from the item linked to it: inside a workflow a run's grant reaches what it lists and never a search across everything, and Lumen could not reach Sage for its retrieval (one hop). It takes `question` and `evidence`; a step made earlier with `input` still runs. An operator may now declare its own argument mapping.

## [0.1.20] - 2026-11-10

### Fixed
- A list of artifacts answers when one of its bodies cannot be opened by the reader: `GET /artifacts/visible` failed whole (500) for a persona's delegation, which opens no person's content key, when one listed artifact's stored body could not be decrypted for it. A page drops that body from its row, as the boundary does for every list; a single read still refuses.

### Added
- A platform operator, "Read an item" (Sage, `get_artifact`): one item, named by a link. A scheduled workflow can read with Sage, since a timer's grant reaches the items it lists and no listing.

## [0.1.19] - 2026-11-10

### Fixed
- A timer's firing runs and is recorded. Crystal's gate asks `GET /grants/my-access` before running a timer's target, and a timer's job delegation could not reach that route, so every firing failed "upstream 403 from /grants/my-access"; it now may, and `check_access` still answers only within the timer's reach. Writing the run back to the timer was refused too: the seal asked for a key without naming the row, so a writer given no key could not fall back to the collection's drop key. It now names the row, as a read does.

## [0.1.18] - 2026-11-10

### Changed
- Beacon's head count (`derive_heads`) is capped by the geometry, `n_features // 2`, as context's is, in place of a stated ceiling of 64. A narrower head block has a cosine carrying only a sign. The `lo` and `hi` arguments are gone. No caller passed them.

## [0.1.17] - 2026-11-10

### Changed
- A timer's job delegation asks Origin for its owner's content key to read an artifact its job grant lists by id, and for nothing else: the timer's settings and its target are read whole on it, where before every sealed field was missing. Its writes still go to the drop key, and every other narrowed delegation still asks for no key.

## [0.1.16] - 2026-11-10

### Added
- A delegation that carries Origin's `job_reach` (a timer's) reaches only those ids and what they contain, along edges that conduct the action, for create, read, update, invoke and add, and never past what the person holds; and only on routes that name the artifact they touch (`JOB_REACH_ROUTES`). It creates nothing at the top level and archives or restores nothing. A timer's own Lumen delegation may update what it reaches: the timer's state.

## [0.1.15] - 2026-11-10

### Fixed
- An edit never puts an artifact back in a container it was removed from. Every write re-placed the row's home membership when its edge was missing, so an artifact removed from its home and still held elsewhere came back there on its next edit (through the edit itself, and through the prior version's snapshot). A row now places a membership only when it is new to its lineage's collection, or names a new one; the home (`collection_id`, its creation edge at Origin) is kept for authority.

### Changed
- The personas the app now calls directly (FR-006) are narrow audiences here too (`DEFAULT_NARROW_AUDIENCES`): each `persona:<name>` scope reaches the platform operators' verdict alone. A persona's own server delegation reaches what its code calls: Aria, Astra and Ophan the operators' verdict, Seraph an artifact and a container's children. Seraph's archive is the person's, never its own delegation's: no write.

## [0.1.14] - 2026-11-10

### Added
- `python -m mantle.system.drop_grants_to --grantee <id> [--dry-run]` drops every grant to one account, archived ones included: for an account deactivated and retired. A plain store delete, for grants that never reached Origin's replica. The release tool runs it only for an account Origin shows deactivated.

## [0.1.13] - 2026-11-10

### Fixed
- Persona tool calls through Crystal work again. Crystal's operator gate asks `GET /artifacts/platform-operators` before every persona tool call, with the delegation the app sends the persona (narrowed to that persona, or to Crystal), and Mantle refused that delegation on every route ("this delegation's scope does not reach this route"); the gate failed closed and every call answered 503, a Timer's arm among them. Each `persona:*` scope now reaches that one read: the verdict of which operators the caller may invoke, never content and no write, as `ember:read` reaches its own verdict.

## [0.1.12] - 2026-11-09

### Fixed
- A person granted create on a shared workspace creates in the collections it holds. `POST /artifacts` with a `container_id` authorized the caller against a grant on that container alone, so a Collaborator on a shared workspace was refused with a 404 "Workspace not found" creating in its Backlog collection. The create now asks the light cone (`dependencies.check_access`, Create or else Add), as every read and update does; an in-process writer with no caller keeps asking the container's own grant. A reader of the workspace is still refused.
- Four lint issues in packaging and tests (an unused-placeholder f-string, a joined import, a lambda, an ambiguous name).

### Added
- `python -m mantle.system.drop_ungranteed_grants` drops stored grants that name no grantee (archived ones included); `--dry-run` counts them. Such a grant reaches no one, and Origin refuses it as malformed. It runs as a release migration.
- `cosign_authority` reports, for the grants it left out as touching ids Origin has seen, how many belong to each grantee (`left out: <n> grant(s) to <id>`), so the operator can tell throwaway accounts from people.

### Fixed
- Every grant names its grantee. The store refuses to write one without (`lattice_api.GrantWithoutGrantee`), and `POST /grants` refuses a direct grant whose request names no `grantee_id` (400). Two such grants were found in production when Origin's ledger was seeded, written by that route.

## [0.1.11] - 2026-11-09

### Fixed
- GitHub CI is green. The full suite installs agience-origin beside agience-prism, as an editable checkout: two review tests check Mantle's reach against Origin's own replica (`origin.services.authority_reach`), and the first-sign-in tests run against a real Origin with its own test helpers (`origin.tests`), which a built wheel leaves out; none could be collected without it. In the base-install job, the store tests that write a grant's sealed fields or a named link are marked as needing the node's data key (agience-prism) and get one where prism is installed; without prism, a grant with a field to seal is refused with the message naming what to install, and a test holds that.

## [0.1.11] - 2026-11-09

### Fixed
- Every call to Origin reads its answer once decoded. The bounded read (`origin_key_share_client._Bounded`) decoded the body and kept the answer's `Content-Encoding`, so an answer the edge had gzipped was decoded a second time and failed as `DecodingError`. Production reaches Origin through the edge: the authority-ledger seed of release 2026.11.4 stopped at its first entry, and live journaling lost entries the same way. On loopback, uncompressed, it never showed.

## [0.1.11] - 2026-11-09

### Changed
- `python -m mantle.system.cosign_authority` states only what Origin has not co-signed: an edge or grant whose receipt the store keeps is left out. `--ids` prints the ids the pending entries touch, and `--ids-stdin` states only entries whose ids are all on stdin. Accounts made since their authority is journaled put ids in Origin's replica, and Origin refuses a bootstrap that restates one; the seed now asks Origin which ids it has not seen and states those. The dry run also counts what is already co-signed.
- `cosign_authority` counts a row Origin refuses as malformed (400: a grant with no grantee, an id longer than Origin keeps) by kind and by reason, and goes on; such a row reaches no one. Any other refusal still stops the run.
- `cosign_authority` names by kind what it left out as touching ids Origin has seen (`left out, touching ids Origin has seen: <e> edge(s), <r> root(s), <g> grant(s)`).

## [0.1.11] - 2026-11-09

### Fixed (release candidate)
- `platform_operators` on the release candidate (`AGIENCE_PLANE=rc`) leaves, and counts, an account whose operator grant cannot be sealed there under a collection key production wrapped, and leaves the operators' collection as production has it when it cannot be converged there; on any other plane that still fails the migration.

### Security
- An invite mail carries one link, its claim link. The personal message, the inviter's display name and the resource's name are defanged in the subject, text and HTML (`services/defang.py`, the same rules as Origin's and the website's lead mail): URLs, markdown links, HTML anchors, bare domains, Unicode and punycode hosts and IPv4 addresses arrive as readable text no mail client links, and the HTML escapes everything. On 2026-11-09 an account sent a real Agience invite with phishing text in its message.
- An invite's personal message is at most 500 characters; a longer one is refused 400 naming the limit, before anything is recorded or mailed.
- The mail names its sender and their verified address ("Name (address) invited you to …"). Creating or resending an invite without an address the issuer verified (`email_verified`) is refused 403 before anything is recorded or mailed.

## [0.1.11] - 2026-11-08

### Fixed
- The search reindex counts an artifact whose index write failed only because its body could not be read here (`ContentStoreUnavailable`, a body it cannot sign an object-store URL for, an undecryptable seal), or was refused by a grant or key, as `unreadable` or `denied` rather than `failed`, whether the indexer raised that exception or logged it. On the release candidate, which has no object store, three type definitions had failed the `reindex` migration on exactly this. Any other fault still fails the pass.
- On the release candidate (`AGIENCE_PLANE=rc`), `upsert_user_collection_grant` leaves a grant name that will not open as it is and converges only the rights. The candidate runs on a copy of production's store under a key of its own, so every name production sealed reads as none there: the upsert saw a difference that was not there, set the name, and the write was refused, failing the `platform_operators` migration. On any other plane a seal that will not open is a fault, and the write still fails on it.
- `seal_titles` on the release candidate (`AGIENCE_PLANE=rc`) reports the titles it could not open and succeeds. The candidate holds keys of its own and no custody, so it can open none of production's sealed titles, and its rehearsal of `--unseal` failed on 612 of them. On any other plane a title that will not open still fails the pass.
- The test guard over the install-root store installs one audit hook per process; a later install adds its recorder to it. Under pytest-xdist, each worker's `sitecustomize` installed the guard before `conftest.py`, and the first hook refused before the second could record, so the detector test failed under `-n 4`.
- The detector test probes the store at its exact path everywhere, and spelled in another case only where the filesystem folds case. On Linux the upper-cased path names a different file, which the guard rightly lets through, so the test failed there.

### Fixed (local check, 2026-11-08)
- Mantle no longer loads or deletes `KEYS_DIR/setup.token` at startup. The token is Origin's, and a single-host install shares one `KEYS_DIR`, so Origin keeps it until setup completes.

### Changed (review 33)
- Offline recovery (`MANTLE_MASTER_KEY_RECOVERY=escrow` with the offline escrow identity) combines this node's share with the escrow share and asks Origin nothing, so it runs when Origin is down, refuses, or has lost its shares. A running node still refuses to start with the identity configured, and a refusal from Origin on a running node never falls through to escrow.
- `rekey_collections --rotate-again <root>` rotates a charged root onto a fresh key and kcv whatever its mark; it refuses a root the run does not rotate.
- On the production plane the server does not start without its lock; elsewhere it logs. Step 21 holds the lock for the whole rotation.

### Changed (review 32)
- A re-run of step 21 leaves a rotated charged root `already`, with its key and kcv, while none of its removed part's rows opens under that key; a split root is reported `split`, not `left`.
- `split_master_keys` refuses a root Mantle's own off-root test finds a removed part under and whose key carries no rotation mark, and counts a split whose activation Origin did not hear as failed (`activation_failed`), exiting non-zero.
- The server holds `<lattice>.server.lock` while it runs (`services/server_lock.py`); step 21 rotates nothing while another process holds it.

### Changed (review 31)
- Step 21 (`rekey_collections`) rotates charged roots' keys only with `--mantle-stopped`, with the ledger feed at Origin's head, and with Origin's `principal-kinds` answer; it exits non-zero without any of them, or when any charged root is left. It rotates every root Mantle's own keep/shred test finds a removed part under, as well as those Origin charges.
- The rotation re-checks each row's `_seq`/`_origin`, the rows under the old key and the key row inside its transaction, and leaves the root on any change; each root fails alone; the new key row carries the rotation mark (`rotated.kcv`), which the report gives for the operator to record at Origin.
- `split_master_keys` refuses a charged root whose key carries no rotation mark for that key, and every master key when Origin does not say which roots are charged (`refused_unrotated`).
- A drop (MED1) is under no master key: `rows_under_master_key` and the exposure counts leave it out.
- The `agience-prism` floor is 0.1.9.

### Changed (review 30)
- Step 21 (`rekey_collections`) rotates each charged root's master key: its own leftovers move under a new key, the removed part's are shredded with the old key; a root with nothing left has its key removed. `OriginShareCustodian.charged_roots` reads the charged roots from Origin.

### Changed (review 29)
- The Origin client passes a release's `pending` on, reading a missing one as pending.
- The owner-call re-key acts as the credential's own subject; an emptied key is removed only for Origin's `root` or `platform` answer, or with `rekey_collections --retire-member-keys`; the rekey report gives `left_per_root`.
- `exposure_counts` reports `rows_keyed_off_their_root`; the seed planner zeroes its index folders; the mail outbox names messages in sending order.

### Changed (review 28)
- The owner-call re-key finds rows by their content key principal (index `ix_v_ckp`), writes its done record only when none is left, counts refusals toward the batch and remembers them for ten minutes.
- A pending Origin share is replaced by a fresh split; only an activated one is completed.
- Only whole non-person master keys are removed; the split pass's exit code is the non-person gate alone; the seed planner overwrites its copy of the store before removing it.

### Changed (review 27)
- Key principals are classified by Origin's replica, not by an id's shape; a root's master key is non-person, split on the call of a person Origin admits for it, and what is under it is re-keyed on that call; the rekey pass removes each non-person master key that keys nothing any more.
- A split interrupted after Origin stored its share is finished with that share kept.
- Origin is told a split key is active, and the store file settled, only after the replacing row commits (`LatticeConn.after_commit`).
- The seed planner names its store and is isolated from Origin and the object stores before any `mantle` import and after the copy's settings load.
- The owner-call re-key scans by key principal, counts refusals as left, and reads its done record by kind and origin; the mesh applies no inbound `custody:` row.

### Changed (review 26)
- A whole collection key is split on the call of any person whose own credential Origin admits for it; only a person's own access token or an unscoped person delegation splits a key, never a persona's or Ember's.
- The split asks Origin's release rule first, stores Origin's share before writing the escrow share, and reads Origin's share back and recombines it before replacing the whole row; a refusal is a `ShareRefused`.
- The store's connections set `secure_delete`, and a split checkpoints the WAL after replacing a whole key row, so the old row leaves no bytes in the store file; a blocked checkpoint is recorded and counted.
- `split_master_keys.exposure_counts` counts by kind (whole person, non-person and collection keys, content under master keys, unsettled replacements); the pass exits non-zero while a non-person master key is still whole.
- The platform mail secrets are members of a platform collection the system principal administers, and the operator holds Update on them.
- Master-key and key-share rows never cross the mesh.
- Under threshold custody a person's content still under their master key is re-keyed onto its collection keys in the background of their own call, bounded and resumable; `exposure_counts` reports what remains and for how many people.
- A seed pass can be planned ahead: `python -m mantle.system.seed_plan` prints a pass's entries and digests, and a pass run with `MANTLE_SEED_PLAN_FILE` derives the same grant ids and submits only planned entries.

### Changed (review 25)
- A whole master key is split in place on its owner's own credential the first time they ask for it; `split_master_keys.exposure_counts` counts what remains whole.
- Telling Origin a key is active carries the acting credential.

### Changed (review 24)
- Comments state the seal rule as Origin now applies it (current Update authority).

### Changed (review 23)
- Under pytest the store and its content tier refuse to open the default `.data` location unless a store is named.
- A person's Origin token is taken only addressed to Mantle.
- A new credential's seals go to Origin after its creation edge; an update that changes a credential's secret reseals it and records the new seals.

### Changed (tester, 2026-10-31)
- `mantle.system.reindex` names each artifact a pass does not index, with its reason (`skipped`, `unreadable`, `denied`, `failed` or `ownerless`), up to 500, and its result carries them as `not_indexed`. Its last line is the summary.
- The index generation is 2, so the next release runs the pass once more. Generation 1 had recorded itself while an old note stayed findable only by its whole hyphenated name, and nothing named what that pass left out.

### Changed (review 22)
- A persona's delegation is taken only addressed to Mantle, and its narrowed bounds are the persona's.
- A credential write records its sealed-copy and endpoint digests at Origin on the writer's credential (`credential_sealing.record_at_origin`).
- `/use` requires the persona's `nonce` and forwards it to Origin.
- A token carrying `token_type` is refused as a bearer.

### Changed (review 21)
- `/artifacts/{id}/use` returns Origin's signed verdict (`verdict`) beside the sealed copy, asked on the persona's own delegation (`OriginShareCustodian.use_verdict`); with no Origin, or a refusal, nothing is returned.
- Invite mail and first-sign-in provisioning read a person record only on that person's own access token (`person_service.own_subject_token`), and ask Origin nothing without one.
- Ember's delegation addressed to Mantle (`aud` `mantle`, actor `ember`) is bounded as an Ember delegation (`dependencies.narrowed_for`).
- `EMBER_INVOKE_TOKEN` is noted as Ember's setting, read by the federation client in Ember's process.

### Changed (review 19)
- `/use` releases a sealed credential only on a delegation Origin signed. A delegation with `iss` `mantle` is refused at authentication.
- The reach digest is `prism.trust.ledger.canonical_reach` (expiry, invite target, claim limit). An applied invite keeps its target digest. A deny on a node deleted at Origin (noted when this store removes its creation edge) is left out, as at Origin.
- The catch-up reads to the head and writes each touched row's latest change over the whole ledger, under `ledger:catchup-review19`. A failure in it never stalls the feed.
- Custody checks the store folder too, reading each folder as itself, and offers `custody_refusal`.
- Every answer from Origin is capped at 4 MiB.

### Changed (review 18)
- The catch-up reads every page of Origin's feed, verified in one chain, before it works out the latest change to each row. It writes that latest change for every row a session touched, and runs again under a new marker for stores the one-page run marked. A short page leaves it undone.
- An expiry that does not parse is past.

### Changed (review 17)
- The feed applies `origin_session` entries, so changes people make in Facet reach this store. The kinds applied are `prism.trust.ledger.MANTLE_APPLIES`. A store whose cursor had moved past such entries catches up once (`catch_up_skipped`), applying each only while it is still the latest change to its row. The operator's `root.retire` drops the id's Add seal.
- The Add seal is `add-seal:<collection>`, bound to the collection key by a MAC. An Add-only write seals only to a seal it verifies against the collection key this node holds; otherwise it is refused with 503 "try again later" (`AddSealPending`) until a reader opens the collection. A legacy `drop-key:` row is never trusted.
- The deny walk follows the whole creation chain, as Origin's does, and a cached cell asks the store's verdict before it is served.
- The mesh plane must be Mantle's own content bucket.

### Changed (review 16)
- The Add seal is Mantle's own key material. It is cached when a reader opens the collection key and re-checked on every Read open, with an ALARM and a repair on a mismatch. Nothing is submitted to or read from Origin, and `drop_key_check` and the Origin comparison are removed.
- `DELETE /artifacts/{container}/children/{member}` resolves both ids to root ids before checking for a creation edge.

### Changed (review 15)
- `DELETE /artifacts/{container}/children/{member}` removing the member's creation edge needs Delete on the member, or Admin on the container, as Origin requires: it deletes the member at Origin. Evict still removes a secondary edge.

### Changed (review 14)

### Changed (round 13)
- `GET /grants/invite-context` and `GET /grants/invite-details` are removed: an invite is described and claimed at Origin, and no Mantle route takes an invite's raw token in its query.

### Changed (review 12)
- Issuer trust roots in configuration: the authority manifest's anchors always win, and Origin's own issuer and every pinned name are taken from the manifest alone; an issuer artifact never adds an issuer or a key, and only keeps a configured external issuer (`AGIENCE_TRUSTED_ISSUERS`) live until it is revoked. `POST /system/issuers` is removed, and no copy of the manifest's anchors is seeded into the store. A JWKS or discovery document is fetched only over https from an origin a configured issuer names or `MANTLE_JWKS_FETCH_ALLOWLIST` lists.
- With Origin's ledger installed, the grant routes (`POST /grants`, claims, accepts, revocations, grant keys and their members) answer 409: authority changes are made at Origin, in the person's Origin session. Every change made there (`origin_page`) is applied here from Origin's feed: grants, denies and invites, and containment edges with their masks.
- Every feed entry is checked before it is applied: its hash recomputed from its body, Origin's co-signature by the kid's key from the authority manifest's Origin anchor, and the chain from the last entry applied. One that fails is not applied and stops the pass, with an alarm.
- A persona's own server delegation exchanged from one narrowed to it (`narrowed` claim) is narrowed: it reaches only the routes that persona calls (`NARROWED_SERVER_ROUTES`), never a grant, an update or a delete.
- A cached key is served only on its requester's own verdict, the double-check under the oracle's lock included. Key-release verdicts are remembered per credential, and forgetting a person's verdicts also forgets the key-release verdicts and the key cache.
- Mantle's pages (/docs, the browser) carry a CSP forbidding framing, base tags and plugins, and `X-Frame-Options: DENY`.
- A credential's `allowed_endpoints` are stored decoded until stable; a path that decodes to a traversal, a backslash or a control character is refused.

### Changed (review 11)
- Ember makes no grant: an Ember delegation, whatever its scope, is refused at `POST /grants`, and `ember:share` reaches no route. Sharing happens only in the person's own session.
- A narrowed delegation is recognised from Origin's claims, not from its actor's name: a delegation addressed to itself as a narrow audience (`MANTLE_NARROW_AUDIENCES`, default Ember and the personas `iris`, `lumen`, `sage`, `crystal`) or to a page's own origin, or one carrying any scope that is not a platform purpose. A scope counts only for its own audience; an audience or scope Mantle does not know reaches nothing; a malformed `MANTLE_NARROW_AUDIENCES` treats every delegation as narrowed (fails closed). A persona's narrowed delegation reaches no Mantle route, and no narrowed delegation opens a key.
- An Ember delegation creates only plain memories (`text/markdown`, `text/plain`) in the caller's own memory collection: never a collection, a credential or another typed artifact.
- Tokens issued before Origin's published sign-in bound for their person, or everyone's, are refused (`prism.trust.not_before`), and that person's Origin verdicts are forgotten when the bound moves.
- A person's memory collection is made at any sign-in that finds it missing, not only the first, and never on a narrowed delegation.
- A deny on a collection, or above it, holds against every path to its key, a member's Read included (`OracleService._authorize`), matching Origin's release rule.

### Changed (review 10)
- Ember opens no person's key: on an Ember delegation no content key, master or collection, is asked for (`content_crypto`), whatever the person's grants. A memory Ember writes is sealed to its collection's drop key, written without Read, and indexed by no one until the person reads it.
- A person's memory collection for Ember is made at their sign-in, on their own token (`user_provisioning._ensure_ember_memory`), which gives it its key and its drop key; an Ember delegation never creates it, and writes only into it.
- An Ember delegation's read check is a verdict (`GET /grants/my-access`), never content; its share is one Read grant on one artifact (never a container or collection) to one named person (never the commons), expiring within 7 days (`grants_router.EMBER_SHARE_MAX_DAYS`). A persona page's narrowed delegation reaches no Mantle route; none needs one.
- A credential names the endpoints its secret may be sent to (`allowed_endpoints`, https URLs, fixed when it is written by its writer, who holds Admin on it by creation): they are sealed to each persona with the secret, stored beside it (`credential_endpoints`) and returned by `POST /artifacts/{id}/use`; no later edit moves them. `/use` no longer carries the unused per-artifact readers of secret names.
- The acting principal carries a delegation's scope.

### Added (review 10)
- `python -m mantle.system.rewrap_kek --new-kek-file PATH [--dry-run]`: re-wraps every stored key (whole master and collection keys, this node's share of each split key), re-seals every node-sealed field, every link name with its keyed tokens and every secret platform setting under a new KEK, verifies each by opening it again, and scrubs the old wraps from the store file.

### Changed (review 8)
- A delegation for Ember (`act.sub` `ember`) reaches only Ember's routes: the caller's memory collection and memories in it (`POST /artifacts`), `GET /artifacts/{id}` and Read grants (`POST /grants`); anything else is 403.
- No delegation is a platform admin.
- Threshold custody is claimed only by isolated production (`services.custody_plane`): Mantle refuses to start, and builds no threshold store, unless `AGIENCE_PLANE=production` and the process shows isolation (not root, `NoNewPrivs` set, its keys folder its own and 0700).

### Added
- Under threshold custody every action, not only Read, needs Origin's verdict as well as the store's grants (`authority_ledger.origin_allows`, through `GET /internal/authority/reach` on the caller's credential); an allow is remembered 30 seconds per requester, resource and action, a refusal not at all.
- Every 300 seconds the feed compares a digest of the store's active grants and containment edges with Origin's replica (`POST /internal/authority/verify`); a divergence is an ERROR alarm.
- Search is keyed per collection.
  - A search cell key is derived from its collection's key, with the owner bound in (`OracleService.derive_cell_key`).
  - Each collection has its own SSE key, derived from its collection key (`derive_sse_key(..., collection_id=)`). An artifact's blind tokens, posting entries and manifest (kept per collection) are under it.
  - A query spanning several collections opens each collection's key on its own (`TokenNarrower`). A collection whose key the caller cannot open (not written, not granted, or refused by Origin) contributes nothing. The master key is not used to search.
  - A key provider without `collection_id` (an embedding consumer's, one key per principal) is used as before (`sse.keys.collection_sse_key`).
  - `SseIndexer.remove_artifact` takes the artifact's `collection_id`, which the ingest pipeline passes.
- A collection's key is minted as it is created, after its creator's grant (`collection_service.ensure_collection_key`, for collections and workspaces). With no key oracle or no acting principal it is minted on the first write instead; under threshold custody that is refused.
- `mantle.system.rekey_collections` also moves the search index (`rekey_index`). Each cell is re-encrypted in place, after reading it back, from its master-derived key to its collection's. Each artifact's postings are written again under its collection's SSE key, then removed from under the principal-wide key, and a rerun finishes an interrupted move.
- An artifact's content is keyed under its creation parent's collection key, stamped on the row when it is created (`content_key_scope`, carried by the entity), as reach follows the creation edge. A move is secondary containment and does not re-key. A row written before the stamp keys to `collection_id`.
- Every collection's content is keyed under its own random collection key (`oracle.get_or_create_collection_key`), minted as the collection is created (below) and held in the key store as `ck:<collection>`. Under threshold custody it is split two-of-three like a master key. Content keyed under a collection is `MEC3` (`content_crypto`), its key derived from the collection key under the same scoped AAD. A `MEC1` blob under the master key still opens. Each collection key is cached under its own id for at most 300 seconds.
- `mantle.system.rekey_collections`, run at the cutover, moves each existing row onto its collection's key: the inline body, the sealed fields, and a content-tier copy. Prior versions are rows of their own and move the same way. The rewrite is in place (`put_artifact(..., snapshot=False)`), so the pass adds no version, and an old content-tier copy is removed once no row names it. The collection key is stored before anything is written under it. Each new blob is read back before the row is written, and the row is replaced in one write only if it is still the row the pass read. What is already collection-keyed is skipped, so the pass is resumable and a second run writes nothing. It reports progress (`--every`), counts (`--dry-run`), and every row it leaves under the master key with the reason (`left`).
- A seed scope (`*-seed`) runs on the operator's seed credential from `MANTLE_SEED_CREDENTIAL_FILE`, minted at Origin for that pass. Without one, a seed pass is background work, which can only narrow reach. One credential serves one pass (`system_identity.seed_pass`; startup's three seeds are one pass): when the pass ends, done or failed, Origin is told (`seed-done`) and the file is deleted.
- Under threshold custody, a `contains` edge or grant from a peer (mesh consume) that widens reach is held in `held_reach_change`, unwritten. A narrowing from a peer is written and journaled. `GET /held-reach` lists the held changes on resources the caller manages; `POST /held-reach/{id}/accept` writes one on the caller's own credential, and that write is the co-signed change (a refused acceptance stays held); `POST /held-reach/{id}/reject` drops it.
- Every change that affects reach is journaled at the store layer every writer goes through (`db.reach_journal`, stdlib only): a grant document written or deleted (`vertex._write_row`, `vertex.delete_artifact`), and a `contains` edge added, changed or retired (`edge._add_one`, `edge._retire_edge_row`). That covers the creation edge the vertex store writes for an artifact placed in a collection, mesh consume, the CLI passes, and the edges a delete takes with it. A new master key's principal and origin root are submitted by the oracle before it stores the key. Entries hold structure only: ids, the CRUDEASIO actions set, effect (`allow`, or `deny` for anything else, as the reach rules read it), state, expiry, an invite's target as a kind and digest (`target_digest`, taken before the address is sealed) and its claim limit, and the edge's decoded mask. They never hold a name, note, label, address or content.
- Recorded changes are submitted to Origin (`services.authority_ledger`, `POST /internal/authority/entries`) on the acting person's own credential, just before the write transaction commits (`seq.LatticeConn.write`). A refusal rolls the whole transaction back (`ReachChangeRefused`). An entry co-signed for a transaction that then fails is withdrawn by a compensating entry. Origin's receipt (`seq`, `entry_hash`, `signature`, `kid`) is kept in the store's `authority_receipt` table in the same transaction.
- A withdrawal Origin does not take is recorded (`authority_compensation_due`), retried before the next change to reach and at startup as the system principal's narrowing, and under threshold custody no change to reach is written while one is outstanding.
- Each receipt's ledger head (`head_seq`) is kept (`authority_receipt`, `ledger:head`, and in memory); a receipt naming a lower head is refused, since Origin's ledger then went backwards.
- A new master key's `root` entry carries the creation the store records for it (who made it, and when), which Origin requires for an id it has not seen.
- A grant's expiry is compared as time when deciding whether a change widens reach, and shortening a deny's expiry counts as widening.
- An entry Origin appended whose receipt is then refused (its head went backwards) is withdrawn.
- Changes to reach are co-signed outside the write lock (`seq.cosigned` on `put_artifact`, `put_many`, `delete_artifact` and the edge writes). The call runs once to learn its changes and is rolled back, Origin is asked with no lock held, and the call runs again and commits only if it makes the same changes against the same co-signed rows. Otherwise the entries are withdrawn and it runs again; after five tries it raises `ReachChangeConflict` with nothing written. Any other write block that changes reach is recorded and replayed only if no other connection committed meanwhile. Ordinary writes no longer wait for Origin.
- A retried withdrawal names the entry it withdraws, so Origin takes it only while that entry is the latest change to its row; a 409 means it was superseded, and it is cleared.
- A creator who does not already hold the owner's rights on the container gets no creator grant on what they add, and none is asked of Origin: the item is the collection's owner's. An inbox sender's add succeeds without reading the inbox.
- An invite is no principal's grant until claimed: `get_active_grants_for_principal_resource`, and so `check_access`, no longer counts an invite whose grantee id equals a principal's id.
- The cutover pass leaves a row to do when the content tier takes no copy, and removes the new copy it made for a row changed underfoot.
- Each co-signed entry is confirmed to Origin once its write commits, outside the write lock; one Origin does not hear is recorded (`authority_confirm_due`) and told again.
- A withdrawal answered 409 is cleared only when the row's latest entry at Origin is one this store committed; otherwise it stays due.
- A replayed write block is checked against the store's write mark, which writes on this connection move too, and no transaction is open while Origin is asked.
- A first key share is stored only on a credential Origin accepts for it; without one the store refuses before writing anything.
- CRUDEASIO (architecture §51): no action but Read releases a content key. The oracle checks Read for every content key, the create base case holds only while no grant names the collection, and the use route no longer widens the key demand to Invoke.
- Writing without reading is an Add grant. Each collection has a public Add seal (X25519, its private half derived from the collection key, cached as `drop-key:<collection>`). A writer holding Add or Create and not Read seals what they write to it (`MED1`, principal, collection and artifact bound); the first reader re-keys it under the collection key and indexes it as themselves.
- `create_workspace_artifact` accepts Add (intake) as well as Create.
- Each operation's changes to reach go to Origin as one batch (`reach_journal.batch`), and a container's root is registered in the batch with its creation grant; a seeded platform collection likewise.
- An `unchanged` receipt is never withdrawn or confirmed, and a withdrawal Origin answers 410 (resolved by the operator) clears.
- The combined-key cache holds a key at most 30 seconds, the canon's verdict memo TTL.
- The cutover pass gives each rewrite its own object-store key, removes object-store copies no version names, and re-files postings for heads only.
- `add_artifact_to_collection` never makes a second creation edge nor demotes one; target-collection links are secondary containment; an identity upsert into another container is refused.
- The held-reach listing asks once per resource (`held_reach_change.resource_id`).
- A person's artifact is their own root: first sign-in creates it as the person, on their own credential, with their own creation grant, in one Origin-issued batch (`workspace_service.create_container`), placed in no collection and granted to no one else. The People directory is no longer created or written by provisioning, an artifact is no longer moved into it, and no owner grant on an old artifact is widened. A member whose old artifact holds `person_artifact_id` gets their own artifact at an id of its own (`own_card_id`). A sign-in no longer creates the Authorities collection.
- `GET /system/users` lists Origin's own person records (`OriginShareCustodian.platform_users`, on the caller's own credential), each with this node's admin verdict; Origin decides who may list. A node with no Origin configured answers 503. The People directory is not read.
- `mantle.system.people_to_signups [--dry-run]` makes the old People directory the platform's sign-up collection: it renames it and revokes each member's grants on their old artifact, as the platform's system principal. It deletes nothing and is resumable and idempotent.
- A container's root and a key's root, submitted to Origin outside a store transaction, are confirmed once their write has landed (`reach_journal.confirm_submitted`).
- `split_master_keys` activates each key's share at Origin once the split key reads back, so it is no longer replaceable.
- The root `conftest.py` keeps every test off the checkout's `.data/`: an open there is refused where it happens (so it fails under xdist too), compared case-insensitively.
- Batches are Origin's: the first receipt of an operation names the batch the rest of it carries.
- A shared credential is sealed to its personas when written (`persona_sealed`); the use route hands the persona its sealed copy and reads the artifact as the persona, so no key is opened as the caller.
- Under threshold custody a cached key is used for a requester only after Origin's verdict for them, memoized 30 seconds.
- The ledger feed is read every 15 seconds and the operator's revocations and edge removals are applied here.
- Removing a member from a container takes Evict or Admin.
- The cutover pass counts object-store references from parsed contexts and re-files postings for archived heads.
- Origin's share of a key is told when this node activates it.
- Under threshold custody the ledger is enforced. A change Origin refuses, or cannot be asked about, is not written. A change to reach with no ledger installed is refused at the store, whatever wrote it. A ledger that cannot be installed is fatal at startup. Under lattice custody the ledger is recorded: the change is written either way and a refusal is logged. `MANTLE_AUTHORITY_LEDGER=off` sends nothing, and is refused under threshold custody. `manage_seed`, `manage_bootstrap` and `seal_titles` install the ledger for their pass.
- An invite claim sends its claim token to Origin as proof (`reach_journal.proof`), which Origin checks and does not store.
- `mantle.system.cosign_authority` co-signs the authority this node already holds at Origin, once, on the operator's bootstrap credential (`--bootstrap-token-file`), and ends that credential at Origin when the batch finishes or fails: every containment edge, then every key principal's root, then every grant, as bootstrap entries, keeping each receipt. A member with more than one creation edge is submitted with the one `get_origin_parent` reads, and the others as secondary containment; the pass reports how many. A re-run appends nothing, and `--dry-run` counts and sends nothing. It runs before threshold custody is turned on and before `mantle.system.split_master_keys`.
- Under threshold custody each share request to Origin carries the acting caller's own credential (`X-Acting-Credential`) and names the collection, and the artifact's root, the key is wanted for (`ThresholdMasterKeyStore.get_scoped`, which the oracle calls). Origin releases the share only when that credential's subject reaches the key by its own replica. A share is replaced only with such a credential.
- The request boundary (`get_auth`, the events socket) carries the caller's bearer in the acting principal when it is an Origin-issued person token or delegation (`acting_principal.ForwardedCredential`, shown only as a hash in any repr). A block run as the principal already acting keeps that credential (`acting_as`), so provisioning at a person's first sign-in acts on the person's own credential.
- Background work, and work acting as the platform system principal, shows a delegation Origin mints for the one principal being opened (`OriginShareCustodian.background_delegation`, reused until a minute before it expires). Origin mints one only while the operator's background authority is in force. Nothing long-lived is kept on this node.
- Under threshold custody a key is refused, warm or cold, to a caller with no credential Origin issued. That covers a grant key (`GrantKeyCannotOpenShare`), an external sign-in, an mcp_client or server token, and background work when Origin mints no delegation. Each refusal names why. A refusal from Origin never falls through to escrow recovery (`ShareRefused`); only an Origin that cannot answer does.
- A combined master key stays in the oracle's cache for at most five minutes (`MANTLE_MASTER_KEY_CACHE_TTL`, 300 seconds by default and at most), after which the store, and under threshold custody Origin, is asked again.

### Changed
- A shared credential's use (`POST /artifacts/{id}/use`) takes two ordinary grants: the caller's Invoke on the credential (and on the artifact), and the persona's own Read on its credential, granted by the collection's Admin when the credential is shared with it. Mantle checks both by grant, reads the artifact and the credential as stored for their type and id only, acts as no persona, mints no delegation for one and opens no key; it hands the persona the copy sealed to its key, which the persona opens itself. There is no `persona.use` job.
- A narrowed delegation (Origin's token exchange: Ember, or a persona page) reaches on every route only what its scopes list: `ember:memory` `POST /artifacts`, `ember:read` `GET /artifacts/{id}`, `ember:share` `POST /grants`, `persona` reads (`GET /artifacts/{id}`, its children and content, `POST /artifacts/recall`). A narrowed delegation with no or an unknown scope reaches nothing.
- A container's root is co-signed before its row is written, so a root Origin refuses leaves no row; Origin's verdict on a read is remembered per credential, so a narrowed delegation never rides on a verdict its subject's own token earned.
- Every background delegation names its job (the acting block's scope), and a block naming none is refused under threshold custody: the ledger's retries run as `ledger.retry`, the rekey pass as `platform.rekey`, the content-tier tool as `platform.content-tier`.
- Mantle answers cross-origin requests only from the origins `MANTLE_CORS_ORIGINS` names (comma-separated), defaulting to the web app's address `FACET_URI`; never `*`.
- Under threshold custody the server refuses to start while `MANTLE_ESCROW_IDENTITY_FILE` is set; recovery runs offline (`split_master_keys --combine` with `MANTLE_MASTER_KEY_RECOVERY=escrow`).
- `split_master_keys` and `rekey_collections` leave no replaced bytes in the store file: once they have rewritten anything they turn on `secure_delete`, `VACUUM` the file and truncate the WAL (`db.scrub`).
- The BLAS negative control runs its child with every thread cap removed, so it passes in a suite run under `OMP_NUM_THREADS=1`.
- The feed's cursor stops before an entry it fails to apply.
- A failed confirmation of an entry submitted outside a store transaction is recorded in `authority_confirm_due`.
- `people_to_signups` names the member by the artifact's derived id, and also revokes the grants the member issued on their old artifact and closes its invites.
- The rekey pass checks an artifact's own versions before it removes an object-store copy a stale count says no row names.
- The test guard also refuses sqlite `file:` URIs, paths through junctions and symlinks, subprocesses aimed at the store, and opens in child Python processes.
- The vertex store writes one creation edge per member, ever. An artifact first placed in a collection gets `is_origin`. An existing artifact that names a new collection (a move) is placed there as secondary containment, so a move never re-roots it. An existing membership is left as it is, so a later put no longer resets its `propagate` mask to unrestricted.
- `lattice_api` wrappers that read a failed write as `False` raise `ReachChangeRefused` instead of absorbing it.

## [0.1.10] - 2026-10-31

### Added
- Threshold custody of master keys, selected by `MANTLE_MASTER_KEY_CUSTODY=threshold` (the default stays `lattice`). Each key is held as 2-of-3 Shamir shares: one in the `master-key:<principal>` row under the KEK, one at Origin (`/internal/key-shares`), and one sealed with pyrage to the escrow age recipient named by `MANTLE_ESCROW_RECIPIENT_FILE`, written to the durable object store at `escrow/<sha256(principal)>.<kcv>.<escrow_id>.age` and never to the lattice. Each split writes a new object only if none has that name, the row names its object, and recovery reads that one; no escrow object is overwritten. Threshold custody is refused at startup when no durable object store is configured. A key is used by combining this node's share with Origin's and checking the result against a stored key-check value; the escrow share is combined only in recovery mode (`MANTLE_MASTER_KEY_RECOVERY=escrow` with `MANTLE_ESCROW_IDENTITY_FILE`). A share that cannot be read, a missing Origin share, an unreachable Origin, or an Origin share while this node holds none all refuse; a key is minted only when nothing holds a share and Origin answers with an explicit "absent" body.
- Every write of a key row under threshold custody takes the custody lock, a file beside the lattice (`<lattice>.custody.lock`), and is conditional on the stored form read under it: a put writes the row pending, then the escrow share (a failed write refuses the put), then Origin's share, and marks the row active only if it is still the row it wrote.
- Each call to Origin for a share signs its own token: 30 seconds of life, a fresh `jti`, and claims naming the method, the route path and the principal.
- Calls made while holding the custody lock are bounded inside its 30-second wait: Origin at 3 seconds to connect and 8 to read, the durable store at 3 and 8 with one attempt (`content_service._make_s3_client` takes optional timeouts and attempts). A hung peer refuses the put.
- `mantle.system.split_master_keys` splits every whole master key into shares, sealing the escrow shares into one export file (`--escrow-out`) before any row is replaced, and replaces a row only after its shares, including Origin's stored copy, recombine to the key. Each row is re-read under the custody lock and left alone if it changed since the pass read it. `--dry-run` counts, `--combine` writes split keys back whole under the KEK for a rollback (dropping a pending row only if it is still pending), and `--export-escrow` copies every sealed escrow share from the durable store into one file for the operator's offline copy. A re-run splits only what is still whole. The keys do not change, so nothing they encrypt is rewritten.


### Changed
- `LatticeMasterKeyStore` refuses a row that holds a share of a split key instead of reading it as absent, so a node returned to whole-key custody without `--combine` cannot mint a replacement over a split key.
- The `service` and `dev` extras require `agience-prism>=0.1.8` (for `prism.trust.shamir`) and `pyrage>=1.2`.

## [0.1.9] - 2026-10-30

### Changed
- A grant's `name`, `notes` and invite address (`target_entity`) are sealed under the node's data key (`db/node_seal`), and the `grant.invite.created` event carries `has_target` instead of the address. A grant stored in plaintext is sealed by `mantle.system.seal_titles`, and `--unseal` restores it for a rollback.
- The name a person gives a link is stored as a keyed token, with the name sealed in the edge for display and a token per dotted prefix, so `remove_links` and the `links` filter still match. The store's own labels (`contains`, `context`, `authorizer`, `link`) stay readable. `mantle.system.seal_titles` rewrites a link named before this the same way and drops the emptied label counter that spelled its name; `--unseal` puts each name back for a rollback.
- The platform system principal holds read and update on the platform's own collections (People, Authorities, and every collection the platform created), granted at provisioning and by `mantle.system.seal_titles`, which then seals the platform's rows. People and Authorities are written as the platform's own id.
- A row's sealed fields open for a grant on the row alone, on every path that reads them, as its body does.
- `mantle.system.drop_plaintext_index` drops the plaintext lexical index an earlier Ember wrote into the store (`fts`, `fts_map`, `fts_vocab` and their shadow tables) and its `fts:total` counter.
- A person's provenance record (`services.principal.person_artifact`) carries no `lemmas`: they were the words of its `sub`, often an email address, stored in the clear and indexed.

### Removed
- The embeddings cache (`search/embeddings_cache.py`, `EMBEDDINGS_CACHE`, `EMBEDDINGS_CACHE_PATH`). Mantle makes no vectors, so it held none, and a cache keyed by a hash of the text would hold a confirmable fingerprint of each text outside every key.

### Fixed
- A grant whose fields were sealed under another node's key (a copied or restored store) failed every lookup for its grantee. Its fields stay absent, its structure authorizes as before, and a save writes the sealed blob back unchanged.
- `platform_operators.grant_to_every_account` does not count the platform system principal as an account.
- A link name that does not open on this node shows as its token, never as a plain membership.
- On a fresh node, the first sign-in was refused the key for the People directory's name, because provisioning acts as the member.
- `mantle.config` imports `python-dotenv` only when `load_env` runs, so the embeddable store surface loads nothing outside the standard library.

## [0.1.8] - 2026-10-30

### Changed
- Every context key an artifact carries, and its top-level `name` and `description`, are sealed under the body's key, as the title was. Structure is the named exception (`doc_boundary.STRUCTURAL_CONTEXT_KEYS`): `content_type`, `content_key`, `content_cas_ref`, the artifact-key bindings `stream` and `inbound`, and the upload bookkeeping `upload`, `processing` and `storage`. Issuers, type definitions, anchors, crosswalks and subscriptions keep their context readable, because it is read before anyone signs in, but their title is still sealed. A sealed blob written before this (title only) still opens.
- The change feed carries the structure alone: no sealed field, in either form, and no `name` or `description`. A subscriber reads them back through the authorized path.
- Recall logs its counts, never the query text.
- A new description or tag set makes a version, as a new title does. What the server records about the bytes (digest, size, `addressing`, the mint) is sealed too, but a completed upload does not fork its artifact.
- `mantle.system.seal_titles` seals every sealable field of a row stored in plaintext, and `--unseal` restores every field for a rollback.
- `provision_user` acts as the user it provisions, so an admin script that provisions writes under that user's key.

### Fixed
- `mantle.system.seal_titles` acts for each row as its creator or the owner of its root, as a person and then as a service, and then as the platform, as `mantle.system.reindex` does; a row with no owner goes to the platform. It writes a seal only if the same actor opens it again, and leaves a row it cannot verify in plain text, reported as `left_plain`. On the release candidate the pass had sealed 43 of the platform's rows that no actor could open.
- A reader the key service would not serve, which then saved what it read, erased the sealed fields for good: the blob was dropped before the decrypt. It is kept unless the decrypt succeeds, and a response never carries it.
- `title:`, `description:` and `tags:` filters read the stored row, where the fields are sealed, and matched nothing. They read the row opened for the searcher.
- `mantle.system.type_uploads` opens a sealed row before deciding whether it is an untyped upload.


## [0.1.7] - 2026-10-29

### Added

- `mantle.system.reindex` is a migration, run with `python -m mantle.system.reindex`, that rebuilds the search index once for each index generation recorded in the `search.reindex.generation` platform setting. Artifacts saved before a change to indexing, such as hyphenated names being found by their parts, are re-indexed on the next release. Each artifact is indexed as a principal whose grants reach it (its creator, the owner of its root, or the platform for its own artifacts), because the platform's principal holds no grant to a person's content. `--check` reports whether a rebuild is due and changes nothing.
- A pass that reports failures records no generation and exits non-zero, so the next release runs it again. Artifacts that cannot be read on the node are counted as unreadable, and index writes the key service refuses as denied; neither is a failure.
- `reindex_all_artifacts` in `mantle.search.init_search` accepts `force=True`, which rebuilds even when an earlier full pass has set the completion marker that makes later boots skip.
- The release workflow (`.github/workflows/publish.yml`) also runs on pushes to `release/**` branches. It builds and checks the package and keeps the files as the `dist` artifact for the platform release to deploy.

### Changed

- The README states what is encrypted and what is stored readable. Artifact content and `context.title` are encrypted per principal. Every other field is governed by grants, including `name`, `description`, other `context` keys, relationship names, grant details, ids, graph edges, the access log and the change feed. Recall logs its query text at `INFO`.
- The README states that the search index holds no plaintext terms: every artifact is indexed by blind token, with no plaintext lexical index to fall back to.

### Fixed

- `mantle.system.seal_titles` (and `--unseal`) handles each row as its creator, else as the owner of its root. A note left in a shared workspace by a contributor whose access was revoked could not be unsealed as them, and stopped the release's rollback check.
- `/version` names the installed version when no `build_info.json` was stamped, as Origin's does. A release installs Mantle from its wheel, with no `build_info.json`, and production Mantle answered with an empty version after 2026.10.14.

## [0.1.6] - 2026-10-28

### Added
- `POST /artifacts/{id}/untrash` restores an artifact from Trash to the state it had before it was deleted, live or archived. It needs `update` and answers 409 when the artifact is not in Trash. Trashed artifacts now carry `trashed_from`.
- `GET /artifacts/{id}/versions` lists an artifact's versions, newest first. `GET /artifacts/{id}/versions/{version_id}` reads one earlier version, with its content and title.
- `POST /artifacts/{id}/versions/{version_id}/restore` writes an earlier version back as the artifact's current content. The replaced version is kept. The route needs `update` on the artifact and `read` on the version. It answers 409 when the restore would show the version to someone it is denied to.
- Each version is shown only to principals who can read that version's own id. A grant on the artifact reaches every version, and a grant or deny on one version reaches that version alone.
- `POST /grants/{grant_id}/resend` sends a pending invite again with a new claim link, and the earlier link stops working. The invite's granter or an admin of its resource may resend it, and the response carries the new `claim_token`, `claim_url` and `email_sent`.
- The response to creating an invite grant in `grants_router` includes `email_sent`, which says whether the invitation was mailed.
- `python -m mantle.system.type_uploads` gives stored uploads the content type recorded in their context, in place and without keeping a version. It supports `--dry-run` and is safe to run more than once.

### Changed
- An invite grant created with an email address is now mailed to that address, with the optional message included. `email_sent` is false when the invite has no address, mail is not configured or the send did not go through. The invite still stands in those cases, and `claim_url` can be passed on.
- A member who claims an invite appears in the access list under the invite's name, or under the address it was sent to when it has no name.
- Uploaded files are typed as their file from creation, for example `text/markdown`. They render as that type and match `type:` filters. The type is kept when the upload completes.
- Deleting an already-archived artifact and restoring it from Trash returns it archived. `PATCH {"state": "live"}` still restores an artifact to live and takes it out of Trash.

## [0.1.5] - 2026-10-22

### Fixed
- The test that Trash is declared before `/artifacts/{artifact_id}` reads the order from the artifacts router itself: newer FastAPI keeps an included router as one entry in `app.routes`, and the test failed on GitHub's runners.
- The platform-operators migration loads the node's settings as Mantle's startup does, so it resolves the platform operator from the store rather than only from Origin; a release that redeployed Mantle alone could not run it.

## [0.1.4] - 2026-10-17

### Added
- A title is part of an artifact's content: the store seals it under the content's key (`context.sealed`) on every write and restores it on every read the key oracle serves; a reader it will not serve gets the context without the title, never the ciphertext. The change feed carries no title in either form. `python -m mantle.system.seal_titles` seals titles stored before, as each row's creator, idempotently. `--unseal` is its reverse, which the release runs before rolling back to a Mantle that does not read sealed titles; a title the key oracle will not open stays sealed rather than emptied. Titles were plain text in the artifact row and the event log.
- The platform system principal uses the platform mail secrets and never reads them: `invoke` on the authorizer and its two credentials, `read` only on the operator and the authorizer. A `platform.email.send` token reaches exactly the platform authorizer (`GET`) and the release of its two credentials (`POST .../use`), by their derived ids. It allowed only `POST .../op/invoke`, a route Mantle does not serve, so it reached nothing.
- `POST /artifacts/{id}/use` releases a credential's secret for one use: only to a persona that proved who it is (a delegation whose `act.iss` is the persona itself), only `for` an artifact that names the secret and is served by that persona (an LLM connection for Lumen; an authorizer or a person's MCP server for Iris), only to someone holding `invoke` on the artifact and the secret (not `read`), and only sealed to the persona's enrolled key, bound to the secret and the artifact. The answer, the edge and any log carry ciphertext. The content key is demanded under `invoke`; each release is in the artifact's and the secret's access logs.
- `GET /artifacts/{id}/children?state=archived` lists a container's archived members, homed there or linked in, behind the same per-member authorization as the live listing. `state=live` is the default.
- `POST /artifacts/batch` takes `include_archived` (default `false`) to return archived artifacts too, for a caller showing them on purpose such as a recall of the `archived` segment.
- An artifact on the children listing and on `POST /artifacts/batch` carries `container_ids`: every container holding it, workspaces included, since a workspace is a collection is an artifact. `committed_collection_ids` still leaves workspaces out, for the sharing checks. `POST /artifacts/batch` carried no memberships at all, so an artifact opened from search said it was in no collection.
- A type's `offer` lineage ends at the root type `*/*`, and an Agience or `+json` data type skips `application/*`, as Crystal resolves it.
- `mantle.services.email_service` sends Mantle's mail: invitations to a workspace or collection, through the Gmail API (`EMAIL_PROVIDER=gmail`, `PLATFORM_EMAIL_ADDRESS`, `GMAIL_OAUTH_*`, display name `PLATFORM_EMAIL_NAME`) or written to `EMAIL_OUTBOX_DIR` (`EMAIL_PROVIDER=outbox`). Invitations used to send nothing: the invite path imported a mail service Mantle did not have. The invitation names the inviter and the resource's title.
- A content type's `type.json` may declare an `offer`: lists of paths (`title`, `context.headline`, `lemmas.0`, `lemmas.1:`) for `title`, `description` and `tags`. The indexer reads the nearest declaration for each through the type's `inherits` and its major wildcard (`text/*`), then the default it used before (top-level `title`, a structured context's `title`, `name`; `description`, a structured context's `description`; no tags).
- `PUT /type-definitions/{server}` stores every type definition one server owns as a system-owned `application/vnd.agience.type+json` artifact, replacing what it published before and archiving a type it no longer sends. Only Crystal's service identity may call it. A persona's definition outranks Crystal's builtin for the same type, as in Crystal. The artifacts of a type whose resolved offer changed are indexed again. Definitions a user wrote are never read.
- Published type definitions are loaded at startup, before the index worker starts.
- Trash. `POST /artifacts/{id}/trash` (needs `delete`) archives the artifact and marks it `trashed_by` and `trashed_time`; `GET /artifacts/trash` lists the caller's Trash, most recently trashed first, each with `purge_after`. Restoring (`PATCH {"state": "live"}`) clears both marks. Every hour, an artifact trashed more than 30 days ago is deleted through the ordinary delete, as the person who trashed it; if they may no longer delete it, it is kept and the refusal logged. `DELETE /artifacts/{id}` still deletes at once.
- `trashed_by` is indexed in `listkey`, so a Trash listing reads the index instead of scanning archived versions; a store whose index is not built is scanned instead, with a warning. `LatticeArtifactStore.lookup_with_list_field` pages every artifact carrying an indexed field.
- The platform provides its core operators as granted artifacts: reconcile accounts, answer from my notes, raise an Inbox item, list my collections and ask a model, in a "Platform operators" collection owned by the platform operator, which holds an owner's grant on each. Each is granted to every account one by one (read and invoke) at first sign-in, so each can be withheld or metered on its own; the release migration `mantle.services.seed_provisioning.platform_operators` grants every existing account. Each declares its inputs, and an input naming an artifact says so (`"format": "artifact-id"`, with the content types it accepts).
- `GET /artifacts/platform-operators` names the platform's own operators the caller may read, by id and slug, derived on the node, so an operator someone shares cannot pass for the platform's by what it says about itself.
- A typed link: `POST /artifacts` with `source_artifact_id` takes a `relationship`, which says what the linked artifact is to the one it hangs from and confers nothing. `GET /artifacts/{id}/children?links=*` (or a relationship's name, matching its `name.` sub-names) lists an artifact's links, each shown only to a reader who may read it; without `links`, links are not listed as members.
- `DELETE /artifacts/{id}/links/{relationship}` removes an artifact's typed links of that name and the names under it, and nothing else: no member is detached and nothing linked is archived, since a link is not a home. It needs `evict` on the artifact. Removing a link through the member route could archive what it named.
- A `contributor` role: read and add, and change nothing anyone else made. The only role that could add, `editor`, also rewrote and deleted another member's artifact, so a shared collection could not keep each contribution's author.

### Changed
- A grant key also updates what its grants let it update, and the version is its issuer's. A timer records each run on its own artifact with its key.
- A grant key creates inside a container its grants let it add to; what it creates belongs to the person who issued the key, and the mint context names the key. A key still creates nothing top-level and reaches nothing its grants do not. Every create by a key answered 401 whatever its permissions, so an agent holding `can_create` on a collection could not record anything in it.
- A container's archived listing (`children?state=archived`) leaves out artifacts in Trash; they are listed in Trash instead.
- Archiving an artifact that is already archived answers 200 with the artifact instead of 404. Any other change to an archived artifact is still refused until it is restored.
- `DELETE /artifacts/{id}` deletes an archived artifact; it answered 404.
- Linking an archived artifact into a container (`POST /artifacts` with `source_artifact_id`) is refused with 409 and a message to restore it first. The link used to succeed into a listing that does not show archived members.
- With archived members included, `list_collection_artifacts` returns an archived artifact linked in from another container, not only one homed in this container.
- Removing an artifact from a container never destroys it. Held elsewhere, it loses only its link here. Held nowhere else, it is archived in place and keeps its link, so the container's archived listing finds it; that needs `update` on the artifact, and the removal is refused (403) without it. The response's new `archived` field says which happened. An artifact held nowhere else used to be destroyed.
- A WordNet synset's lemmas are indexed as its names because its type declares them so (Sage's `text/x-wordnet` type), not by a rule in the indexer naming that type. Until Crystal publishes that declaration, a synset is indexed under the default offer.
- A grant key carries what its owner holds now: each grant it carries is narrowed, at every use, to what its issuer holds on that resource, so a right the issuer loses leaves every key they issued too. It was clamped once, when minted.
- A key's owner may put on it any resource they hold something on, clamped to what they hold; it needed admin there. A timer's key reaches the operators its workflow runs, which an account holds as read and invoke.
- `GET /artifacts/platform-operators` names every operator the platform provides, with the persona tool it runs and whether the caller may invoke it, and answers a grant key too, so Crystal can refuse a withheld operator's tool however it is reached.
- Each version names the version it was made from (`parent_id`), so a lineage is a DAG a reconcile operator can join; no row records `superseded_by` any more, since a version may have more than one successor. A change of title keeps the version it replaced, as a change of body does: the title is part of the content (declared on the root type and inherited), and was overwritten in place with no trace. `revise()` treats the same content revised again as the version that already holds it.

### Fixed
- An artifact shared on its own, short of its collection, opens for the person it was shared with. Content keys are checked per collection, so the key oracle refused a reader who reached the artifact but not its collection: `/grants/my-access` said allowed and `GET /artifacts/{id}` answered 404. A key request now names the artifact being decrypted, and a grant reaching that artifact is enough for its key, by the same walk `check_access` makes; the key stays in Mantle, and the artifact's siblings stay closed.
- The maker of an artifact in someone else's collection edits and deletes it, as the owner's grant minted at its creation says. The update path asked for `update` on the container instead, by direct grant only: a contributor could not fix a typo in their own idea, and an editor of the collection could rewrite anyone's artifact. Authorization is now the routes' `check_access` on the artifact alone.

### Removed
- Commits: `GET /artifacts/{id}/commits`, the Commit and CommitItem entities and the two unreferenced service paths that wrote them. An artifact's changes are its versions. Stores that hold commit rows keep them hidden from artifact queries.

## [0.1.3] - 2026-10-09

### Breaking
- Artifact `state` is now `live` or `archived`. Every write path records `live`, and responses report `"state": "live"` where they reported `committed`. Stored `committed` and `draft` rows, and those sent by mesh peers, read as `live` until `system/manage_state_collapse` relabels them.
- The draft and commit workflow is gone from `mantle.db.lattice_api`. `get_draft_artifact`, `list_draft_artifacts` and `batch_commit_drafts` are removed. `get_latest_committed_artifact` is now `get_latest_live_artifact`, and `list_committed_artifacts_by_context_content_type` is now `list_live_artifacts_by_context_content_type`. `db.backend.find_version_in_state` is also removed.
- `list_collection_artifacts` no longer returns `has_committed_version`. A collection member's current version is its newest non-archived version.
- The `state:*` counter and the usage metric formerly reported as `committed_artifact_versions_total` are now `live_artifact_versions_total`.
- The trusted-proxy setting in `.env.example` now defaults to loopback only (`127.0.0.0/8` and `::1`) when unset, instead of trusting no one. `none` trusts no one. A value replaces the default, so list loopback as well if a same-host edge still fronts the node. An edge on another host, or one reaching a container over a bridge network, must still be listed.

### Added
- `identity` can now be combined with `container_id` on artifact create, provided the caller has create permission on that collection. The identity names the member's root, derived as for top-level artifacts. A repeat write overwrites that member's live version in place, and an overwrite does not answer `201 Created`.
- Federation sends `EMBER_INVOKE_TOKEN` to peers as `X-Ember-Token`. It is the secret every shard's `/v1/invoke` requires. Peer base URLs are listed in `EMBER_PEERS`. Both are documented in `.env.example`.
- `db.constants` exposes `STATE_LIVE`, `STATE_ARCHIVED`, `LIVE_STATES`, `LEGACY_LIVE_STATES` and `live_states()`. A query for state `live` matches every recorded value that reads as live. A query for `draft` matches only legacy drafts, which is how the migration tool finds them.

### Changed
- `parse_artifact_context` merges a context's `caller` block under its top-level keys, with the top level winning. It no longer lifts store-owned keys (the rung, the mint and the content address) out of `caller`, so a client's claim is never read as the store's own derivation.
