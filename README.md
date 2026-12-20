# Agience Mantle

[![PyPI](https://img.shields.io/pypi/v/agience-mantle)](https://pypi.org/project/agience-mantle/)
[![Python](https://img.shields.io/pypi/pyversions/agience-mantle)](https://pypi.org/project/agience-mantle/)
[![License](https://img.shields.io/pypi/l/agience-mantle)](LICENSE)
[![CI](https://github.com/Agience/agience-mantle/actions/workflows/ci.yml/badge.svg)](https://github.com/Agience/agience-mantle/actions/workflows/ci.yml)
[![Sponsor](https://img.shields.io/badge/Sponsor-Agience-EA4AAA?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/Agience)

The documentation is in [docs/](docs/README.md).

**The lattice — an encrypted artifact store and search engine where authorization is the
encryption.**

Every artifact carries its identity, version history and provenance inside itself, so audit is the
data structure for everything written through the system. Access control is enforced
cryptographically: each cell of the index is encrypted under a per-cell key derived from the owner's
master key, and authorization is computed as reachability in a typed graph — the *light cone*.

Reachability decides **which keys are issued**. The cell key is derived on demand and never
persisted, so there is nothing at rest to take, and one piece of code decides both what a search may
touch and what key is issued. Revocation is a single grant edit — no re-encryption, no key rotation
— effective within the authorization cache's window, 30 seconds by default and disableable outright.

*Grants are keys, not metadata.*

**What is encrypted, and what is not.** An artifact's content and every one of its fields — title,
name, description, tags, filename, custom keys, and the body's SHA-256 and byte length — are sealed
per principal, bound cryptographically to the collection they were written for, and opened only for
a grant that reaches them. The search index holds blind tokens, never terms, with no plaintext index
to fall back to, and recall logs no query. The change feed carries structure only.

What the store reads is structure, which it needs before any key is issued: ids, content type,
creator and timestamps, the content's storage addresses, graph edges and the grants it walks to
decide who is issued a key, and the ids beside each blind token
(`db/doc_boundary.STRUCTURAL_CONTEXT_KEYS` names each readable key and why). Issuers, type
definitions, anchors, crosswalks and subscriptions keep their context readable, because it is read
before anyone signs in; their title is still sealed.

A few fields are read for a caller who holds no grant yet, or written by a path with no person's
key: a grant's name, notes and invite address, and the name a person gives a link. These are sealed
under the node's own data key (`db/node_seal`), and a link's name is stored as a keyed token the
store matches without reading. That keeps them out of the store's files and backups, not from the
node itself; keys held by the principals rather than the node is the open item. The platform's own
collections are granted to its system principal, so the back-fill
(`mantle.system.seal_titles`) seals the platform's rows like everyone else's; a row it cannot seal
is reported as `left_plain`, never sealed blind.

Durability is an operator responsibility — [Backing a node up](#backing-a-node-up) is the procedure.

## Run it

Mantle runs on Python 3.11, 3.12 and 3.13. Many Linux systems ship a Python with no `pip`, or
refuse a system-wide install: there, install with `uv tool install 'agience-mantle[service]'`
(uv brings a Python it supports), or make a virtual environment first
(`python3 -m venv .venv && . .venv/bin/activate`, after the distribution's `python3-venv`
package where it has one).

**Mantle is the database.** The store is one SQLite file (`MANTLE_LATTICE_PATH`, schema created on
open) plus a filesystem CAS, opened in-process — zero external database processes to provision.

<!-- quickstart: serves -->
```bash
pip install 'agience-mantle[service]'     # or: uv tool install 'agience-mantle[service]'

# A fresh KEYS_DIR does not boot: the lifespan loads key material. This writes a
# throwaway development keyset.
# Its secret files are 0600 in a 0700 directory, and the server refuses to start while
# another user can read one. KEYS.md names what each key protects and how to replace it;
# ENCRYPTION.md says which stored bytes each key seals.
mantle-init-keys --keys-dir ./.data/keys

AGIENCE_BASE_DIR=$PWD KEYS_DIR=./.data/keys MANTLE_LATTICE_PATH=./.data/mantle.db \
  mantle-serve --port 8081
```

An install puts eleven commands on the path:

| command | what it does |
|---|---|
| `mantle-serve` | wraps uvicorn, so the app object, the default port and the log config travel with the package. Needs `[service]` |
| `mantle-init-keys` | writes a development keyset — the signing key *and* the trust anchor that verifies it, so a node trusts its own key from first boot |
| `mantle-token` | mints a user token against that keyset, offline, over `KEYS_DIR` |
| `mantle-login` | signs you in to a node as yourself through the OIDC issuer it trusts, in your browser: the issuer sends the code back to it on `127.0.0.1:53134`, and it keeps the answer owner-only in `~/.agience/logins/`. `mantle-login --url URL --print` prints a current token for an MCP client or `MANTLE_TOKEN`, and `mantle-import` uses it for its `--url` when given no token |
| `mantle-mcp` | serves the MCP tools over stdio for a desktop MCP client, as the local operator: `mantle-mcp --data-dir DIR` starts the node in its own process, answers one JSON-RPC message per line, and opens no network port. It exits 3 while `mantle-serve` holds the same data directory. `mantle-mcp --url URL` serves a node that is already running instead, as the person `mantle-login` signed in there. Either way, with the `[embed]` extra it sends each search with its query's vector, made by the model `mantle-import` writes with, so the search ranks by meaning |
| `mantle-anchors` | loads and shows the shard's AnchorSet, which switches semantic search on: `mantle-anchors --data-dir DIR load anchors.json`, then `show`. It verifies every anchor id against its own content. A running node reads its set when it starts, so a load exits 3 while `mantle-serve` holds the data directory |
| `mantle-import` | brings first sources onto a running shard: `mantle-import folder DIR` makes a node of one workspace per Markdown, text, PDF and Word (.docx) file, names each file it skips and why, and is safe to run again; `mantle-import transcript --title T [FILE]` appends a transcript line by line, so it is searchable while it grows; `mantle-import session` is a Claude Code `Stop` hook that a repo opts in to by committing it in its own `.claude/settings.json`, appending each turn of its sessions (text, and tools by name) to one stream per session. It reads the token from `--token` or `MANTLE_TOKEN` |
| `mantle-follow` | keeps this shard in step with one root on another node, such as a team's board: `mantle-follow --source URL --root ID` pulls that root's rows, then pulls again each time the source writes, so a write there is found here within about a second. It reads your token at the source from `--token` or `MANTLE_SOURCE_TOKEN`, else the sign-in `mantle-login` keeps for that URL, refreshed as it nears expiry; `--once` pulls once |
| `mantle-doctor` | checks, read-only, that a local shard is safe for real data: owner-only keys and directories, a server on loopback only, a content key that opens the store, the schema step this release knows, and free disk. One line per check; non-zero on any fail |
| `mantle-wal-checkpoint` | reclaims the write-ahead log without a restart, for a node that has been up for weeks and cannot be bounced. It needs the readers quiet and exits non-zero when they were not |
| `mantle-service` | runs a local shard as a per-user service, a launchd agent on macOS, a logon supervisor on Windows and a systemd user unit on Linux (WSL and a Raspberry Pi included), kept up with no one signed in: `mantle-service install --data-dir DIR` starts it at login (at boot on Linux), on 127.0.0.1 only, and starts it again within seconds after a crash. `start`, `stop`, `status` and `remove` act on it; `remove` keeps the data. One agent or unit serves one data directory. Its log is `DIR/.data/logs/mantle-service.log` |

**Set `AGIENCE_BASE_DIR` on a pip-installed node.** It is the root every derived default hangs off —
the SSE index, the encrypted cells, `KEYS_DIR` and `MANTLE_LATTICE_PATH`.
Unset, an installed node derives it from **the directory it was started in**, so starting the same
node from elsewhere brings it up healthy on an empty universe. A checkout keeps deriving the repo
root, so `.data/` stays beside `src/` when developing here.

Mantle boots as a pure database layer with an empty type registry; an application on top provisions
data through the API.

### On Windows

The same steps in PowerShell. On Windows the shard keeps its secret keys in the Credential Manager
(`MANTLE_KEY_PROVIDER=keychain`), so only the public files are written to `KEYS_DIR`. Set it in
every shell that runs a `mantle-` command. A remote session signed in by key (ssh) has no Credential
Manager: there, leave `MANTLE_KEY_PROVIDER` unset and the keys are files in `KEYS_DIR`.

<!-- quickstart: windows -->
```powershell
python -m pip install "agience-mantle[service]"     # or: uv tool install "agience-mantle[service]"

$env:MANTLE_KEY_PROVIDER = "keychain"
mantle-init-keys --keys-dir .\.data\keys

$env:AGIENCE_BASE_DIR = $PWD
$env:KEYS_DIR = ".\.data\keys"
$env:MANTLE_LATTICE_PATH = ".\.data\mantle.db"
mantle-service install --data-dir $PWD --port 8081
```

The shard listens on 127.0.0.1 only. It starts at each logon and again within seconds after a
crash; `mantle-service stop`, `start`, `status` and `remove` act on it, with the same `--data-dir`.
Mint a token that lasts 30 days and check the shard:

<!-- quickstart: windows -->
```powershell
$env:MANTLE_KEY_PROVIDER = "keychain"
$env:AGIENCE_BASE_DIR = $PWD
$env:KEYS_DIR = ".\.data\keys"
$env:MANTLE_LATTICE_PATH = ".\.data\mantle.db"
mantle-token --keys-dir .\.data\keys --ttl-hours 720
mantle-doctor --keys-dir .\.data\keys --port 8081
```

Then bring in a first folder of notes, and a transcript:

<!-- quickstart: windows -->
```powershell
$env:MANTLE_TOKEN = mantle-token --keys-dir .\.data\keys --ttl-hours 720 --token-only
mantle-import folder $HOME\Documents\Notes
Get-Content .\meeting.txt | mantle-import transcript --title "Planning call"
```

To keep a team's board on another node in step on this shard, follow its root there. Each
ticket written there is found by search here within about a second while both are online. The
rows open here with your own key, so this shard must hold your key, as one you signed up on
does. A shard you start on your own machine takes your keys once from the node you signed up on:
sign in to that node as yourself, then enrol this shard as your home node. It takes your own
key and the key of each collection you reach there, one shared with you included, sealed to this
shard alone; a key the node will not open for you stays there. A share revoked later leaves this
shard too, its key and its rows, once the revoke reaches it. Running the enrolment again changes
nothing.

<!-- quickstart: windows -->
```powershell
mantle-login --url $NodeUrl
python -m mantle.system.enrol_home --source $NodeUrl
mantle-follow --source $BoardUrl --root $BoardId
```

`mantle-follow` and the enrolment use the sign-in `mantle-login` keeps for each URL, so neither
needs a token of its own; `MANTLE_SOURCE_TOKEN` or `--token-file` still names one.

`mantle-token` prints a `claude mcp add` line, as in the next section. Paste it into the shell
and Claude Code reaches the shard's tools. `mantle-service` starts the shard again after a restart;
the store and its keys stay where they are.

pip's `mantle-*.exe` launchers are unsigned, so Windows Application Control (Smart App Control) may
block one. `python -m mantle COMMAND` runs the same command through Python, with the same arguments:
`python -m mantle import folder DIR` for `mantle-import folder DIR`, and `python -m mantle` lists them.

### Connect a client

A hosted node that signs people in through its Origin needs no token pasted. Claude Code adds it with
one command, then signs in in the browser (`/mcp` in Claude Code):

    claude mcp add --transport http mantle https://mantle.agience.ai/mcp \
      --client-id dcr_J3EsmYPfAxJARK3rQPnwGmFer5G9FgG8 --callback-port 53134

That id is the client agience.ai's Origin registered for Claude Code: a public client with no
secret, called back only at `http://localhost:53134/callback` on your own machine. It is a
third-party client, so it receives a scoped token, with no email, name or roles. Another node's
operator registers one for Claude Code the same way (`POST /auth/register`, with
`http://localhost:53134/callback` among the node's registrable callbacks) and gives you its id.
`agience-cli` is `mantle-login`'s own client and is not for other programs.

To sign people in with your own OIDC issuer's tokens instead, see
[EXTERNAL-ISSUERS.md](EXTERNAL-ISSUERS.md).

A standalone node is a complete node — one keyset, one file, no bootstrap step. In a second shell:

<!-- quickstart -->
```bash
mantle-token --keys-dir ./.data/keys
```

<!-- quickstart: output -->
```text
Minted a user token, signed by ./.data/keys/mantle.private.pem and trusted by this node's own
authority.manifest.json anchor. DEVELOPMENT ONLY - these keys have no custody.

    subject   d99d859b-876e-57f6-b196-7b22fa54335c
    audience  http://localhost:8080   (config.AUTHORITY_ISSUER - what the verifier requires)
    expires   2026-08-12T03:55:49Z   (12 hours)

Add it to Claude Code:

    claude mcp add --transport http mantle http://localhost:8081/mcp \
      --header "Authorization: Bearer eyJhbGciOiJSUzI1NiIsImtpZCI6Im1hbnRsZS0xIiwidHlwIjoiSldUIn0..."
```

Three values in that block are read from the code rather than chosen by the command. **`audience`**
is `config.AUTHORITY_ISSUER`, the same attribute the verifier compares against — a *name* a token
must carry, not a host anything dials. **`expires`** is
`services/auth_service.ACCESS_TOKEN_EXPIRE_HOURS`. **`subject`** is
`uuid5(instance.uuid, "mantle/local-user")`, derived from the keyset, so re-running mints for the
same person and everything the last token stored stays reachable. `--subject <label>` names a second
identity on the same keyset.

Paste the `claude mcp add` line and the client is connected. A search over that connection is
ranked by words alone, since an agent sends no vector. For searches ranked by meaning as well,
install the `[embed]` extra and connect through `mantle-mcp`, which embeds each search's query on
this machine:

    claude mcp add mantle -- mantle-mcp --url http://localhost:8081

A tool call over `curl`, with the token:

<!-- quickstart -->
```bash
TOKEN=$(mantle-token --keys-dir ./.data/keys --token-only)

curl -s http://localhost:8081/mcp \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"create_artifact",
       "arguments":{"name":"Kickoff notes","content_type":"text/markdown",
                    "content":"We agreed to ship the encrypted lexical arm first."}}}'
```

<!-- quickstart: output -->
```json
{"jsonrpc":"2.0","id":1,"result":{
 "structuredContent":{"id":"df65a79f-1a57-4a5b-b10d-62f4032557fc","name":"Kickoff notes",
   "content_type":"text/markdown","state":"live","collection_id":null,
   "created_time":"2026-08-12T01:56:01Z"}}}
```

The token's `subject` is the principal, and an artifact made with no container is its own: it holds
the one grant on it, which is why the next call can find it.

**Send `content_type`.** Omitted, it is `text/markdown`, so anything else stored without it comes
back as markdown.

**Send `identity` for anything you will store more than once.** It names the *thing* the artifact is
of — `file:/repo/README.md`, `session:7c7bcb7b` — and the artifact's id is derived from it
(`services/artifact_identity`), so the write is idempotent: storing the same thing again updates that
one artifact.

<!-- quickstart -->
```bash
curl -s http://localhost:8081/mcp \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"create_artifact",
       "arguments":{"identity":"file:/repo/NOTES.md","name":"Notes",
                    "content_type":"text/markdown","content":"Second revision."}}}'
```

Run that twice and there is one artifact holding `Second revision.` Without `identity` the id is a
fresh `uuid4` per call, so a client must remember the id it was given, and a write whose reply is
lost still succeeds — leaving the next write to create a second root.

The derivation includes the calling principal, so the same name from a different principal is a
different artifact: two people capturing their own `README.md` cannot collide, and converging on one
artifact stays a deliberate act — a grant. `identity` also works with `container_id` (the caller
needs create permission there): the first write makes the member, and a repeat write changes it in
place rather than filing a second member.

<!-- quickstart -->
```bash
curl -s http://localhost:8081/mcp \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"search",
       "arguments":{"query":"kickoff"}}}'
```

<!-- quickstart: output -->
```json
{"jsonrpc":"2.0","id":2,"result":{"structuredContent":{
  "results":[{"id":"df65a79f-1a57-4a5b-b10d-62f4032557fc","title":"Kickoff notes",
              "content_type":"text/markdown",
              "text":"We agreed to ship the encrypted lexical arm first.",
              "collection_id":null,"score":1}],
  "total":1}}}
```

Each result carries the artifact's text, its type, the collection it was made in (when you may read
that collection), who made it and when it last changed, best first; `score` is the count of the
query's words the result covers. A search reads an artifact's title, description and
tags, and every word of a text artifact's content (`text/markdown`, `text/plain` and the other
`text/*` types), so a word deep in a long note finds it. The create sent no `title` in its `context` JSON, so the artifact is titled
by its `name`.

Then bring in a first folder of notes, and a transcript. `mantle-import` reads the token from
`MANTLE_TOKEN`; point `folder` at your own notes:

<!-- quickstart -->
```bash
export MANTLE_TOKEN=$(mantle-token --keys-dir ./.data/keys --token-only)
mkdir -p notes && echo '# Pilot plan' > notes/plan.md
mantle-import --url http://localhost:8081 folder ./notes
echo 'We agreed to start the pilot on Friday.' | \
  mantle-import --url http://localhost:8081 transcript --title 'Planning call'
```

**`KEYS_DIR` is the root credential of a standalone node.** Read access to it is full access to the
store, bounded by no grant, no revocation and no expiry. `mantle-token` names that exposure rather
than creating it. Back the directory up separately and under different custody.

**Authenticate with a static `Authorization` header.** A standalone node serves one document of the
OAuth surface, `/.well-known/oauth-protected-resource`, and `config.authorization_servers()` names
an authority once one has been declared — an `AUTHORITY_ISSUER` or `ORIGIN_URI` in the environment,
a `branding.origin_uri` row that differs from the default, or a configured
`AGIENCE_TRUSTED_ISSUERS`. Point a node at a real issuer and the document names it. Every issuer,
Origin included, is held to one contract: [EXTERNAL-ISSUERS.md](EXTERNAL-ISSUERS.md).

#### From Claude on the web or on your phone

Claude's custom connectors reach a node on the internet, not one on 127.0.0.1, and sign in by OAuth
against the node's issuer. With Origin as the issuer:

1. The issuer's operator registers one client for Claude. Set `CLIENT_REGISTRATION_ENABLED=1`, an
   initial access token in `CLIENT_REGISTRATION_INITIAL_ACCESS_TOKEN` (registration has no rate
   limit, so keep it gated), and Claude's callbacks in `CLIENT_REGISTRATION_REDIRECT_URIS`:
   `https://claude.ai/api/mcp/auth_callback,https://claude.com/api/mcp/auth_callback`. Then
   `POST /auth/register` with that token as a bearer and `{"client_name": "Claude", "redirect_uris":
   [...], "token_endpoint_auth_method": "none", "grant_types": ["authorization_code",
   "refresh_token"]}`. It answers a public `client_id`.
2. In Claude: Settings, Connectors, Add custom connector, with the URL `https://<node>/mcp` and,
   under Advanced settings, that `client_id` as the OAuth Client ID. Connect, and sign in with your
   account.
3. The connector is on every device signed in to that Claude account, the phone app included. Its
   searches find what your account on that node can read. Bring sources there with
   `mantle-import --url https://<node> folder DIR`, after `mantle-login` for that URL.

### Semantic recall, and seeding an AnchorSet

A node you just installed answers `POST /artifacts/recall` from the lexical arm. Both arms are wired
and both have somewhere to write — the encrypted vector cells work on local disk with no bucket —
but the semantic arm routes every vector against an **AnchorSet**, the shared coordinate system, and
a fresh node has none.

The contract is three steps:

1. **Seed a set.** `mantle-anchors load anchors.json`
2. **Send query vectors in that set's space** — `space_id` must equal the set's `model_id`, and the
   width must equal its `dim`.
3. **Read ranked results.** `POST /artifacts/recall` returns them with `ordering: "semantic"` and a
   cosine on every hit.

The client owns the coordinate system end to end: it authors the set, it names the space, and one
node serves exactly one space. A query in any other space is refused with a 400 naming both.

An anchor id is content-addressed over `(label, model_id, embedding)`, so anchors fitted to whatever
corpus a node happens to hold would mint region ids no other node computes — two deployments each
routing confidently into disjoint cells. Vectors therefore arrive from a caller; this process runs
no model and fits no projection between spaces.

Until a set is seeded:

| path | what happens |
|---|---|
| an artifact write | succeeds and is indexed **lexically**; the vector arm returns `skipped` and logs a `WARNING` naming the missing AnchorSet (`search/ingest/pipeline_unified.py`) |
| `POST /artifacts/recall` | narrows on the query's terms, then answers most-recently-updated first: `ordering` is `"recency"`, `score` is `null` |
| `POST /artifacts/recall` with `vector` + `space_id` | **400.** This node ranks in no space, so the vector names one that does not exist here. The message names both ways out: seed the set, or send the recall without `vector` |
| a full reindex | runs, and reports `"vector_arm": "off (no AnchorSet)"` |

**Check which state a node is in** — `KEYS_DIR` must already hold a keyset, since the command derives
the platform system principal from it:

```bash
mantle-anchors show
```

It names the live set's anchor count, model, dimension and **fingerprint** — a hash over the anchor
ids, so two operators can establish that their nodes route into the same regions without either
exporting an anchor, a label or a vector. `/status` carries the same value.

**Seed it.** An anchor **is an artifact** (`application/vnd.agience.anchor+json`) and the AnchorSet
**is the collection** of them (slug `agience-anchorset`, created on first use):

```bash
mantle-anchors load anchors.json
```

`anchors.json` is the single-file form `AnchorSet.save`/`load` emits. `--dry-run` verifies the file
and reports its fingerprint without writing. Reindex afterwards so already-stored artifacts reach
the vector cells.

**Load anchors with that command rather than `POST /artifacts`.** An anchor's id is
`uuid5(sha256(label ‖ model_id ‖ embedding))`, and that id **is** the cluster id — it names the cell
storage path, the HKDF key `info`, the AEAD associated data and the mesh region. The write path
assigns a fresh `uuid4`, so posting anchors one at a time replaces exactly the value that makes two
nodes' cells comparable: queries route to regions the writer never produced, cells miss, the request
still answers `200` on lexical results, and mesh sync transfers nothing and reports success. The load
command preserves every id and verifies each against its own content, refusing a file whole if any
anchor disagrees.

| symptom | the error names |
|---|---|
| recall comes back `ordering: "recency"` with null scores | no set is seeded — `--action inspect` says so and gives the load command |
| `400` on a query with `vector` | the width is not the set's `dim`, or `space_id` is not its `model_id`. The message names the expected value and both spaces |
| `REFUSED:` from `--action load` | an anchor's stated id disagrees with its own content. Re-export with `AnchorSet.save`; the ids cannot be repaired by hand, because the id **is** the content hash |
| the arm refuses after it worked | the seeded set is a different space from the one this store's cells were written under. Restore that set, or drop the cells and reindex |

**Several embedding spaces.** A node serves one AnchorSet per space, side by side, up to
`MANTLE_MAX_SPACES` (default 2). Loading a set whose `model_id` is a new space adds it in a collection
of its own. A recall or a write picks the set by its `space_id`; a call that names none reads
`MANTLE_DEFAULT_SPACE`, else the first set loaded. Cluster ids derive from each anchor's model, so two
spaces never share a cell, a key or a region. To re-embed with no downtime:

1. Load the new space's set (`--action load`).
2. Write each artifact's vector in the new space (`PATCH` with `vector` and the new `space_id`). Its
   vector in the old space stays and keeps serving.
3. Set `MANTLE_DEFAULT_SPACE` to the new space and restart.
4. Drop the old space: `mantle-anchors drop OLD`. Its anchors
   stop routing and its cells are deleted. The default space is never dropped.

`--action inspect` lists every space, the default first, and `/status` reports each under
`anchorset.spaces`. A peer routes a mesh query in the query's own space, and refuses a space it does
not serve by name.

**Recall orders.** Recall narrows by the query's terms and ranks what survives by the vector's cosine
(`ordering: "semantic"`). `sort: "fused"` instead fuses the coverage order with a cosine order over
everything the caller can read, by reciprocal rank fusion (`1/(60 + rank)` from each), so a hit near
the vector can come back without the terms; each hit carries `rank_lexical` and `rank_vector`. Type
and date filters (`type:`, `field:>date`) narrow both. Every score is comparable within one response
only.

## The surfaces

Everything is an artifact, so most of what follows is a `content_type` rather than a new plane.

**HTTP.** Five routers: `/artifacts` (CRUD, children, commits, content, and `POST /artifacts/recall`
for ranked and candidate-set retrieval), `/grants` (grants, invites, grant keys and key bundles),
`/events`, `/system` (the admin namespace behind one predicate — issuers, users, seed, admin grants,
and `POST /system/erasure/{person_id}`), and `/mcp`.

`/mcp` is Model Context Protocol over Streamable HTTP, and the surface is round: `create_artifact`
stores and `recall` finds, beside `update_artifact`, `delete_artifact`, `list_artifacts`,
`get_artifact` and `get_children`, with `list_grants`, `issue_grant` and `revoke_grant` for grants,
and `whoami` (`GET /credentials/whoami`) for the caller's own principal id, kind and user id.
Every tool dispatches into the REST handler that owns the verb with the caller's own principal, so
the write is the one `POST /artifacts` makes and the search is the one `POST /artifacts/recall`
makes, including the field filters, the coverage ordering, and every 400 and 401 verbatim.

**Grants.** A node issues, revokes and lists its grants itself, over HTTP or MCP, with no other
service:

| | HTTP | MCP |
|---|---|---|
| Issue | `POST /grants` | `issue_grant` |
| Revoke | `DELETE /grants/{grant_id}` | `revoke_grant` |
| List | `GET /grants?resource_id=` | `list_grants` |

A grant names a user, a provider group (its name within its issuer tenant; members reach the
resource while their tokens' `groups` claim names it) or an invite, and its actions as a `role`
(`GET /grants/roles`) or `can_*` flags. Issuing and listing need admin on the resource; an invite
needs share or admin. A grant is narrowed to what its issuer holds. Each write updates the access
resolver's `grant_reach` rows in the same store write, so the next check sees it, in the same
request or any later one. With an authority named, each grant write is sent to it to be co-signed,
on the person's own credential, and its receipt is kept beside the grant. A refusal writes nothing;
under threshold custody, neither does an authority that cannot be asked. Grant keys are minted at
the authority's own page, and the key routes answer 409 naming it.

`/docs` and `/openapi.json` are always served: the schema is the API's contract, and every route
behind it enforces its own authorization. A secret is a `vnd.agience.credential+json` artifact whose
value is its content, so the envelope encrypts it at rest and the light cone decides who may read it
— one cipher and one authorization path, the same two every other artifact gets.

**The change feed.** Every artifact write emits an event at the persistence chokepoint
(`db/doc_boundary.py`), so coverage is complete by construction. `event_bus.py` fans out in-process
and appends to a durable log a consumer resumes from by cursor; a subscription is an artifact
(`vnd.agience.subscription+json`) carrying a filter and that cursor, created and shared through
`/artifacts` like anything else. `event_backplane.py` adds optional Redis or MQTT distribution across
processes — unconfigured is a supported configuration, and the app refuses to boot multi-worker
without one rather than dropping events quietly. Live delivery re-runs the ACL filter in every
receiving process, so a back-plane carries signal and never authority.

**The context lattice.** A context is an artifact too (`entities/context.py`), composed over context
edges by one bounded, attenuating walk (`services/context_service.py`). The walk takes a **required**
authority ceiling — the id universe it may not leave — so a context edge only ever narrows;
`UNCONFINED` is a named opt-out for callers wanting the lattice's shape rather than an authorization
answer, and there is no default. It is additive: cell-key derivation stays
`HKDF(master, collection_id ‖ cluster_id)` and no ciphertext moves. `services/dependencies.check_access`
— the gate in front of every read — walks containment only, so the resolver holds the context walk to
the grant-derived set. Two answers to "what may this principal reach" that disagree is a key issued
for an artifact the gate would then 404.

**Vector ingress.** An artifact create or update may carry an optional `vector` plus the `space_id`
it belongs to; `space_id` is required whenever `vector` is present, because two vectors are
comparable only within a named space. `api/vectors.py` validates shape — finite numbers, a bounded
positive dimension, a non-zero norm. `POST /artifacts/recall` takes the same pair as the reader's
half of that seam.

**Streams.** A transcript that grows for an hour is a stream: `POST /artifacts/{id}/segments`
appends a segment, a member of the stream with its own text, `start` and `end` seconds and,
optionally, its own `vector`. Each segment is indexed and recalled on its own, and an append never
rewrites the stream. The first append marks the stream `context.stream.state: "open"`, so a client
that stops mid-way leaves a readable stream marked open. `POST /artifacts/{id}/finalise` joins the
segments in order into the stream's content once and records `segments` and the content's `sha256`;
a finalised stream refuses appends with 409.

**Query syntax.** `query_text` carries terms and filters together. Terms: `+term` (required),
`!term` (excluded), `~term` (selects what gets embedded), `="phrase"` (exact).

| | |
|---|---|
| Filterable | `id`, `root_id`, `collection_id`, `content_type` (alias `type`), `owner_id`, `title`, `description`, `tags` (alias `tag`), `created_at`, `updated_at` |
| Operators | `field:value` (case-insensitive; `a,b` is any-of) · `field:="Exact Value"` (case-sensitive, whole) · `!field:value` · `field:>value` / `field:<value` on `created_at` / `updated_at` only |
| Combining | filters conjoin; each additional one narrows further |
| Refused, with a 400 naming it and why | `state:`, `content:`, `size:`, `filename:` · `field:~value` · a range on an unordered field · a query of nothing but filters |
| Not a filter at all | any other word — it searches as an ordinary term |

**`word:value` is a filter only when `word` is a field on one of those two rows**, so
`https://example.com`, `meeting at 3:30`, `D:\notes\example` and `ratio 16:9` are ordinary searches.
The parser holds no field list of its own — it asks `search/field_filters.is_filter_field`, the same
roster the resolver resolves against. The cost is that a **misspelled field is a search term**:
`titel:foo` searches for the literal text and finds nothing, so check the Filterable row when a
`field:value` query returns nothing.

A filter resolves to a set of artifact ids and is intersected with the light cone **before**
retrieval, so both arms honour it identically and `total` and pagination count filtered matches. It
can only narrow: the predicate is shown docs of authorized artifacts only, so a filter naming an
unreadable artifact is indistinguishable from one matching nothing. Filterable is everything a doc
plainly carries; `content` is encrypted at rest, and `state` selects the index segment — a
separately keyed tree chosen before the query runs. Filter tokens never reach the index, and
`applied_filters` on the response lists what actually narrowed the result. Quoting forces a term
either way, which is how to search for a field's name literally (`"type:pdf"`).

## Security invariants

Four properties hold across the codebase, are asserted by tests, and must survive every change:

1. **Geometry never authorizes.** Embeddings and routing rank *within* an already-authorized
   candidate set. The routing path receives no key material and runs strictly before any key request.
2. **Authorization is decided only by the light cone and grants, and the light cone is bounded above
   by them.** Access is default-deny. Reach comes from grants on containers, carried down
   containment edges: a create inside a collection adds an edge, not a grant, and a new root gets
   one grant, its creator's, explicit and revocable like any other. Two tighter statements hold
   inside this one, both structural:
   - *The resolve cannot exceed the read gate.* The context walk is confined to the grant-derived id
     set, so `resolve(principal, action) ⊆ grants-alone(principal, action)` is a property of how the
     call is made.
   - *A grant on one artifact means one artifact.* Recall cuts twice: a posting entry must clear the
     collection cut and the artifact-granular cut from the same resolve. An empty authorized set and
     an absent one are distinct — empty returns nothing, never the whole scope.
3. **Ciphertext is bound to its identity.** Every cell is AEAD-encrypted with associated data bound
   to its context and cluster, so a blob presented under the wrong key or moved to the wrong slot
   fails authentication before deserialization.
4. **Revocation requires no re-encryption.** Removing a grant alone prevents routing to, deriving
   keys for, and decrypting the affected cells.

**One rule decides what a principal reaches**, for listing, search and a collection key alike
(`search/mantle/lightcone.py`, `diamond.py`). An allow reaches down every `contains` edge whose
`propagate` mask carries the action, a creation edge or a link. A link conducts only when the
person who made it held Share on the item, so it reaches no one its maker could not share with. A
live deny for an action reaches down those edges and down every creation edge whatever it conducts,
and beats every allow however that allow reaches. Context edges carry no authority.
Share and admin are held directly on the item and do not reach down any edge, but the same deny
rule refuses them: a deny for share or admin on the item, up its creation chain, or down an edge
that carries the action beats a direct allow. Origin co-signs a grant change by this rule too.
`tests/test_one_deny_rule_for_listing_get_and_keys.py` holds the rule over swept shapes.

**Composition along a path is monotone and non-amplifying**, and one operator makes it so.
[`src/mantle/attenuation.py`](src/mantle/attenuation.py) holds the meet: a bounded meet-semilattice
over the CRUDEASIO action set, with an absorbing deny and a full-authority identity. Both storage
encodings — the `edge.propagate` TEXT column and `Grant`'s nine `can_*` booleans — are codecs onto
the same `Mask` type and round-trip through it, so the light-cone walk and a grant's own mask cannot
disagree about the zero element. `tests/test_attenuation_algebra.py` proves the laws exhaustively and
`tests/test_attenuation_is_single_sourced.py` sweeps `src/mantle` by AST for a second implementation.

On the data plane Mantle serves and verifies rather than asserts: it never fabricates provenance and
never embeds on its own behalf. It signs exactly one thing
([`services/peer_signing.py`](src/mantle/services/peer_signing.py)): a short-lived, audience-scoped
service JWT saying "Mantle is calling", used on its one outbound peer call. RFC 8693 delegation is
inbound-only — `services/dependencies.py` accepts one, resolves it to the subject with the acting
server recorded in `actor`, and the peer that issues it is the authority issuer.

## Layout

| path | what it is |
|---|---|
| [`db/`](src/mantle/db/) | the lattice store. `backend.py` is the one import point → `lattice_api.py` → `vertex.py` / `edge.py` / `seq.py` / `schema.py` (SQLite + filesystem CAS), plus the object-storage content adapter. `doc_boundary.py` is the write chokepoint: content envelope crypto and the change event, in one place |
| [`routers/`](src/mantle/routers/) | the five FastAPI routers `main.py` mounts — `artifacts`, `grants`, `events`, `system`, `mcp`. Thin and type-agnostic: validate, delegate, return |
| [`services/`](src/mantle/services/) | orchestration — workspaces, collections, grants, content, contexts, OIDC, seed provisioning, and `peer_signing.py`. `content_crypto.py` is the per-principal content envelope; `acting_principal.py` answers who is acting, `principal.py` what artifact a principal *is* |
| [`api/`](src/mantle/api/) | Pydantic request/response models by domain, including `vectors.py` |
| [`entities/`](src/mantle/entities/) | entity models and serialization. A collection *is* an artifact; `collection.py` says so literally, and `context.py` and `subscription.py` are the same move |
| [`search/`](src/mantle/search/) | retrieval. `embeddings.py` is the vector arm's provider facade, which takes a writer's vectors and makes none; `mantle/sse/` is the encrypted lexical arm; `mantle/lightcone.py` is authorization as reachability; `anchors/` is the semantic arm, whose result cut is `entroptics_context.cut`, and `beacon/density.py` picks a hit's dense excerpt; `ingest/` is the indexing queue |
| [`attenuation.py`](src/mantle/attenuation.py) | the one authorization meet — CRUDEASIO masks, deny absorbing, composed along every path |
| [`events/`](src/mantle/events/) | the change feed: in-process fan-out with a durable log, plus the optional back-plane |
| [`system/`](src/mantle/system/) | boot and operations — logging, `runner_hooks.py`, and the `manage_*.py` bootstrap, seed, addon and anchor operations |
| [`mesh/`](src/mantle/mesh/) | the peering plane: content-addressed Ed25519-signed shards, anchor-keyed regions, incremental Merkle sync |
| [`oci/`](src/mantle/oci/) | an OCI registry over the lattice — an image is a collection, a blob is content |
| [`shard/`](src/mantle/shard/) | persistence beneath the store: local cache and regions, content tiering, curation, erasure |
| [`clients/`](src/mantle/clients/) | the wire outward. `origin_client.py` is the one outbound peer client; `artifact_helpers.py` is the consumer's side, mapping `content_type` ⇄ `mimeType` |
| [`ui/`](src/mantle/ui/) | server-rendered browse pages |
| [`scripts/`](src/mantle/scripts/) | the console-script implementations plus `manage_erasure.py`, CAS rekey and usage snapshots |
| [`tests/e2e/`](tests/e2e/) | the blackbox HTTP suite, driving a live stack over the wire — see [tests/e2e/README.md](tests/e2e/README.md) |
| [`.env.example`](.env.example) | config template. Only `MANTLE_LATTICE_PATH` and `KEYS_DIR` are set outright, so an untouched copy runs on defaults |

## Running a node

With no token: `/health` answers 200 `{"status": "ok"}` when the store answers and 503 with
`Retry-After` when it does not (a readiness probe); `/status` gives the detail; `/version` names
the release and commit. `/openapi.json`'s `info.version` is the release that serves it. A second
`mantle-serve` on the same store prints one `already running` line and exits with status 3.
[OUTBOUND.md](OUTBOUND.md) lists every connection the node may open, and how to turn each off.
[AUTHORITY.md](AUTHORITY.md) covers running without an authority, adding the authority service later, and what it holds.
[ENCRYPTION.md](ENCRYPTION.md) says which stored bytes are encrypted, under which key, and where
the keys live; [KEYS.md](KEYS.md) says how to keep and replace each key.

## Concurrent writers

A node has one writer at a time. A request's write that waits too long for the lock answers 503 with `Retry-After`. [CONCURRENCY.md](CONCURRENCY.md) describes the model and how to shard by type or by time.

## Backing a node up

This is a runbook. Nothing here runs on a schedule, verifies a copy, or notices if you never make
one — the store is a file and a directory, so the procedure is short and getting it slightly wrong is
silent.

A node is **four** things, and a backup missing any one of them does not restore:

| part | where | notes |
|---|---|---|
| the lattice | `MANTLE_LATTICE_PATH` | one SQLite file in WAL mode — so really three (`.db`, `-wal`, `-shm`) |
| key material | `KEYS_DIR` | **without this the rest is unreadable ciphertext** |
| content | the local CAS under `AGIENCE_BASE_DIR/.data`, and/or the content bucket | whichever tiers this node uses — see `CONTENT_*` in `.env.example` |
| the indexes | `MANTLE_SSE_DIR`, `MANTLE_CELL_DIR` | derived from the lattice, and a full rebuild is measured in days-to-weeks under write contention, so treat them as data |

**Take the lattice with the backup API or command.** A platform admin downloads a consistent copy
of the running store with `GET /system/backup`; on the node, `python -m mantle.scripts.backup --to
/backups/mantle-lattice.db` writes one. Both use `VACUUM INTO`, described next, and never copy the
database file.

**Copy the lattice with `VACUUM INTO`.** A plain file copy of a WAL-mode database while the service
is running captures the `.db` without the committed pages still in the `-wal`, and the result opens
without complaint and is missing recent writes. `VACUUM INTO` runs inside a read transaction and
writes one consistent, already-compacted file, with no downtime and without blocking writers:

```bash
sqlite3 "$MANTLE_LATTICE_PATH" "VACUUM INTO '/backups/mantle-lattice.db'"
```

Copy `KEYS_DIR` and the content tiers with an ordinary file copy, and take the key material
**separately and under different custody**: a copy of the lattice without `encryption.key` decrypts
to nothing, and a copy of both in one place is a single object that surrenders the whole store.

**Restore with the restore command.** It puts the parts back into an empty data directory and
prints the settings that start a node there:

```bash
python -m mantle.scripts.restore --backup /backups/mantle-lattice.db --keys /custody/keys \
  --cas /backups/cas --sse /backups/sse --cells /backups/cells --into /data/restored
```

A backup records a check value for each key the store is sealed under (`encryption.key` and
`content.key`): a keyed hash that names the key and reveals nothing of it. The restore compares the
keys it is given against those values and writes nothing when one differs or is missing, since a
store opened under the wrong keys reads as one with nothing in it. A backup that records no check
values restores only with `--unverified`, on your word that the keys are its keys.

A backup you have not restored is a hypothesis: restore into a scratch directory and read an
artifact back. Scheduling, verification and off-site replication belong in your platform.

**What an erase keeps.** Erasing an artifact removes every version's row, its blobs in the CAS and
the content bucket, its edges, and its entries in the search index, and leaves none of their bytes
in any file of the shard. It keeps three records, none of which holds content: the tombstone (the
row's vacated sequence number, which tells a peer the row is gone), the access history (who read
which id, when), and the change feed's rows about it, each cut to the artifact's id.

**A nearly full disk refuses writes, not reads.** Before a create, an update or an upload writes
anything, the node measures the free space under its store file and its CAS. Below the reserve
(the platform setting `storage.reserve_mb`, else `MANTLE_DISK_RESERVE_MB`, else 512 MB) it
answers 507 with nothing written. Reading, recall and erase go on working, so the owner can erase
to make room. A write that fails for space part-way removes the body it stored.

**A backup undoes a later erasure.** A backup holds what the store held when it was taken, so
restoring one brings back everything erased since, a person's erasure included. Keep backups no
longer than an erasure may wait, or erase from them by the same rule as from the store.

## Releases

Mantle's version is `0.MINOR.PATCH`. Each release is tagged `vX.Y.Z` in this repository and
published to PyPI as `agience-mantle`; a node names the release it runs at `/version` and in
`/openapi.json`'s `info.version`.

Each release has an entry in [CHANGELOG.md](CHANGELOG.md) (Added, Changed, Fixed, Removed,
Security), and each change a caller has to act on is listed under **Breaking** with what to change.
Before 1.0 any release can carry a breaking change, so read that section before upgrading. Fixes,
security fixes included, ship in the next release; earlier releases are not patched. How to report a
security issue is in [SECURITY.md](SECURITY.md).

## Contributing

Bug reports, tests and hardening contributions are welcome. Read
[CONTRIBUTING.md](CONTRIBUTING.md) first — Mantle has a security-invariant test discipline that
contributions must follow.

## Star history

<a href="https://www.star-history.com/?repos=Agience%2Fagience-mantle&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=Agience/agience-mantle&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=Agience/agience-mantle&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=Agience/agience-mantle&type=date&legend=top-left" />
 </picture>
</a>

Security issues: email **connect@agience.ai** rather than opening a public issue; see
[SECURITY.md](SECURITY.md).

Licensed under Apache-2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

## Declaration of generative AI use

The author used Anthropic's Claude Opus (versions 4.8, 5, and 5.5) in the preparation of this work. Its
contribution was to write code, and to generate and validate content. The ideas, the construction
and the claims are the author's. No other generative AI tool was used. The author reviewed and
edited all output and takes full responsibility for the content of this publication.
