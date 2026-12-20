# What the server can see

This page lists what a Mantle node stores, and whether the node, or anyone who runs it, can read
each thing. It answers for a node set to `MANTLE_MASTER_KEY_CUSTODY=principal`, with every person
signed out. "The node" means everything on the server side together: the process, its memory, its
key files, its store files, its index, its backups, and the operator who holds all of them. None of
these holds a person's secret.

Each row names the code that decides it. "Proof test" means
`tests/test_nothing_the_server_holds_opens_a_principals_content.py` checks it: that test runs a
node over HTTP, signs everyone out, takes every byte the server side holds, and tries every key in
it against every sealed thing. A row marked "not settled" says what the code shows and what it
leaves open.

## Under principal custody, with every person signed out

| What the node stores | Can the node read it? | Where in the code | Proof test |
|---|---|---|---|
| Artifact ids | Yes. Ids route, list and expire artifacts. | `src/mantle/db/schema.py` (`vertex.id`) | Not checked: ids are meant to be readable |
| Content types | Yes. The store selects and filters by type before any key is issued. | `src/mantle/db/doc_boundary.py` (`STRUCTURAL_CONTEXT_KEYS`) | Not checked |
| Created and modified times, and who created and last changed an artifact | Yes. | `src/mantle/db/schema.py` (`created_by`, `created_time`); `src/mantle/entities/artifact.py` (`modified_by`, `modified_time`) | Not checked |
| Version history: which version replaced which, and by whom | Yes. | `src/mantle/db/schema.py` (`root_id`, `_origin`, `_seq`) | Not checked |
| Containment edges: which artifact holds which, their order, and the mask of actions each edge passes down | Yes. The node walks them to decide who reaches what. | `src/mantle/db/edge.py`; `src/mantle/db/schema.py` (`edge`) | Not checked |
| Grants: grantor, grantee, the artifact, the actions, allow or deny, state, when granted, accepted, revoked and when it expires, and claim counts | Yes. The node reads them to decide who is wrapped a key. | `src/mantle/entities/grant.py`; `src/mantle/db/schema.py` (`grant_reach`) | Not checked |
| A grant's name and notes, when grantor and grantee both have a custody key | No. Sealed to the grantor's and the grantee's own keys. | `src/mantle/db/lattice_api.py` (`_seal_to_principals`); `src/mantle/search/mantle/principal_custody.py` (`seal_to`) | No. `tests/test_a_principals_key_opens_only_where_they_are.py` covers it |
| A grant's name and notes, when a party has no custody key (a group, a grant key, a person who has not yet signed in this way) | Yes. Sealed under the node's own key, which the node holds. | `src/mantle/db/node_seal.py`; `src/mantle/db/lattice_api.py` (`GRANT_SEALED_FIELDS`) | No |
| Invites: the address an invite was sent to, and its name and notes | Yes. Sealed under the node's own key, so a claimant who holds no grant yet can be matched. A digest of the address is kept beside it. | `src/mantle/db/lattice_api.py` (`to_lattice_doc`); `src/mantle/db/node_seal.py` | No |
| Link labels (the name a person gives a link) | Yes. Stored as a token keyed by the node, with the name sealed under the node's own key for display. Labels the store uses itself (`contains`, `context`, `link`, `authorizer`) are in clear. | `src/mantle/db/lattice_api.py` (`_label_token`, `_SYSTEM_LABELS`) | No |
| Content bodies, titles, names, descriptions and every other field a writer supplies | No. Sealed under the collection's key, which is wrapped only to the people who may read it. | `src/mantle/db/doc_boundary.py` (`seal_content_fields`) | Yes. No key the node holds opens a body, and no title or word of a body appears in clear |
| A few fields the store reads itself: where a body's bytes are stored, upload progress, a stream's key binding, and the state and queue fields of a workflow type | Yes. Platform configuration types (type definitions and the like) keep all but their title in clear. | `src/mantle/db/doc_boundary.py` (`STRUCTURAL_CONTEXT_KEYS`, `_readable`); `src/mantle/services/workflow.py` (`open_fields`) | Not checked |
| The size of a body | Close to it. The recorded size is sealed, but the length of the sealed bytes shows roughly how large the body is. | `src/mantle/db/doc_boundary.py` (`UNVERSIONED_SEALED_KEYS`) | Not checked |
| Search index entries: posting entries, manifests, cells | The words, no: each entry is sealed, and each token is a keyed hash under a key derived from the collection's key. The node does see, for each entry, the person, the artifact, the collection and the token, so it can tell which artifacts share a term and how many terms each has. | `src/mantle/search/mantle/sse/sqlite_stores.py`; `src/mantle/search/mantle/cell.py` | Partly. No word of a body appears in clear in the index files. The test does not try keys against index entries |
| Master key wraps | No. Each is sealed under a secret only the person holds: a passkey's output, or a recovery code. The node sees whose wrap it is and how many there are. | `src/mantle/search/mantle/principal_custody.py` | Yes |
| Collection key wraps | No. Each is sealed to the public key of a person the collection reaches. The node sees who is wrapped which collection, and which key version. | `src/mantle/search/mantle/principal_custody.py` (`wrap_to`, `renew`) | Yes |
| Master keys of people who have not signed in with a passkey since the node moved to principal custody | Yes. These keys stay in the node's custody until their owner signs in. `GET /custody/remaining` counts them. | `src/mantle/search/mantle/principal_custody.py`; `src/mantle/routers/custody_router.py` | No. The test's people start under principal custody |
| A master key that is moving: opened once with a passkey, not yet confirmed by a second sign-in | Yes. The node keeps its own copy until the same secret opens the key a second time, then deletes it. | `src/mantle/search/mantle/principal_custody.py` | No |
| The change feed | What the rows show: ids, types, who wrote, when, and which collections hold the artifact. An event never carries a body. | `src/mantle/events/row_feed.py` | Yes. The feed is part of the store file the test takes |
| Read receipts: who read which artifact in which collection, and when | Yes. | `src/mantle/db/read_receipts.py` | Not checked |
| Work queue rows: status, priority, who claimed a task and when | Yes. | `src/mantle/db/schema.py` (`task`) | Not checked |
| The bin and expiry, and dictionary words: who moved an artifact to the bin, when and from where; when it expires; the `lemmas` and `calls` list fields | Yes. They are top-level fields of the row, outside the sealed fields, and `lemmas`, `calls`, `trashed_by` and `expires_at` are also copied into a lookup table. `lemmas` are set on dictionary entries and on a principal's own record (the words of its sign-in subject); no write path in this code sets them, or `calls`, from a person's content. | `src/mantle/db/vertex.py` (`LIST_INDEX_FIELDS`); `src/mantle/entities/artifact.py` | Not checked |
| Authority ledger rows Origin co-signs, and their receipts | Yes. They hold structure only: ids, actions, allow or deny, state, expiry, an invite's address digest and claim limit, an edge's mask. Never a name, note, label, address or content. | `src/mantle/db/reach_journal.py`; `src/mantle/services/authority_ledger.py` | Not checked |
| An agent's Key | The Key's record (the person, the agent and what it may reach) is in clear. The collection keys wrapped to it open only while the Key itself is presented. | `src/mantle/search/mantle/principal_custody.py` (`open_token`) | Yes, for a delegation the person opened their key for |
| A job's key, on the node that runs the job | Yes, by the person's approval. The person approved that this node holds the job's key for the job's life. It opens only the collections the job may reach. When the job's grant ends, the key is deleted. | `src/mantle/search/mantle/principal_custody.py` (`approve_job`); `src/mantle/routers/custody_router.py` | Yes. The job's key opens its collection and nothing else |
| Records in the second store behind `/core`: context, body, files, stream segments, versions and vector cells | No. Each is sealed under a key derived from its owner's own master key. A write while that key is closed is refused (409, `key_closed`), and nothing of a person's is sealed under the node's `core.key`. Only the node's own shard record is. Records written under `core.key` before the node moved to principal custody stay so until their owner rewrites them, and the node opens those. Each record's id, root, type, times and its root's owner are in clear; so are a vector cell's space, model and size. A record in another person's root does not open for a reader in this store, since only its owner's own key opens it. | `src/mantle/core/seal.py` (`Seal._seal`); `src/mantle/core/store.py`; `src/mantle/core/vectors.py` | Yes. No key the node holds, `core.key` included, opens the record, and a write with the key closed is refused |
| Search tokens in the second store behind `/core` | The words, no. Each token is keyed by a key derived from the person's own master key, so the node cannot make the token for a word it guesses. It sees which records share a token. A search finds only the searcher's own records, and needs their key open. Records copied from a peer are not indexed here until their owner writes them. | `src/mantle/core/service.py` (`Session._skey`); `src/mantle/core/search.py`; `src/mantle/core/peer.py` | Yes. No key the node holds makes the tokens of the person's words |
| Grant names arriving from Origin's ledger | Not settled from this repository. A grant made at Origin can carry its name in the ledger entry. The node seals it on write, as above. Whether Origin keeps it in clear is decided outside this code. | `src/mantle/services/authority_ledger.py` | No |

While a person is signed in, the node holds their open key in memory, for no more than 12 hours
and until they sign out. During that time the node can read what they can read. A delegation they
open their key for closes with their sign-in.

## Under the other custody kinds

`lattice` is the default. The node's own key-encryption key wraps every master key, so the node,
and its operator, can open every person's content.

Under `threshold`, each master key is split into three shares, and any two open it. The node
holds one, Origin holds one, and the operator's escrow holds one. The node opens a key with its
share and Origin's, so it can open every person's content. An operator holding the escrow can too.

Under both, grant names and notes, invites and link labels are sealed under the node's own key,
which the node holds. The other rows read as above.

## Moving your content to your own custody

On a node under principal custody, sign in with a passkey: your key is then wrapped under your
passkey, and the node deletes its own copy once a second sign-in with the same passkey opens it.
