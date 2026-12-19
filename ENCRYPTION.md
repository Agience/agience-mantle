# Encryption at rest

This page names each place a Mantle node writes, which bytes there are encrypted, under which key,
and where that key lives. [KEYS.md](KEYS.md) covers the key files themselves: their modes, what a
leak of each exposes and how to replace it.

## The keys

Mantle has two kinds of key: node keys, read from `KEYS_DIR`, and content keys, one per collection
and one per principal, held in a key store.

| Key | What it is | Where it lives |
|---|---|---|
| `content.key` | the node's content key | `KEYS_DIR` (or the macOS Keychain, `MANTLE_KEY_PROVIDER=keychain`) |
| `encryption.key` | the node's data key (Fernet) | `KEYS_DIR` (or the Keychain) |
| key-encryption key | wraps the master and collection keys in the store | `encryption.key` by default (`MANTLE_KEK_PROVIDER=local`); AWS KMS (`kms`) or Vault Transit (`vault`), where it never leaves the service |
| master key | 256 bits per principal, the collection's origin root | the lattice, one `master-key:<principal>` row, wrapped by the key-encryption key |
| collection key | 256 bits per collection, minted on its first write | the lattice, beside the master keys, wrapped the same way |

A collection's content key, search key and cell keys are each derived from its collection key with
HKDF, under their own salts. Derived keys are never stored. Content written before collections had
keys is under the principal's master key. Under threshold custody it is re-encrypted under its
collection key, in the background, the first time its principal opens it.

Under threshold custody (`MANTLE_MASTER_KEY_CUSTODY=threshold`) no node holds a master or
collection key whole. Each is split into three Shamir shares, any two of which make the key:

- share 1 is in this node's lattice, wrapped by the key-encryption key;
- share 2 is in Origin, in its own encrypted table, released only to a caller whose grants reach
  the collection;
- share 3 is sealed to the operator's age public key (`MANTLE_ESCROW_RECIPIENT_FILE`) and written
  to the durable object store, for recovery. The node cannot open it.

A key is made from shares 1 and 2 only on a reader's request, and is held in memory for at most 30
seconds (`MANTLE_MASTER_KEY_CACHE_TTL`). [AUTHORITY.md](AUTHORITY.md) says when to turn threshold custody on.

A content key is issued only to a caller whose grants reach the content: holding the key is the
ability to read it.

## What is encrypted, place by place

| Place | What is encrypted | Under which key | What is in the clear |
|---|---|---|---|
| Content blobs, local (`cas/` beside the lattice) | every artifact body, file and upload | twice: AES-256-GCM under the collection's content key, then AES-256-GCM again under a node-wide key derived from `content.key`, with the blob's address as associated data | the blob's address (a SHA-256 hash) and its size |
| Content blobs, object store (`CONTENT_DURABLE_BUCKET`) and mesh segments | the same bodies | the collection's content key, then Fernet under `content.key`, so any node of the fleet can serve the bytes and none can read them without the collection's key | the object's key and size |
| Artifact rows (the lattice, `vertex`) | the title, the name, the description and every context field a writer supplies; a body written before the content tier sits inline, sealed the same way | the collection's content key (AES-256-GCM, bound to the collection) | ids, the parent collection, `content_type`, timestamps, versions, the content address, and the upload bookkeeping the server writes itself |
| Configuration types (type definitions, the operators the platform seeds, and a type marked `readable_context`, that acts on create or that issues tokens) | the title | the collection's content key | the rest of the context, which the node reads before any person's key is issued |
| Grant rows | the target, the name and the notes | the node's data key, `encryption.key` (Fernet) | the grant's other fields, which authorization reads |
| Relationship labels (edges) | the label a person gives a link | `encryption.key`: sealed, and matched by a keyed token | the two ends of the edge |
| Platform settings | every setting marked secret | `encryption.key` (Fernet) | the other settings |
| Shared credentials | the secret | sealed to the enrolled key of each persona that uses it, bound to the credential's id | the credential's other fields |
| Lexical index (`MANTLE_SSE_DIR`, its own SQLite file) | every posting list and manifest | AES-256-GCM under the collection's search key; each term is stored as a blind token, an HMAC under the same key | the principal, collection and artifact ids of each posting, so which artifacts share a token |
| Vector index (`mantle-cells`, local or in the object store) | every cell: the chunk embeddings, ids and chunk text | AES-256-GCM under the cell's key, bound to its collection and cluster | the principal, collection and cluster ids in the cell's path, and its size |
| Backups (`GET /system/backup`, `mantle.scripts.backup`) | as stored: sealed fields stay sealed and `cas/` blobs are copied as they are | as above | as above. The keys are not in a backup: they are backed up apart, under other custody |

The lattice file itself is not encrypted as a whole. What is in the clear in it is the structure the
node reads before it knows who is asking: which artifacts exist, their types, where they sit and
when they changed.

## Failing closed

- A write that cannot be encrypted fails. Mantle never stores plaintext in place of ciphertext.
- A read that cannot be decrypted returns an error, never the ciphertext.
- Every blob is checked against its address after it is decrypted, so a blob changed on disk or in
  the bucket is reported as corrupt, not returned.
- A blob encrypted for one collection does not open in another: moving content between collections
  is a re-encryption.
