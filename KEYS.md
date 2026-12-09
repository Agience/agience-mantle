# Keys

A Mantle node reads its key material from `KEYS_DIR`. `content.key` may also sit in the `keys`
folder beside the lattice. This page names each file, what it protects, what a leak of it exposes
and how to replace it. [ENCRYPTION.md](ENCRYPTION.md) says which stored bytes each key encrypts.

## Where the keys are kept

`MANTLE_KEY_PROVIDER` chooses where the secret keys live:

- `file` (the default): each secret is a file in `KEYS_DIR`, with the modes below.
- `keychain`: each secret is a generic password in the macOS login Keychain, under the service
  `MANTLE_KEYCHAIN_SERVICE` (`agience-mantle` by default) and an account named for the file
  (`content.key`, `encryption.key`, `mantle.private.pem`, `inbound_nonce.secret`,
  `principal.secret`, `core.key`, and `content.key.1`, `content.key.2` and so on for earlier content
  keys).
  The Keychain encrypts them under the user's login, and no copy stays on disk. The public files
  (`mantle.public.pem`, `instance.uuid`, `authority.manifest.json`) stay in `KEYS_DIR`.

To move a keyset into the Keychain, stop the node and run:

    python -m mantle.scripts.keys_to_keychain --keys-dir "$KEYS_DIR"

Each secret file is stored, read back, compared, and then removed from disk (`--keep` leaves the
files). Then start the node with `MANTLE_KEY_PROVIDER=keychain`. It refuses to start where there is
no Keychain, and it reads each key once at start, so the first start may ask to allow access.

To replace a key under the Keychain, write the new file into `KEYS_DIR` as the table below says,
then move only that key: `python -m mantle.scripts.keys_to_keychain --name <file>`. For
`content.key`, move the old key to `content.key.1` the same way (`--name content.key.1`) before the
new `content.key`, and restart the node. A key minted by the node itself (`principal.secret`) is
written to the Keychain directly.

## File modes

Every secret file is its owner's alone: mode 0600, in a 0700 directory. `mantle-init-keys` writes
them that way, a key the node mints later (the first `content.key`, `principal.secret`) is created
0600, and `mantle-serve` runs under umask 077, so the lattice, its WAL and `cas/` are owner-only
too.

The server will not start while the group or the world can read or write a secret file. It names
each file, its mode and the `chmod 600` that fixes it. `MANTLE_KEY_MODES=warn` starts it anyway
and logs the same message as a warning. That is for a node that has to stay up while the modes
are fixed, not a setting to keep. A keys directory that others can list is logged as a warning.

Windows has no group or world bits, so there the check finds nothing. Keep `KEYS_DIR` in a
folder only the service account can open.

## The secret files

| File | Protects | A leak exposes | To replace it |
|---|---|---|---|
| `content.key` | the content cipher: every stored blob in `cas/`, every object in the object store and every mesh segment | the plaintext of all content, to anyone who also holds the blobs (a copy of `cas/`, the bucket, or a mesh peer's segments) | Move it to `content.key.1` (a decrypt-only fallback), write a new `content.key`, and name the old file in `MANTLE_CONTENT_KEY_PREVIOUS` so the local CAS still opens what it holds. New writes use the new key. `python -m mantle.scripts.mantle_cas_rekey --dry-run` reports what is still under the old key. Every mesh peer needs the new key before it is used. |
| `encryption.key` | platform settings and secrets at rest, the wrapped search master keys, and the node seal | with a copy of the lattice: every stored secret and setting, and the keys to the encrypted search cells | Mantle reads this one key and no earlier one, so replacing it makes everything sealed under it unreadable. There is no rotation in place: after a leak, move the data to a node with a new keyset. |
| `mantle.private.pem` | the node's signature on its service token, and on the user tokens `mantle-token` mints | anyone can sign tokens this node, and every node that trusts its anchor, accepts | Write a new key pair and put its public key in the `mantle` anchor of `authority.manifest.json` in the same change. The manifest is read again without a restart. Peers that hold a copy of the anchor need the new one. |
| `inbound_nonce.secret` | the HMAC behind the inbound-nonce gate | anyone can make nonces the gate accepts | Write a new random secret and restart. Nonces issued under the old one stop working. |
| `core.key` | every node's content in the minimal core (`mantle.core`): each origin root's content key is derived from it | with a copy of the core's store, the plaintext of all its content | It cannot be replaced in place: every root's key derives from it. Move the content to a node with a new key, reading it under the old one once. |
| `principal.secret` | the blinded region ids of one person's cells | anyone can link a person's cells and work out region ids | It cannot be replaced in place: a new secret re-keys every cell this node routes to. Copy the same file to each of that person's devices. |

Other files the platform may place in a shared `KEYS_DIR` (`origin.private.pem`,
`licensing_private.pem`, `platform_internal.secret`, `setup.token`) belong to other services.
They are checked the same way, because the node will not start beside a readable secret.
`minio.pass` is not checked: the platform installer makes it readable for the object store's
own container. It opens the bucket, and every object in the bucket is encrypted under
`content.key`.

## The public files

`mantle.public.pem`, `instance.uuid`, `authority.manifest.json` and `keyset.owner` are meant to be
read and are 0644. `instance.uuid` is not secret, but a new one makes a new node, whose derived ids
differ from the old one's.
