# Running a local shard

A local shard is Agience Mantle running on one machine for one person and their agents: one store file, a content
store and a set of keys, served on the loopback address only. This page covers setting one up, its keys, and
taking, checking and restoring a backup. The [README](../README.md) lists every command, and
[KEYS.md](../KEYS.md) and [ENCRYPTION.md](../ENCRYPTION.md) say what each key protects.

## Set it up

```bash
pip install 'agience-mantle[service]'

export AGIENCE_BASE_DIR=$HOME/mantle
mantle-init-keys --keys-dir "$AGIENCE_BASE_DIR/.data/keys"
mantle-serve --port 8081
```

`AGIENCE_BASE_DIR` is the root every other path hangs off: the store, the content store, the indexes and the keys.
Set it, so the shard is the same one whatever directory it is started from.

Then check it:

- `mantle-doctor` checks, without writing, that the shard is safe for real data: owner-only keys and folders, a
  server on loopback only, a content key that opens the store, and free disk.
- `/health` answers 200 while the store answers, and 503 with `Retry-After` while it does not.
- A second `mantle-serve` on the same store exits with status 3.

To keep it running: `mantle-service install --data-dir DIR` starts the shard at login (a launchd agent on macOS, a
logon supervisor on Windows) or at boot (a systemd user unit on Linux), on 127.0.0.1 only, and restarts it after a crash. A desktop MCP client can instead start the shard itself over stdio with
`mantle-mcp --data-dir DIR`, which opens no network port.

## Keys

The keys are what make the store readable. They live in `KEYS_DIR`, owner-only, and the server refuses to start
while another user can read one. `MANTLE_KEY_PROVIDER=keychain` keeps the secret keys in the operating system's
secret store instead (the macOS Keychain, the Windows Credential Manager, or the Secret Service on Linux), with no
copy on disk.

Keep a copy of the keys under different custody from the store. A copy of the store without its keys is unreadable,
and a copy of both in one place gives away everything in it.

## Back up

A shard is four parts, and a backup without any one of them does not restore:

| part | where |
|---|---|
| the store | `MANTLE_LATTICE_PATH` (and the core's store beside it) |
| the keys | `KEYS_DIR`, or the keychain |
| the content | the content store under `AGIENCE_BASE_DIR/.data` |
| the indexes | `MANTLE_SSE_DIR` and `MANTLE_CELL_DIR` |

Take the store with the backup command while the shard runs, never by copying its file:

```bash
python -m mantle.scripts.backup --to /backups/mantle-lattice.db
python -m mantle.scripts.backup --core --to /backups/mantle-core.db
```

Each writes one consistent SQLite file without stopping writers, and records a check value for each key the store
is sealed under: a keyed hash that names the key and reveals nothing of it. Copy the keys, the content and the
indexes as ordinary files.

The backup is also the export: a whole, self-contained SQLite file that any copy of Mantle opens with the same
keys.

## Restore

Restore into an empty directory:

```bash
python -m mantle.scripts.restore --backup /backups/mantle-lattice.db --keys /custody/keys \
  --core /backups/mantle-core.db --cas /backups/cas --sse /backups/sse --cells /backups/cells \
  --into /data/restored
```

The restore checks the keys against the values the backup recorded and writes nothing when one is missing or
different, since a store opened under the wrong keys reads as empty. It prints the settings that start a shard on
the restored directory.

A backup not yet restored is untested: restore into a scratch directory and read an artifact back. A backup also
holds what was erased after it was taken, so keep backups no longer than an erasure may wait.

## An example

A store is copied while open, the copy is checked against the keys it was taken under (and refuses any others),
and the copy opens and reads back what was written.

```python example
import os
import tempfile
from pathlib import Path

from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services.backup import CORE_KEY_NAMES, RestoreRefused, check_keys, snapshot


def keyset(folder):
    folder.mkdir(mode=0o700)
    for name in CORE_KEY_NAMES:
        (folder / name).write_bytes(os.urandom(32))
    return folder


home = Path(tempfile.mkdtemp())
keys = keyset(home / "keys")
secret = (keys / "core.key").read_bytes()

core = Core(Store(str(home / "mantle-core.db")), lambda: secret)
note = core.session("ann").create(content_type="text/markdown", context={"title": "Plan"},
                                  content="Ship it.")

copy = snapshot(home / "mantle-core.db", home / "backup.db", keys_dirs=[keys], key_names=CORE_KEY_NAMES)
check_keys(copy, keys)

try:
    check_keys(copy, keyset(home / "other-keys"))
    raise AssertionError("a backup accepted keys it was not taken under")
except RestoreRefused:
    pass

restored = Core(Store(str(copy)), lambda: secret)
assert restored.session("ann").read(note["id"])["content"] == "Ship it."
```
