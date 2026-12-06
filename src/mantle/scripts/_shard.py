"""A local shard's data directory, as a command that acts on it in its own process takes it.

`--data-dir` is the node's `AGIENCE_BASE_DIR`: the keyset is `<data>/.data/keys` and the store
`<data>/.data/mantle-lattice.db` unless `KEYS_DIR` or `MANTLE_LATTICE_PATH` say otherwise.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def use_data_dir(data_dir: Optional[str]) -> None:
    """Point this process at the shard in ``data_dir`` (none: the environment's, else the node's
    default), write what it writes owner-only, and read the node's settings. Call it before
    anything imports the node's config."""
    if os.name != "nt":
        os.umask(0o077)
    if data_dir:
        data = Path(data_dir).expanduser().resolve()
        os.environ["AGIENCE_BASE_DIR"] = str(data)
        os.environ.setdefault("KEYS_DIR", str(data / ".data" / "keys"))
        os.environ.setdefault("MANTLE_LATTICE_PATH", str(data / ".data" / "mantle-lattice.db"))
    import mantle
    from mantle import config
    config.load_env(Path(mantle.__file__).resolve().parent.parent)
