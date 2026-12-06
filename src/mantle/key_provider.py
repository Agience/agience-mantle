"""Where a node's secret keys are kept: files in `KEYS_DIR` (the default), or the macOS Keychain.

`MANTLE_KEY_PROVIDER` names the provider:

- `file` (the default): each secret is a file in its keys directory, owner-only (`key_files`).
- `keychain`: each secret is a generic password in the login Keychain, under the service
  `MANTLE_KEYCHAIN_SERVICE` (`agience-mantle` by default) and the account of the file's name
  (`content.key`, `encryption.key`, ...). The Keychain holds it encrypted under the user's login,
  and no copy is left on disk. Public files (`mantle.public.pem`, `instance.uuid`,
  `authority.manifest.json`) stay in `KEYS_DIR` whatever the provider.

Every reader asks `key_ref(keys_dir, name)` for a key and reads what it returns as it would read a
`Path`: `exists()`, `is_file()`, `read_bytes()`, `read_text()`. Under `file` it is the `Path`
itself, so a node that sets nothing behaves as before. `python -m mantle.scripts.keys_to_keychain`
moves a keyset's secrets from `KEYS_DIR` into the Keychain; `KEYS.md` says how each key is replaced
under each provider.
"""
from __future__ import annotations

import base64
import os
import shlex
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Callable, Mapping, Optional

from mantle.key_files import is_secret

PROVIDER_ENV = "MANTLE_KEY_PROVIDER"
SERVICE_ENV = "MANTLE_KEYCHAIN_SERVICE"
DEFAULT_SERVICE = "agience-mantle"
PROVIDERS = ("file", "keychain")

#: `security` exits 44 when no item matches.
_NOT_FOUND = 44


class KeyProviderError(RuntimeError):
    """The configured key provider cannot be used, or refused a read or a write."""


class Keychain:
    """Secrets as generic passwords in the macOS login Keychain, through `/usr/bin/security`.

    A value is stored base64-encoded, so a binary secret (`principal.secret`) survives the text
    interface. A write passes the value on `security -i`'s standard input, never on a command line,
    where any local user could read it from the process table. Reads are held for the life of the
    process: a key is read at start, and a write here replaces what is held."""

    kind = "keychain"

    def __init__(self, service: str = DEFAULT_SERVICE, run: Optional[Callable] = None,
                 tool: Optional[str] = None) -> None:
        self.service = service
        self._run = run or subprocess.run
        self._tool = tool or shutil.which("security") or "/usr/bin/security"
        self._held: dict = {}
        self._lock = threading.Lock()

    def get(self, name: str) -> Optional[bytes]:
        with self._lock:
            if name in self._held:
                return self._held[name]
        p = self._run([self._tool, "find-generic-password", "-s", self.service, "-a", name, "-w"],
                      capture_output=True, text=True)
        if p.returncode == _NOT_FOUND:
            value = None
        elif p.returncode != 0:
            raise KeyProviderError("the Keychain refused to read %s/%s (security exited %d): %s"
                                   % (self.service, name, p.returncode, (p.stderr or "").strip()))
        else:
            try:
                value = base64.b64decode(p.stdout.strip(), validate=True)
            except ValueError:
                raise KeyProviderError(
                    "the Keychain item %s/%s is not one this provider wrote (not base64). Put it "
                    "there with python -m mantle.scripts.keys_to_keychain." % (self.service, name))
        with self._lock:
            self._held[name] = value
        return value

    def put(self, name: str, data: bytes) -> None:
        value = base64.b64encode(bytes(data)).decode("ascii")
        line = "add-generic-password -U -s %s -a %s -w %s\n" % (
            shlex.quote(self.service), shlex.quote(name), value)
        p = self._run([self._tool, "-i"], input=line, capture_output=True, text=True)
        if p.returncode != 0:
            raise KeyProviderError("the Keychain refused to store %s/%s (security exited %d): %s"
                                   % (self.service, name, p.returncode, (p.stderr or "").strip()))
        with self._lock:
            self._held[name] = bytes(data)

    def forget(self) -> None:
        """Drop what this process holds, so the next read asks the Keychain again."""
        with self._lock:
            self._held.clear()


class StoredKey:
    """A key in a provider, read as a `Path` to its file would be."""

    def __init__(self, store, name: str) -> None:
        self.store = store
        self.name = name

    def exists(self) -> bool:
        return self.store.get(self.name) is not None

    is_file = exists

    def read_bytes(self) -> bytes:
        value = self.store.get(self.name)
        if value is None:
            raise FileNotFoundError("no %s in the %s (service %s)"
                                    % (self.name, self.store.kind, self.store.service))
        return value

    def read_text(self, encoding: str = "utf-8", errors: str = "strict") -> str:
        return self.read_bytes().decode(encoding, errors)

    def __str__(self) -> str:
        return "%s:%s/%s" % (self.store.kind, self.store.service, self.name)

    __repr__ = __str__


_STORES: dict = {}
_STORES_LOCK = threading.Lock()


def provider_name(env: Optional[Mapping] = None) -> str:
    env = os.environ if env is None else env
    name = str(env.get(PROVIDER_ENV) or "file").strip().lower()
    if name not in PROVIDERS:
        raise KeyProviderError("%s=%s names no key provider; use one of: %s"
                               % (PROVIDER_ENV, name, ", ".join(PROVIDERS)))
    return name


def store(env: Optional[Mapping] = None):
    """The configured secret store, or None for files in `KEYS_DIR`."""
    env = os.environ if env is None else env
    if provider_name(env) == "file":
        return None
    service = str(env.get(SERVICE_ENV) or DEFAULT_SERVICE).strip()
    with _STORES_LOCK:
        got = _STORES.get(service)
        if got is None:
            got = _STORES[service] = Keychain(service)
        return got


def use(store_or_none, env: Optional[Mapping] = None) -> None:
    """Install a store for the configured service: a test's, or one built with its own runner."""
    env = os.environ if env is None else env
    service = str(env.get(SERVICE_ENV) or DEFAULT_SERVICE).strip()
    with _STORES_LOCK:
        if store_or_none is None:
            _STORES.pop(service, None)
        else:
            _STORES[service] = store_or_none


def key_ref(keys_dir, name: str, env: Optional[Mapping] = None):
    """The key `name` of the keyset in `keys_dir`: its file, or, for a secret under a provider
    other than `file`, its entry there."""
    s = store(env) if is_secret(name) else None
    return Path(keys_dir) / name if s is None else StoredKey(s, name)


def write_key(keys_dir, name: str, data: bytes, *, exclusive: bool = False,
              env: Optional[Mapping] = None) -> None:
    """Store a secret the node mints, where the provider keeps secrets."""
    s = store(env) if is_secret(name) else None
    if s is None:
        from mantle.key_files import private_dir, write_secret

        private_dir(keys_dir)
        write_secret(Path(keys_dir) / name, data, exclusive=exclusive)
        return
    if exclusive and s.get(name) is not None:
        raise FileExistsError(str(StoredKey(s, name)))
    s.put(name, data)


def check_usable(env: Optional[Mapping] = None) -> Optional[str]:
    """At start: the provider in use, described for the log, or `KeyProviderError` when it cannot
    serve on this machine."""
    s = store(env)
    if s is None:
        return None
    tool = getattr(s, "_tool", None)
    if tool is not None and not (os.path.isfile(tool) and os.access(tool, os.X_OK)):
        raise KeyProviderError(
            "%s=keychain needs the macOS Keychain (%s is not here). Unset it to keep keys in "
            "KEYS_DIR." % (PROVIDER_ENV, tool))
    return "keys from the %s, service %s" % (s.kind, s.service)
