"""Where a node's secret keys are kept: files in `KEYS_DIR` (the default), or the OS keychain.

`MANTLE_KEY_PROVIDER` names the provider:

- `file` (the default): each secret is a file in its keys directory, owner-only (`key_files`).
- `keychain`: each secret is kept by the operating system's own secret store, under the service
  `MANTLE_KEYCHAIN_SERVICE` (`agience-mantle` by default) and the account of the file's name
  (`content.key`, `encryption.key`, ...) of its keyset (`entry_name`): a generic password in the macOS login Keychain
  (`Keychain`), a generic credential in the Windows Credential Manager (`WindowsCredentials`), or
  an item in the Secret Service on Linux (`SecretService`, through `secret-tool`). Each holds it
  encrypted under the user's login, and no copy is left on disk. Public files
  (`mantle.public.pem`, `instance.uuid`, `authority.manifest.json`) stay in `KEYS_DIR` whatever
  the provider.

One machine may hold several keysets under one service (a shard each, in its own `KEYS_DIR`), so
an entry is named by its key and by its keyset, the resolved keys directory: `content.key@<id>`,
`id` a digest of the directory's path. A keyset's entries are its own, and a second keyset on the
machine neither reads nor overwrites the first's. An entry stored by its bare name (as every entry
was before keysets were told apart) belongs to the first keyset that reads it, recorded in the
service's `LEGACY_OWNER` entry, and is read by that keyset only.

Every reader asks `key_ref(keys_dir, name)` for a key and reads what it returns as it would read a
`Path`: `exists()`, `is_file()`, `read_bytes()`, `read_text()`. Under `file` it is the `Path`
itself, so a node that sets nothing behaves as before. `python -m mantle.scripts.keys_to_keychain`
moves a keyset's secrets from `KEYS_DIR` into the Keychain; `KEYS.md` says how each key is replaced
under each provider.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Mapping, Optional

from mantle.key_files import is_secret

PROVIDER_ENV = "MANTLE_KEY_PROVIDER"
SERVICE_ENV = "MANTLE_KEYCHAIN_SERVICE"
DEFAULT_SERVICE = "agience-mantle"
PROVIDERS = ("file", "keychain")

#: The entry naming the keys directory whose keyset owns the entries stored by bare name.
LEGACY_OWNER = "bare-entries.keyset"

#: The entry a store writes, reads back and removes to show it can keep a key (`SecretService.usable`).
PROBE = "mantle.probe"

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

    def usable(self) -> Optional[str]:
        """Why this store cannot serve on this machine, or None."""
        if os.path.isfile(self._tool) and os.access(self._tool, os.X_OK):
            return None
        return "%s=keychain needs the macOS Keychain (%s is not here)" % (PROVIDER_ENV, self._tool)


class _Held:
    """What a store has read or written, held for the life of the process."""

    def __init__(self) -> None:
        self._held: dict = {}
        self._lock = threading.Lock()

    def _cached(self, name: str, load: Callable[[], Optional[bytes]]) -> Optional[bytes]:
        with self._lock:
            if name in self._held:
                return self._held[name]
        value = load()
        with self._lock:
            self._held[name] = value
        return value

    def _keep(self, name: str, value: Optional[bytes]) -> None:
        with self._lock:
            self._held[name] = value

    def forget(self) -> None:
        with self._lock:
            self._held.clear()


#: The most bytes the Windows Credential Manager keeps in one credential (CRED_MAX_CREDENTIAL_BLOB_SIZE).
WINDOWS_MAX_BLOB = 5 * 512


class _WinApi:
    """CredReadW, CredWriteW and CredDeleteW from advapi32, for generic credentials kept on this
    machine for this user (CRED_PERSIST_LOCAL_MACHINE: they never roam with a domain profile)."""

    GENERIC, LOCAL_MACHINE, NOT_FOUND = 1, 2, 1168
    #: What a refusal means, by its error code: the cause and the next step, said plainly.
    MEANS = {1312: "no Credential Manager in this logon (ERROR_NO_SUCH_LOGON_SESSION: a remote session signed "
                   "in by key has none); run it in a desktop session"}

    @classmethod
    def refused(cls, what: str, target: str, err: int) -> "KeyProviderError":
        means = cls.MEANS.get(err)
        return KeyProviderError("the Credential Manager refused to %s %s: %s" % (what, target, means) if means
                                else "the Credential Manager refused to %s %s (error %d)" % (what, target, err))

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        class FILETIME(ctypes.Structure):
            _fields_ = [("lo", wintypes.DWORD), ("hi", wintypes.DWORD)]

        class CREDENTIAL(ctypes.Structure):
            _fields_ = [("Flags", wintypes.DWORD), ("Type", wintypes.DWORD),
                        ("TargetName", wintypes.LPWSTR), ("Comment", wintypes.LPWSTR),
                        ("LastWritten", FILETIME), ("CredentialBlobSize", wintypes.DWORD),
                        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
                        ("Persist", wintypes.DWORD), ("AttributeCount", wintypes.DWORD),
                        ("Attributes", ctypes.c_void_p), ("TargetAlias", wintypes.LPWSTR),
                        ("UserName", wintypes.LPWSTR)]

        self._c, self._CREDENTIAL = ctypes, CREDENTIAL
        api = ctypes.WinDLL("advapi32", use_last_error=True)
        self._read, self._write, self._delete = api.CredReadW, api.CredWriteW, api.CredDeleteW
        self._read.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                               ctypes.POINTER(ctypes.POINTER(CREDENTIAL))]
        self._write.argtypes = [ctypes.POINTER(CREDENTIAL), wintypes.DWORD]
        self._delete.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
        self._free = api.CredFree
        for f in (self._read, self._write, self._delete):
            f.restype = wintypes.BOOL

    def read(self, target: str) -> Optional[bytes]:
        c = self._c
        got = c.POINTER(self._CREDENTIAL)()
        if not self._read(target, self.GENERIC, 0, c.byref(got)):
            err = c.get_last_error()
            if err == self.NOT_FOUND:
                return None
            raise self.refused("read", target, err)
        try:
            return c.string_at(got.contents.CredentialBlob, got.contents.CredentialBlobSize)
        finally:
            self._free(got)

    def write(self, target: str, user: str, blob: bytes) -> None:
        c = self._c
        buf = (c.c_ubyte * len(blob)).from_buffer_copy(blob)
        cred = self._CREDENTIAL(Type=self.GENERIC, TargetName=target, CredentialBlobSize=len(blob),
                                CredentialBlob=c.cast(buf, c.POINTER(c.c_ubyte)),
                                Persist=self.LOCAL_MACHINE, UserName=user)
        if not self._write(c.byref(cred), 0):
            raise self.refused("store", target, c.get_last_error())

    def delete(self, target: str) -> None:
        if not self._delete(target, self.GENERIC, 0) and self._c.get_last_error() != self.NOT_FOUND:
            raise self.refused("delete", target, self._c.get_last_error())


class WindowsCredentials(_Held):
    """Secrets as generic credentials in the Windows Credential Manager, each named
    `<service>/<file name>`. The value is kept as its own bytes, encrypted by Windows under the
    user's login; nothing goes on a command line."""

    kind = "Windows Credential Manager"

    def __init__(self, service: str = DEFAULT_SERVICE, api=None) -> None:
        super().__init__()
        self.service = service
        self._api = api

    def _target(self, name: str) -> str:
        return "%s/%s" % (self.service, name)

    def _calls(self):
        if self._api is None:
            self._api = _WinApi()
        return self._api

    def get(self, name: str) -> Optional[bytes]:
        return self._cached(name, lambda: self._calls().read(self._target(name)))

    def put(self, name: str, data: bytes) -> None:
        data = bytes(data)
        if len(data) > WINDOWS_MAX_BLOB:
            raise KeyProviderError("%s is %d bytes; the Credential Manager keeps at most %d"
                                   % (name, len(data), WINDOWS_MAX_BLOB))
        self._calls().write(self._target(name), name, data)
        self._keep(name, data)

    def delete(self, name: str) -> None:
        self._calls().delete(self._target(name))
        self._keep(name, None)

    def usable(self) -> Optional[str]:
        """Why this store cannot serve in this logon, or None once a read of an entry that is not
        there comes back as not there."""
        if sys.platform != "win32" and self._api is None:
            return "%s=keychain uses the Windows Credential Manager only on Windows" % PROVIDER_ENV
        try:
            self._calls().read(self._target(".probe"))
        except KeyProviderError as e:
            return str(e)
        return None


class SecretService(_Held):
    """Secrets as items in the freedesktop Secret Service (GNOME Keyring, KWallet), through
    `secret-tool`, with the attributes `service` and `account` (the file's name). A value is stored
    base64-encoded and passed on `secret-tool store`'s standard input, never on a command line."""

    kind = "Secret Service"

    def __init__(self, service: str = DEFAULT_SERVICE, run: Optional[Callable] = None,
                 tool: Optional[str] = None) -> None:
        super().__init__()
        self.service = service
        self._run = run or subprocess.run
        self._tool = tool or shutil.which("secret-tool") or "secret-tool"
        self._checked: Optional[str] = None     # "" once a round trip passed, else why it failed

    def _attrs(self, name: str) -> list:
        return ["service", self.service, "account", name]

    def get(self, name: str) -> Optional[bytes]:
        def load():
            p = self._run([self._tool, "lookup", *self._attrs(name)], capture_output=True, text=True)
            if p.returncode != 0:
                if (p.stderr or "").strip():
                    raise KeyProviderError("the Secret Service refused to read %s/%s (secret-tool "
                                           "exited %d): %s" % (self.service, name, p.returncode,
                                                               p.stderr.strip()))
                why = self.usable()         # exit 1 with nothing said: no such item, once the
                if why:                     # store has shown it can keep one
                    raise KeyProviderError(why)
                return None
            try:
                return base64.b64decode(p.stdout.strip(), validate=True)
            except ValueError:
                raise KeyProviderError("the Secret Service item %s/%s is not one this provider "
                                       "wrote (not base64)" % (self.service, name))
        return self._cached(name, load)

    def put(self, name: str, data: bytes) -> None:
        value = base64.b64encode(bytes(data)).decode("ascii")
        p = self._run([self._tool, "store", "--label", "%s %s" % (self.service, name),
                       *self._attrs(name)], input=value, capture_output=True, text=True)
        if p.returncode != 0:
            raise KeyProviderError("the Secret Service refused to store %s/%s (secret-tool exited "
                                   "%d): %s" % (self.service, name, p.returncode, (p.stderr or "").strip()))
        self._keep(name, bytes(data))

    def delete(self, name: str) -> None:
        self._run([self._tool, "clear", *self._attrs(name)], capture_output=True, text=True)
        self._keep(name, None)

    def usable(self) -> Optional[str]:
        """Why this store cannot serve, or None once it has stored a probe item and read it back.

        `secret-tool` answers a lookup it cannot make (no D-Bus session, a locked keyring) as it
        answers one that finds nothing, so only a round trip shows that a missing key is missing."""
        with self._lock:
            if self._checked is not None:
                return self._checked or None
        try:
            why = self._round_trip()
        except OSError:
            why = ("%s=keychain needs the Secret Service's secret-tool (libsecret-tools), which is "
                   "not on PATH" % PROVIDER_ENV)
        with self._lock:
            self._checked = why or ""
        return why

    def _round_trip(self) -> Optional[str]:
        token = base64.b64encode(os.urandom(12)).decode("ascii")
        attrs = self._attrs(PROBE)
        p = self._run([self._tool, "store", "--label", "%s probe" % self.service, *attrs],
                      input=token, capture_output=True, text=True)
        if p.returncode != 0:
            return ("%s=keychain cannot store in the Secret Service (secret-tool exited %d: %s); it "
                    "needs an unlocked keyring on a D-Bus session"
                    % (PROVIDER_ENV, p.returncode, (p.stderr or "").strip() or "no reason given"))
        q = self._run([self._tool, "lookup", *attrs], capture_output=True, text=True)
        self._run([self._tool, "clear", *attrs], capture_output=True, text=True)
        if q.returncode != 0 or q.stdout.strip() != token:
            return ("%s=keychain stored an item in the Secret Service and could not read it back "
                    "(a locked keyring?), so no key there can be told apart from a missing one"
                    % PROVIDER_ENV)
        return None


def native(service: str = DEFAULT_SERVICE):
    """This operating system's secret store for `service`."""
    if sys.platform == "darwin":
        return Keychain(service)
    if sys.platform == "win32":
        return WindowsCredentials(service)
    return SecretService(service)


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
            got = _STORES[service] = native(service)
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


def keyset_of(keys_dir) -> str:
    """The keyset in `keys_dir`, as the store records it: the directory's resolved path."""
    return str(Path(keys_dir).expanduser().resolve())


def entry_name(s, keys_dir, name: str) -> str:
    """The entry under which store `s` keeps key `name` of the keyset in `keys_dir`: `name@<id>`,
    or the bare `name` when that entry exists and this keyset owns the bare entries (claimed here,
    by the first keyset that reads one, when none has)."""
    keyset = keyset_of(keys_dir)
    scoped = "%s@%s" % (name, hashlib.sha256(keyset.encode("utf-8")).hexdigest()[:16])
    if s.get(scoped) is not None or s.get(name) is None:
        return scoped
    owner = s.get(LEGACY_OWNER)
    if owner is None:
        s.put(LEGACY_OWNER, keyset.encode("utf-8"))
        return name
    return name if owner.decode("utf-8", "replace") == keyset else scoped


def key_ref(keys_dir, name: str, env: Optional[Mapping] = None):
    """The key `name` of the keyset in `keys_dir`: its file, or, for a secret under a provider
    other than `file`, its entry there (`entry_name`)."""
    s = store(env) if is_secret(name) else None
    return Path(keys_dir) / name if s is None else StoredKey(s, entry_name(s, keys_dir, name))


def write_key(keys_dir, name: str, data: bytes, *, exclusive: bool = False,
              env: Optional[Mapping] = None) -> None:
    """Store a secret the node mints, where the provider keeps secrets.

    `exclusive` stores it only when the keyset has none, and raises `FileExistsError` otherwise,
    so of two processes minting one key at once exactly one stores it and the other reads that
    one: a file is created with O_EXCL, an entry in a store by `mint_key`."""
    s = store(env) if is_secret(name) else None
    if s is None:
        from mantle.key_files import private_dir, write_secret

        private_dir(keys_dir)
        write_secret(Path(keys_dir) / name, data, exclusive=exclusive)
        return
    if exclusive:
        mint_key(s, keys_dir, name, data)
    else:
        s.put(entry_name(s, keys_dir, name), data)


def mint_key(s, keys_dir, name: str, data: bytes) -> None:
    """Store key `name` of the keyset in `keys_dir` in store `s` only when the keyset has none
    there, else raise `FileExistsError`: the check and the write are made under `_minting`, and
    the check asks the store again rather than what this process read before."""
    with _minting(keys_dir, name):
        s.forget()
        entry = entry_name(s, keys_dir, name)
        if s.get(entry) is not None:
            raise FileExistsError(str(StoredKey(s, entry)))
        s.put(entry, data)


@contextlib.contextmanager
def _minting(keys_dir, name: str):
    """Held by one process at a time for key `name` of the keyset in `keys_dir`: an OS lock on the
    empty file `.<name>.mint` there, released when the process ends however it ends."""
    from mantle.key_files import private_dir

    path = private_dir(keys_dir) / (".%s.mint" % name)
    with open(path, "a+b") as fh:
        if sys.platform == "win32":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def check_usable(env: Optional[Mapping] = None) -> Optional[str]:
    """At start: the provider in use, described for the log, or `KeyProviderError` when it cannot
    serve on this machine."""
    s = store(env)
    if s is None:
        return None
    why = s.usable() if hasattr(s, "usable") else None
    if why:
        raise KeyProviderError("%s. Unset %s to keep keys in KEYS_DIR." % (why, PROVIDER_ENV))
    return "keys from the %s, service %s" % (s.kind, s.service)
