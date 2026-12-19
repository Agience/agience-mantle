"""Owner-only key files, and the startup check that refuses a key other users can read.

Every secret under `KEYS_DIR` is written by `write_secret`: created 0600, and set back to 0600
when it already existed, so a file is never readable by the group or the world while it holds a
secret. A directory made for keys is 0700 (`private_dir`). `KEYS.md` names what each key protects.

`check_key_modes` runs before the server loads any key. It first sets to 0600 each secret file that
this process's own user owns and that only that user could have written: no world write, a
group write only where the group is the owner's own private group with no other member, and a keys
directory that neither the group nor the world can write. It logs each file it changed. That is
how a key an earlier release wrote under the shell's umask (0644 or 0664) opens under this one. A
secret file still exposed after that stops the start, naming each file, its mode and the `chmod`
that fixes it.
`MANTLE_KEY_MODES=warn` starts the node anyway and logs the same message as a warning, for an
operator who has to keep a node up while the modes are fixed. Windows has no group or world bits,
so there the check finds nothing.
"""
from __future__ import annotations

import logging
import os
import stat
from pathlib import Path
from typing import Iterable, Mapping, Optional

log = logging.getLogger(__name__)

#: The secret files a keys directory can hold. Public material (`*.public.pem`, `instance.uuid`,
#: `authority.manifest.json`, `keyset.owner`) is meant to be read and is not checked. Neither is
#: `minio.pass`: the platform installer makes it readable on purpose, for the object store's own
#: container, and it opens only the bucket, whose objects `content.key` encrypts.
SECRET_NAMES = (
    "encryption.key",
    "inbound_nonce.secret",
    "mantle.private.pem",
    "content.key",
    "core.key",
    "principal.secret",
    "platform_internal.secret",
    "setup.token",
    "origin.private.pem",
    "licensing_private.pem",
    "push.private.pem",
)
#: Earlier content keys kept for decryption (`content.key.<n>`).
SECRET_PREFIXES = ("content.key.",)

#: `warn` starts a node whose key files others can read, with a warning; anything else refuses.
MODE_ENV = "MANTLE_KEY_MODES"

_OWNER_ONLY = 0o600
_PRIVATE_DIR = 0o700
_OTHERS = 0o077


class KeyFilesExposed(RuntimeError):
    """A secret key file that other users can read or write."""


def is_secret(name: str) -> bool:
    return name in SECRET_NAMES or name.startswith(SECRET_PREFIXES)


def write_secret(path, data: bytes, *, exclusive: bool = False) -> None:
    """Write `data` to `path`, owner-only (0600) from the moment the file exists.

    `exclusive` creates the file or raises `FileExistsError`, so two writers cannot both mint a
    key. Otherwise an existing file is truncated and set back to 0600 before the secret goes in.
    """
    flags = os.O_WRONLY | os.O_CREAT | (os.O_EXCL if exclusive else os.O_TRUNC)
    flags |= getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, _OWNER_ONLY)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, _OWNER_ONLY)
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
    finally:
        os.close(fd)


def private_dir(path) -> Path:
    """`path` as a directory that only its owner can enter: each missing directory up to it is
    made 0700, and `path` itself is set to 0700. A directory this process does not own keeps its
    mode, and the startup check names it."""
    p = Path(path)
    missing = []
    q = p
    while not q.exists():
        missing.append(q)
        if q.parent == q:
            break
        q = q.parent
    for d in reversed(missing):
        d.mkdir(mode=_PRIVATE_DIR, exist_ok=True)
    if os.name != "nt":
        try:
            os.chmod(p, _PRIVATE_DIR)
        except OSError:
            pass
    return p


def exposed(keys_dir) -> list:
    """`[(name, mode)]` for each secret file in `keys_dir` that the group or the world can read
    or write. Empty on Windows, and for a directory that is not there."""
    if os.name == "nt":
        return []
    kd = Path(keys_dir)
    if not kd.is_dir():
        return []
    found = []
    for p in sorted(kd.iterdir()):
        if is_secret(p.name) and p.is_file():
            mode = stat.S_IMODE(p.stat().st_mode)
            if mode & _OTHERS:
                found.append((p.name, mode))
    return found


def _private_group(gid: int, uid: int) -> bool:
    """Whether group `gid` is user `uid`'s own: named as the user, and with no listed member but
    the user. False where it cannot be read."""
    try:
        import grp
        import pwd
        user, group = pwd.getpwuid(uid), grp.getgrgid(gid)
    except (ImportError, KeyError):
        return False
    return group.gr_name == user.pw_name and set(group.gr_mem) <= {user.pw_name}


def tighten(keys_dir) -> list:
    """Each secret file in `keys_dir` set to 0600 where only its owner, this process's user, could
    have written it (see the module docstring); `[(name, old mode)]` for each one changed, logged."""
    if os.name == "nt":
        return []
    kd = Path(keys_dir)
    if not kd.is_dir():
        return []
    st_dir = kd.stat()
    if stat.S_IMODE(st_dir.st_mode) & 0o022 or st_dir.st_uid != os.geteuid():
        return []
    changed = []
    for name, mode in exposed(kd):
        p = kd / name
        st = p.stat()
        if st.st_uid != os.geteuid() or mode & 0o002:
            continue
        if mode & 0o020 and not _private_group(st.st_gid, st.st_uid):
            continue
        os.chmod(p, _OWNER_ONLY)
        log.warning("key file %s was %04o; set to 0600, since only its owner could have written it",
                    p, mode)
        changed.append((name, mode))
    return changed


def check_key_modes(keys_dirs: Iterable, env: Optional[Mapping] = None) -> list:
    """Refuse, by `KeyFilesExposed`, a secret file in any of `keys_dirs` that others can read or
    write; with `MANTLE_KEY_MODES=warn`, log it and go on. A keys directory others can enter is
    logged as a warning. Returns the messages logged."""
    env = os.environ if env is None else env
    said = []
    seen = set()
    for kd in keys_dirs:
        if not kd:
            continue
        kd = Path(kd)
        key = str(kd.resolve()) if kd.exists() else str(kd)
        if key in seen:
            continue
        seen.add(key)
        tighten(kd)
        bad = exposed(kd)
        if bad:
            msg = ("key files in %s can be read by other users: %s. Whoever can read them can open "
                   "what they protect (KEYS.md). Fix: chmod 600 %s"
                   % (kd, ", ".join("%s (%04o)" % (n, m) for n, m in bad),
                      " ".join(str(kd / n) for n, _ in bad)))
            if str(env.get(MODE_ENV, "")).strip().lower() == "warn":
                log.warning("%s. Starting anyway, because %s=warn.", msg, MODE_ENV)
                said.append(msg)
            else:
                raise KeyFilesExposed(
                    "%s. Set %s=warn to start anyway while the modes are fixed." % (msg, MODE_ENV))
        if os.name != "nt" and kd.is_dir() and stat.S_IMODE(kd.stat().st_mode) & _OTHERS:
            msg = ("keys directory %s is %04o: other users can list it. Fix: chmod 700 %s"
                   % (kd, stat.S_IMODE(kd.stat().st_mode), kd))
            log.warning(msg)
            said.append(msg)
    return said
