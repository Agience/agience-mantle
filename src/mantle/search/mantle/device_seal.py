"""The owner's opened keys, sealed to the device, so the owner reads their content offline.

Under threshold custody (`threshold_custody`) a key opens only when Origin releases its share, so a
local shard cut off from Origin can open nothing, its owner's own content included. The device seal
closes that gap for the owner alone (agience-pharos design/local-first-shard.md, "Keys offline").

The owner arms it while signed in, with a passphrase: `arm(owner, passphrase)`. From then on, each
key the owner's own credential opens (`threshold_custody.is_persons_own_credential`) is also written
here, sealed under a key derived from two things: the passphrase (scrypt), and this device's secret
(`device-seal.key`, minted once in the node's keys, owner-only). A copy of the sealed files without
that secret, or that secret without the passphrase, opens nothing. A cache of opened keys is the
keys, so it is held to the same rules: files 0600 in a 0700 directory under the node's keys.

After a restart, nothing is open. The owner unseals with the same passphrase (`unseal`), which
loads their sealed keys into this process. While Origin cannot be reached, a key the unsealed owner
asks for, on their own credential, is served from here, and only after it matches the key-check
value stored with its share on this node. Nobody else is served: another person, a grant key,
background work and a delegation are refused as they are when Origin is down, and a wrong
passphrase unseals nothing. An answer from Origin always wins: a refusal is never overridden from
here, and whenever Origin answers, the key comes from the shares as before.

The passphrase is the owner's unsealing factor here; a passkey's PRF output can stand in for it,
as the same bytes, once the client sends one.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import threading
from pathlib import Path
from typing import Dict, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from cryptography.hazmat.primitives import hashes

logger = logging.getLogger(__name__)

#: The device's own secret, in the node's keys.
DEVICE_KEY = "device-seal.key"
#: The directory of sealed keys, in the node's keys.
SEALED_DIR = "device-seal"
#: scrypt's cost: about 0.1 s and 16 MiB a derivation, once per arm and unseal.
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2 ** 14, 8, 1
_CHECK = b"agience device seal v1"


class SealRefused(Exception):
    """The passphrase does not open this owner's seal, or the owner has none."""


def _name(owner: str) -> str:
    return hashlib.sha256(owner.encode()).hexdigest()[:32]


class DeviceSeal:
    """The sealed keys of each owner who armed this device, and the ones unsealed in this
    process."""

    def __init__(self, keys_dir) -> None:
        self._dir = Path(keys_dir)
        self._lock = threading.Lock()
        self._armed: Dict[str, bytes] = {}            # owner -> sealing key
        self._open: Dict[str, Dict[str, bytes]] = {}  # owner -> principal -> key

    # -- the files ----------------------------------------------------------------------------

    def _device_secret(self) -> bytes:
        from mantle.key_provider import key_ref, write_key

        ref = key_ref(self._dir, DEVICE_KEY)
        try:
            data = ref.read_bytes()
        except FileNotFoundError:
            data = None
        if not data:
            try:
                write_key(self._dir, DEVICE_KEY, os.urandom(32), exclusive=True)
            except FileExistsError:
                pass                                  # another process minted it first
            data = key_ref(self._dir, DEVICE_KEY).read_bytes()
        if len(data) != 32:
            raise SealRefused(f"{DEVICE_KEY} is {len(data)} bytes, not 32")
        return data

    def _owner_dir(self, owner: str) -> Path:
        from mantle.key_files import private_dir

        d = self._dir / SEALED_DIR / _name(owner)
        private_dir(self._dir / SEALED_DIR)
        private_dir(d)
        return d

    def _write(self, path: Path, data: bytes) -> None:
        from mantle.key_files import write_secret

        tmp = path.with_suffix(".tmp")
        write_secret(tmp, data)
        os.replace(tmp, path)

    def _sealing_key(self, owner: str, passphrase: str, salt: bytes) -> bytes:
        stretched = Scrypt(salt=salt, length=32, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P).derive(
            passphrase.encode())
        return HKDF(algorithm=hashes.SHA256(), length=32, salt=self._device_secret(),
                    info=b"device-seal:" + owner.encode()).derive(stretched)

    @staticmethod
    def _seal(key: bytes, data: bytes, aad: bytes) -> bytes:
        nonce = os.urandom(12)
        return nonce + AESGCM(key).encrypt(nonce, data, aad)

    @staticmethod
    def _open_sealed(key: bytes, blob: bytes, aad: bytes) -> bytes:
        return AESGCM(key).decrypt(blob[:12], blob[12:], aad)

    def _alone_key(self, aad: bytes) -> bytes:
        return HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
                    info=b"device-seal alone:" + aad).derive(self._device_secret())

    def seal_alone(self, data: bytes, aad: bytes) -> bytes:
        """`data` sealed under this device's own secret alone, with no passphrase: the node opens
        it unattended, and only here (a job's key, `principal_custody`)."""
        return self._seal(self._alone_key(aad), data, aad)

    def open_alone(self, blob: bytes, aad: bytes) -> bytes:
        """What `seal_alone` sealed, opened on this device."""
        return self._open_sealed(self._alone_key(aad), blob, aad)

    # -- arming and unsealing -----------------------------------------------------------------

    def arm(self, owner: str, passphrase: str) -> None:
        """Seal `owner`'s keys to this device from now on, under `passphrase`. An owner who armed
        before must give the same passphrase; a new one starts with nothing sealed."""
        if not passphrase:
            raise SealRefused("a passphrase is needed to seal keys to this device")
        d = self._owner_dir(owner)
        head = d / "seal.json"
        if head.exists():
            key = self._check(owner, passphrase, json.loads(head.read_text()))
        else:
            salt = os.urandom(16)
            key = self._sealing_key(owner, passphrase, salt)
            self._write(head, json.dumps({
                "salt": base64.b64encode(salt).decode(),
                "check": base64.b64encode(self._seal(key, _CHECK, owner.encode())).decode(),
            }).encode())
        with self._lock:
            self._armed[owner] = key
            self._open.setdefault(owner, {})

    def _check(self, owner: str, passphrase: str, head: dict) -> bytes:
        key = self._sealing_key(owner, passphrase, base64.b64decode(head["salt"]))
        try:
            ok = self._open_sealed(key, base64.b64decode(head["check"]), owner.encode()) == _CHECK
        except Exception:  # noqa: BLE001 — a wrong passphrase fails authentication
            ok = False
        if not ok:
            raise SealRefused("the passphrase does not open the keys sealed to this device")
        return key

    def unseal(self, owner: str, passphrase: str) -> int:
        """Open `owner`'s sealed keys into this process with `passphrase`, and keep sealing new
        ones; the number opened."""
        head = self._dir / SEALED_DIR / _name(owner) / "seal.json"
        if not head.exists():
            raise SealRefused("no keys are sealed to this device for this person")
        key = self._check(owner, passphrase, json.loads(head.read_text()))
        opened: Dict[str, bytes] = {}
        for f in head.parent.glob("*.key"):
            try:
                rec = json.loads(f.read_text())
                pid = rec["principal"]
                opened[pid] = self._open_sealed(key, base64.b64decode(rec["sealed"]),
                                                (owner + "\0" + pid).encode())
            except Exception:  # noqa: BLE001 — one unreadable file does not close the rest
                logger.warning("a key sealed to this device could not be opened: %s", f.name)
        with self._lock:
            self._armed[owner] = key
            self._open[owner] = opened
        return len(opened)

    def armed(self, owner: str) -> bool:
        with self._lock:
            return owner in self._armed

    # -- keeping and serving ------------------------------------------------------------------

    def keep(self, owner: str, principal_id: str, master_key: bytes) -> None:
        """Seal `principal_id`'s key, which `owner` just opened, when `owner` armed this device."""
        with self._lock:
            key = self._armed.get(owner)
            if key is None or self._open.get(owner, {}).get(principal_id) == master_key:
                return
            self._open.setdefault(owner, {})[principal_id] = master_key
        try:
            sealed = self._seal(key, master_key, (owner + "\0" + principal_id).encode())
            self._write(self._owner_dir(owner) / f"{_name(principal_id)}.key", json.dumps({
                "principal": principal_id, "sealed": base64.b64encode(sealed).decode()}).encode())
        except Exception:  # noqa: BLE001 — sealing is a convenience; the open itself succeeded
            logger.warning("could not seal a key to this device", exc_info=True)

    def held(self, owner: str, principal_id: str) -> Optional[bytes]:
        """`principal_id`'s key, when `owner` unsealed it in this process."""
        with self._lock:
            return self._open.get(owner, {}).get(principal_id)

    def forget(self, owner: Optional[str] = None) -> None:
        """Close `owner`'s keys in this process (None: everyone's). The sealed files stay."""
        with self._lock:
            for o in [owner] if owner else list(self._armed):
                self._armed.pop(o, None)
                self._open.pop(o, None)


def matches(principal_id: str, key: bytes, kcv: str) -> bool:
    from mantle.search.mantle.threshold_custody import key_check_value

    return bool(kcv) and hmac.compare_digest(key_check_value(principal_id, key), kcv)


_seal: Optional[DeviceSeal] = None
_seal_lock = threading.Lock()


def device_seal() -> DeviceSeal:
    """This node's device seal, over its keys directory."""
    global _seal
    if _seal is None:
        with _seal_lock:
            if _seal is None:
                from mantle.config import keys_dir
                _seal = DeviceSeal(keys_dir())
    return _seal


def set_device_seal(seal: Optional[DeviceSeal]) -> None:
    """Use `seal` (None: the node's own, made again on next use). For tests."""
    global _seal
    _seal = seal
