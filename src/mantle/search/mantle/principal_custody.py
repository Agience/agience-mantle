"""Key custody: a principal's master key opens only where the principal is (architecture §61).

The store keeps each master key wrapped under secrets the principal holds, and nothing on the node
opens it. A secret is a passkey's PRF output, or a passphrase joined with a device's own secret
(`device_seal`): 32 or more bytes the client derives and the server never keeps. Each secret makes
one wrap: the first device, a second device, a printed recovery secret. Any one of them opens the
key, and the server cannot open it with none.

A key is opened for a holder: a sign-in (the Origin session its tokens name) or an agent's
delegation (its own token). `open_for` unwraps it with the holder's secret and keeps it in this
process for the holder's life (`expires`), and `close` drops it. A person's open sign-in also opens
their key for a delegation they issued (`open_from`), for no longer than the sign-in's own open,
and closing the sign-in closes it. A request is served the key only while the holder it comes from
is open and it acts for the key's principal (`get`); otherwise `get` refuses with `KeyClosed`, which is
not the absence of a key: a principal with a wrap is never minted over. The oracle keeps no copy
of a key from this store (`per_caller`), so its cache serves no one else either. A key is minted only while a holder is open, and is
wrapped under the secret of each holder open then (`put`). An open holder adds a wrap under another
of the principal's secrets (`add_wrap`); recovery is that, and never the node's or an operator's.

Nothing here is written in clear: a wrap is AES-256-GCM under a key HKDF derives from the secret
and the wrap's own salt, with the principal's id as associated data, so a wrap moved to another
principal opens nothing.

A principal's master key derives their custody key pair (`sealed_box`); its public half is kept
beside their wraps. A collection's key is wrapped to each principal it reaches, sealed to that
principal's public key, so it is written for a reader whose key is closed and opened only through
a principal whose key is open (`wrap_to`, `get`). A key still under the node's custody is served
from the node's store until it is wrapped to principals.

A collection key has versions. A grant that ends removes the wraps of whom it reached on every
version, and the next open starts a new version wrapped only to those it still reaches (`renew`):
writes from then on are under it, and what was stored keeps the version it was written under. The
first version is `ck:<collection>`, a later one `ck:<collection>#<version>`; `version` says which
is the newest.

A grant's name and notes are sealed to the custody public keys of the principals on it, the
grantor and the grantee (`seal_to`), and open only for a request whose own key is open
(`open_sealed`); the node walks the grant's reach without reading why it was given.

An agent's Key (an artifact token, `artifact_tokens`) is a principal of its own here,
`token:<root id>`: its secret derives its custody key, so it opens only while the token is
presented, and the collection keys of its reach are wrapped to it (`open_token`). Its doc records
the person, the agent and the reach it acts within, which bound the wraps it keeps.

A job a person approves (a timer, a run) is a principal of its own too, `job:<job grant id>`. Its
key is made on this node at approval and sealed under the device's own secret (`device_seal`), so
the node opens it for each firing with no one present, and nowhere else. The person, their key
open, wraps to it the newest version of each collection key in the job grant's reach
(`approve_job`). A request made under a job delegation (its `job_grant` claim) opens keys through
that job's key alone, never the person's, and only while the job grant is live (`job_grant`); a
job grant that ends takes the job's key with it, and the next open drops its wraps.
"""
from __future__ import annotations

import base64
import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from mantle.search.mantle.custody import MasterKeyUnavailable
from mantle.services import sealed_box
from prism.trust.ledger import COLLECTION_KEY_PREFIX

CONTENT_TYPE = "application/vnd.agience.principal-wrapped-key+json"
#: A collection key wrapped to the principals it reaches: `to` maps each to a sealed box.
COLLECTION_CONTENT_TYPE = "application/vnd.agience.principal-wrapped-collection-key+json"
#: The least a secret may be: a passkey PRF output is 32 bytes.
MIN_SECRET = 32
_INFO = b"agience principal custody v1"
_KEY_BYTES = 32
_PAIR_SALT = b"agience principal custody key"
_PAIR_INFO = b"principal custody key v1"
_BOX_LABEL = b"agience collection key wrap v1"
_FIELDS_LABEL = b"agience sealed fields v1"
#: A Key's custody principal: `token:<root id>`.
TOKEN_PREFIX = "token:"
_TOKEN_INFO = b"agience artifact token custody v1"
#: How long a presented token keeps its Key open: the life of the delegation Origin's exchange
#: signs for it, with room for the calls that follow.
TOKEN_OPEN_S = 600
#: A job's custody principal: `job:<job grant id>`.
JOB_PREFIX = "job:"
#: A job grant as the authority ledger records it (`authority_ledger`), kept as `job-grant:<id>`.
JOB_GRANT_CONTENT_TYPE = "application/vnd.agience.job-grant+json"
JOB_GRANT_ID = "job-grant:"


class KeyClosed(MasterKeyUnavailable):
    """The principal's key exists, wrapped under their secrets, and no holder of theirs is open."""


class SecretRefused(PermissionError):
    """The secret opens none of the principal's wraps."""


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def _unb64(s: str) -> bytes:
    return base64.b64decode(s.encode("ascii"))


def _wrapping_key(secret: bytes, salt: bytes) -> bytes:
    if len(secret) < MIN_SECRET:
        raise SecretRefused("a secret is at least %d bytes" % MIN_SECRET)
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=_INFO).derive(secret)


def wrap(principal_id: str, master_key: bytes, secret: bytes) -> dict:
    """One wrap of `master_key` under `secret`, bound to `principal_id`."""
    salt, nonce = os.urandom(16), os.urandom(12)
    sealed = AESGCM(_wrapping_key(secret, salt)).encrypt(nonce, master_key, principal_id.encode())
    return {"salt": _b64(salt), "nonce": _b64(nonce), "sealed": _b64(sealed)}


def unwrap(principal_id: str, w: dict, secret: bytes) -> Optional[bytes]:
    """The key `w` wraps, or None when `secret` is not the one it was wrapped under."""
    try:
        key = AESGCM(_wrapping_key(secret, _unb64(w["salt"]))).decrypt(
            _unb64(w["nonce"]), _unb64(w["sealed"]), principal_id.encode())
    except SecretRefused:
        raise
    except Exception:
        return None
    return key if len(key) == _KEY_BYTES else None


def custody_public_key(master_key: bytes) -> bytes:
    """The public half of the custody key pair `master_key` derives."""
    return sealed_box.public_key(master_key, salt=_PAIR_SALT, info=_PAIR_INFO)


def _box_aad(key_id: str, principal_id: str) -> bytes:
    return b"|".join(b"%d:%s" % (len(v.encode()), v.encode()) for v in (key_id, principal_id))


def is_collection_key(key_id: str) -> bool:
    return key_id.startswith(COLLECTION_KEY_PREFIX)


def _split(key_id: str):
    """`ck:<collection>#<version>` as its first version's id and its version."""
    base, sep, v = key_id.rpartition("#")
    return (base, int(v)) if sep and v.isdigit() else (key_id, 1)


def _vid(base: str, version: int) -> str:
    return base if version == 1 else "%s#%d" % (base, version)


@dataclass
class _Held:
    key: bytes
    secret: bytes
    expires: float
    #: The holder this one was opened from (`open_from`): it closes with that one.
    opened_by: Optional[str] = None


@dataclass
class _Principal:
    holders: Dict[str, _Held] = field(default_factory=dict)


class PrincipalHeldMasterKeyStore:
    """A `MasterKeyStore` whose keys open only for a live holder of their principal."""

    #: Each key is served to the request whose holder is open, so the oracle caches none.
    per_caller = True

    def __init__(self, db_factory: Callable[[], object], clock: Callable[[], float] = time.time,
                 node: Optional[object] = None) -> None:
        """`node` is the store that held keys under the node's custody before this one (the
        KEK-wrapped lattice store): a key still there moves to its principal's custody the first
        time they open it, and is gone from the node's then."""
        self._db_factory = db_factory
        self._node = node
        self._clock = clock
        #: Guards the open holders and every change to a principal's wraps, each one read and
        #: write, so wraps added at once all stay.
        self._lock = threading.RLock()
        self._open: Dict[str, _Principal] = {}

    @staticmethod
    def _id(principal_id: str) -> str:
        return "master-key:" + principal_id

    def _doc(self, principal_id: str) -> Optional[dict]:
        return self._db_factory().artifacts.get_artifact(self._id(principal_id)) or None

    def _wraps(self, principal_id: str) -> List[dict]:
        doc = self._doc(principal_id)
        if not doc:
            return []
        if doc.get("content_type") != CONTENT_TYPE and not doc.get("wraps"):
            raise MasterKeyUnavailable(
                "the master key for %r is held under the node's custody; it moves to the "
                "principal's own at their next sign-in (`enrol`)" % principal_id)
        return list(doc.get("wraps") or [])

    def _write(self, principal_id: str, wraps: List[dict], master_key: bytes,
               node_copy: Optional[dict] = None) -> None:
        """Write the principal's wraps. `node_copy` is the node's own doc for the key: while it
        holds the node's wrapped token, that is kept beside the wraps, in the node's form, so the
        node still opens the key until an open confirms the principal's secret (`open_for`)."""
        keep = ({k: node_copy[k] for k in ("content_type", "token")}
                if node_copy and node_copy.get("token") else {})
        self._db_factory().artifacts.put_artifact(
            {"id": self._id(principal_id), "content_type": CONTENT_TYPE, "wraps": wraps,
             "public": _b64(custody_public_key(master_key)), **keep})

    def still_with_node(self) -> Dict[str, int]:
        """How many principals' master keys the node still opens: `node`, not yet opened by their
        principal, and `moving`, wrapped to them too but kept with the node until a separate open
        confirms their secret. Counts only; collection keys and agents' Keys are not principals'."""
        from mantle.search.mantle.oracle import LatticeMasterKeyStore
        counts = {"node": 0, "moving": 0}
        for d in self._db_factory().artifacts.list_artifacts(
                content_type=LatticeMasterKeyStore.CONTENT_TYPE):
            pid = str(d.get("id", ""))[len(self._id("")):]
            if d.get("token") and not is_collection_key(pid) and not pid.startswith(TOKEN_PREFIX):
                counts["moving" if d.get("wraps") else "node"] += 1
        return counts

    def public_key(self, principal_id: str) -> Optional[bytes]:
        """The principal's custody public key, or None before their key is in their custody."""
        doc = self._doc(principal_id)
        if not doc or not doc.get("public"):
            return None
        return _unb64(doc["public"])

    def _live(self, principal_id: str) -> Optional[_Held]:
        now = self._clock()
        p = self._open.get(principal_id)
        if p is None:
            return None
        for name in [n for n, h in p.holders.items() if h.expires <= now]:
            p.holders.pop(name)
        return next(iter(p.holders.values()), None)

    def _held(self, principal_id: str) -> Optional[_Held]:
        """The principal's holder this request comes from, while open: the sign-in or delegation
        it was opened for (`ActingPrincipal.holder`), on a request acting for that principal, so
        neither another session of the same person nor another person's delegation is served it.
        A Key's principal is open while its token is presented (`open_token`)."""
        from mantle.services.acting_principal import current_acting_principal
        self._live(principal_id)
        acting = current_acting_principal()
        job = acting is not None and acting.job_grant
        if job:
            key = self._job_key(job) if principal_id == JOB_PREFIX + job else None
            return _Held(key=key, secret=b"", expires=0) if key else None
        name = ("token" if principal_id.startswith(TOKEN_PREFIX) else
                acting and str(acting.principal_id) == principal_id and acting.holder)
        p = self._open.get(principal_id)
        return p.holders.get(name) if p is not None and name else None

    # -- the MasterKeyStore boundary -------------------------------------------------------------

    def get(self, principal_id: str) -> Optional[bytes]:
        if is_collection_key(principal_id):
            return self._collection_key(principal_id)
        with self._lock:
            held = self._held(principal_id)
            if held is not None and held.key:
                return held.key
        if self._wraps(principal_id):
            raise KeyClosed("the master key of %r opens only while they, or an agent on their "
                            "delegation, are here" % principal_id)
        return None

    def put(self, principal_id: str, master_key: bytes) -> None:
        """Mint: wrap the new key under the secret of each holder open for the principal, so every
        device that opened before the key existed opens it. A collection key is wrapped to
        principals instead (`wrap_to`)."""
        if is_collection_key(principal_id):
            raise MasterKeyUnavailable("a collection key is wrapped to principals (wrap_to)")
        with self._lock:
            if self._held(principal_id) is None:
                raise KeyClosed("a key for %r is minted only while they are here" % principal_id)
            if self._wraps(principal_id):
                raise MasterKeyUnavailable("a key for %r exists; refusing to mint over it" % principal_id)
            holders = list(self._open[principal_id].holders.values())
            secrets = dict.fromkeys(h.secret for h in holders)
            self._write(principal_id, [wrap(principal_id, master_key, s) for s in secrets],
                        master_key)
            for h in holders:
                h.key = master_key

    # -- holders ---------------------------------------------------------------------------------

    def open_for(self, principal_id: str, holder: str, secret: bytes, expires: float) -> bool:
        """Open the principal's key for `holder` until `expires`. True when a key exists and opened;
        False for a principal with none yet (its first write mints one, under this secret).
        `SecretRefused` when the secret opens none of their wraps.

        A key the node still holds is enrolled under a secret that opens none of its wraps, and the
        node keeps its copy, so a secret that was derived wrongly and never comes back loses
        nothing. The node's copy goes when a separate open (a holder not open now) opens the key
        with a secret that already wrapped it: the secret has been derived again. All of it holds
        the lock, so a mint or another open cannot fall between what it reads and what it writes."""
        with self._lock:
            self._live(principal_id)
            doc = self._doc(principal_id) or {}
            node_key = (self._node.get(principal_id)
                        if doc.get("token") and self._node is not None else None)
            wraps = self._wraps(principal_id) if not node_key else list(doc.get("wraps") or [])
            key = next((k for k in (unwrap(principal_id, w, secret) for w in wraps) if k), None)
            if key is None and node_key:
                self.enrol(principal_id, node_key, secret)
                key = node_key
            elif wraps and key is None:
                raise SecretRefused("that secret opens none of %r's keys" % principal_id)
            elif key is not None and doc.get("token") and holder not in self._open.get(
                    principal_id, _Principal()).holders:
                self._write(principal_id, wraps, key)           # confirmed: the node's copy goes
            elif key is not None and not doc.get("public"):
                self._write(principal_id, wraps, key, doc)
            # With no key yet the holder is open for a mint, and `get` answers absent until then.
            self._open.setdefault(principal_id, _Principal()).holders[holder] = _Held(
                key=key or b"", secret=secret, expires=expires)
        return key is not None

    def open_from(self, principal_id: str, holder: str, other: str, expires: float) -> None:
        """Open the key `holder` has open for `other` as well (a delegation the principal issued),
        until `expires` or the end of `holder`'s own open, whichever is first; it closes with
        `holder`. Its requests are served the key only while they act for the principal."""
        with self._lock:
            self._live(principal_id)
            held = self._open.get(principal_id, _Principal()).holders.get(holder)
            if held is None or not held.key:
                raise KeyClosed("a key is opened for a delegation only while it is open here")
            self._open[principal_id].holders[other] = _Held(
                key=held.key, secret=b"", expires=min(expires, held.expires), opened_by=holder)

    def close(self, holder: str) -> None:
        """Close `holder`, and every holder opened from it."""
        with self._lock:
            for p in self._open.values():
                for name in [n for n, h in p.holders.items() if holder in (n, h.opened_by)]:
                    p.holders.pop(name)

    def add_wrap(self, principal_id: str, holder: str, secret: bytes) -> None:
        """Wrap the key `holder` has open under another secret of the principal's: a second
        device's, or a recovery secret they keep. Either then opens the key alone; recovery is the
        principal's own, and nothing the node or its operator holds stands in for it."""
        with self._lock:
            self._live(principal_id)
            held = self._open.get(principal_id, _Principal()).holders.get(holder)
            if held is None or not held.key:
                raise KeyClosed("a wrap is added only while the key is open for that holder")
            self._add_wrap(principal_id, held.key, secret)

    def secrets(self, principal_id: str) -> int:
        """How many of the principal's secrets open their key; the node's copy is not one."""
        return len((self._doc(principal_id) or {}).get("wraps") or [])

    def enrol(self, principal_id: str, master_key: bytes, secret: bytes) -> None:
        """Wrap a key the node holds under the principal's secret, beside any wraps it has; the
        node's copy stays until an open confirms a secret (`open_for`)."""
        self._add_wrap(principal_id, master_key, secret)

    def _add_wrap(self, principal_id: str, key: bytes, secret: bytes) -> None:
        """Wrap `key` under `secret` beside the principal's wraps, read and written under the lock;
        a secret that already opens one adds nothing, and the node's copy, if any, is kept."""
        with self._lock:
            doc = self._doc(principal_id) or {}
            wraps = list(doc.get("wraps") or [])
            if not any(unwrap(principal_id, w, secret) for w in wraps):
                self._write(principal_id, wraps + [wrap(principal_id, key, secret)], key, doc)

    # -- an agent's Key ----------------------------------------------------------------------------

    def open_token(self, root_id: str, token: str, *, person: str, actor: str, reach,
                   expires: float) -> str:
        """Open the Key `root_id` while its token is presented: its custody key is derived from the
        token, so nothing at rest opens it. Records the person, agent and reach it acts within.
        Returns its principal id."""
        principal_id = TOKEN_PREFIX + root_id
        key = HKDF(algorithm=hashes.SHA256(), length=_KEY_BYTES, salt=None,
                   info=_TOKEN_INFO).derive(token.encode("utf-8"))
        bounds = {"person": person, "actor": actor or "", "reach": sorted(str(r) for r in reach)}
        doc = self._doc(principal_id) or {}
        public = _b64(custody_public_key(key))
        if doc.get("public") != public or any(doc.get(k) != v for k, v in bounds.items()):
            self._db_factory().artifacts.put_artifact(
                {"id": self._id(principal_id), "content_type": CONTENT_TYPE, "wraps": [],
                 "public": public, **bounds})
        with self._lock:
            self._open.setdefault(principal_id, _Principal()).holders["token"] = _Held(
                key=key, secret=b"", expires=expires)
        return principal_id

    def token_bounds(self, principal_id: str) -> Optional[dict]:
        """The person, agent and reach a Key's principal acts within; None for anyone else."""
        if not principal_id.startswith(TOKEN_PREFIX):
            return None
        doc = self._doc(principal_id) or {}
        return {k: doc.get(k) for k in ("person", "actor", "reach")} if doc.get("person") else None

    def open_tokens_for(self, person: str, actor: Optional[str]) -> List[str]:
        """The Keys open now that act for `person` as `actor`: the work in hand is theirs."""
        if not actor:
            return []
        with self._lock:
            open_ids = [p for p in self._open if p.startswith(TOKEN_PREFIX) and self._live(p)]
        return [p for p in open_ids
                if (b := self.token_bounds(p)) and b["person"] == person and b["actor"] == actor]

    # -- a job -------------------------------------------------------------------------------------

    def job_grant(self, grant_id: str) -> Optional[dict]:
        """The job grant `grant_id` as the ledger records it, while it is active and not past its end;
        else None."""
        from datetime import datetime
        doc = self._db_factory().artifacts.get_artifact(JOB_GRANT_ID + grant_id) or {}
        ends = str(doc.get("expires_at") or "").replace("Z", "+00:00")
        if doc.get("state") != "active" or (ends and datetime.fromisoformat(ends).timestamp()
                                            <= self._clock()):
            return None
        return doc

    def _job_key(self, grant_id: str) -> Optional[bytes]:
        from mantle.search.mantle.device_seal import device_seal
        doc = self._doc(JOB_PREFIX + grant_id) or {}
        if not doc.get("sealed") or self.job_grant(grant_id) is None:
            return None
        return device_seal().open_alone(_unb64(doc["sealed"]), (JOB_PREFIX + grant_id).encode())

    def approve_job(self, grant_id: str, person: str) -> List[str]:
        """Make the job's key here, once, sealed under the device's own secret, and wrap to it the
        newest version of each collection key in its job grant's reach, opened through `person`'s
        open key. Only the person the grant acts for approves it. Returns the collections wrapped."""
        from mantle.search.mantle.device_seal import device_seal
        grant = self.job_grant(grant_id)
        if grant is None or grant.get("person") != person:
            raise PermissionError("no live job grant of yours by that id")
        principal_id = JOB_PREFIX + grant_id
        with self._lock:
            if not (self._doc(principal_id) or {}).get("sealed"):
                key = os.urandom(_KEY_BYTES)
                self._db_factory().artifacts.put_artifact(
                    {"id": self._id(principal_id), "content_type": CONTENT_TYPE, "wraps": [],
                     "public": _b64(custody_public_key(key)),
                     "sealed": _b64(device_seal().seal_alone(key, principal_id.encode()))})
        wrapped = []
        for collection in grant.get("reach") or ():
            base = COLLECTION_KEY_PREFIX + str(collection)
            key_id = _vid(base, self.version(base))
            key = self._collection_key(key_id)
            if key is not None and principal_id in self.wrap_to(key_id, key, (person, principal_id)):
                wrapped.append(str(collection))
        return wrapped

    # -- collection keys ---------------------------------------------------------------------------

    def _open_key(self, principal_id: str) -> Optional[bytes]:
        with self._lock:
            held = self._held(principal_id)
            return held.key if held is not None and held.key else None

    def _collection_key(self, key_id: str) -> Optional[bytes]:
        base, version = _split(key_id)
        doc = self._doc(base)
        if not doc:
            return None
        if doc.get("content_type") != COLLECTION_CONTENT_TYPE:
            return self._node.get(key_id) if self._node is not None else None
        slots, _ = self._slots(doc)
        for principal_id, box in (slots.get(str(version)) or {}).items():
            master = self._open_key(principal_id)
            if master is None:
                continue
            private = sealed_box.private_key(master, salt=_PAIR_SALT, info=_PAIR_INFO)
            return sealed_box.open_box(_unb64(box), private=private, label=_BOX_LABEL,
                                       aad=_box_aad(_vid(base, version), principal_id))
        if str(version) not in slots:
            return None
        raise KeyClosed("the key of %r opens only while a principal it reaches is here" % key_id)

    @staticmethod
    def _slots(doc: dict):
        """A collection key doc's wraps by version, and its newest version."""
        current = int(doc.get("current") or 1)
        return {**(doc.get("older") or {}), str(current): dict(doc.get("to") or {})}, current

    def version(self, key_id: str) -> int:
        """The newest version of a collection key: 1 until a grant that ends starts the next."""
        doc = self._doc(key_id) or {}
        return int(doc.get("current") or 1) if doc.get("content_type") == COLLECTION_CONTENT_TYPE else 1

    def wrap_to(self, key_id: str, key: bytes, principal_ids) -> List[str]:
        """Wrap the version of a collection key `key_id` names to each of
        `principal_ids` with a custody public key, beside the wraps it has. Returns the principals
        that version is now wrapped to. A principal newly wrapped to the newest version is wrapped
        to each older one this request opens too, so they read what was written before. A key
        wrapped to no one would be lost, so a new key with no principal to seal to is refused. A
        key under the node's custody moves to the principals it is wrapped to, and stays with the
        node while there are none."""
        base, version = _split(key_id)
        doc = self._doc(base) or {}
        ours = doc.get("content_type") == COLLECTION_CONTENT_TYPE
        slots, current = self._slots(doc) if ours else ({}, 1)
        had = dict(slots.get(str(version)) or {})
        to = self._seal_key(base, version, key, principal_ids, dict(had))
        if not to and doc:
            return []           # still under the node's custody, until a principal can take it
        if not to:
            raise KeyClosed("no principal %r reaches holds a custody key yet" % key_id)
        if to != had:
            slots[str(version)] = to
            self._write_collection(base, slots, current)
            for older in (v for v in slots if int(v) < version == current):
                try:
                    old = self._collection_key(_vid(base, int(older)))
                except KeyClosed:
                    continue
                self.wrap_to(_vid(base, int(older)), old, [p for p in to if p not in had])
        return sorted(to)

    def _seal_key(self, base: str, version: int, key: bytes, principal_ids,
                  to: Dict[str, str]) -> Dict[str, str]:
        for principal_id in dict.fromkeys(p for p in principal_ids if p):
            public = self.public_key(principal_id) if principal_id not in to else None
            if public is not None:
                to[principal_id] = _b64(sealed_box.seal(
                    key, to=public, aad=_box_aad(_vid(base, version), principal_id),
                    label=_BOX_LABEL))
        return to

    def renew(self, key_id: str, key: bytes, principal_ids) -> int:
        """Start the collection key's next version, `key`, wrapped to each of `principal_ids`:
        writes from then on are under it, and older versions stay for what was written under
        them. Returns the new version."""
        with self._lock:
            doc = self._doc(key_id) or {}
            if doc.get("content_type") != COLLECTION_CONTENT_TYPE:
                raise MasterKeyUnavailable("only a key wrapped to principals has versions")
            slots, current = self._slots(doc)
            to = self._seal_key(key_id, current + 1, key, principal_ids, {})
            if not to:
                raise KeyClosed("no principal %r reaches holds a custody key" % key_id)
            slots[str(current + 1)] = to
            self._write_collection(key_id, slots, current + 1)
            return current + 1

    def wrapped_to(self, key_id: str) -> List[str]:
        """The principals a collection key is wrapped to; none while the node holds it."""
        doc = self._doc(key_id) or {}
        return sorted(doc.get("to") or {}) if doc.get("content_type") == COLLECTION_CONTENT_TYPE else []

    def unwrap_from(self, key_id: str, principal_ids) -> None:
        """Remove the wraps of `principal_ids`, whom the key no longer reaches, on every version.
        Needs no open key; a version's last wrap is kept, so no version is ever lost."""
        doc = self._doc(key_id) or {}
        if doc.get("content_type") != COLLECTION_CONTENT_TYPE:
            return
        had, current = self._slots(doc)
        slots = {v: {p: b for p, b in to.items() if p not in set(principal_ids)} or to
                 for v, to in had.items()}
        if slots != had:
            self._write_collection(key_id, slots, current)

    # -- fields sealed to principals ---------------------------------------------------------------

    def seal_to(self, doc_id: str, plain: dict, principal_ids) -> Optional[Dict[str, str]]:
        """`plain` sealed to each of `principal_ids`, bound to `doc_id`: one box per principal.
        None when any of them has no custody public key, so no party is left unable to read."""
        ids = list(dict.fromkeys(str(p) for p in principal_ids if p))
        publics = {p: self.public_key(p) for p in ids}
        if not publics or None in publics.values():
            return None
        data = json.dumps(plain).encode("utf-8")
        return {p: _b64(sealed_box.seal(data, to=pub, aad=_box_aad(doc_id, p), label=_FIELDS_LABEL))
                for p, pub in publics.items()}

    def open_sealed(self, doc_id: str, boxes: Dict[str, str]) -> Optional[dict]:
        """The fields `seal_to` sealed, opened through the requester's own open key; None when
        no principal it was sealed to is open for this request."""
        for principal_id, box in boxes.items():
            master = self._open_key(principal_id)
            if master is not None:
                private = sealed_box.private_key(master, salt=_PAIR_SALT, info=_PAIR_INFO)
                return json.loads(sealed_box.open_box(_unb64(box), private=private, label=_FIELDS_LABEL,
                                                      aad=_box_aad(doc_id, principal_id)))
        return None

    def _write_collection(self, key_id: str, slots: Dict[str, Dict[str, str]],
                          current: int) -> None:
        """The newest version's wraps are `to`; older ones are under `older`, by version."""
        older = {v: to for v, to in slots.items() if v != str(current)}
        self._db_factory().artifacts.put_artifact(
            {"id": self._id(key_id), "content_type": COLLECTION_CONTENT_TYPE,
             "to": slots[str(current)], **({"current": current, "older": older} if older else {})})


_store: Optional[PrincipalHeldMasterKeyStore] = None


def store() -> Optional[PrincipalHeldMasterKeyStore]:
    """The store `MANTLE_MASTER_KEY_CUSTODY=principal` selects, once the oracle is built; else None."""
    return _store


def set_store(held: Optional[PrincipalHeldMasterKeyStore]) -> None:
    global _store
    _store = held
