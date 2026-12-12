"""Home-node enrolment: the owner moves their own keys to their home node, once.

A home node holds its own key custody. It never takes custody rows through sync
(`mesh.sync` refuses every `master-key:` and `custody:` id); the owner enrols it instead:

1. The home node makes a fresh age identity and asks the source node, with the owner's own
   credential, for a bundle sealed to that identity's recipient (`POST /keys/home-enrol`).
2. The source opens, through its oracle and as the owner, the owner's master key and the
   collection key of each collection the owner created, and seals each whole key to the
   recipient. The oracle's own checks decide what opens; nothing here widens them.
3. The home node opens the bundle and writes each key with its own store's `put`: under its own
   KEK, or split under its own custody.

Only a person's own credential exports (`is_persons_own_credential`): never a grant key, an
artifact's token, a persona, a narrowed delegation or background work. Import refuses the whole
bundle when a row on the home node already holds a different key, and skips a row that already
holds the same one, so running it twice changes nothing.
"""
from __future__ import annotations

import base64
import json
from typing import Iterable, Optional

#: The bundle format. An import refuses any other.
BUNDLE_VERSION = 1

_KEY_ROW_PREFIX = "master-key:"


class EnrolRefused(Exception):
    """The enrolment cannot go ahead; the message says why."""


def owned_collection_ids(db, owner: str) -> list:
    """Ids of the collections `owner` created on this node, sorted."""
    from mantle.db.constants import COLLECTION_CONTENT_TYPE
    from mantle.db.typed_fetch import list_by_content_type

    docs = list_by_content_type(db.artifacts, COLLECTION_CONTENT_TYPE)
    return sorted({str(d["id"]) for d in docs
                   if d.get("id") and str(d.get("created_by") or "") == str(owner)})


def _seal_key(key_id: str, key: bytes, recipient: str) -> dict:
    """One bundle entry. The key id travels inside the sealed plaintext, so an entry cannot be
    relabelled to another row without opening it."""
    from mantle.search.mantle.threshold_custody import key_check_value, seal

    plain = json.dumps({"id": key_id, "key": base64.b64encode(key).decode("ascii")}).encode()
    return {"id": _KEY_ROW_PREFIX + key_id, "kcv": key_check_value(key_id, key),
            "sealed": base64.b64encode(seal(plain, recipient)).decode("ascii")}


def export_bundle(owner: str, recipient: str, *, oracle=None,
                  collection_ids: Optional[Iterable[str]] = None, db=None,
                  node: Optional[str] = None) -> dict:
    """The owner's keys, each sealed whole to `recipient`. Runs as the acting principal, who
    must be `owner` on their own credential. With `node`, that home node is also registered
    for the owner's lane (`mesh.home_lane`), sealed to the same recipient, and the bundle names
    this node (`lane`: its mesh id, and its lane recipient when it holds a lane identity), which
    the home node records as its upstream lane."""
    from mantle.search.mantle.custody import MasterKeyMissing
    from mantle.search.mantle.oracle import KeyPurpose, KeyRequest, collection_key_id
    from mantle.search.mantle.threshold_custody import check_recipient, is_persons_own_credential
    from mantle.services.acting_principal import current_acting_principal

    acting = current_acting_principal()
    if acting is None or acting.principal_id != owner:
        raise EnrolRefused("only the owner enrols their home node, acting as themselves")
    if not is_persons_own_credential(acting):
        raise EnrolRefused("a home node is enrolled on the owner's own sign-in only: not a grant "
                           "key, an artifact's token, a persona or a narrowed delegation")
    try:
        recipient = check_recipient(recipient)
    except ValueError as exc:
        raise EnrolRefused(str(exc)) from None
    if oracle is None:
        from mantle.search.mantle.wiring import _build_oracle
        oracle = _build_oracle()
    if oracle is None:
        raise EnrolRefused("the key oracle is unavailable on this node")
    if db is None and (collection_ids is None or node):
        from mantle.db import backend
        db = backend.store_handle()
    if node:
        from mantle.mesh.home_lane import LaneRefused, register
        try:
            register(db, owner, node, recipient)
        except LaneRefused as exc:
            raise EnrolRefused(str(exc)) from None
    if collection_ids is None:
        if db is None:
            from mantle.db import backend
            db = backend.store_handle()
        collection_ids = owned_collection_ids(db, owner)

    def request() -> KeyRequest:
        return KeyRequest(requester_id=owner, purpose=KeyPurpose.GRANT,
                          requester_type=acting.principal_type, action="read", may_create=False)

    keys = []
    try:
        keys.append(_seal_key(owner, oracle.get_or_create_master_key(owner, request()),
                              recipient))
    except MasterKeyMissing:
        pass                                  # nothing was ever written under it
    for cid in collection_ids:
        try:
            key = oracle.get_or_create_collection_key(owner, cid, request())
        except MasterKeyMissing:
            continue                          # a collection with no content key yet
        keys.append(_seal_key(collection_key_id(cid), key, recipient))
    out = {"version": BUNDLE_VERSION, "owner": owner, "keys": keys}
    if node:
        from mantle.mesh.identity import MeshIdentityError
        try:
            out["lane"] = upstream_lane()
        except MeshIdentityError as exc:
            raise EnrolRefused("this node has no mesh id for a home lane: %s" % exc) from None
    return out


def upstream_lane() -> dict:
    """This node as a home node's upstream: its mesh id, and its lane recipient when it holds a
    lane identity (`MANTLE_HOME_LANE_IDENTITY`), else none, and then a home node publishes nothing
    up to it."""
    import os

    import pyrage

    from mantle.mesh.home_lane import IDENTITY_ENV, read_identity
    from mantle.mesh.identity import node_id

    path = (os.getenv(IDENTITY_ENV) or "").strip()
    recipient = (str(pyrage.x25519.Identity.from_str(read_identity(path)).to_public())
                 if path else "")
    return {"node": node_id(), "recipient": recipient}


def _open_entry(entry: dict, identity: str) -> tuple:
    from mantle.search.mantle.threshold_custody import key_check_value, open_sealed

    row_id = str(entry.get("id") or "")
    if not row_id.startswith(_KEY_ROW_PREFIX):
        raise EnrolRefused(f"a bundle entry names no key row: {row_id!r}")
    try:
        plain = json.loads(open_sealed(base64.b64decode(entry["sealed"]), identity))
        key = base64.b64decode(plain["key"])
    except Exception as exc:  # noqa: BLE001 — any failure to open is a refusal
        raise EnrolRefused(f"{row_id}: the sealed key does not open: {exc}") from None
    key_id = row_id[len(_KEY_ROW_PREFIX):]
    if plain.get("id") != key_id:
        raise EnrolRefused(f"{row_id}: the sealed key names another row")
    if len(key) != 32 or key_check_value(key_id, key) != entry.get("kcv"):
        raise EnrolRefused(f"{row_id}: the key does not match its check value")
    return key_id, key


def import_bundle(store, bundle: dict, identity: str) -> dict:
    """Write each key of `bundle` with `store.put`. Every entry is opened and checked against the
    rows already here before any is written: a row holding a different key refuses the whole
    bundle, and a row holding the same key is left as it is."""
    if not isinstance(bundle, dict) or bundle.get("version") != BUNDLE_VERSION:
        raise EnrolRefused("not a home-enrolment bundle this node reads")
    opened = [_open_entry(e, identity) for e in bundle.get("keys") or ()]
    to_write = []
    for key_id, key in opened:
        existing = store.get(key_id)
        if existing is None:
            to_write.append((key_id, key))
        elif existing != key:
            raise EnrolRefused(f"master-key:{key_id} already holds a different key on this node")
    for key_id, key in to_write:
        store.put(key_id, key)
    return {"written": len(to_write), "unchanged": len(opened) - len(to_write)}
