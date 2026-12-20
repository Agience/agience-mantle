"""Home-node enrolment: the owner moves their own keys to their home node, once.

A home node holds its own key custody. It never takes custody rows through sync
(`mesh.sync` refuses every `master-key:` and `custody:` id); the owner enrols it instead:

1. The home node makes a fresh age identity and asks the source node, with the owner's own
   credential, for a bundle sealed to that identity's recipient (`POST /keys/home-enrol`).
2. The source opens, through its oracle and as the owner, the owner's master key and the
   collection key of each collection the owner created or reaches (a collection shared with them
   included, as the home lane carries it), and seals each whole key to the recipient. The
   oracle's own checks decide what opens; nothing here widens them, and a key it refuses is left
   out. A revoke re-keys nothing (Pharos, peering: a revoke ends the lane, not what was already
   held).
3. The home node opens the bundle and writes each key with its own store's `put`: under its own
   KEK, or split under its own custody.

Only a person's own credential exports (`is_persons_own_credential`), or that sign-in narrowed to
`HOME_SCOPE` (mantle-login's): never a grant key, an artifact's token, a persona, another narrowed
delegation or background work. Import refuses the whole
bundle when a row on the home node already holds a different key, and skips a row that already
holds the same one, so running it twice changes nothing. The one row it replaces is the owner's
master key the home node minted itself before it was enrolled: what the node wrote under that key
is first moved onto its collections' keys (`rekey_own_writes`), and the import is refused when any
row would be left under it.
"""
from __future__ import annotations

import base64
import json
from typing import Iterable, Optional

#: The bundle format. An import refuses any other.
BUNDLE_VERSION = 1

#: The scope Origin narrows a native client's sign-in to for the owner's home node (mantle-login's).
HOME_SCOPE = "mantle:home"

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


def enrolled_collection_ids(db, owner: str) -> list:
    """Ids of the collections whose keys a home node takes, sorted: each `owner` created, and each
    `owner` reaches on this node (`access.reachable_collections`), so the rows of a collection shared
    with them that the home lane brings open there."""
    from mantle.db import access

    reached = access.reachable_collections(db, owner)
    return sorted(set(owned_collection_ids(db, owner)) | {str(c) for c in reached or ()})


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
    the home node records as its upstream lane, and what the home node trusts from this node
    (`trust`, `mesh.upstream_trust`)."""
    from mantle.search.mantle.custody import MasterKeyMissing
    from mantle.search.mantle.oracle import GrantDenied, KeyPurpose, KeyRequest, collection_key_id
    from mantle.search.mantle.threshold_custody import check_recipient, is_persons_own_credential
    from mantle.services.acting_principal import current_acting_principal

    acting = current_acting_principal()
    if acting is None or acting.principal_id != owner:
        raise EnrolRefused("only the owner enrols their home node, acting as themselves")
    if not is_persons_own_credential(acting, scope=HOME_SCOPE):
        raise EnrolRefused("a home node is enrolled on the owner's own sign-in only (or that "
                           f"sign-in narrowed to {HOME_SCOPE}): not a grant key, an artifact's "
                           "token, a persona or another narrowed delegation")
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
        collection_ids = enrolled_collection_ids(db, owner)

    def request(may_create: bool = False) -> KeyRequest:
        return KeyRequest(requester_id=owner, purpose=KeyPurpose.GRANT,
                          requester_type=acting.principal_type, action="read",
                          may_create=may_create)

    # The owner's master key is minted here when this node holds none yet, so the home node takes
    # this one and never mints its own: the owner holds one master key on every node (B-9249).
    keys = [_seal_key(owner, oracle.get_or_create_master_key(owner, request(may_create=True)),
                      recipient)]
    for cid in collection_ids:
        try:
            key = oracle.get_or_create_collection_key(owner, cid, request())
        except MasterKeyMissing:
            continue                          # a collection with no content key yet
        except GrantDenied:
            continue                          # the oracle's check decides; a refused key stays here
        keys.append(_seal_key(collection_key_id(cid), key, recipient))
    out = {"version": BUNDLE_VERSION, "owner": owner, "keys": keys}
    if node:
        from mantle.mesh.identity import MeshIdentityError
        try:
            out["lane"] = upstream_lane()
        except MeshIdentityError as exc:
            raise EnrolRefused("this node has no mesh id for a home lane: %s" % exc) from None
        # The types this node knows, by the server that published each: a home node with no
        # Crystal beside it knows them only from here (the Key type its device credential is).
        from mantle.services import type_offers
        out["types"] = type_offers.published(db)
        # This node's sign-in for the owner, and its grant key (`mesh.upstream_trust`).
        from mantle.mesh import upstream_trust
        out["trust"] = upstream_trust.offered(owner)
    return out


def import_types(db, bundle: dict) -> int:
    """Store the type definitions a bundle carries, each server's as that server published them
    (`type_offers.publish`), and load them. Answers how many were stored or already here."""
    from mantle.services import type_offers
    from mantle.services.system_identity import system_acting_context

    types = bundle.get("types") or {}
    if not isinstance(types, dict):
        return 0
    n = 0
    with system_acting_context(scope="platform.types"):
        for server, definitions in sorted(types.items()):
            if isinstance(definitions, list) and definitions:
                got = type_offers.publish(db, str(server), definitions)
                n += int(got.get("stored", 0)) + int(got.get("unchanged", 0))
        if n:
            type_offers.load_definitions(db)
    return n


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


def import_bundle(store, bundle: dict, identity: str, *, rekey=None) -> dict:
    """Write each key of `bundle` with `store.put`. Every entry is opened and checked against the
    rows already here before any is written: a row holding a different key refuses the whole
    bundle, and a row holding the same key is left as it is.

    The owner's own master key is the exception when `rekey` is given: a node that minted one
    before it was enrolled takes the bundle's in its place once `rekey(owner)`, which moves what
    was written here under the node's key onto collection keys, answers that no row is left
    under it. A row left there refuses the bundle, so nothing written here becomes unreadable."""
    if not isinstance(bundle, dict) or bundle.get("version") != BUNDLE_VERSION:
        raise EnrolRefused("not a home-enrolment bundle this node reads")
    owner = str(bundle.get("owner") or "")
    opened = [_open_entry(e, identity) for e in bundle.get("keys") or ()]
    to_write, replaced = [], 0
    for key_id, key in opened:
        existing = store.get(key_id)
        if existing is None:
            to_write.append((key_id, key))
        elif existing != key:
            if not (owner and key_id == owner and rekey is not None):
                raise EnrolRefused(f"master-key:{key_id} already holds a different key on "
                                   f"this node")
            to_write.append((key_id, key))
            replaced += 1
    if replaced:
        left = rekey(owner)
        if left:
            raise EnrolRefused(f"master-key:{owner} already holds this node's own key, and "
                               f"{left} row(s) written here under it have no collection key to "
                               f"move to; replacing it would leave them unreadable")
    for key_id, key in to_write:
        store.put(key_id, key)
    return {"written": len(to_write) - replaced, "unchanged": len(opened) - len(to_write),
            "replaced": replaced}


def rekey_own_writes(db_factory, *, cas=None):
    """`import_bundle`'s `rekey` on a home node: as the owner, move every row this node wrote
    under its own master key for them onto its collection's key (`owner_rekey.rekey_owner`, batch
    by batch until a batch moves nothing), and answer how many rows are still under it."""
    def run(owner: str) -> int:
        from mantle.services import owner_rekey
        from mantle.services.acting_principal import acting_as

        db = db_factory()
        with acting_as(owner, principal_type="user", source="system", scope="platform.rekey"):
            while owner_rekey.rekey_owner(db, owner, cas=cas).get("rekeyed"):
                pass
        return sum(1 for _ in owner_rekey.rows_under_master_key(db, owner))
    return run
