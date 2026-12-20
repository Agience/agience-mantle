"""Bearer tokens an artifact issues (`services.on_create`, the ``token`` stamp).

A type whose field carries ``on_create: {"stamp": "token", "prefix": <prefix>, ...}`` makes each of
its artifacts a credential. The token is ``<prefix><root id>.<secret>``: it names the artifact that
holds its hash, so resolving it is one read of that lineage, with no index of hashes.

A token resolves while:

- the artifact's current version is live: archiving or deleting it ends the token;
- every collection it was created under is live: archiving the approval it sits in ends it too;
- its hash matches, compared in constant time;
- its ``ends`` field, when the rule names one, is in the future.

It authenticates as the person who created the artifact (the subject), acted by the agent its
``acts`` field names (the actor) or, when that is empty, as the person's own key, held to the ``reach`` ids and the ``actions`` the rule names (`AGENT_SCOPE`). Those
bounds are checked on every request by `check_access`, which also never goes past what the person
holds. A token that does not resolve is refused; it never falls through to another credential.

A token whose artifact the current store has never held resolves from the core
(`mantle.core.Core.document`), where every node is live and the rule's ``ends`` field bounds it.
"""
from __future__ import annotations

import hmac
import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

#: The shape of an artifact token: a type's prefix, the artifact's root id, a dot, the secret.
TOKEN_SHAPE = re.compile(r"^([a-z]{2,8}_)([A-Za-z0-9-]{1,128})\.([A-Za-z0-9_-]{20,})$")


def looks_like(token: str) -> bool:
    """Is ``token`` shaped like an artifact token? Grant keys carry no dot, and JWTs start
    ``ey`` with no underscore prefix."""
    return isinstance(token, str) and TOKEN_SHAPE.match(token) is not None


def _ctx(doc: Dict[str, Any]) -> Dict[str, Any]:
    ctx = doc.get("context")
    if isinstance(ctx, str):
        try:
            ctx = json.loads(ctx)
        except ValueError:
            return {}
    return ctx if isinstance(ctx, dict) else {}


def _current(store_db: Any, root_id: str) -> Optional[Dict[str, Any]]:
    """The newest version of ``root_id`` when it is live; None when it is archived or gone."""
    from mantle.db.constants import STATE_LIVE, state_of
    versions = store_db.artifacts.versions_of(root_id) or []
    if not versions:
        return None
    doc = versions[-1]
    return doc if state_of(doc) == STATE_LIVE else None


def _chain_live(store_db: Any, root_id: str) -> bool:
    """Is every collection ``root_id`` was created under live?"""
    from mantle.db import lattice_api
    current, seen = root_id, {root_id}
    while True:
        parent = lattice_api.get_origin_parent(store_db, current)
        if not parent or not parent[0]:
            return True
        current = parent[0]
        if current in seen:
            return True
        seen.add(current)
        if _current(store_db, current) is None:
            return False


def _core_doc(root_id: str) -> Optional[Dict[str, Any]]:
    """The core's node ``root_id`` as a document, or None; a node with no core file has none."""
    from mantle.core import router as core_router
    core = core_router.open_core()
    return None if core is None else core.document(root_id)


def resolve(store_db: Any, token: str) -> Optional[Tuple[Dict[str, Any], Dict[str, Any], dict]]:
    """``(artifact, context, rule)`` for a live token, else None."""
    from mantle.services import on_create, type_offers
    m = TOKEN_SHAPE.match(token or "")
    if m is None:
        return None
    prefix, root_id = m.group(1), m.group(2)
    in_core = not store_db.artifacts.versions_of(root_id)
    doc = _core_doc(root_id) if in_core else _current(store_db, root_id)
    if doc is None:
        return None
    ctx = _ctx(doc)
    found = type_offers.token_rule(doc.get("content_type") or ctx.get("content_type") or "")
    if found is None:
        return None
    field, rule = found
    stored = ctx.get(field)
    if rule.get("prefix") != prefix or not isinstance(stored, str):
        return None
    if not hmac.compare_digest(stored, on_create.token_hash(token)):
        return None
    if rule.get("ends"):
        until = on_create.parse_time(ctx.get(rule["ends"]))
        if until is None or until <= datetime.now(timezone.utc):
            return None
    if not in_core and not _chain_live(store_db, root_id):
        return None
    return doc, ctx, rule


def auth_of(store_db: Any, token: str):
    """The `AuthContext` a live token authenticates as, or None."""
    from mantle.services.dependencies import AGENT_SCOPE, AuthContext
    found = resolve(store_db, token)
    if found is None:
        return None
    doc, ctx, rule = found
    person = str(doc.get("created_by") or "")
    if not person:
        return None
    reach = tuple(str(i) for i in (ctx.get(rule["reach"]) or [])) if rule.get("reach") else ()
    # The actions the Key names (checked against the vocabulary when it was made), each conducted
    # only as far as the person holds it at every check.
    actions = frozenset(ctx.get(rule["actions"]) or []) if rule.get("actions") else frozenset()
    actor = str(ctx.get(rule["acts"]) or "") if rule.get("acts") else ""
    root_id = str(doc.get("root_id") or doc.get("id"))
    _open_custody(root_id, token, person, actor, reach)
    return AuthContext(
        principal_id=person, principal_type="user", user_id=person,
        actor=actor or None,
        scope=AGENT_SCOPE, job_reach=reach, reach_actions=actions,
        token_artifact=root_id,
        token_ends=ctx.get(rule["ends"]) if rule.get("ends") else None,
    )


def _open_custody(root_id: str, token: str, person: str, actor: str, reach: tuple) -> None:
    """Under principal custody (architecture §61), a presented token opens its Key's own custody
    key for a while: the collection keys of its reach open through it with no one else here."""
    import time

    from mantle.search.mantle import principal_custody
    held = principal_custody.store()
    if held is not None:
        held.open_token(root_id, token, person=person, actor=actor, reach=reach,
                        expires=time.time() + principal_custody.TOKEN_OPEN_S)


def context_of(doc: Dict[str, Any]) -> Dict[str, Any]:
    """``doc``'s context as a dict."""
    return _ctx(doc)


def current_document(store_db: Any, root_id: str) -> Optional[Dict[str, Any]]:
    """``root_id``'s current document from the store that holds it, the core when this store has
    never held it; None when it is archived or gone."""
    if not store_db.artifacts.versions_of(root_id):
        return _core_doc(root_id)
    return _current(store_db, root_id)


def seal_sender(person: str, address: str) -> str:
    """``address`` sealed to ``person`` (`content_crypto.encrypt_content`), as a rule's ``sender``
    field keeps it: only the server opens it, and a reader of the artifact sees ciphertext."""
    import base64
    from mantle.services.content_crypto import encrypt_content
    return base64.b64encode(encrypt_content(person, address.encode("utf-8"))).decode("ascii")


def sender_of(store_db: Any, auth: Any) -> Optional[str]:
    """The verified address an invite sent with ``auth``'s token names its sender by: the one its
    rule's ``sender`` field kept when the person made it, else None."""
    import base64
    from mantle.services import type_offers
    from mantle.services.content_crypto import decrypt_content
    root_id = str(getattr(auth, "token_artifact", None) or "")
    person = str(getattr(auth, "user_id", None) or "")
    if not root_id or not person:
        return None
    doc = current_document(store_db, root_id)
    if doc is None:
        return None
    ctx = _ctx(doc)
    found = type_offers.token_rule(doc.get("content_type") or ctx.get("content_type") or "")
    sealed = ctx.get(found[1].get("sender") or "") if found else None
    if not isinstance(sealed, str) or not sealed:
        return None
    try:
        return decrypt_content(person, base64.b64decode(sealed), require_encrypted=True).decode("utf-8")
    except Exception:  # noqa: BLE001 - an address that does not open is no address
        return None


__all__ = ["TOKEN_SHAPE", "auth_of", "looks_like", "resolve", "sender_of"]
