"""A grant the current store commits reaches the core's grants table, so a share made in the app
gives its grantee the node on the core, and a revoke ends it there.

The current store's write is where a grant is decided: Origin co-signs it there, and a write it
refuses rolls back. The core takes only what committed (`vertex.on_commit_of`, with the row as
written), so a refused grant never reaches it, and it never grants on its own.

A person's active grant is put as it stands, its authority one mask (`entities.grant.mask_of`);
any other state takes it out. A grant taken out stays a row in another state, which reach never
reads (`store.grants_of_on` reads active grants), so a peer that holds the grant takes the change
(`core.peer`) as it takes any other row. The core decides reach for people, so a grant to an invite, a
group, a grant key or anything else is not copied; an invite reaches the core as the person's
grant its claim writes. A grant that expires is not copied either, and one that gains an expiry
is taken out: the core's grants carry no expiry, and a share must not outlive the time it was
given for (`DEFERRED`).

A grant that does not carry Read on a collection whose context names its instructions artifact
(`services.collection_instructions`) comes with Read on that artifact alone, a one-artifact share
in the grant's own state, so a person who may only add to the collection still learns how to
(architecture section 58). It is put and taken out with the grant.

Grants collapse as the migration collapses them (`core.migrate`, Pharos
design/ownership-from-containment.md): every deny is put, and an allow only where the person does
not already reach every action it carries from the grants and edges above its node. One that adds
nothing is not copied, and a copy already held is taken out, so a person's grants on the core are
the roots they hold and the shares they were given, not everything they made.

`resync` brings a whole core in line with a current store at once: a node restored from copies of
the two stores taken at different moments (`services.backup.restore`) holds in each the grants
made, changed or revoked between them as the other never saw. Every grant the current store holds
is mirrored again, and a core grant on a node the current store holds that names none of its
grants is taken out. The core's own grants on nodes only it holds are kept.
"""
from __future__ import annotations

from typing import Any, Dict

from mantle.attenuation import Mask
from mantle.core.store import GrantRow

_ALLOW = Mask.of(()).code       # the allow bit alone: a code below it is a deny

#: The state of a grant held but taken out while active: one that expires, or that adds nothing.
OUT = "out"


def mirror(doc: Dict[str, Any], store=None) -> None:
    """Bring the core's copy of the grant ``doc`` in line with it: in ``store``, else in this
    node's core when it has one."""
    from mantle.entities.grant import Grant, mask_of

    gid, grantee, resource = doc.get("id"), doc.get("grantee_id"), doc.get("resource_id")
    if not gid or doc.get("grantee_type") != "user" or not grantee or not resource:
        return
    if store is None:
        from mantle.core import router
        core = router.open_core()
        if core is None:
            return
        store = core.store
    grant = Grant.from_dict(doc)
    mask = mask_of(grant)
    out = GrantRow(str(gid), str(grantee), str(resource), mask.code,
                   grant.state if grant.state != Grant.STATE_ACTIVE else OUT)
    _instructions_read(store, gid, grantee, resource, mask,
                       Grant.STATE_ACTIVE if grant.state == Grant.STATE_ACTIVE
                       and not doc.get("expires_at") else out.state)
    if grant.state != Grant.STATE_ACTIVE or doc.get("expires_at"):
        store.put_grant(out)
        return
    if mask.code >= _ALLOW:
        store.put_grant(out)                      # decided against the grants without it
        if _held_from_above(store, str(grantee), str(resource), mask):
            return
    store.put_grant(GrantRow(str(gid), str(grantee), str(resource), mask.code,
                             Grant.STATE_ACTIVE))


def _instructions_read(store, gid, grantee, resource, mask: Mask, state: str) -> None:
    """Put the Read on ``resource``'s instructions artifact that a grant without Read on it comes
    with, in ``state``; nothing for a grant that reads it, or a resource that names none."""
    if mask.allows("read") or mask.code < _ALLOW:
        return
    from mantle.core import router
    from mantle.services.collection_instructions import FIELD
    core = router.open_core()
    doc = core.document(str(resource)) if core is not None else None
    named = (doc or {}).get("context", {}).get(FIELD) if isinstance((doc or {}).get("context"), dict) else None
    if isinstance(named, str) and named.strip():
        store.put_grant(GrantRow(f"reads:{gid}", str(grantee), named.strip(),
                                 Mask.of(("read",)).code, state))


def resync(db, store) -> Dict[str, int]:
    """Bring the core's grants in ``store`` in line with the current store ``db``'s, and say how
    many were mirrored and how many taken out."""
    from mantle.db import lattice_api as la

    docs = sorted(la._grant_docs(db), key=lambda d: (str(d.get("created_time") or ""),
                                                     str(d.get("id") or "")))
    known = {str(d.get("id")) for d in docs}
    cx = store.connect()
    cx.execute("BEGIN IMMEDIATE")
    try:
        for doc in docs:
            mirror(doc, store)
        stale = [gid for gid, resource in cx.execute("SELECT id, resource FROM grants")
                 if gid not in known and _held_by(db, resource)]
        store.drop_grants(stale)
        cx.execute("COMMIT")
    except BaseException:
        cx.execute("ROLLBACK")
        raise
    return {"mirrored": len(docs), "dropped": len(stale)}


def _held_by(db, node: str) -> bool:
    """Does the current store ``db`` hold ``node``?"""
    return db.artifacts.get_artifact(node) is not None


def _held_from_above(store, person: str, node: str, mask) -> bool:
    """Does ``person`` already reach ``node`` for every action ``mask`` carries, without it?"""
    from mantle.attenuation import ACTIONS
    from mantle.core.reach import Reach

    acts = [a for a in ACTIONS if mask.carries(a)]
    if not acts:
        return False
    reach = Reach(store, person)
    return all(reach.can(node, a) for a in acts)
