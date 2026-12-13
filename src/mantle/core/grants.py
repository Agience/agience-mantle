"""A grant the current store commits reaches the core's grants table, so a share made in the app
gives its grantee the node on the core, and a revoke ends it there.

The current store's write is where a grant is decided: Origin co-signs it there, and a write it
refuses rolls back. The core takes only what committed (`vertex.on_commit_of`, with the row as
written), so a refused grant never reaches it, and it never grants on its own.

A person's active grant is put as it stands, its authority one mask (`entities.grant.mask_of`);
any other state takes it out. The core decides reach for people, so a grant to an invite, a
group, a grant key or anything else is not copied; an invite reaches the core as the person's
grant its claim writes. A grant that expires is not copied either, and one that gains an expiry
is taken out: the core's grants carry no expiry, and a share must not outlive the time it was
given for (`DEFERRED`).

Grants collapse as the migration collapses them (`core.migrate`, Pharos
design/ownership-from-containment.md): every deny is put, and an allow only where the person does
not already reach every action it carries from the grants and edges above its node. One that adds
nothing is not copied, and a copy already held is taken out, so a person's grants on the core are
the roots they hold and the shares they were given, not everything they made.
"""
from __future__ import annotations

from typing import Any, Dict

from mantle.attenuation import Mask
from mantle.core.store import GrantRow

_ALLOW = Mask.of(()).code       # the allow bit alone: a code below it is a deny


def mirror(doc: Dict[str, Any]) -> None:
    """Bring the core's copy of the grant ``doc`` in line with it, when this node has a core."""
    from mantle.core import router
    from mantle.entities.grant import Grant, mask_of

    gid, grantee, resource = doc.get("id"), doc.get("grantee_id"), doc.get("resource_id")
    if not gid or doc.get("grantee_type") != "user" or not grantee or not resource:
        return
    core = router.open_core()
    if core is None:
        return
    grant = Grant.from_dict(doc)
    if grant.state != Grant.STATE_ACTIVE or doc.get("expires_at"):
        core.store.drop_grants([str(gid)])
        return
    mask = mask_of(grant)
    if mask.code >= _ALLOW:
        core.store.drop_grants([str(gid)])        # decided against the grants without it
        if _held_from_above(core.store, str(grantee), str(resource), mask):
            return
    core.store.put_grant(GrantRow(str(gid), str(grantee), str(resource), mask.code,
                                  Grant.STATE_ACTIVE))


def _held_from_above(store, person: str, node: str, mask) -> bool:
    """Does ``person`` already reach ``node`` for every action ``mask`` carries, without it?"""
    from mantle.attenuation import ACTIONS
    from mantle.core.reach import Reach

    acts = [a for a in ACTIONS if mask.carries(a)]
    if not acts:
        return False
    reach = Reach(store, person)
    return all(reach.can(node, a) for a in acts)
