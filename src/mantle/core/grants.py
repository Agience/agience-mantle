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
"""
from __future__ import annotations

from typing import Any, Dict

from mantle.core.store import GrantRow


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
    if grant.state == Grant.STATE_ACTIVE and not doc.get("expires_at"):
        core.store.put_grant(GrantRow(str(gid), str(grantee), str(resource), mask_of(grant).code,
                                      Grant.STATE_ACTIVE))
    else:
        core.store.drop_grants([str(gid)])
