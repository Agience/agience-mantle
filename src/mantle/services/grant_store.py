"""Authorization record access for Mantle — sovereign.

Mantle is the authority for its own data plane: grants live in Mantle's own store —
the SQLite lattice, reached through ``db.backend`` — and Mantle enforces authorization
(the diamond resolver, ``search.mantle.lightcone``) with no call to Origin.
Origin is identity-only.

Bearer credentials are grants too (``grantee_type="grant_key"``), so they need no
separate backend here; :mod:`services.grant_key_service` owns that path.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

from mantle.entities.grant import Grant as GrantEntity

logger = logging.getLogger(__name__)

class LocalBackend:
    """Grants from Mantle's own lattice. No Origin dependency."""

    def list_grants_by_principal_resource(self, db, *, grantee_id, resource_id) -> List[GrantEntity]:
        from mantle.db import backend as dba
        return dba.get_active_grants_for_principal_resource(db, grantee_id=grantee_id, resource_id=resource_id)

    def list_grants_by_grantee(self, db, grantee_id, grantee_type="user") -> List[GrantEntity]:
        from mantle.db import backend as dba
        return dba.get_active_grants_for_grantee(db, grantee_id=grantee_id, grantee_type=grantee_type)

    def lookup_grants_by_key(self, db, token) -> List[GrantEntity]:
        from mantle.db import backend as dba
        return dba.get_active_grants_by_key(db, token)

    def upsert_user_grant(self, db, *, user_id, resource_id, granted_by, flags, name=None) -> Tuple[Optional[GrantEntity], bool]:
        from mantle.db import backend as dba
        return dba.upsert_user_collection_grant(
            db, user_id=user_id, collection_id=resource_id, granted_by=granted_by,
            can_create=flags.get("can_create", False), can_read=flags.get("can_read", True),
            can_update=flags.get("can_update", False), can_delete=flags.get("can_delete", False),
            can_evict=flags.get("can_evict", False), can_invoke=flags.get("can_invoke", False),
            can_add=flags.get("can_add", False), can_share=flags.get("can_share", False),
            can_admin=flags.get("can_admin", False), name=name,
        )


_LOCAL = LocalBackend()


def get_grant_backend() -> LocalBackend:
    """Grant read/write backend (sovereign: always Mantle's own lattice)."""
    return _LOCAL
