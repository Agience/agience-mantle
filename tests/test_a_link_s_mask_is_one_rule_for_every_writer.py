"""A link's mask is one rule wherever it is written: Mantle's `link_mask` for a person's link and
the operator's restatement of an existing link (decided at Origin and by every co-signer) both use
`prism.trust.rules.link_mask`. Neither conducts Share or Admin, and neither conducts anything for a
writer without Share."""
from __future__ import annotations

from unittest import mock

import pytest

from mantle.services import dependencies as D
from mantle.services.dependencies import AuthContext


@pytest.mark.parametrize("held", [
    ["read", "update", "share", "admin"],
    ["read", "share"],
    ["read", "update", "admin"],
    [],
])
def test_mantle_s_link_mask_is_prism_s(held):
    from prism.trust.rules import link_mask

    auth = AuthContext(principal_id="p", principal_type="user")
    with mock.patch.object(D, "allowed_actions", return_value=list(held)), \
            mock.patch.object(D, "is_narrowed", return_value=False):
        got = D.link_mask(auth, "a", store_db=None)
    assert got == link_mask(held)
    assert "share" not in got and "admin" not in got
    assert got == [] or "share" in held
