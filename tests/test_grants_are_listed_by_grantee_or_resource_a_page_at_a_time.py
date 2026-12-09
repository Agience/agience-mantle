"""Grants are listed by grantee or by resource, a page at a time, to a caller who administers them.

`GET /grants?resource_id=R` lists every grant on R to its creator or an admin of it.
`GET /grants?grantee=G` lists G's grants on the resources the caller administers, and refuses a
caller who administers none of them. A page holds `limit` grants, oldest first; the `Link` header
names the next one while more remain.
"""
from __future__ import annotations

import pytest
from fastapi import HTTPException, Response

from mantle.routers import grants_router as grants
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext
from mantle.services import workspace_service as ws

from .test_there_is_no_promotion_state import OTHER, USER, real_node

WORKSPACE_CT = "application/vnd.agience.workspace+json"
STRANGER = "u-stranger"


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


def _auth(user):
    return AuthContext(principal_id=user, principal_type="user", user_id=user,
                       email=f"{user}@example.invalid", email_verified=True)


async def _list(db, who, response=None, **query):
    with acting_as(who, principal_type="user"):
        return await grants.list_grants_endpoint(response=response, auth=_auth(who), store_db=db,
                                                 **query)


async def _shared_places(db, n):
    """USER makes n workspaces and grants OTHER read on each."""
    places, made = [], []
    with acting_as(USER, principal_type="user"):
        for i in range(n):
            place = ws.create_container(db, USER, content_type=WORKSPACE_CT, name=f"Plans {i}").id
            grant = await grants.create_grant_endpoint(
                body=grants.CreateGrantRequest(resource_id=place, grantee_type="user",
                                               grantee_id=OTHER, can_read=True),
                auth=_auth(USER), store_db=db)
            places.append(place)
            made.append(grant["id"])
    return places, made


async def test_a_grantee_s_grants_are_listed_to_the_admin_of_their_resources(db):
    places, made = await _shared_places(db, 3)
    listed = await _list(db, USER, grantee=OTHER)
    assert sorted(g["id"] for g in listed) == sorted(made)
    assert {g["resource_id"] for g in listed} == set(places)
    assert all(g["grantee_id"] == OTHER for g in listed)


async def test_a_resource_s_grants_are_listed_to_its_admin(db):
    places, made = await _shared_places(db, 2)
    listed = await _list(db, USER, resource_id=places[0])
    assert made[0] in [g["id"] for g in listed]
    assert made[1] not in [g["id"] for g in listed]


async def test_a_grantee_s_grants_page_through_with_a_next_link(db):
    _, made = await _shared_places(db, 3)
    first_headers = Response()
    first = await _list(db, USER, response=first_headers, grantee=OTHER, limit=2)
    assert len(first) == 2
    link = first_headers.headers["link"]
    assert f"after={first[-1]['id']}" in link and 'rel="next"' in link
    last_headers = Response()
    rest = await _list(db, USER, response=last_headers, grantee=OTHER, limit=2,
                       after=first[-1]["id"])
    assert "link" not in last_headers.headers
    assert sorted(g["id"] for g in first + rest) == sorted(made)


async def test_a_caller_without_admin_is_refused(db):
    places, _ = await _shared_places(db, 1)
    for query in ({"resource_id": places[0]}, {"grantee": OTHER}):
        with pytest.raises(HTTPException) as refused:
            await _list(db, STRANGER, **query)
        assert refused.value.status_code == 403
    with pytest.raises(HTTPException) as refused:
        await _list(db, OTHER, resource_id=places[0])
    assert refused.value.status_code == 403


async def test_a_list_names_one_of_resource_or_grantee(db):
    places, _ = await _shared_places(db, 1)
    for query in ({}, {"resource_id": places[0], "grantee": OTHER}):
        with pytest.raises(HTTPException) as refused:
            await _list(db, USER, **query)
        assert refused.value.status_code == 400
