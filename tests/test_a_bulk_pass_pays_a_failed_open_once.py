"""A bulk pass over rows it cannot open pays for each failure once, not once per row.

`seal_titles --unseal` opens every sealed row, acting first as each holder and last as the
platform's system principal. On a node holding keys other than the ones the rows were sealed under,
every open fails, and each failure cost a KEK unwrap of the same wrapped token and a call to Origin
for the operator id that the system scope records for audit. Over a store of a few thousand rows
that is past the release's migration limit. The key store remembers a token its KEK could not
unwrap, and the Origin client remembers its answer for a minute, so the pass pays each once.
"""
from __future__ import annotations

import httpx
import pytest

from mantle.search.mantle.oracle import LatticeMasterKeyStore, MasterKeyUnavailable


class _RefusingKek:
    def __init__(self):
        self.unwraps = 0

    def wrap(self, plaintext: bytes) -> str:
        return plaintext.hex()

    def unwrap(self, token: str) -> bytes:
        self.unwraps += 1
        raise ValueError("not this KEK's token")


class _Artifacts:
    def __init__(self):
        self.docs = {}

    def put_artifact(self, doc):
        self.docs[doc["id"]] = dict(doc)

    def get_artifact(self, artifact_id):
        return self.docs.get(artifact_id)


class _Db:
    def __init__(self):
        self.artifacts = _Artifacts()


def _stored(db, principal, token):
    db.artifacts.put_artifact({"id": "master-key:" + principal,
                               "content_type": LatticeMasterKeyStore.CONTENT_TYPE, "token": token})


def test_a_token_the_kek_cannot_unwrap_is_tried_once_per_token():
    db, kek = _Db(), _RefusingKek()
    keys = LatticeMasterKeyStore(kek, lambda: db)
    _stored(db, "root-a", "aa")
    for _ in range(50):
        with pytest.raises(MasterKeyUnavailable, match="could not be unwrapped"):
            keys.get("root-a")
    assert kek.unwraps == 1
    _stored(db, "root-a", "bb")             # rewrapped: a new token is tried again
    with pytest.raises(MasterKeyUnavailable):
        keys.get("root-a")
    assert kek.unwraps == 2
    _stored(db, "root-b", "bb")             # another principal is its own failure
    with pytest.raises(MasterKeyUnavailable):
        keys.get("root-b")
    assert kek.unwraps == 3


def _answering_client(monkeypatch, calls, status=200, body=None):
    from mantle.clients.origin_client import OriginClient
    monkeypatch.setattr(OriginClient, "_headers", lambda self: {})
    client = OriginClient(base_uri="http://origin.invalid:9")

    def _get(url, **_k):
        calls.append(url)
        return httpx.Response(status, json=body if body is not None else {},
                              request=httpx.Request("GET", url))

    monkeypatch.setattr(client._client, "get", _get)  # noqa: SLF001
    return client


@pytest.mark.parametrize("status,body,expect", [(200, {"operator_id": "op-1"}, "op-1"), (401, {}, None)])
def test_origin_s_operator_answer_stands_for_a_minute(monkeypatch, status, body, expect):
    import mantle.clients.origin_client as oc
    clock = [1000.0]
    monkeypatch.setattr(oc.time, "monotonic", lambda: clock[0])
    calls: list = []
    client = _answering_client(monkeypatch, calls, status, body)
    assert [client.get_operator_id() for _ in range(40)] == [expect] * 40
    assert len(calls) == 1, "one call for the pass, not one per row"
    assert client.get_operator_id(fresh=True) == expect
    assert len(calls) == 2, "a request-time lookup asks again"
    clock[0] += oc._ANSWER_MEMO_SECONDS + 1  # noqa: SLF001
    client.get_operator_id()
    assert len(calls) == 3, "the answer expires"
