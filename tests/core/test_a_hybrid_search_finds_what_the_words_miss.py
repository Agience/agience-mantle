"""An agent's one search joins the vector arm to the words' (Pharos retrieval.md §8): both give
candidates, the query's vector orders every one with an embedding in its space, and the words' hits
with none follow. Over a fixed corpus, twenty paraphrased queries share no word with the artifact
they mean, so the words alone miss it; with the query's vector it is first, and each result names
the model, dimension and space of the embedding it was ranked by.

Mantle never embeds, so the test brings its own model: a fixed table of words to concepts, the same
for the corpus and the queries, standing in for a client's embedder."""
from __future__ import annotations

import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core.router import get_core, router
from mantle.core import artifacts
from mantle.core.service import Core, Session
from mantle.core.store import Store
from mantle.services.dependencies import AuthContext, get_auth

SPACE = "test-concepts"
MODEL = "concept-table-v1"

#: Each concept with the words that mean it: the first holds the corpus's words, the second the
#: paraphrases' words. No word is in both.
CONCEPTS = [
    ("budget forecast spending", "money plan expenses"),
    ("hiring recruitment candidates", "staffing applicants talent"),
    ("outage incident downtime", "failure disruption breakdown"),
    ("invoice billing payment", "charges receipts dues"),
    ("onboarding orientation newcomer", "induction welcome joiner"),
    ("roadmap milestones timeline", "schedule phases horizon"),
    ("vacation holiday leave", "absence timeoff break"),
    ("security breach vulnerability", "intrusion exploit weakness"),
    ("customer complaint dissatisfaction", "client grievance unhappy"),
    ("database migration schema", "datastore transfer tables"),
    ("marketing campaign advertising", "promotion outreach ads"),
    ("performance review appraisal", "evaluation feedback assessment"),
    ("office relocation move", "premises shift resettle"),
    ("contract renewal agreement", "extension deal terms"),
    ("training course workshop", "lesson class seminar"),
    ("inventory stock warehouse", "goods supplies storage"),
    ("travel expense reimbursement", "trip costs refund"),
    ("compliance audit regulation", "inspection rules oversight"),
    ("release deployment rollout", "launch shipping delivery"),
    ("survey questionnaire poll", "census interview responses"),
]
TABLE = {w: i for i, (a, b) in enumerate(CONCEPTS) for w in (a + " " + b).split()}
DIM = len(CONCEPTS) + 1


def embed(text: str):
    """The test's model: one axis per concept, counting the words that mean it, and a last axis
    always 1, so no text embeds to zero."""
    v = [0.0] * DIM
    v[-1] = 1.0
    for w in text.lower().split():
        if w in TABLE:
            v[TABLE[w]] += 1.0
    return v


#: (artifact title, the paraphrased query that means it)
CORPUS = [(f"{a.split()[0].title()} {a.split()[1]} and {a.split()[2]} notes", b)
          for a, b in CONCEPTS]


@pytest.fixture
def client(tmp_path):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    who = {"id": "ann"}
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id=who["id"], principal_type="user", user_id=who["id"])
    with TestClient(app) as c:
        c.who, c.core = who, core
        yield c
    core.store.close()


def _tool(client, name, args):
    return artifacts.call(Session(client.core, client.who["id"]), name, args)


def _make(client, title, vector=True):
    args = {"name": title, "content": f"About {title}."}
    if vector:
        args.update(vector=embed(title), space_id=SPACE, model_id=MODEL)
    return _tool(client, "create_artifact", args)["id"]


def _search(client, q, vector=None, space=SPACE):
    r = client.post("/core/search", json={"q": q, "vector": vector,
                                          "space_id": space if vector else None, "limit": 10})
    assert r.status_code == 200, r.text
    return r.json()["items"]


@pytest.fixture
def corpus(client):
    return {q: _make(client, title) for title, q in CORPUS}


def test_twenty_paraphrases_the_words_miss_find_their_artifact_first(client, corpus):
    assert len(corpus) == 20
    for q, expected in corpus.items():
        assert expected not in [h["id"] for h in _search(client, q)], q      # the words miss it
        hits = _search(client, q, vector=embed(q))
        assert hits[0]["id"] == expected, q
        assert hits[0]["embedding"] == {"model_id": MODEL, "dim": DIM, "space_id": SPACE}
        assert all("distance" in h for h in hits)


def test_the_words_hits_join_the_candidates_and_the_vector_orders_them(client, corpus):
    # A note the words find whose embedding is far from the query, and one with no embedding.
    far = _make(client, "Shipping warehouse stock notes")
    bare = _make(client, "Shipping notes", vector=False)
    q = "launch shipping delivery"
    hits = _search(client, q, vector=embed(q))
    ids = [h["id"] for h in hits]
    assert ids[0] == corpus[q]
    assert far in ids and ids.index(far) < ids.index(bare)
    assert ids[-1] == bare and "embedding" not in hits[-1] and hits[-1]["covers"] == 1
    near = [h["distance"] for h in hits if "distance" in h]
    assert near == sorted(near)


def test_another_space_s_embeddings_are_never_compared(client, corpus):
    q = "money plan expenses"
    hits = _search(client, q, vector=embed(q), space="another-space")
    assert all("embedding" not in h for h in hits)


def test_another_person_s_artifacts_are_not_found(client, corpus):
    client.who["id"] = "bob"
    q = "money plan expenses"
    assert _search(client, q, vector=embed(q)) == []


def test_the_search_tool_takes_the_query_vector(client, corpus):
    q = "intrusion exploit weakness"
    out = _tool(client, "search", {"query": q, "vector": embed(q), "space_id": SPACE})
    assert out["results"][0]["id"] == corpus[q]
    assert out["results"][0]["embedding"] == {"model_id": MODEL, "dim": DIM, "space_id": SPACE}
