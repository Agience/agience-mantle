"""Recall latency and quality on a standalone node, for pharos design/retrieval.md.

A node in a temporary directory (one lattice file, local index directories, no object storage)
is filled with this repository's own files, one artifact per file, spread over `COLLECTIONS`
collections. Each file is written through `create_artifact` with its model2vec vector and
`space_id`, after an AnchorSet of `ANCHORS` anchors is seeded in that space, so both arms of
recall answer: the blind-token index narrows by text and the cells rank by vector. Every recall
goes through `recall_artifacts`, the route's own handler, signed in as the owner.

Rows:

* write: each `create_artifact` call, vector included.
* nothing: a query that matches nothing (1 and 10 nonsense terms), and one word repeated 10 times.
* arms: one question as text only, vector only, and text with vector.
* size: one common term at size 1, 5, 20 and 100.
* terms: 1 and 10 real terms.
* scope: over 1, 2, 4 and every collection in scope, a term that matches nothing (the lexical
  probes alone) and a common term at size 100 (probes and the hits they return).
* light cone: a reader's cone resolved with 1, 10, 100 and every artifact granted to them,
  cold (`walk`) and warm (the held cone).
* quality: hit@1 and hit@3 for text, vector, text with vector, and the union (both arms supply
  candidates, the vector orders them, and text-only survivors follow), over the eight body
  questions of agience-cloud's `.agience-build/hooks/eval_real.py`. A hit is a result whose
  title has the target file's basename.

Collection-key release, cold and warm, is `bench_whitepaper`.

Each timed row is the wall time of one call over `REPS` calls after `WARMUP` untimed ones,
reported as median and 95th percentile (nearest rank) in milliseconds, with the commit measured.
model2vec and its `minishlab/potion-base-8M` weights are needed; without them the run stops.

    python -m mantle.scripts.bench_recall --out recall.json
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import statistics
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

COLLECTIONS = 8
ANCHORS = 16
REPS = 30
WARMUP = 3
MAX_BYTES = 200_000
MODEL = "minishlab/potion-base-8M"
OWNER = "bench-owner"
READER = "bench-reader"

#: The eight body cases of agience-cloud `.agience-build/hooks/eval_real.py`: question, target.
CASES = [
    ("when should I use mantle instead of local memory", "CLAUDE.md"),
    ("how is authorization done in this store", "README.md"),
    ("how does an artifact's content get stored", "src/mantle/services/content_service.py"),
    ("what keeps content out of the lattice document", "src/mantle/db/doc_boundary.py"),
    ("how are blind tokens narrowed to artifacts", "src/mantle/search/mantle/sse/narrowing.py"),
    ("how is a posting list encrypted", "src/mantle/search/mantle/sse/posting.py"),
    ("how does the anchor set get loaded", "src/mantle/search/anchors/repo.py"),
    ("what happens when an artifact is indexed", "src/mantle/search/ingest/pipeline_unified.py"),
]
NONSENSE = ["zqxvwk", "plorbt", "vexnud", "quaffle", "drimzo", "snorvak", "glimpet", "twazzle",
            "frenqo", "blurtix"]
COMMON = "import"
TEN_TERMS = "artifact collection grant index recall vector anchor lattice content principal"
ARMS_QUESTION = "how does the anchor set get loaded"


def _stats(samples_ns: list) -> dict:
    ms = sorted(s / 1e6 for s in samples_ns)
    return {"n": len(ms), "median_ms": round(statistics.median(ms), 3),
            "p95_ms": round(ms[math.ceil(0.95 * len(ms)) - 1], 3)}


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _commit() -> str:
    root = _root()
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                         check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=root,
                           capture_output=True, text=True, check=True).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def _corpus(root: Path, limit: int) -> list:
    """(relative path, text) for the repository's top-level Markdown and every source file.

    This script is left out: it holds the words the "nothing" rows search for.
    """
    own = Path(__file__).resolve()
    paths = sorted(root.glob("*.md")) + sorted(
        p for p in (root / "src").rglob("*")
        if p.suffix in (".py", ".md") and p.is_file() and p.resolve() != own)
    out = []
    for p in paths:
        text = p.read_text(encoding="utf-8", errors="replace")[:MAX_BYTES]
        if text.strip():
            out.append((p.relative_to(root).as_posix(), text))
    return out[:limit] if limit else out


class _Embedder:
    def __init__(self) -> None:
        from model2vec import StaticModel
        self._model = StaticModel.from_pretrained(MODEL)
        import numpy as np
        w = np.asarray(self._model.embedding)
        digest = hashlib.sha256(w.tobytes() + str(w.shape).encode() + str(w.dtype).encode())
        self.space_id = f"model2vec:{MODEL}:{digest.hexdigest()[:16]}"
        self.dim = int(w.shape[1])

    def __call__(self, texts: list):
        import numpy as np
        return np.asarray(self._model.encode(texts), dtype=np.float32)


def _anchors(vectors, k: int, space_id: str):
    """`k` anchors by k-means (fixed seed) over the corpus vectors, saved as the live set."""
    import numpy as np
    from mantle.search.anchors import store
    from mantle.search.anchors.anchorset import AnchorSet
    from mantle.search.anchors.repo import InMemoryAnchorRepo

    x = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    rng = np.random.default_rng(0)
    centres = x[rng.choice(len(x), size=min(k, len(x)), replace=False)]
    for _ in range(25):
        label = np.argmax(x @ centres.T, axis=1)
        for j in range(len(centres)):
            members = x[label == j]
            if len(members):
                centres[j] = members.mean(axis=0)
    store.set_anchor_repo(InMemoryAnchorRepo())
    aset = AnchorSet(space_id, x.shape[1])
    for j, c in enumerate(centres):
        aset.add_text(f"anchor-{j}", c.astype(np.float32))
    store.save_live_anchorset(aset)


class _Patches:
    """Attribute and environment changes, undone in reverse on exit."""

    def __init__(self) -> None:
        self._undo = []

    def setattr(self, obj, name, value) -> None:
        old = getattr(obj, name)
        self._undo.append(lambda: setattr(obj, name, old))
        setattr(obj, name, value)

    def env(self, name, value) -> None:
        old = os.environ.get(name)
        self._undo.append(lambda: os.environ.pop(name, None) if old is None
                          else os.environ.__setitem__(name, old))
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

    def undo(self) -> None:
        while self._undo:
            self._undo.pop()()


class _EveryRequesterHoldsEveryKey:
    def authorized(self, *, requester_id, requester_type, principal_id, collection_id,
                   action) -> bool:
        return True


def _node(tmp: Path, patches: _Patches):
    """A standalone node: one store file, local index directories, no object storage."""
    from cryptography.fernet import Fernet
    from mantle.db import lattice_api as store
    from mantle.search.ingest import pipeline_unified
    from mantle.search.mantle import wiring
    from mantle.search.mantle.oracle import FernetMasterKeyStore, OracleService
    from mantle.services import content_crypto
    from mantle.services import workspace_service as ws
    import mantle.services.dependencies as deps

    database = store.open_database(str(tmp / "node.db"))
    patches.env("MANTLE_SSE_STORE", None)
    patches.env("MANTLE_CELL_STORE", None)
    patches.env("MANTLE_SSE_DIR", str(tmp / "sse"))
    patches.env("MANTLE_CELL_DIR", str(tmp / "cells"))
    patches.setattr(wiring, "edge_object_storage_is_configured", lambda: False)
    patches.setattr(wiring, "edge_s3_if_reachable", lambda what: (None, None))
    oracle = OracleService(FernetMasterKeyStore(Fernet(Fernet.generate_key())),
                           grant_verifier=_EveryRequesterHoldsEveryKey())
    patches.setattr(wiring, "_build_oracle", lambda: oracle)

    def _store_db():
        yield database
    patches.setattr(deps, "get_store_db", _store_db)
    patches.setattr(pipeline_unified, "index_queue", None)
    patches.setattr(ws, "_store_content_in_s3",
                    lambda artifact_id, content, context_str, **_:
                    (f"artifacts/{artifact_id}.content", content, None))
    encrypt, decrypt = content_crypto.encrypt_content, content_crypto.decrypt_content

    def _provider(principal_id: str) -> bytes:
        return hashlib.sha256(("master:" + principal_id).encode("utf-8")).digest()
    patches.setattr(content_crypto, "encrypt_content",
                    lambda pid, pt, **kw: encrypt(pid, pt, master_key_provider=_provider, **kw))
    patches.setattr(content_crypto, "decrypt_content",
                    lambda pid, blob, **kw: decrypt(pid, blob, master_key_provider=_provider, **kw))
    return database


class _Bench:
    def __init__(self, db, embed: _Embedder, reps: int, warmup: int) -> None:
        from mantle.services.dependencies import AuthContext
        self.db, self.embed, self.reps, self.warmup = db, embed, reps, warmup
        self.auth = AuthContext(principal_id=OWNER, principal_type="user", user_id=OWNER)
        self.loop = asyncio.new_event_loop()

    def _as_owner(self, coro_fn):
        from mantle.services.acting_principal import acting_as
        with acting_as(OWNER, principal_type="user"):
            return self.loop.run_until_complete(coro_fn())

    def create(self, **body) -> dict:
        from fastapi.responses import Response
        from starlette.requests import Request
        from mantle.routers import artifacts_router as artifacts
        req = Request({"type": "http", "method": "POST", "headers": [], "path": "/",
                       "query_string": b""})
        out = self._as_owner(lambda: artifacts.create_artifact(
            request=req, response=Response(), auth=self.auth, store_db=self.db,
            body=artifacts.CreateArtifactRequest(**body)))
        return out if isinstance(out, dict) else out.model_dump()

    def recall(self, text: str = "", *, vector=None, size: int = 20, scope=None) -> dict:
        from mantle.routers import artifacts_router as artifacts
        body = {"query_text": text, "size": size}
        if vector is not None:
            body.update(vector=[float(v) for v in vector], space_id=self.embed.space_id)
        if scope is not None:
            body["scope"] = list(scope)
        out = self._as_owner(lambda: artifacts.recall_artifacts(
            body=artifacts.ArtifactRecallRequest(**body), auth=self.auth, store_db=self.db))
        return out if isinstance(out, dict) else out.model_dump()

    def time(self, fn) -> dict:
        """`fn` timed, with the number of hits its recall returns."""
        hits = len(fn().get("hits", []))
        for _ in range(self.warmup):
            fn()
        samples = []
        for _ in range(self.reps):
            t = time.perf_counter_ns()
            fn()
            samples.append(time.perf_counter_ns() - t)
        return {**_stats(samples), "hits": hits}


def _titles(result: dict) -> list:
    return [h.get("title") or "" for h in result.get("hits", [])]


def _rank(titles: list, target: str):
    base = target.rsplit("/", 1)[-1]
    for i, t in enumerate(titles, 1):
        if t.rsplit("/", 1)[-1] == base:
            return i
    return None


def _union(vector_titles: list, text_titles: list) -> list:
    """Both arms supply candidates; the vector orders them; text-only survivors follow."""
    seen = set(vector_titles)
    return vector_titles + [t for t in text_titles if t not in seen]


def run(reps: int, warmup: int, collections: int, limit: int) -> dict:
    from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
    from mantle.services import workspace_service as ws
    from mantle.services.acting_principal import acting_as

    root = _root()
    embed = _Embedder()
    corpus = _corpus(root, limit)
    vectors = embed([text for _, text in corpus])
    patches = _Patches()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            db = _node(Path(tmp), patches)
            _anchors(vectors, ANCHORS, embed.space_id)
            bench = _Bench(db, embed, reps, warmup)
            with acting_as(OWNER, principal_type="user"):
                cols = [ws.create_container(db, OWNER, content_type=WORKSPACE_CONTENT_TYPE,
                                            name=f"bench-{i}").id for i in range(collections)]
            write_ns, ids = [], []
            for i, ((path, text), vec) in enumerate(zip(corpus, vectors)):
                t = time.perf_counter_ns()
                made = bench.create(container_id=cols[i % collections], content=text,
                                    content_type="text/plain",
                                    context=json.dumps({"title": path}),
                                    vector=[float(v) for v in vec], space_id=embed.space_id)
                write_ns.append(time.perf_counter_ns() - t)
                ids.append(made["id"])

            q = lambda text: embed([text])[0]
            arms_vec = q(ARMS_QUESTION)
            rows = {
                "write": _stats(write_ns),
                "nothing_1_term": bench.time(lambda: bench.recall(NONSENSE[0])),
                "nothing_10_terms": bench.time(lambda: bench.recall(" ".join(NONSENSE))),
                "one_word_10_times": bench.time(lambda: bench.recall(" ".join([COMMON] * 10))),
                "text_only": bench.time(lambda: bench.recall(ARMS_QUESTION)),
                "vector_only": bench.time(lambda: bench.recall(vector=arms_vec)),
                "text_and_vector": bench.time(lambda: bench.recall(ARMS_QUESTION, vector=arms_vec)),
                "terms_1": bench.time(lambda: bench.recall(COMMON)),
                "terms_10": bench.time(lambda: bench.recall(TEN_TERMS)),
            }
            rows.update({f"size_{n}": bench.time(lambda n=n: bench.recall(COMMON, size=n))
                         for n in (1, 5, 20, 100)})
            # A term no file holds: every hit costs its own read, so a matching term would time
            # the hits returned; this times the lexical probes over the collections in scope.
            for k in sorted({1, 2, 4, collections}):
                if k <= collections:
                    rows[f"scope_{k}_collections"] = bench.time(
                        lambda k=k: bench.recall(NONSENSE[0], scope=cols[:k]))
                    rows[f"scope_{k}_collections_matching"] = bench.time(
                        lambda k=k: bench.recall(COMMON, size=100, scope=cols[:k]))

            quality, present = {"text": [], "vector": [], "text_and_vector": [], "union": []}, []
            corpus_paths = {p for p, _ in corpus}
            for question, target in CASES:
                present.append(target in corpus_paths)
                v = q(question)
                text_t = _titles(bench.recall(question))
                vec_t = _titles(bench.recall(vector=v))
                both_t = _titles(bench.recall(question, vector=v))
                for arm, titles in (("text", text_t), ("vector", vec_t),
                                    ("text_and_vector", both_t), ("union", _union(vec_t, text_t))):
                    quality[arm].append(_rank(titles, target))
            scored = {arm: {"hit_at_1": sum(1 for r in ranks if r == 1),
                            "hit_at_3": sum(1 for r in ranks if r is not None and r <= 3),
                            "of": len(ranks), "ranks": ranks}
                      for arm, ranks in quality.items()}

            cone = _light_cone(db, ids, reps, warmup)
        finally:
            patches.undo()
            from mantle.search.anchors import store as anchor_store
            anchor_store.set_anchor_repo(None)

    return {"rows": rows, "quality": scored,
            "quality_targets_in_corpus": dict(zip([t for _, t in CASES], present)),
            "light_cone": cone,
            "corpus": {"artifacts": len(corpus), "collections": collections,
                       "anchors": ANCHORS, "space_id": embed.space_id, "dim": embed.dim}}


def _light_cone(db, ids: list, reps: int, warmup: int) -> dict:
    """A reader's cone with G artifacts granted to them, cold and warm, for growing G."""
    from mantle.attenuation import ACTIONS
    from mantle.db import lattice_api as la
    from mantle.entities.grant import Grant
    from mantle.search.mantle.lightcone import LightConeResolver

    out, granted = {}, 0
    for g in sorted({1, 10, 100, len(ids)}):
        if g > len(ids):
            continue
        for artifact_id in ids[granted:g]:
            la.create_grant(db, Grant(id=str(uuid.uuid4()), resource_id=artifact_id,
                                      grantee_type="user", grantee_id=READER, granted_by=OWNER,
                                      effect="allow", state=Grant.STATE_ACTIVE,
                                      **{f"can_{a}": a == "read" for a in ACTIONS}))
        granted = g
        resolver = LightConeResolver(db)
        reach = len(resolver.walk(READER, "read"))

        def timed(fn):
            for _ in range(warmup):
                fn()
            samples = []
            for _ in range(reps):
                t = time.perf_counter_ns()
                fn()
                samples.append(time.perf_counter_ns() - t)
            return _stats(samples)
        out[f"grants_{g}"] = {"reach": reach,
                              "cold": timed(lambda: resolver.walk(READER, "read")),
                              "warm": timed(lambda: resolver.resolve(READER, "read"))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--collections", type=int, default=COLLECTIONS)
    ap.add_argument("--limit", type=int, default=0, help="first N files only (0: every file)")
    a = ap.parse_args()
    result = run(a.reps, a.warmup, a.collections, a.limit)
    result.update(repo="agience-mantle", commit=_commit(), script="mantle.scripts.bench_recall",
                  measured_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  reps=a.reps, warmup=a.warmup)
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["rows"], indent=2))
    print(json.dumps({k: {x: v[x] for x in ("hit_at_1", "hit_at_3", "of")}
                      for k, v in result["quality"].items()}, indent=2))


if __name__ == "__main__":
    main()
