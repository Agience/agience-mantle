"""Pooled candidates for blind judging, as docs/measuring-search.md says.

A standalone node (bench_recall's) is filled with a corpus, one artifact per row of the corpus
files (JSON lines of {id, title, text}), each passage embedded with model2vec. For each question
of the set (JSON lines; only each row's `question` is read), the top `depth` of every configuration
are taken: the lexical arm alone (text), the semantic arm alone (vector), and recall's consolidated
order (text and vector). They are merged, duplicates removed, and shuffled with a fixed seed, and
written one candidate per line, {question, artifact, title, text}, with no configuration and no
rank, so a judge cannot tell who found what. A record of the run (commit, set and corpus digests,
model, seed, depth, configurations) is written beside the pools.

    python -m mantle.scripts.pool_search --set heldout.jsonl --corpus tickets.jsonl docs.jsonl \
        --out pools.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path

from mantle.scripts import bench_recall as br

CONFIGURATIONS = ("lexical", "semantic", "consolidated")
TEXT_MAX = 6000


def digest(paths) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def questions(set_path) -> list:
    """Each row's question, in order; nothing else of the set is read."""
    out = []
    for line in Path(set_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(str(json.loads(line).get("question") or ""))
    return out


def corpus(paths) -> list:
    rows, seen = [], set()
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("id") in seen or not str(r.get("text") or "").strip():
                continue
            seen.add(r["id"])
            rows.append({"id": str(r["id"]), "title": str(r.get("title") or r["id"]),
                         "text": str(r["text"])[:br.MAX_BYTES]})
    return rows


def pool(ranked: dict, depth: int, rng: random.Random) -> list:
    """The top `depth` of each configuration's ranking, merged, de-duplicated and shuffled."""
    merged = sorted({a for ids in ranked.values() for a in ids[:depth]})
    rng.shuffle(merged)
    return merged


def _hit_ids(result: dict) -> list:
    return [str(h.get("id") or h.get("artifact_id") or "") for h in result.get("hits", [])]


def run(set_path, corpus_paths, out, depth: int = 20, seed: int = 0, collections: int = 8) -> dict:
    from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
    from mantle.services import workspace_service as ws
    from mantle.services.acting_principal import acting_as

    asked = questions(set_path)
    rows = corpus(corpus_paths)
    embed = br._Embedder()
    spans = [br._passages(r["title"], r["text"]) for r in rows]
    flat = embed([br._context(r["title"], r["text"]) + "\n" + r["text"][a:b]
                  for r, cut in zip(rows, spans) for a, b in cut])
    at, vecs_of = 0, []
    for cut in spans:
        vecs_of.append(flat[at:at + len(cut)])
        at += len(cut)
    rng = random.Random(seed)
    patches = br._Patches()
    by_node = {}
    written = 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        try:
            db = br._node(Path(tmp), patches)
            br._anchors(flat, br.ANCHORS, embed.space_id)
            bench = br._Bench(db, embed, 0, 0)
            with acting_as(br.OWNER, principal_type="user"):
                cols = [ws.create_container(db, br.OWNER, content_type=WORKSPACE_CONTENT_TYPE,
                                            name=f"pool-{i}").id for i in range(collections)]
            for i, (r, cut, vecs) in enumerate(zip(rows, spans, vecs_of)):
                made = bench.create(container_id=cols[i % collections], content=r["text"],
                                    content_type="text/plain",
                                    context=json.dumps({"title": r["title"]}),
                                    passages=[{"start": a, "end": b,
                                               "vector": [float(v) for v in vec]}
                                              for (a, b), vec in zip(cut, vecs)
                                              if float((vec * vec).sum()) > 1e-12],
                                    space_id=embed.space_id)
                by_node[str(made["id"])] = r
            with open(out, "w", encoding="utf-8") as f:
                for qi, question in enumerate(asked):
                    if not question:
                        continue
                    v = embed([question])[0]
                    ranked = {
                        "lexical": _hit_ids(bench.recall(question, size=depth)),
                        "semantic": _hit_ids(bench.recall(vector=v, size=depth)),
                        "consolidated": _hit_ids(bench.recall(question, vector=v, size=depth)),
                    }
                    for node_id in pool(ranked, depth, rng):
                        r = by_node.get(node_id)
                        if r is None:
                            continue
                        f.write(json.dumps({"question": qi, "artifact": r["id"], "title": r["title"],
                                            "text": r["text"][:TEXT_MAX]}) + "\n")
                        written += 1
            bench.close()
        finally:
            patches.undo()
    record = {"commit": br._commit(), "set_sha256": digest([set_path]),
              "corpus_sha256": digest(corpus_paths), "corpus_rows": len(rows),
              "questions": len(asked), "candidates": written, "depth": depth, "seed": seed,
              "model": getattr(embed, "space_id", ""), "configurations": list(CONFIGURATIONS)}
    Path(str(out) + ".record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", required=True)
    ap.add_argument("--corpus", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rec = run(a.set, a.corpus, a.out, depth=a.depth, seed=a.seed)
    print(json.dumps({k: rec[k] for k in ("questions", "corpus_rows", "candidates")}))


if __name__ == "__main__":
    main()
