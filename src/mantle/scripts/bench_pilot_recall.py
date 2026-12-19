"""Recall quality on the path a person's pilot takes: `mantle-import`, then search from an agent.

This repository's files (`bench_recall._corpus`) are imported into a fresh core store by
`import_sources.import_folder` with the writer's embedder, each file one node with the vectors of
its path and lead paragraph and of each passage (`Embedder.of_file`). Each file is copied as its name plus ``.txt``, since the importer reads
documents and most targets are source files; the name keeps the file's basename and path words. Each
of `bench_recall.CASES` is then asked as `mantle-mcp` asks it: the search call gains its query's
vector (`mcp_stdio.with_vector`) and goes to the core's search, which answers the nodes nearest the
vector first, then those only the words find. A hit is a result whose title has the target's
basename (any of them, for a question several files answer); hit@1 and hit@3 are counted, with words only beside them, and each search's wall time
(median and slowest, in milliseconds, through the route in this process).

    python -m mantle.scripts.bench_pilot_recall --out pilot.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path


def run(root: Path) -> dict:
    from fastapi.testclient import TestClient

    from mantle.clients.passages import Embedder
    from mantle.core import router as core_router
    from mantle.core.service import Core
    from mantle.core.store import Store
    from mantle.main import app
    from mantle.scripts import bench_recall, import_sources, mcp_stdio

    embed = Embedder()
    corpus = bench_recall._corpus(root, 0)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "corpus"
        for rel, text in corpus:
            path = folder / (rel + ".txt")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        secret = os.urandom(32)
        core = Core(Store(str(Path(tmp) / "core.db")), lambda: secret)
        held, core_router._core = core_router._core, core
        from mantle.services.dependencies import AuthContext, get_auth
        owner = "00000000-0000-4000-8000-00000000b137"
        app.dependency_overrides[get_auth] = lambda: AuthContext(
            principal_id=owner, principal_type="user", user_id=owner)
        try:
            shard = import_sources.Shard(TestClient(app))
            t0 = time.perf_counter()
            counts = import_sources.import_folder(shard, folder, embed=embed)
            import_s = time.perf_counter() - t0
            rows = []
            took: dict = {"words": [], "vector": []}
            for question, target in bench_recall.CASES:
                bases = [Path(t).name for t in (target if isinstance(target, tuple) else (target,))]
                row = {"question": question, "target": target}
                for arm, use in (("words", None), ("vector", embed)):
                    call = {"method": "tools/call",
                            "params": {"name": "search", "arguments": {"query": question}}}
                    args = mcp_stdio.with_vector(call, use)["params"]["arguments"]
                    body = {"q": question, "limit": 10}
                    if "vector" in args:
                        body.update(vector=args["vector"], space_id=args["space_id"])
                    t1 = time.perf_counter()
                    items = shard.post("/core/search", body)["items"]
                    took[arm].append((time.perf_counter() - t1) * 1000)
                    titles = [(h.get("context") or {}).get("title") or h.get("title") or ""
                              for h in items]
                    ranks = [i for i, t in enumerate(titles) if any(b in t for b in bases)]
                    row[arm] = ranks[0] + 1 if ranks else None
                rows.append(row)
        finally:
            core_router._core = held
            app.dependency_overrides.pop(get_auth, None)
            core.store.close()
            shutil.rmtree(folder, ignore_errors=True)
    out = {"files": len(corpus), "import": {k: (v if k != "skipped" else len(v))
                                             for k, v in counts.items()},
           "import_s": round(import_s, 1), "space_id": embed.space_id, "cases": rows}
    for arm in ("words", "vector"):
        ms = sorted(took[arm])
        out[f"{arm}_search_ms_median"] = round(ms[len(ms) // 2], 1)
        out[f"{arm}_search_ms_max"] = round(ms[-1], 1)
        out[f"{arm}_hit_at_1"] = sum(1 for r in rows if r[arm] == 1)
        out[f"{arm}_hit_at_3"] = sum(1 for r in rows if r[arm] and r[arm] <= 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[3]))
    args = ap.parse_args()
    out = run(Path(args.root))
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print({k: v for k, v in out.items() if k != "cases"})


if __name__ == "__main__":
    main()
