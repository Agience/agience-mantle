"""Where a node's stored bytes go: every SQLite file's tables and indexes, the core's versions, and
the files beside them. It reads sizes and counts only, never a record's content.

    python -m mantle.system.storage_report DATA_DIR [--json]

Standard library only, so it also runs as a plain script on a copy of a node's data:
`python storage_report.py DATA_DIR`. It opens each database read-only.

For each `*.db` file under DATA_DIR: its size and, from SQLite's `dbstat`, the bytes of each table
and index. For a core store (a file with `nodes` and its `chain` of replaced versions, `mantle.core.store`,
or the `versions` table a file kept before it): how
many nodes and replaced versions it holds, the bytes of their sealed records, versions per node
(median, 90th percentile and most), how many versions are deltas (`mantle.core.history`) and
their bytes, and how many versions point at a file. For a lattice store (a
file with a `vertex` table): rows and bytes by content type and by state, how much of each row is
its inline body, how many rows and bytes are versions another version replaced (named as a
`parent_id`), and versions per artifact. For the feed's kept events (`kept_event`): rows and payload bytes by
event name, and the span of time it holds. For the other files: bytes under each folder of
DATA_DIR, and their count.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from typing import Any, Dict, List


def _ro(path: str) -> sqlite3.Connection:
    return sqlite3.connect("file:%s?mode=ro" % path, uri=True)


def _tables(conn) -> List[Dict[str, Any]]:
    try:
        rows = conn.execute("SELECT name, SUM(pgsize), COUNT(*) FROM dbstat GROUP BY name "
                            "ORDER BY SUM(pgsize) DESC").fetchall()
    except sqlite3.DatabaseError:
        return []                            # a build with no dbstat: the file size still counts
    return [{"name": n, "bytes": int(b or 0), "pages": int(p)} for n, b, p in rows]


def _quantile(sorted_counts: List[int], q: float) -> int:
    if not sorted_counts:
        return 0
    return sorted_counts[min(len(sorted_counts) - 1, int(q * len(sorted_counts)))]


def _core(conn) -> Dict[str, Any]:
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    kept = next((t for t in ("chain", "versions") if t in names), None)
    if "nodes" not in names or kept is None:
        return {}
    nodes, node_bytes = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(LENGTH(sealed)), 0) FROM nodes").fetchone()
    based = "base" in {r[1] for r in conn.execute(f"PRAGMA table_info({kept})")}
    versions, version_bytes, with_file, deltas, delta_bytes = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(LENGTH(sealed)), 0), "
        "COALESCE(SUM(content_ref IS NOT NULL AND content_ref != ''), 0), "
        + ("COALESCE(SUM(base IS NOT NULL), 0), "
           "COALESCE(SUM(CASE WHEN base IS NOT NULL THEN LENGTH(sealed) END), 0) " if based
           else "0, 0 ") + f"FROM {kept}").fetchone()
    per = sorted(int(r[0]) for r in conn.execute(
        f"SELECT COUNT(*) FROM {kept} GROUP BY node_id"))
    return {"nodes": nodes, "node_sealed_bytes": node_bytes, "versions": versions,
            "version_sealed_bytes": version_bytes, "versions_with_file": with_file,
            "version_deltas": deltas, "version_delta_bytes": delta_bytes,
            "nodes_with_versions": len(per), "versions_per_node": {
                "median": _quantile(per, 0.5), "p90": _quantile(per, 0.9),
                "max": per[-1] if per else 0}}


def _lattice(conn, names) -> Dict[str, Any]:
    if "vertex" not in names:
        return {}
    by_ct = [{"content_type": ct, "rows": int(n), "bytes": int(b or 0), "body_bytes": int(c or 0),
              "with_file": int(f or 0)} for ct, n, b, c, f in conn.execute(
        "SELECT ct, COUNT(*), SUM(LENGTH(doc)), SUM(LENGTH(json_extract(doc, '$.content'))), "
        "SUM(content_ref IS NOT NULL AND content_ref != '') FROM vertex GROUP BY ct "
        "ORDER BY SUM(LENGTH(doc)) DESC")]
    by_state = [{"state": s, "rows": int(n), "bytes": int(b or 0)} for s, n, b in conn.execute(
        "SELECT json_extract(doc, '$.state'), COUNT(*), SUM(LENGTH(doc)) FROM vertex "
        "GROUP BY 1 ORDER BY 3 DESC")]
    replaced, replaced_bytes, replaced_body = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(LENGTH(doc)), 0), "
        "COALESCE(SUM(LENGTH(json_extract(doc, '$.content'))), 0) FROM vertex WHERE id IN "
        "(SELECT json_extract(doc, '$.parent_id') FROM vertex "
        "WHERE json_extract(doc, '$.parent_id') IS NOT NULL)").fetchone()
    per = sorted(int(r[0]) for r in conn.execute(
        "SELECT COUNT(*) FROM vertex WHERE root_id IS NOT NULL GROUP BY root_id"))
    return {"by_content_type": by_ct[:40], "content_types": len(by_ct), "by_state": by_state,
            "replaced_versions": {"rows": int(replaced), "bytes": int(replaced_bytes),
                                  "body_bytes": int(replaced_body)},
            "versions_per_artifact": {"artifacts": len(per), "median": _quantile(per, 0.5),
                                      "p90": _quantile(per, 0.9), "max": per[-1] if per else 0}}


def _events(conn, names) -> Dict[str, Any]:
    if "kept_event" not in names:
        return {}
    by_name = [{"name": n, "rows": int(c), "payload_bytes": int(b or 0)} for n, c, b in conn.execute(
        "SELECT name, COUNT(*), SUM(LENGTH(payload)) FROM kept_event GROUP BY name "
        "ORDER BY 3 DESC")]
    first, last = conn.execute("SELECT MIN(ts), MAX(ts) FROM kept_event").fetchone()
    return {"by_name": by_name[:40], "names": len(by_name),
            "span_days": round(((last or 0) - (first or 0)) / 86400.0, 1)}


def report(data_dir: str) -> Dict[str, Any]:
    dbs, folders = [], {}
    for root, _dirs, files in os.walk(data_dir):
        for f in files:
            path = os.path.join(root, f)
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            if f.endswith(".db"):
                entry: Dict[str, Any] = {"file": os.path.relpath(path, data_dir), "bytes": size}
                try:
                    conn = _ro(path)
                    try:
                        entry["tables"] = _tables(conn)
                        core = _core(conn)
                        if core:
                            entry["core"] = core
                        names = {r[0] for r in conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'")}
                        for key, part in (("lattice", _lattice(conn, names)),
                                          ("events", _events(conn, names))):
                            if part:
                                entry[key] = part
                    finally:
                        conn.close()
                except sqlite3.DatabaseError as exc:
                    entry["error"] = type(exc).__name__
                dbs.append(entry)
                continue
            top = os.path.relpath(path, data_dir).split(os.sep)[0]
            got = folders.setdefault(top, {"bytes": 0, "files": 0})
            got["bytes"] += size
            got["files"] += 1
    dbs.sort(key=lambda d: -d["bytes"])
    total = sum(d["bytes"] for d in dbs) + sum(v["bytes"] for v in folders.values())
    return {"data_dir": data_dir, "total_bytes": total, "databases": dbs,
            "other_files": dict(sorted(folders.items(), key=lambda kv: -kv[1]["bytes"]))}


def _mb(n: int) -> str:
    return "%.1f MB" % (n / 1e6)


def render(rep: Dict[str, Any]) -> str:
    lines = ["total %s" % _mb(rep["total_bytes"])]
    for d in rep["databases"]:
        lines.append("%s  %s" % (_mb(d["bytes"]), d["file"]))
        for t in d.get("tables", [])[:12]:
            lines.append("    %10s  %s" % (_mb(t["bytes"]), t["name"]))
        if d.get("core"):
            c = d["core"]
            lines.append("    core: %d nodes (%s sealed), %d versions (%s sealed, %d of them "
                         "deltas in %s, %d with a file), versions a node: median %d, p90 %d, max %d"
                         % (c["nodes"], _mb(c["node_sealed_bytes"]), c["versions"],
                            _mb(c["version_sealed_bytes"]), c["version_deltas"],
                            _mb(c["version_delta_bytes"]), c["versions_with_file"],
                            c["versions_per_node"]["median"], c["versions_per_node"]["p90"],
                            c["versions_per_node"]["max"]))
        if d.get("lattice"):
            lat = d["lattice"]
            r = lat["replaced_versions"]
            lines.append("    lattice: replaced versions %d rows, %s (%s of it bodies); versions an "
                         "artifact: median %d, p90 %d, max %d"
                         % (r["rows"], _mb(r["bytes"]), _mb(r["body_bytes"]),
                            lat["versions_per_artifact"]["median"],
                            lat["versions_per_artifact"]["p90"], lat["versions_per_artifact"]["max"]))
            for t in lat["by_content_type"][:8]:
                lines.append("    %10s  %d rows  %s" % (_mb(t["bytes"]), t["rows"], t["content_type"]))
        if d.get("events"):
            ev = d["events"]
            lines.append("    event log: %.1f days" % ev["span_days"])
            for e in ev["by_name"][:8]:
                lines.append("    %10s  %d rows  %s" % (_mb(e["payload_bytes"]), e["rows"], e["name"]))
    for name, v in rep["other_files"].items():
        lines.append("%s  %s/ (%d files)" % (_mb(v["bytes"]), name, v["files"]))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Where a node's stored bytes go (sizes only).")
    ap.add_argument("data_dir")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    rep = report(args.data_dir)
    print(json.dumps(rep, indent=2) if args.json else render(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
