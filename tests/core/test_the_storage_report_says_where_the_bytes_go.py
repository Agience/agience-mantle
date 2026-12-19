"""`system.storage_report` says where a node's stored bytes go, reading sizes and counts only: each
database's tables, a core store's nodes and replaced versions with their sealed bytes and versions
per node, and the other files by folder. It never prints a record's content."""
from __future__ import annotations

import json

from mantle.core.store import Node, Store
from mantle.system import storage_report


def _node(i, body):
    return Node(id="n%d" % i, root_id="n%d" % i, content_type="text/plain", created_at=1.0,
                updated_at=1.0, sealed=body, content_ref=None)


def test_the_report_counts_a_core_s_versions_and_the_files_beside_it(tmp_path, capsys):
    store = Store(str(tmp_path / "core.db"))
    secret = b"a private note nobody else reads"
    for i in range(3):
        store.put_node(_node(i, secret))
    for v in range(4):
        store.put_version(_node(0, secret), "v%d" % v)
    store.put_version(_node(1, secret), "v0")
    store.put_version(_node(2, secret), "d1", sealed=b"12345", base="v0")
    (tmp_path / "files").mkdir()
    (tmp_path / "files" / "blob").write_bytes(b"x" * 1000)

    rep = storage_report.report(str(tmp_path))
    [db] = [d for d in rep["databases"] if d["file"] == "core.db"]
    core = db["core"]
    assert (core["nodes"], core["versions"], core["nodes_with_versions"]) == (3, 6, 3)
    assert core["version_sealed_bytes"] == 5 * len(secret) + 5
    assert (core["version_deltas"], core["version_delta_bytes"]) == (1, 5)
    assert core["versions_per_node"]["max"] == 4
    assert rep["other_files"]["files"] == {"bytes": 1000, "files": 1}

    assert storage_report.main([str(tmp_path), "--json"]) == 0
    printed = capsys.readouterr().out
    assert json.loads(printed)["total_bytes"] >= 1000
    assert "private note" not in printed
    storage_report.main([str(tmp_path)])
    assert "private note" not in capsys.readouterr().out


def test_the_report_breaks_down_a_lattice_and_its_kept_events(tmp_path, capsys):
    import sqlite3
    conn = sqlite3.connect(str(tmp_path / "lattice.db"))
    conn.execute("CREATE TABLE vertex (id TEXT PRIMARY KEY, ct TEXT, content_ref TEXT, "
                 "root_id TEXT, doc TEXT)")
    conn.execute("CREATE TABLE kept_event (name TEXT, ts REAL, payload TEXT)")
    secret = "a private note nobody else reads"
    rows = [("v1", "text/plain", None, "r", {"state": "archived", "content": secret}),
            ("v2", "text/plain", None, "r", {"state": "archived", "content": secret,
                                             "parent_id": "v1"}),
            ("v3", "text/plain", None, "r", {"state": "live", "content": secret, "parent_id": "v2"}),
            ("g1", "application/vnd.agience.grant+json", None, "g1", {"state": "active"})]
    for i, ct, ref, root, doc in rows:
        conn.execute("INSERT INTO vertex VALUES (?, ?, ?, ?, ?)", (i, ct, ref, root, json.dumps(doc)))
    conn.executemany("INSERT INTO kept_event VALUES (?, ?, ?)",
                     [("artifact.updated", 0.0, secret), ("artifact.updated", 86400.0, secret)])
    conn.commit()
    conn.close()

    [db] = storage_report.report(str(tmp_path))["databases"]
    lat = db["lattice"]
    assert lat["replaced_versions"]["rows"] == 2
    assert lat["replaced_versions"]["body_bytes"] == 2 * len(secret)
    assert lat["versions_per_artifact"]["max"] == 3
    assert lat["by_content_type"][0]["content_type"] == "text/plain"
    assert {s["state"]: s["rows"] for s in lat["by_state"]}["archived"] == 2
    ev = db["events"]
    assert ev["by_name"] == [{"name": "artifact.updated", "rows": 2,
                              "payload_bytes": 2 * len(secret)}]
    assert ev["span_days"] == 1.0
    storage_report.main([str(tmp_path)])
    assert "private note" not in capsys.readouterr().out
