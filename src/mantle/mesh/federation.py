"""The mesh: two (or more) Ember shards, each a full local Ember/Mantle install with its own
ArcadeDB+Garage, holding a disjoint half of the corpus (partitioned by EMBER_SHARDS). Writes stay
local on each box — that is the write-scaling win. This module federates the read side: it fans out
to peers over their HTTP /health endpoint and merges the numbers so /status shows one universe.

Federation is metric-level and content-blind here (counts, ρ, curriculum) — no artifact bytes cross
the wire, so it is cheap and leaks nothing. Deeper federation (op.mesh.search across shards) builds
on the same peer list. Artifacts themselves reach other nodes by the digest sync in
`mantle.mesh.sync`, the one replication path.

Peers are configured out-of-band, never hardcoded:
    EMBER_PEERS = "http://<peer-host>:8091,http://…"   # comma-separated peer base URLs

This module runs in Ember's process (`ember.genesis`), and `EMBER_PEERS` is Ember's setting.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Any, Dict, List

# A peer's /health runs a metrics scan (several seconds on a large shard), so give it room and
# cache the aggregate briefly — /status polling must not re-hit the peer on every request.
_PEER_TIMEOUT = 20.0
_CACHE: Dict[str, Any] = {"ts": 0.0, "val": None}
_CACHE_TTL = 30.0


def peers() -> List[str]:
    raw = os.getenv("EMBER_PEERS", "") or ""
    return [p.strip().rstrip("/") for p in raw.split(",") if p.strip()]


def _get(url: str, *, timeout: float = _PEER_TIMEOUT) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def peer_stats(base: str, *, timeout: float = 6.0) -> Dict[str, Any]:
    """A peer's snapshot (its stats.json via /stats) — instant, no scan on the peer side. This is
    what the dashboard aggregates: N tiny snapshot reads, never N full-corpus scans."""
    try:
        d = _get(base + "/stats", timeout=timeout)
        d["peer"] = base
        d["reachable"] = "error" not in d
        return d
    except Exception as e:
        return {"peer": base, "reachable": False, "error": str(e)[:120]}


def peer_health(base: str, *, timeout: float = _PEER_TIMEOUT) -> Dict[str, Any]:
    """One peer's headline numbers (from its /health), tagged with the peer's address. Never raises
    — an unreachable peer returns {reachable: False} so the mesh view degrades, not crashes."""
    try:
        h = _get(base + "/health", timeout=timeout)
        w = h.get("worker") or {}
        return {"peer": base, "reachable": True, "status": h.get("status"),
                "artifacts": h.get("artifacts"), "rho": h.get("rho"),
                "worker_alive": w.get("alive"), "worker_age_s": w.get("age_s"),
                "recent_errors": w.get("recent_errors")}
    except Exception as e:
        return {"peer": base, "reachable": False, "error": str(e)[:120]}


def mesh_status(local_artifacts: int, *, local_rho: float | None = None) -> Dict[str, Any]:
    """Aggregate this shard + every configured peer into one universe view. `local_artifacts` is
    passed in (the caller already has the cheap count) so this stays a pure network fan-out."""
    now = time.time()
    if _CACHE["val"] is not None and (now - _CACHE["ts"]) < _CACHE_TTL:
        ps = _CACHE["val"]
    else:
        ps = [peer_health(b) for b in peers()]
        _CACHE["val"] = ps
        _CACHE["ts"] = now
    reachable = [p for p in ps if p.get("reachable")]
    peer_total = sum(int(p.get("artifacts") or 0) for p in reachable)
    return {
        "shards": 1 + len(ps),
        "peers": ps,
        "peers_reachable": len(reachable),
        "local_artifacts": int(local_artifacts or 0),
        "peer_artifacts": peer_total,
        "total_artifacts": int(local_artifacts or 0) + peer_total,
        "local_rho": local_rho,
    }

