"""The Mantle whitepaper's measured figures (section 11), in one run: key release, then recall.

`bench_recall` measures search (fixed overhead, each arm, results returned, query terms, scope),
write latency through the chokepoint, light-cone resolve against grant count, revocation to
effect, event fan-out and store size per artifact; its rows are this run's `recall`. The rest of
this docstring is the key release, Mantle's side of a collection-key release.

`OracleService.get_or_create_collection_key` over `ThresholdMasterKeyStore`, as a signed-in
person's read opens a collection's content key:

* cold: the key cache and the requester's verdict memo are empty (as after their time-to-live).
  The open reads this node's share row from the lattice, unwraps it under the KEK, asks the
  custodian for Origin's share, recombines the two, checks the key check value, and checks the
  collection's Add seal.
* warm: the same open again, served from the key cache on the requester's memoized verdict, with
  the Add seal checked.

The parts are the production ones: a lattice file (`open_lattice`), the self-host KEK
(`LocalKeyProvider`, Fernet), Mantle's own RSA key for the Add seal, and the custody lock. Two are
held in process: Origin's share is served from memory, and the grant verifier allows. Origin's
leg of a cold release (its reach check and share release over HTTP) is measured in agience-origin
(`src/origin/tests/bench_whitepaper.py`, `release`), so a cold release end to end is the sum of
the two; a warm release asks Origin nothing.

Each measurement is the wall time of one call over `REPS` calls, one collection per call, after
one untimed open per collection; reported as median and 95th percentile (nearest rank) in
milliseconds, with the commit measured.

    python -m mantle.scripts.bench_whitepaper --out bench.json [--limit N]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

COLLECTIONS = 200
REPS = 200
READER = "alice"


def _stats(samples_ns: list) -> dict:
    ms = sorted(s / 1e6 for s in samples_ns)
    return {"n": len(ms), "median_ms": round(statistics.median(ms), 3),
            "p95_ms": round(ms[math.ceil(0.95 * len(ms)) - 1], 3)}


def _commit() -> str:
    root = Path(__file__).resolve().parents[3]
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                         check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=root,
                           capture_output=True, text=True, check=True).stdout.strip()
    return sha + ("-dirty" if dirty else "")


class _OriginShares:
    """Origin's share of each key, held in memory: `get_share` as the custodian client answers."""

    def __init__(self) -> None:
        self.shares: dict = {}

    def get_share(self, principal_id, *, credential=None, collection_id=None, artifact_id=None):
        s = self.shares.get(principal_id)
        return dict(s) if s else None


class _Escrow:
    def put_if_absent(self, name, sealed):
        raise RuntimeError("the bench writes no escrow object")

    def get(self, name):
        return None


class _Allow:
    def authorized(self, **_kw) -> bool:
        return True


def _peer_key(keys_dir: Path) -> None:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    from mantle.scripts.dev_init_keys import _RSA_BITS

    key = rsa.generate_private_key(public_exponent=65537, key_size=_RSA_BITS)
    (keys_dir / "mantle.private.pem").write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--out", type=Path, help="write the result JSON here as well as to stdout")
    ap.add_argument("--limit", type=int, default=0, help="recall over the first N files only (0: every file)")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "keys").mkdir()
        _peer_key(tmp_path / "keys")
        os.environ["KEYS_DIR"] = str(tmp_path / "keys")
        result = _run(tmp_path)

    from mantle.scripts import bench_recall
    result["recall"] = bench_recall.run(bench_recall.REPS, bench_recall.WARMUP,
                                        bench_recall.COLLECTIONS, args.limit)
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")


def _run(tmp_path: Path) -> dict:
    import pyrage
    from cryptography.fernet import Fernet

    from mantle.db import open_lattice
    from mantle.search.mantle import threshold_custody as tc
    from mantle.search.mantle.key_provider import LocalKeyProvider
    from mantle.search.mantle.oracle import (KeyPurpose, KeyRequest, OracleService,
                                             collection_key_id)
    from mantle.services.acting_principal import ForwardedCredential, acting_as

    db = open_lattice(str(tmp_path / "lattice.db"),
                      origin=os.getenv("MANTLE_ORIGIN") or os.getenv("EMBER_NODE_ID") or "mantle")
    kek = LocalKeyProvider(Fernet(Fernet.generate_key()))
    origin = _OriginShares()
    recipient = str(pyrage.x25519.Identity.generate().to_public())
    store = tc.ThresholdMasterKeyStore(kek, lambda: db, origin, recipient, _Escrow(),
                                       tc.CustodyLock(str(tmp_path / "lattice.db.custody.lock")))
    oracle = OracleService(store, grant_verifier=_Allow())

    collections = [f"C{i}" for i in range(COLLECTIONS)]
    keys = {}
    for cid in collections:
        kid = collection_key_id(cid)
        keys[cid] = os.urandom(32)
        row, origin_share, _escrow, _sealed = tc.split_key(kid, keys[cid], kek, recipient)
        db.artifacts.put_artifact(row)
        origin.shares[kid] = origin_share

    request = KeyRequest(requester_id=READER, purpose=KeyPurpose.GRANT, action="read")

    def _open(cid: str) -> int:
        start = time.perf_counter_ns()
        key = oracle.get_or_create_collection_key(READER, cid, request)
        took = time.perf_counter_ns() - start
        if key != keys[cid]:
            raise SystemExit(f"the release of {cid} returned another key")
        return took

    cold, warm = [], []
    with acting_as(READER, principal_type="user", source="request",
                   credential=ForwardedCredential("bench-token")):
        for cid in collections:            # one untimed open each: the Add seal is written
            _open(cid)
        for i in range(REPS):
            cid = collections[i % COLLECTIONS]
            oracle.forget_cache()
            store.forget_verdicts_of(None)
            cold.append(_open(cid))
            warm.append(_open(cid))

    return {"repo": "agience-mantle", "commit": _commit(),
            "script": "src/mantle/scripts/bench_whitepaper.py",
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "collections": COLLECTIONS,
            "key_release": {"cold": _stats(cold), "warm": _stats(warm)}}


if __name__ == "__main__":
    main()
