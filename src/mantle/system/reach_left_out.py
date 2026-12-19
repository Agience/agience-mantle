"""What this node's digest of reach leaves out, by reason, against Origin's replica: read only.

The authority ledger compares this store's digest of reach with Origin's replica every interval
(`authority_ledger.verify_with_origin`). The digest leaves out a deny on a node deleted at Origin
and reach on a node only the core holds; a row left out here that Origin still holds reads as Origin
holding more. This prints, as one JSON line, this store's digest and counts, Origin's when it
answers, and each left-out class with its count and its first ids.

    python -m mantle.system.reach_left_out [--ids N]
"""
from __future__ import annotations

import argparse
import json
import sys


def report(db, custodian=None, ids: int = 20) -> dict:
    from mantle.db import reach_journal
    from mantle.services import authority_ledger as ledger

    mine = ledger.reach_digest(db)
    custodian = custodian or getattr(reach_journal._authority, "custodian", None)
    verify = getattr(custodian, "verify_reach", None)
    theirs = None
    if verify is not None:
        try:
            theirs = (verify(mine) or {}).get("replica")
        except Exception as exc:  # noqa: BLE001 — Origin not answering is said, not raised
            theirs = {"error": f"{type(exc).__name__}: {exc}"}
    left = ledger.reach_left_out(db)
    return {"here": mine, "origin": theirs,
            "left_out": {k: {"count": len(v), "ids": [str(i) for i in v[:ids]]} for k, v in left.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mantle.system.reach_left_out",
                                 description="What the digest of reach leaves out, by reason (read only).")
    ap.add_argument("--ids", type=int, default=20, help="ids printed per reason")
    args = ap.parse_args(argv)
    from mantle.core.migrate import _start
    from mantle.services import authority_ledger as ledger
    db = _start()
    try:
        ledger.install_for_cli()
    except Exception:  # noqa: BLE001 — no Origin to ask: this store's side alone
        pass
    print(json.dumps(report(db, ids=args.ids)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
