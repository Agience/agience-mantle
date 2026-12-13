"""`python -m mantle.core.migrate --all` runs the migration once for each person who holds a grant,
as that person: each person's nodes and files are on the core after one call. It prints one report
per person and a total, and exits 1, naming the person, when any person's file does not open. A
person whose run is refused is reported not ok with why, and the run goes on to the rest; a listed
row whose key the person may not hold drops its content and counts as unopened."""
from __future__ import annotations

import json
import os

import pytest

from mantle.core import migrate as migration
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.routers import artifacts_router as artifacts
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from ..test_a_client_cannot_forge_its_mint import _auth, db  # noqa: F401
from .test_a_file_moved_onto_the_core_opens_with_no_old_grant import (_bytes_request,
                                                                       _old_store_files, _Tier)

ANN, BOB = "u-ann", "u-bob"


async def _home_with_a_file(db, who, data):  # noqa: F811
    with acting_as(who, principal_type="user"):
        home = ws.create_container(db, who, name="Home").id
        init = await artifacts.upload_initiate(
            artifact_id=home, body=artifacts.UploadInitiateRequest(filename="f.bin",
                                                                   content_type="image/png",
                                                                   size=len(data)),
            auth=_auth(who, "user"), store_db=db)
        await artifacts.put_artifact_content(artifact_id=init["upload_id"],
                                             request=_bytes_request(data),
                                             auth=_auth(who, "user"), store_db=db)
    return home, init["upload_id"]


def _ref(db, node_id):  # noqa: F811
    ctx = db.artifacts.get_artifact(node_id)["context"]
    return (json.loads(ctx) if isinstance(ctx, str) else ctx)["content_cas_ref"]


async def test_one_call_moves_each_person_s_nodes_and_files(db, tmp_path, monkeypatch):  # noqa: F811
    _old_store_files(monkeypatch)
    ann_home, ann_file = await _home_with_a_file(db, ANN, b"ann's photo")
    bob_home, bob_file = await _home_with_a_file(db, BOB, b"bob's photo")
    secret = os.urandom(32)
    tier = _Tier()
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret, blobs=lambda: tier)
    reports = migration.migrate_all(db, core)
    assert set(reports) >= {ANN, BOB}
    assert all(r.ok for r in reports.values()), {p: r.as_dict() for p, r in reports.items()}
    assert core.session(ANN).bytes_of(ann_file)[0] == b"ann's photo"
    assert core.session(BOB).bytes_of(bob_file)[0] == b"bob's photo"
    assert core.store.node(ann_home) and core.store.node(bob_home)
    assert migration.summary(reports)["ok"] is True
    core.store.close()


async def test_a_file_that_does_not_open_fails_the_call_and_names_its_person(db, tmp_path,  # noqa: F811
                                                                             monkeypatch, capsys):
    _, broken = _old_store_files(monkeypatch)
    await _home_with_a_file(db, ANN, b"fine")
    _, lost = await _home_with_a_file(db, BOB, b"lost")
    broken.add(_ref(db, lost))
    secret = os.urandom(32)
    tier = _Tier()
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret, blobs=lambda: tier)
    monkeypatch.setattr(migration, "_start", lambda: db)
    monkeypatch.setattr("mantle.core.router.get_core", lambda: core)

    assert migration.main(["--all"]) == 1
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.strip()]
    per = {x["person"]: x for x in lines if "person" in x}
    assert per[ANN]["ok"] is True and per[BOB]["unopened_files"] == 1
    total = lines[-1]["total"]
    assert (total["ok"], total["unopened_files"], total["not_ok"]) == (False, 1, [BOB])
    core.store.close()


async def test_a_person_whose_run_is_refused_is_reported_and_the_rest_go_on(db, tmp_path,  # noqa: F811
                                                                           monkeypatch, capsys):
    from mantle.search.mantle.oracle import GrantDenied
    _old_store_files(monkeypatch)
    await _home_with_a_file(db, ANN, b"fine")
    await _home_with_a_file(db, BOB, b"refused")
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret, blobs=lambda: _Tier())
    monkeypatch.setattr(migration, "_start", lambda: db)
    monkeypatch.setattr("mantle.core.router.get_core", lambda: core)
    run = migration.migrate

    def refused_for_bob(db, core, person, **kw):  # noqa: F811
        if person == BOB:
            raise GrantDenied(f"principal {BOB} holds no 'read' grant reaching a collection")
        return run(db, core, person, **kw)

    monkeypatch.setattr(migration, "migrate", refused_for_bob)

    assert migration.main(["--all"]) == 1
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.strip()]
    per = {x["person"]: x for x in lines if "person" in x}
    assert per[ANN]["ok"] is True
    assert per[BOB]["ok"] is False and per[BOB]["error"].startswith("GrantDenied")
    total = lines[-1]["total"]
    assert (total["ok"], total["not_ok"]) == (False, [BOB])
    core.store.close()


def test_a_listed_row_whose_key_is_refused_drops_its_content_and_stays_flagged(monkeypatch):
    from mantle.db import doc_boundary
    from mantle.search.mantle.oracle import GrantDenied
    from mantle.services import content_crypto

    def refuse(*a, **kw):
        raise GrantDenied("no 'read' grant reaching the collection")

    monkeypatch.setattr(content_crypto, "decrypt_content", refuse)
    row = {"id": "a-1", "created_by": BOB, "content": "TUVDMQ==", "content_encrypted": True}
    doc_boundary._decrypt_body(row, strict=False)
    assert row["content"] is None and row["content_encrypted"] is True
    strict = dict(row, content="TUVDMQ==")
    with pytest.raises(GrantDenied):
        doc_boundary._decrypt_body(strict, strict=True)
