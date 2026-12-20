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


async def test_a_file_that_does_not_open_is_named_and_the_call_reads_the_same_each_run(
        db, tmp_path, monkeypatch, capsys):  # noqa: F811
    _, broken = _old_store_files(monkeypatch)
    await _home_with_a_file(db, ANN, b"fine")
    _, lost = await _home_with_a_file(db, BOB, b"lost")
    broken.add(_ref(db, lost))
    secret = os.urandom(32)
    tier = _Tier()
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret, blobs=lambda: tier)
    monkeypatch.setattr(migration, "_start", lambda: db)
    monkeypatch.setattr("mantle.core.router.get_core", lambda: core)

    for run in ("first", "second"):
        assert migration.main(["--all"]) == 0, run
        lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.strip()]
        per = {x["person"]: x for x in lines if "person" in x}
        assert per[ANN]["ok"] is True and per[BOB]["unopened_files"] == 1, run
        assert list(per[BOB]["unopened_files_why"]) == [lost], run
        total = lines[-1]["total"]
        assert (total["ok"], total["unopened_files"], total["not_ok"]) == (True, 1, []), run
    assert list(core.store.unopened_files()) == [lost]
    core.store.close()


async def test_a_file_whose_bytes_this_node_cannot_reach_is_left_and_the_run_is_ok(db, tmp_path,  # noqa: F811
                                                                                   monkeypatch):
    # A restored copy holds the data but not the object store its files live in.
    import mantle.services.content_service as cs
    held, _ = _old_store_files(monkeypatch)
    _, far = await _home_with_a_file(db, BOB, b"far away")
    gone = _ref(db, far)
    get = cs.get_bytes_decrypted

    def unreachable(content_key, owner_id, *, cas_ref=None, **kw):
        if cas_ref == gone:
            raise cs.ContentStoreUnavailable("not in this node's local content tier and no object-store address")
        return get(content_key, owner_id, cas_ref=cas_ref, **kw)
    monkeypatch.setattr(cs, "get_bytes_decrypted", unreachable)
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret, blobs=lambda: _Tier())
    rep = migration.migrate_all(db, core)[BOB]
    assert rep.ok and rep.files_left == 1 and rep.unopened_files == [], rep.as_dict()
    assert core.store.node(far) is not None and not core.store.node(far).content_ref
    core.store.close()


@pytest.mark.parametrize("why, left", [("no key here", True), ("no bytes here", True), ("no grant here", True),
                                       ("broken envelope", False), ("opens here", None)])
async def test_a_node_sealed_under_a_key_this_node_lacks_is_left_and_any_other_stays_a_failure(
        db, tmp_path, monkeypatch, why, left):  # noqa: F811
    # A restored copy holds the data but not the keys its bodies are sealed under, nor the object
    # store a body kept as bytes lives in.
    from mantle.db import doc_boundary, lattice_api
    from mantle.search.mantle.custody import MasterKeyMissing
    from mantle.services.content_service import ContentStoreUnavailable
    from mantle.db.doc_boundary import ContentDecryptionError
    from mantle.search.mantle.oracle import GrantDenied
    _old_store_files(monkeypatch)
    home, _ = await _home_with_a_file(db, BOB, b"photo")
    listed, opened = lattice_api.decrypt_listed, doc_boundary.decrypt_artifact_content

    def sealed(d):
        if d.get("id") == home:
            d["content_encrypted"] = True
            return
        listed(d)

    def strict(d, strict=True):
        if d.get("id") == home and why == "opens here":
            # The list read left it sealed; the single read opens it (B-8991).
            d["content"], d["content_encrypted"] = "photo", False
            return
        if d.get("id") == home:
            cause = {"no key here": MasterKeyMissing("no master key"),
                     "no bytes here": ContentStoreUnavailable("not in this node's local content tier"),
                     # A linked node the person holds no read grant on (B-8991, the copy's last four).
                     "no grant here": GrantDenied("holds no 'read' grant reaching it"),
                     }.get(why, ValueError("bad tag"))
            # The read wraps what it met, as _decrypt_body does under strict (B-8991).
            raise ContentDecryptionError("could not be read") from cause
        return opened(d, strict=strict)
    monkeypatch.setattr(lattice_api, "decrypt_listed", sealed)
    monkeypatch.setattr(doc_boundary, "decrypt_artifact_content", strict)
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret, blobs=lambda: _Tier())
    rep = migration.migrate_all(db, core)[BOB]
    if left is None:
        assert (rep.nodes_left, rep.unopened) == ([], []), rep.as_dict()
        assert rep.ok and core.store.node(home) is not None, rep.as_dict()
    else:
        assert (rep.nodes_left, rep.unopened) == (([home], []) if left else ([], [home])), rep.as_dict()
        assert rep.ok is left, rep.as_dict()
        # The report names why a node did not open, down its read's cause chain (B-8991).
        assert rep.as_dict()["unopened_why"] == ({} if left else {
            home: "ContentDecryptionError: could not be read <- ValueError: bad tag"}), rep.as_dict()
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


async def test_each_committed_batch_prints_how_far_the_person_s_run_has_got(db, tmp_path, monkeypatch,  # noqa: F811
                                                                             capsys):
    """A run stopped at a time limit has printed one line per committed batch, so the caller sees
    its progress: the person, the nodes done so far and the nodes in all."""
    _old_store_files(monkeypatch)
    await _home_with_a_file(db, ANN, b"ann's photo")
    monkeypatch.setattr(migration, "BATCH", 1)
    core = Core(Store(str(tmp_path / "core.db")), lambda: b"k" * 32, blobs=lambda: _Tier())
    rep = migration.migrate_all(db, core)[ANN]
    said = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
    done = [x["nodes_done"] for x in said if x.get("person") == ANN]
    assert done == list(range(1, rep.nodes + 1)), said
    assert {x["nodes"] for x in said if x.get("person") == ANN} == {rep.nodes}
    core.store.close()
