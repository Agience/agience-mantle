"""A restore refuses a copy given as the wrong store, or one that is not whole, before it writes
anything.

Each copy records which store it is (`backup.KINDS`): the lattice copy and the core's copy pass the
same key checks when both sets of keys are present, so without it a swapped pair restores, and the
node comes up with each store in the other's place. Each copy must also pass SQLite's
`quick_check`: a download cut short reads as a store until something reads the missing pages.
"""
from __future__ import annotations

import os
import sqlite3

import pytest

from mantle.services import backup
from mantle.services.backup import RestoreRefused


@pytest.fixture
def pair(tmp_path):
    keys = tmp_path / "keys"
    keys.mkdir()
    for name in ("encryption.key", "content.key", "core.key"):
        (keys / name).write_bytes(os.urandom(32))
    copies = {}
    for kind, names in (("lattice", backup.KEY_NAMES), ("core", backup.CORE_KEY_NAMES)):
        live = tmp_path / f"{kind}-live.db"
        c = sqlite3.connect(str(live))
        with c:
            c.execute("CREATE TABLE rows (id INTEGER PRIMARY KEY, body TEXT)")
            c.executemany("INSERT INTO rows (body) VALUES (?)",
                          [(f"{kind} row {n} " + "x" * 200,) for n in range(2000)])
        c.close()
        copies[kind] = backup.snapshot(live, tmp_path / f"{kind}-copy.db", keys_dirs=(keys,),
                                       key_names=names)
    return copies, keys, tmp_path


def test_each_copy_records_its_store(pair):
    copies, _, _ = pair
    assert backup.recorded_kind(copies["lattice"]) == "lattice"
    assert backup.recorded_kind(copies["core"]) == "core"


def test_a_swapped_pair_is_refused_and_nothing_is_written(pair):
    copies, keys, tmp = pair
    into = tmp / "restored"
    with pytest.raises(RestoreRefused, match="core store, given as the lattice"):
        backup.restore(copies["core"], keys, into, core=copies["lattice"])
    assert not into.exists()


def test_a_copy_taken_before_kinds_were_recorded_is_known_by_its_keys(pair):
    copies, keys, tmp = pair
    for path in copies.values():
        c = sqlite3.connect(str(path))
        with c:
            c.execute("DELETE FROM %s WHERE name = 'kind'" % backup.CHECK_TABLE)
        c.close()
    assert backup.recorded_kind(copies["core"]) == "core"
    with pytest.raises(RestoreRefused, match="given as the lattice"):
        backup.restore(copies["core"], keys, tmp / "restored", core=copies["lattice"])


def test_a_copy_cut_short_is_refused_and_nothing_is_written(pair):
    copies, keys, tmp = pair
    cut = tmp / "cut.db"
    data = copies["lattice"].read_bytes()
    cut.write_bytes(data[: len(data) // 2])
    into = tmp / "restored"
    with pytest.raises(RestoreRefused):
        backup.restore(cut, keys, into, core=copies["core"])
    assert not into.exists()


def test_the_right_pair_restores(pair):
    copies, keys, tmp = pair
    env = backup.restore(copies["lattice"], keys, tmp / "restored", core=copies["core"])
    assert set(env) >= {"MANTLE_LATTICE_PATH", "MANTLE_CORE_PATH"}
    c = sqlite3.connect(env["MANTLE_CORE_PATH"])
    assert c.execute("SELECT count(*) FROM rows").fetchone()[0] == 2000
    c.close()
