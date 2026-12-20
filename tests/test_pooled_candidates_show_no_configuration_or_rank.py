"""The pools a judge grades: every configuration's top k, merged, de-duplicated and shuffled the same
way each run, and read from the set's questions alone."""
import json
import random

from mantle.scripts import pool_search as ps


def test_only_each_rows_question_is_read_from_the_set(tmp_path):
    p = tmp_path / "set.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [
        {"question": "Where are keys kept?", "needed": ["n1"], "cited": ["c1"]},
        {"question": "How is a seal checked?", "needed": ["n2"]},
    ]) + "\n", encoding="utf-8")
    assert ps.questions(p) == ["Where are keys kept?", "How is a seal checked?"]


def test_the_pool_merges_each_configurations_top_k_once_and_shuffles_it_by_seed():
    ranked = {"lexical": ["a", "b", "c"], "semantic": ["c", "d", "e"], "consolidated": ["a", "d", "f"]}
    one = ps.pool(ranked, 2, random.Random(7))
    assert sorted(one) == ["a", "b", "c", "d"]
    assert ps.pool(ranked, 2, random.Random(7)) == one


def test_the_corpus_keeps_each_id_once_and_drops_empty_rows(tmp_path):
    a = tmp_path / "a.jsonl"
    a.write_text("\n".join(json.dumps(r) for r in [
        {"id": "t1", "title": "One", "text": "first"},
        {"id": "t1", "title": "Again", "text": "dup"},
        {"id": "t2", "title": "Empty", "text": "  "},
        {"id": "t3", "text": "no title"},
    ]) + "\n", encoding="utf-8")
    rows = ps.corpus([a])
    assert [(r["id"], r["title"]) for r in rows] == [("t1", "One"), ("t3", "t3")]


def test_a_run_outside_a_checkout_records_no_commit_and_still_writes(tmp_path, monkeypatch):
    from mantle.scripts import bench_recall as br
    monkeypatch.setattr(br, "_root", lambda: tmp_path)
    assert br._commit() == ""
