"""`mantle-import` brings a person's first sources onto a shard, over the core API.

A folder's Markdown, text, PDF and Word files become nodes of one workspace, once: a second run makes
none, and a changed file is rewritten in place, its old words no longer finding it. A word deep inside
a 20,000-word file finds it, and a word on the last page of a PDF finds the PDF. A file it cannot read
is skipped and named, with why. A transcript appended line by line is searchable after each append, and
a second run with the same title appends to the same stream.
"""
from __future__ import annotations

import os
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mantle.clients.passages import Embedder
from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.main import app
from mantle.scripts import import_sources as imp

DEEP = "zephyrquill"


@pytest.fixture
def shard(tmp_path, monkeypatch):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", core)
    yield imp.Shard(TestClient(app))
    core.store.close()


def _found(shard, word):
    return {hit["id"] for hit in shard.get("/core/search", q=word)["items"]}


def _folder(root):
    (root / "sub").mkdir(parents=True)
    (root / ".hidden").mkdir()
    (root / "kickoff.md").write_text("We agreed to ship the lexical arm first.", encoding="utf-8")
    (root / "sub" / "call.txt").write_text("Budget review with the finance team.", encoding="utf-8")
    (root / ".hidden" / "skip.md").write_text("never imported", encoding="utf-8")
    (root / "data.json").write_text('{"not": "text"}', encoding="utf-8")
    words = [f"filler{chr(97 + i % 26)}{chr(97 + i // 26 % 26)}" for i in range(19_999)]
    (root / "long.md").write_text(" ".join(words[:19_990] + [DEEP] + words[19_990:]),
                                  encoding="utf-8")
    return root


def test_a_folder_imports_once_and_a_changed_file_is_rewritten(shard, tmp_path):
    folder = _folder(tmp_path / "notes")
    skipped = [("data.json", ".json is not a document it reads (.docx, .markdown, .md, .pdf, .txt)")]
    assert imp.import_folder(shard, folder) == {"made": 3, "rewritten": 0, "kept": 0, "skipped": skipped}
    assert imp.import_folder(shard, folder) == {"made": 0, "rewritten": 0, "kept": 3, "skipped": skipped}

    spaces = [n for n in shard.roots(imp.WORKSPACE) if n["context"].get("source")
              == f"folder:{folder.resolve()}"]
    assert len(spaces) == 1
    members = {n["context"]["title"]: n for n in shard.children(spaces[0]["id"])}
    assert set(members) == {"kickoff.md", "sub/call.txt", "long.md"}
    assert members["sub/call.txt"]["content_type"] == "text/plain"

    assert _found(shard, DEEP) == {members["long.md"]["id"]}
    assert members["kickoff.md"]["id"] in _found(shard, "lexical")

    (folder / "kickoff.md").write_text("We moved the launch to spring.", encoding="utf-8")
    assert imp.import_folder(shard, folder) == {"made": 0, "rewritten": 1, "kept": 2, "skipped": skipped}
    assert members["kickoff.md"]["id"] in _found(shard, "spring")
    assert members["kickoff.md"]["id"] not in _found(shard, "lexical")


def _pdf(path, pages):
    """A PDF of the given pages, each a list of lines, with a correct cross-reference table."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for lines in pages:
        text = "BT /F1 10 Tf 40 800 Td 12 TL " + " ".join("(%s) Tj T*" % ln for ln in lines) + " ET"
        objs.append("<< /Length %d >>\nstream\n%s\nendstream" % (len(text), text))
        objs.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Contents %d 0 R "
                    "/Resources << /Font << /F1 3 0 R >> >> >>" % len(objs))
        kids.append("%d 0 R" % len(objs))
    objs[1] = "<< /Type /Pages /Kids [%s] /Count %d >>" % (" ".join(kids), len(kids))
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i, body.encode("latin-1"))
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    path.write_bytes(out)


def _docx(path, paragraphs):
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join("<w:p><w:r><w:t>%s</w:t></w:r></w:p>" % p for p in paragraphs)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", '<w:document xmlns:w="%s"><w:body>%s</w:body></w:document>' % (w, body))


def test_pdf_and_word_files_import_as_their_text_and_an_unreadable_one_is_named(shard, tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    filler = ["the board keeps every ticket and its notes in one place"] * 60
    _pdf(folder / "report.pdf", [filler, filler, filler[:40] + ["deep on the last page " + DEEP]])
    _docx(folder / "minutes.docx", ["Minutes of the planning call", "We chose the vellumtree option."])
    (folder / "broken.pdf").write_bytes(b"not a pdf at all")
    (folder / "empty.docx").write_bytes(b"PK not a zip")

    counts = imp.import_folder(shard, folder)
    assert (counts["made"], counts["rewritten"], counts["kept"]) == (2, 0, 0)
    why = dict(counts["skipped"])
    assert set(why) == {"broken.pdf", "empty.docx"}
    assert why["broken.pdf"].startswith("the PDF does not parse")
    assert why["empty.docx"] == "not a Word .docx document"
    space = next(n for n in shard.roots(imp.WORKSPACE)
                 if n["context"].get("source") == f"folder:{folder.resolve()}")
    members = {n["context"]["title"]: n for n in shard.children(space["id"])}
    assert set(members) == {"report.pdf", "minutes.docx"}
    assert _found(shard, DEEP) == {members["report.pdf"]["id"]}
    assert _found(shard, "vellumtree") == {members["minutes.docx"]["id"]}

    again = imp.import_folder(shard, folder)
    assert (again["made"], again["rewritten"], again["kept"]) == (0, 0, 2), "an unchanged PDF is not read again"
    _docx(folder / "minutes.docx", ["We chose the copperleaf option instead."])
    assert imp.import_folder(shard, folder)["rewritten"] == 1
    assert _found(shard, "copperleaf") == {members["minutes.docx"]["id"]}
    assert not _found(shard, "vellumtree")


def test_a_transcript_is_searchable_as_it_is_appended(shard):
    first = imp.import_transcript(shard, "Standup", ["Alice: the parser is done.\n", "\n",
                                                     "Bob: tests next.\n"], flush_s=0)
    assert first["segments"] == 2
    assert first["id"] in _found(shard, "parser")

    again = imp.import_transcript(shard, "Standup", ["Alice: shipping the quokka build.\n"])
    assert again == {"id": first["id"], "segments": 1}
    assert first["id"] in _found(shard, "quokka")
    assert "parser" in shard.get(f"/core/nodes/{first['id']}")["content"]


def test_lines_are_sent_in_batches_no_larger_than_an_append_takes():
    batches = list(imp._batches((f"line {i}\n" for i in range(2500)), flush_s=3600))
    assert [len(b) for b in batches] == [1000, 1000, 500]


def _entry(role, content):
    import json
    return json.dumps({"type": role, "message": {"role": role, "content": content}}) + "\n"


def test_a_session_hook_appends_each_turn_once_and_its_words_are_found(shard, tmp_path):
    # B-9121: a repo that opts in (a Stop hook in its own .claude/settings.json) keeps each turn.
    t = tmp_path / "s.jsonl"
    t.write_text(_entry("user", "Where is the wombat config?")
                 + _entry("assistant", [{"type": "thinking", "thinking": "hidden musing"},
                                        {"type": "text", "text": "In settings, beside the marmot."},
                                        {"type": "tool_use", "name": "Read", "input": {"path": "x"}}])
                 + '{"type": "system"}\n', encoding="utf-8")
    hook = {"session_id": "s-1", "transcript_path": str(t), "cwd": str(tmp_path / "repo")}
    state = tmp_path / "state"
    got = imp.import_session(shard, hook, state)
    assert got["segments"] == 5
    assert got["id"] in _found(shard, "wombat") and got["id"] in _found(shard, "marmot")
    assert got["id"] not in _found(shard, "musing"), "thinking is not what was said"
    body = shard.get(f"/core/nodes/{got['id']}")["content"]
    assert "_(tools used: Read)_" in body and '"path"' not in body, "a tool by its name only"

    assert imp.import_session(shard, hook, state)["segments"] == 0, "nothing new: nothing sent"
    with open(t, "a", encoding="utf-8") as fh:
        fh.write(_entry("user", "And the quokka?") + '{"type": "user", "message": {"ro')
    again = imp.import_session(shard, hook, state)
    assert again == {"id": got["id"], "segments": 2}, "the half-written line waits for its turn"
    assert got["id"] in _found(shard, "quokka")


class _Embedder(Embedder):
    """`mantle.clients.passages.Embedder` with a model of three directions: a text about spending
    points one way, one about a canoe a second, any other text the third."""
    space_id = "test:import@1"
    model_id = "test"

    def __init__(self):
        self.seen = []

    def __call__(self, texts):
        self.seen += texts
        return np.asarray([[1.0, 0.0, 0.0] if "Spending" in t else
                           [0.0, 0.0, 1.0] if "canoe" in t.split("\n", 1)[-1] else
                           [0.0, 1.0, 0.0] for t in texts], dtype=np.float32)


def test_an_imported_file_carries_its_context_s_vector_and_a_query_vector_ranks_it(shard, tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "plan.md").write_text("# Spending\n\nThe budget is set in March.\n", encoding="utf-8")
    (notes / "trip.md").write_text("# Travel\n\nWe leave on Friday.\n", encoding="utf-8")
    embed = _Embedder()
    assert imp.import_folder(shard, notes, embed)["made"] == 2
    assert "plan. # Spending" in embed.seen, "a file is embedded by its path words and lead"
    found = shard.post("/core/search", {"q": "zzz", "vector": [0.9, 0.1, 0.0],
                                        "space_id": _Embedder.space_id})["items"]
    assert [hit["context"]["title"] for hit in found][:1] == ["plan.md"]
    assert found[0]["distance"] < found[1]["distance"]
    assert imp.import_folder(shard, notes, embed)["kept"] == 2, "an embedded file is kept"
    assert imp.import_folder(shard, notes)["kept"] == 2, "and kept by a run with no model"


def test_a_file_written_before_there_was_a_model_is_embedded_once_there_is(shard, tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "plan.md").write_text("# Spending\n\nThe budget is set in March.\n", encoding="utf-8")
    assert imp.import_folder(shard, notes)["made"] == 1
    assert imp.import_folder(shard, notes, _Embedder())["rewritten"] == 1
    found = shard.post("/core/search", {"q": "zzz", "vector": [1.0, 0.0, 0.0],
                                        "space_id": _Embedder.space_id})["items"]
    assert [hit["context"]["title"] for hit in found] == ["plan.md"]


def test_a_long_file_is_found_by_the_passage_a_question_matches(shard, tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "log.md").write_text("# Summer log\n\n" + "Rain again today.\n\n" * 60
                                  + "## Lake\n\nWe took the canoe out at dawn.\n", encoding="utf-8")
    (notes / "trip.md").write_text("# Travel\n\nWe leave on Friday.\n", encoding="utf-8")
    assert imp.import_folder(shard, notes, _Embedder())["made"] == 2
    found = shard.post("/core/search", {"q": "zzz", "vector": [0.0, 0.1, 0.9],
                                        "space_id": _Embedder.space_id})["items"]
    assert [hit["context"]["title"] for hit in found][:1] == ["log.md"]
    lead = {hit["context"]["title"]: hit["distance"] for hit in found}
    assert lead["log.md"] < lead["trip.md"], "its matching passage brings it ahead of a file with the same lead"
