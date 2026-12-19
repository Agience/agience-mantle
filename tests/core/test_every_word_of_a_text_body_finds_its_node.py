"""Every word of a text body finds its node on the core: a 150-word and a 20,000-word text are each
found by every distinct word they hold, a rewrite of the body drops the words it no longer holds,
a body that is not text is not read as words, and a node written before bodies were indexed is
found by its words once `mantle.system.index_core_bodies` has run."""
from __future__ import annotations

import os
import random

import pytest

from mantle.core.reach import Reach
from mantle.core.search import body_text, search_key
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.search.mantle.sse.blind_tokens import FIELD_CONTENT, blind_tokens_for_terms
from mantle.search.mantle.sse.tokenizer import tokenize
from mantle.system.index_core_bodies import index_core_bodies

LETTERS = "abcdefghijklmnopqrstuvwxyz"


def _text(words: int, seed: int) -> str:
    """`words` words of made-up text, about three in four distinct, with case and punctuation."""
    rnd = random.Random(seed)
    vocab = ["".join(rnd.choice(LETTERS) for _ in range(rnd.randint(4, 11)))
             for _ in range(max(8, words * 3 // 4))]
    out = []
    for i in range(words):
        w = rnd.choice(vocab) if i % 4 == 3 else vocab[i * 3 // 4 % len(vocab)]
        out.append(w.capitalize() + "." if i % 17 == 0 else w)
    return " ".join(out)


@pytest.fixture
def world(tmp_path):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    yield core, core.session("ann"), search_key(secret)
    core.store.close()


def _held(core, nid):
    return {t for (t,) in core.store.connect().execute(
        "SELECT token FROM postings WHERE node_id = ?", (nid,))}


def _found(core, key, word, nid):
    return nid in [n for n, _ in core.index.query(key, word, Reach(core.store, "ann").visible,
                                                    limit=50)]


def test_a_150_word_text_is_found_by_every_word_it_holds(world):
    core, s, _ = world
    text = _text(150, seed=1)
    nid = s.create(content_type="text/markdown", context={"title": "Short note"},
                   content=text)["id"]
    other = s.create(content_type="text/markdown", context={"title": "Other note"},
                     content="nothing shared here")["id"]
    words = sorted({w.strip(".") for w in text.split()})
    assert len(words) >= 90
    for w in words:
        hits = [h["id"] for h in s.search(w)]
        assert nid in hits, f"{w!r} does not find its node"
        assert other not in hits


def test_a_20000_word_text_is_found_by_every_word_it_holds(world):
    core, s, key = world
    text = _text(20000, seed=2)
    nid = s.create(content_type="text/plain", context={"title": "Long text"}, content=text)["id"]
    terms = sorted(set(tokenize(text)))
    assert len(terms) > 10000
    # Every distinct term of the body is held for the node, under the content field.
    assert set(blind_tokens_for_terms(key, FIELD_CONTENT, terms)) <= _held(core, nid)
    # And each distinct word, asked alone, finds it.
    words = sorted({w.strip(".") for w in text.split()})
    missed = [w for w in words if not _found(core, key, w, nid)]
    assert missed == []
    # The search route's own path answers a sample of them the same way.
    for w in random.Random(3).sample(words, 50):
        assert nid in [h["id"] for h in s.search(w)]


def test_a_rewrite_of_the_body_drops_the_words_it_no_longer_holds(world):
    core, s, key = world
    nid = s.create(content_type="text/markdown", context={"title": "Draft"},
                   content="periwinkle lantern")["id"]
    assert _found(core, key, "periwinkle", nid)
    s.update(nid, content="saffron harbour")
    assert not _found(core, key, "periwinkle", nid)
    assert _found(core, key, "harbour", nid)
    s.update(nid, context={"title": "Final"})                  # a field-only write keeps the body's
    assert _found(core, key, "saffron", nid) and _found(core, key, "final", nid)


def test_a_body_that_is_not_text_is_not_read_as_words(world):
    core, s, key = world
    nid = s.create(content_type="application/json", context={"title": "Settings"},
                   content='{"colour": "vermilion"}')["id"]
    assert not _found(core, key, "vermilion", nid)
    assert _found(core, key, "settings", nid)
    assert body_text("text/plain", None) == "" and body_text("text/plain", b"x") == ""


def test_a_node_indexed_before_bodies_is_found_by_its_words_after_the_migration(world):
    core, s, key = world
    nid = s.create(content_type="text/markdown", context={"title": "Old note"},
                   content="obsidian marmalade")["id"]
    plain = s.create(content_type="application/json", context={"title": "Old data"},
                     content="{}")["id"]
    core.index.put(key, nid, {"title": "Old note"})              # as a node written before
    assert not _found(core, key, "obsidian", nid)
    assert index_core_bodies(core, dry_run=True)["indexed"] >= 1
    assert not _found(core, key, "obsidian", nid)                # a dry run writes nothing
    counts = index_core_bodies(core)
    assert counts["indexed"] >= 1 and counts["kept"] >= 1
    assert _found(core, key, "obsidian", nid) and _found(core, key, "note", nid)
    assert _found(core, key, "data", plain)
    assert index_core_bodies(core) == counts                     # idempotent
