"""A shard that sets MANTLE_LEXICAL_BODY=full finds a body by any word it holds, the last word of a
20,000-word transcript included. The default (offer) indexes the body's projection, so the setting is
how a deployment says its bodies must be found whole; an unknown value is refused, not guessed."""
from __future__ import annotations

import time

import pytest

from mantle.search.ingest import pipeline_unified as pu

from .test_a_hyphenated_word_is_found_by_its_parts import _found, _note
from .test_there_is_no_promotion_state import USER, real_node
from mantle.services.acting_principal import acting_as
from mantle.services import workspace_service as ws

WORKSPACE_CT = "application/vnd.agience.workspace+json"


def _transcript(words: int, last: str) -> str:
    """Speech-like text from a few thousand distinct words, ending on `last`."""
    vocab = ["w%sx%s" % (chr(97 + i % 26), i) for i in range(3000)]
    common = ["the", "and", "so", "we", "then", "it", "was", "a", "of", "to"]
    out = [vocab[(i * 7919) % len(vocab)] if i % 3 == 0 else common[i % len(common)] for i in range(words - 1)]
    return " ".join(out + [last])


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


def test_full_hands_the_whole_body_to_the_lexical_arm_and_offer_does_not(monkeypatch):
    body = _transcript(400, "zephyrquartz")
    monkeypatch.setenv(pu.LEXICAL_BODY_ENV, "full")
    assert pu._fields_to_index({"title": "call", "content": body})["content"] == body
    monkeypatch.setenv(pu.LEXICAL_BODY_ENV, "offer")
    assert len(pu._fields_to_index({"title": "call", "content": body}).get("content", "")) < len(body)
    monkeypatch.delenv(pu.LEXICAL_BODY_ENV)
    assert pu.lexical_body() == "offer", "the default is unchanged"
    monkeypatch.setenv(pu.LEXICAL_BODY_ENV, "fulll")
    with pytest.raises(ValueError, match="MANTLE_LEXICAL_BODY"):
        pu.lexical_body()


async def test_a_20000_word_transcript_is_recalled_by_its_last_word(db, monkeypatch):
    monkeypatch.setenv(pu.LEXICAL_BODY_ENV, "full")
    with acting_as(USER, principal_type="user"):
        home = ws.create_container(db, USER, content_type=WORKSPACE_CT, name="Calls").id
    t0 = time.monotonic()
    aid = await _note(db, home, "Monday call", _transcript(20000, "zephyrquartz"))
    took = time.monotonic() - t0
    other = await _note(db, home, "Tuesday call", _transcript(300, "harbourline"))
    assert aid in await _found(db, "zephyrquartz")
    assert other not in await _found(db, "zephyrquartz")
    assert other in await _found(db, "harbourline")
    print(f"20,000-word write with the full body indexed: {took:.1f}s")
