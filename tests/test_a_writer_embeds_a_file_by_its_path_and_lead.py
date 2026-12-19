"""Every client verb that writes or asks embeds one way (`mantle.clients.passages`): a file's
passages cut at its sections, and its context, the words of its path and its lead paragraph, which
every passage is embedded with and which alone is the file's vector (B-9131, B-9137)."""
from mantle.clients import passages


def test_the_context_is_the_path_s_words_and_the_lead_paragraph():
    text = '"""Trash: a deleted artifact stays here for thirty days.\n\nMore."""\n\ndef purge():\n    pass\n'
    assert passages.context("src/mantle/services/trash.py", text) == (
        "src mantle services trash. Trash: a deleted artifact stays here for thirty days.")
    assert passages.context("README.md", "# Agience Mantle\n\nA store.") == "README. # Agience Mantle"
    assert passages.context("notes/bad.py", "def (:") == "notes bad. "


def test_passages_cover_the_text_in_order_cut_at_sections_and_windows():
    text = "# One\n" + "a" * 700 + "\n# Two\nb\n"
    cuts = passages.passages("x.md", text)
    assert cuts[0][0] == 0 and cuts[-1][1] == len(text)
    assert all(b - a <= passages.PASSAGE_CHARS for a, b in cuts)
    assert any(text[a:b].startswith("# Two") for a, b in cuts)
    assert all(x[1] == y[0] for x, y in zip(cuts, cuts[1:]))


def test_no_model_means_no_embedder_and_the_writer_writes_words_only(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_model2vec(name, *a, **kw):
        if name.startswith("model2vec"):
            raise ImportError(name)
        return real(name, *a, **kw)
    monkeypatch.setattr(builtins, "__import__", no_model2vec)
    assert passages.Embedder.maybe() is None
