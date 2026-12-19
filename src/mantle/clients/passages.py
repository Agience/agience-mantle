"""What a writer embeds, and the model it embeds with (pharos design/retrieval.md, the semantic arm).

Mantle never embeds: a vector reaches the vector arm only from the writer of the text it
describes, and a query's from whoever asks. This is that writer's side, used by every client verb
of this package that writes or asks (`mantle-import`, `bench_recall`), so they embed one way:

* `passages(path, text)`: the spans a text is cut into, Markdown at its headings, Python at its
  top-level `def` and `class` lines, every section longer than PASSAGE_CHARS in windows of it.
* `context(path, text)`: what every passage of a file is embedded with, ahead of its own words:
  the words of the file's path and its lead paragraph. A small passage alone rarely says what its
  file is about; with this it does. Alone, it is the vector of the whole file.
* `Embedder`: the default static model, loaded once, and its `space_id`, which names the weights
  by their hash, so two machines with the same weights share a space. `Embedder.maybe()` is None
  where model2vec or its weights are missing: the writer then writes words only.

On bench_recall's 40 questions over this repository, hit@3: passages alone 15, one context vector
per file 27, passages each with their file's context 32 (B-9131).
"""
from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path
from typing import List, Optional, Tuple

MODEL = "minishlab/potion-base-8M"
#: The longest passage, in characters: a section longer than this is cut into windows of it.
PASSAGE_CHARS = 300
#: The longest lead paragraph a passage is embedded with.
LEAD_CHARS = 600

_SECTION = {".md": r"^#{1,6} ", ".py": r"^(?:async def|def|class) "}


def passages(path: str, text: str, size: int = PASSAGE_CHARS) -> List[Tuple[int, int]]:
    """(start, end) of each passage of `text`, in order, together covering it."""
    mark = _SECTION.get(Path(path).suffix)
    cuts = [0] + ([m.start() for m in re.finditer(mark, text, re.M) if m.start()] if mark else [])
    out = []
    for start, end in zip(cuts, cuts[1:] + [len(text)]):
        out += [(at, min(at + size, end)) for at in range(start, end, size)
                if text[at:min(at + size, end)].strip()]
    return out or [(0, len(text))]


def context(path: str, text: str) -> str:
    """The words of `path` (its ending dropped) and the lead paragraph of `text`: a Python file's
    docstring, else the text's opening up to its first blank line, at most LEAD_CHARS."""
    lead = text
    if path.endswith(".py"):
        try:
            lead = ast.get_docstring(ast.parse(text)) or ""
        except (SyntaxError, ValueError):
            lead = ""
    words = [w for w in re.split(r"[/\\_.\-]+", Path(path).with_suffix("").as_posix()) if w]
    return "%s. %s" % (" ".join(words), lead.split("\n\n")[0][:LEAD_CHARS].strip())


class Embedder:
    """The default model, loaded once; `self(texts)` gives one float32 row per text."""

    def __init__(self, model: str = MODEL) -> None:
        from model2vec import StaticModel
        import numpy as np
        self._model = StaticModel.from_pretrained(model)
        w = np.asarray(self._model.embedding)
        digest = hashlib.sha256(w.tobytes() + str(w.shape).encode() + str(w.dtype).encode())
        self.model_id = model
        self.space_id = f"model2vec:{model}:{digest.hexdigest()[:16]}"
        self.dim = int(w.shape[1])

    @classmethod
    def maybe(cls) -> Optional["Embedder"]:
        """An Embedder, or None where model2vec or the model's weights cannot be had."""
        try:
            return cls()
        except Exception:  # noqa: BLE001 - not installed, no weights and no network: words only
            return None

    def __call__(self, texts: List[str]):
        """One row per text, encoded in this process: model2vec's own pool, which it starts past
        ten thousand texts, leaves its pipes open in the caller."""
        import numpy as np
        return np.asarray(self._model.encode(list(texts), use_multiprocessing=False),
                          dtype=np.float32)

    def vector(self, text: str) -> Optional[dict]:
        """`text`'s vector in the shape a core write takes, or None for one that embeds to zero
        (words the model does not know name no direction)."""
        return (self.vectors([text]) or [None])[0]

    def vectors(self, texts: List[str]) -> List[dict]:
        """Each text's vector in the shape a core write takes, in order, leaving out each that
        embeds to zero (words the model does not know name no direction)."""
        return [{"values": [float(v) for v in row], "space_id": self.space_id,
                 "model_id": self.model_id}
                for row in self(texts) if float((row * row).sum()) > 1e-12]

    def of_file(self, path: str, text: str) -> List[dict]:
        """The vectors a file is written with: its context (`context`), then each passage
        (`passages`) with the context before it, so a question that matches one passage finds
        the file, and the file's own words place every passage."""
        lead = context(path, text)
        return self.vectors([lead] + [lead + "\n" + text[a:b] for a, b in passages(path, text)])
