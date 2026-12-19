"""The core's search (Pharos §24 "search is encrypted lexical"; retrieval.md §10, the fields).

A node's title, description, tags and text body are analysed by the store's one English pipeline
(`sse.tokenizer`: lowercase, ASCII-fold, possessive and Porter stems) and each term becomes an
HMAC blind token (`sse.blind_tokens`) under the custodian's search key, derived from `core.key`.
The store keeps tokens and node ids and never a word. A body is indexed under the content field
when it is text (`body_text`: a `text/*` node's string content), so every word of it finds its
node; a body held by reference, or one that is not text, is not. A stream's appended segments are
indexed under the same field, each as it arrives, in postings of their own that a rewrite of the
node leaves alone (`put_segment`), and once it is finalised its content replaces them
(`put_body`), indexed again at each update, so search follows the stream's text as it is now.

A query is analysed the same way. Recall answers membership: the nodes holding any of the query's
tokens, ordered by how many of its distinct terms each covers, then the nodes under a root the person
holds a grant on, then by id; no term frequency, no document length, no BM25. The index holds every
person's nodes, so a common title's matches from other people would otherwise fill the scan before
the person's own. Reach is asked of the hits a page returns only, so a query costs the postings it
touches and one verdict per hit, never a pass over everything the person reaches.
"""
from __future__ import annotations

import json
from typing import Callable, Dict, List, Optional, Set, Tuple

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from mantle.core.store import Store
from mantle.search.mantle.sse.blind_tokens import (FIELD_CONTENT, FIELD_DESCRIPTION, FIELD_TAGS,
                                                  FIELD_TITLE, blind_tokens_for_terms)
from mantle.search.mantle.sse.tokenizer import tokenize

#: The context fields indexed, by the key each is read from, and the blind-token field it is
#: blinded under. The body is indexed beside them, under FIELD_CONTENT.
FIELDS: Dict[str, str] = {"title": FIELD_TITLE, "description": FIELD_DESCRIPTION,
                          "tags": FIELD_TAGS}

SCHEMA = """
CREATE TABLE IF NOT EXISTS postings (
    token TEXT NOT NULL,
    node_id TEXT NOT NULL,
    PRIMARY KEY (token, node_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS postings_node ON postings (node_id);
CREATE TABLE IF NOT EXISTS stream_postings (
    token TEXT NOT NULL,
    node_id TEXT NOT NULL,
    PRIMARY KEY (token, node_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS stream_postings_node ON stream_postings (node_id);
"""

#: The most candidates one page reads before it stops looking for reachable hits.
SCAN = 2000


def search_key(secret: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
                info=b"agience-core search").derive(secret)


def _text(value) -> str:
    if isinstance(value, (list, tuple)):
        return " ".join(str(v) for v in value)
    return "" if value is None else str(value)


def body_text(content_type: Optional[str], content) -> str:
    """The text of a body the index reads: a `text/*` node's string content, else nothing."""
    if isinstance(content, str) and str(content_type or "").startswith("text/"):
        return content
    return ""


def tokens_of(key: bytes, context: Dict, body: str = "") -> List[str]:
    out: List[str] = []
    for name, field in FIELDS.items():
        out += blind_tokens_for_terms(key, field, tokenize(_text(context.get(name))))
    if body:
        out += blind_tokens_for_terms(key, FIELD_CONTENT, sorted(set(tokenize(body))))
    return sorted(set(out))


def query_tokens(key: bytes, text: str) -> List[List[str]]:
    """One group per distinct query term: the term's token in each indexed field and in a
    stream's segments."""
    groups = []
    for term in sorted(set(tokenize(text))):
        groups.append([blind_tokens_for_terms(key, f, [term])[0]
                       for f in (*FIELDS.values(), FIELD_CONTENT)])
    return groups


class Index:
    def __init__(self, store: Store) -> None:
        self.store = store
        self.store.connect().executescript(SCHEMA)

    def put(self, key: bytes, node_id: str, context: Dict, body: str = "") -> None:
        """Index `node_id`'s fields and `body` (`body_text`), replacing what was indexed for it."""
        cx = self.store.connect()
        cx.execute("DELETE FROM postings WHERE node_id = ?", (node_id,))
        cx.executemany("INSERT OR IGNORE INTO postings (token, node_id) VALUES (?, ?)",
                       [(t, node_id) for t in tokens_of(key, context, body)])

    def put_segment(self, key: bytes, node_id: str, text: str) -> None:
        """Add one appended segment's terms to `node_id`'s stream postings, keeping the rest."""
        self.store.connect().executemany(
            "INSERT OR IGNORE INTO stream_postings (token, node_id) VALUES (?, ?)",
            [(t, node_id) for t in set(blind_tokens_for_terms(key, FIELD_CONTENT, tokenize(text)))])

    def put_body(self, key: bytes, node_id: str, text: str) -> None:
        """Index `text` as `node_id`'s stream postings, replacing what was there."""
        cx = self.store.connect()
        cx.execute("DELETE FROM stream_postings WHERE node_id = ?", (node_id,))
        cx.executemany(
            "INSERT OR IGNORE INTO stream_postings (token, node_id) VALUES (?, ?)",
            [(t, node_id) for t in set(blind_tokens_for_terms(key, FIELD_CONTENT, tokenize(text)))])

    def drop(self, node_id: str) -> None:
        cx = self.store.connect()
        cx.execute("DELETE FROM postings WHERE node_id = ?", (node_id,))
        cx.execute("DELETE FROM stream_postings WHERE node_id = ?", (node_id,))

    def query(self, key: bytes, text: str, visible: Callable[[List[str]], List[str]],
              limit: int = 20, grantee: Optional[str] = None) -> List[Tuple[str, int]]:
        """Up to `limit` reachable nodes for `text`, each with how many query terms it covers,
        most first. `visible` is the request's reach (`Reach.visible`); among nodes of equal
        cover, those under a root where `grantee` holds a grant are read first."""
        groups = query_tokens(key, text)
        if not groups:
            return []
        cover: Dict[str, int] = {}
        cx = self.store.connect()
        for group in groups:
            marks = ",".join("?" * len(group))
            for (nid,) in cx.execute(
                    f"SELECT node_id FROM postings WHERE token IN ({marks}) UNION "
                    f"SELECT node_id FROM stream_postings WHERE token IN ({marks})", group + group):
                cover[nid] = cover.get(nid, 0) + 1
        near = self._under_roots_of(list(cover), grantee)
        ranked = sorted(cover.items(), key=lambda kv: (-kv[1], kv[0] not in near, kv[0]))[:SCAN]
        out: List[Tuple[str, int]] = []
        for at in range(0, len(ranked), limit * 2):
            part = ranked[at:at + limit * 2]
            keep = set(visible([nid for nid, _ in part]))
            out += [(nid, c) for nid, c in part if nid in keep]
            if len(out) >= limit:
                break
        return out[:limit]

    def _under_roots_of(self, ids: List[str], grantee: Optional[str]) -> Set[str]:
        """The nodes of `ids` whose root holds a node `grantee` has an active allow grant on. The
        grants are read for the candidates' roots only, so the query costs the same whatever the
        person holds."""
        if not grantee or not ids:
            return set()
        return {nid for (nid,) in self.store.connect().execute(
            "WITH c(id) AS (SELECT value FROM json_each(?)), "
            "r(root) AS (SELECT DISTINCT n.root_id FROM nodes n JOIN c ON n.id = c.id) "
            "SELECT n.id FROM nodes n JOIN c ON n.id = c.id WHERE n.root_id IN ("
            "SELECT r.root FROM r WHERE EXISTS (SELECT 1 FROM nodes h JOIN grants g "
            "ON g.resource = h.id WHERE h.root_id = r.root AND g.grantee = ? "
            "AND g.state = 'active' AND g.mask >= 512))", (json.dumps(ids), grantee))}


__all__ = ["FIELDS", "Index", "SCAN", "query_tokens", "search_key", "tokens_of"]
