"""`mantle-mcp` makes the vector a search needs: an agent sends only words, and the node never
embeds, so the stdio bridge adds the query's vector and space to each `search` call it passes on,
whether it serves the node in its own process or one running at `--url` (B-9137)."""
from __future__ import annotations

import io
import json

from mantle.scripts import mcp_stdio


class _Embedder:
    space_id = "test:query@1"

    def vector(self, text):
        return None if text == "zz" else {"values": [1.0, 0.0], "space_id": self.space_id,
                                          "model_id": "test"}


def _call(name, **args):
    return {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": args}}


def test_a_search_gains_its_query_s_vector_and_nothing_else_changes():
    out = mcp_stdio.with_vector(_call("search", query="the budget"), _Embedder())
    assert out["params"]["arguments"] == {"query": "the budget", "vector": [1.0, 0.0],
                                          "space_id": "test:query@1"}
    other = _call("get_artifact", artifact_id="a")
    assert mcp_stdio.with_vector(other, _Embedder()) == other
    given = _call("search", query="x", vector=[0.0, 1.0], space_id="s")
    assert mcp_stdio.with_vector(given, _Embedder()) == given, "a caller's own vector is kept"
    assert mcp_stdio.with_vector(_call("search", query="zz"), _Embedder()) == _call("search", query="zz")
    assert mcp_stdio.with_vector(_call("search", query="a"), None) == _call("search", query="a")
    batch = mcp_stdio.with_vector([_call("search", query="a"), other], _Embedder())
    assert "vector" in batch[0]["params"]["arguments"] and batch[1] == other


def test_with_a_url_each_line_goes_to_the_node_with_the_vector_and_each_answer_comes_back():
    sent = []

    def send(msg):
        sent.append(msg)
        return None if "id" not in msg else {"jsonrpc": "2.0", "id": msg["id"], "result": {}}
    stdin = io.StringIO(json.dumps(_call("search", query="the budget")) + "\n\nnot json\n"
                        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
    out = io.StringIO()
    assert mcp_stdio.forward(stdin, out, send, _Embedder()) == 0
    assert sent[0]["params"]["arguments"]["vector"] == [1.0, 0.0]
    answers = [json.loads(line) for line in out.getvalue().splitlines()]
    assert answers[0] == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert answers[1]["error"]["code"] == -32700
    assert len(answers) == 2, "a notification is answered with nothing"
