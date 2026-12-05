"""The small chat server: OpenAI-style requests, tool steps, and sessions kept across requests."""
import json
import urllib.request

import pytest

pytest.importorskip("tokenizers")
import _tiny  # noqa: E402
from exealm.agent import ModelBackend, ScriptedBackend, SearchTool, TextLibrary, search_then_answer  # noqa: E402
from exealm.chat_format import chat_tokenizer  # noqa: E402
from exealm.serve import ChatService, serve  # noqa: E402


def post(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def test_server_answers_with_tool_steps():
    lib = TextLibrary([dict(id=1, title="BM25", text="BM25 ranks documents by term frequency.")])
    service = ChatService(lambda: ScriptedBackend([search_then_answer] * 4), [SearchTool(lib)])
    httpd = serve(service, port=0)
    port = httpd.server_address[1]
    try:
        out = post(port, dict(messages=[dict(role="user", content="what ranks documents by term frequency?")]))
        assert out["choices"][0]["message"]["content"] == "From the library: BM25"
        assert out["steps"][0]["tool_call"]["name"] == "search" and out["steps"][1]["role"] == "tool"
        health = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10).read())
        assert health["ok"]
        with pytest.raises(urllib.error.HTTPError):
            post(port, dict(messages=[dict(role="robot", content="x")]))
    finally:
        httpd.shutdown()


def test_server_continues_a_cached_session(tmp_path):
    tok = chat_tokenizer(_tiny.tokenizer(tmp_path))
    m = _tiny.model(tok.get_vocab_size())
    made = []

    def factory():
        made.append(ModelBackend(m, tok, window=16, max_new_tokens=4, temperature=0))
        return made[-1]

    service = ChatService(factory, [], sessions=2)
    httpd = serve(service, port=0)
    port = httpd.server_address[1]
    try:
        first = [dict(role="user", content="red")]
        a = post(port, dict(messages=first))
        reply = a["choices"][0]["message"]
        b = post(port, dict(messages=first + [reply, dict(role="user", content="blue")]))
        assert len(made) == 1 and b["usage"]["tokens_read"] > 0      # the same backend, continued
        post(port, dict(messages=[dict(role="user", content="green")]))
        assert len(made) == 2                                          # a new conversation, a new session
    finally:
        httpd.shutdown()
