"""deploy/: the demo server's page, its chat answers with the library entries it read, Heliod-style tool calls,
streaming, the API key on /v1, the rate and queue limits, and the export of a fine-tune to a bf16 release folder."""
import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import asdict

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "deploy"))
sys.path.insert(0, os.path.dirname(__file__))
import app as A  # noqa: E402
from exealm.agent.library import TextLibrary  # noqa: E402
from exealm.serve_heliod import CodingService  # noqa: E402
from test_serve_heliod import Stand  # noqa: E402

ENTRIES = [dict(title="BM25", text="BM25 ranks documents by term frequency and inverse document frequency."),
           dict(title="Velocity Verlet", text="Velocity Verlet integrates Newton's equations, conserving energy well."),
           dict(title="Trie", text="A trie stores strings by their prefixes.")]


class Reader:
    """A stand-in chat model: answers with the first library entry's title it was shown, or "I do not know"."""

    def __init__(self):
        self.gen = dict(max_new_tokens=512, temperature=0.3, top_k=40)
        self.shown = []

    def reply(self, messages):
        self.shown.append(messages)
        tool = next((m["content"] for m in messages if m["role"] == "tool"), "")
        first = tool.split("\n", 1)[0].split("] ", 1)[-1] if "<|retrieved|>" in tool else None
        return dict(role="assistant", content=f"From the library: {first}." if first else "I do not know."), None


def post(port, path, body, headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req) as r:
        return r.headers.get("Content-Type"), r.read().decode()


@pytest.fixture
def server():
    chat = A.ChatDemo(Reader, TextLibrary(ENTRIES), k=2, model_id="exealm-test")
    app = A.App(chat, CodingService(Stand, "exealm-test"), dict(ckpt="test"), api_key=None, limiter=A.Limiter(0, 0))
    httpd = A.serve(app, port=0)
    yield app, httpd.server_address[1]
    httpd.shutdown()


def test_the_page_and_health(server):
    _, port = server
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
        page = r.read().decode()
        assert r.headers.get("Content-Type").startswith("text/html")
    assert "ExeaLM 3B with its library" in page and "trained by Exea Labs on 12B tokens; answers may be wrong" in page
    assert "Wikipedia, arXiv" in page
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
        h = json.loads(r.read())
    assert h["ok"] and h["ckpt"] == "test" and "may be wrong" in h["note"]


def test_the_page_call_answers_with_the_entries_it_read(server):
    app, port = server
    _, out = post(port, "/api/chat", dict(messages=[dict(role="user", content="How does BM25 rank documents?")]))
    r = json.loads(out)
    assert r["answer"] == "From the library: BM25." and r["sources"][0]["title"] == "BM25"
    assert r["sources"][0]["snippet"].startswith("BM25 ranks documents") and len(r["sources"]) <= 2
    _, out = post(port, "/api/chat", dict(messages=[dict(role="user", content="What is BM25?"),
                                                    dict(role="assistant", content="A ranking."),
                                                    dict(role="user", content="And a trie?")]))
    r = json.loads(out)
    assert r["answer"] == "From the library: Trie."                      # the last question is searched
    with pytest.raises(urllib.error.HTTPError) as e:
        post(port, "/api/chat", dict(messages=[dict(role="assistant", content="hi")]))
    assert e.value.code == 400


def test_v1_chat_tools_and_streaming(server):
    _, port = server
    _, out = post(port, "/v1/chat/completions", dict(messages=[dict(role="user", content="Velocity Verlet?")]))
    r = json.loads(out)
    assert r["object"] == "chat.completion" and r["choices"][0]["message"]["content"] == \
        "From the library: Velocity Verlet." and r["sources"][0]["title"] == "Velocity Verlet"
    tools = [dict(type="function", function=dict(name="read", parameters={}))]
    _, out = post(port, "/v1/chat/completions", dict(messages=[dict(role="user", content="Check a.py.")], tools=tools))
    r = json.loads(out)
    assert r["choices"][0]["finish_reason"] == "tool_calls"
    assert r["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "bash"
    ctype, out = post(port, "/v1/chat/completions", dict(messages=[dict(role="user", content="Trie?")], stream=True))
    assert ctype == "text/event-stream"
    lines = [x[len("data: "):] for x in out.split("\n\n") if x.startswith("data: ")]
    assert lines[-1] == "[DONE]" and json.loads(lines[0])["choices"][0]["delta"]["content"] == "From the library: Trie."


def test_the_api_key_guards_v1_but_not_the_page():
    chat = A.ChatDemo(Reader, TextLibrary(ENTRIES), model_id="t")
    httpd = A.serve(A.App(chat, None, {}, api_key="sekret", limiter=A.Limiter(0, 0)), port=0)
    port = httpd.server_address[1]
    try:
        body = dict(messages=[dict(role="user", content="BM25?")])
        with pytest.raises(urllib.error.HTTPError) as e:
            post(port, "/v1/chat/completions", body)
        assert e.value.code == 401
        assert json.loads(post(port, "/v1/chat/completions", body, {"Authorization": "Bearer sekret"})[1])["sources"]
        assert json.loads(post(port, "/api/chat", body)[1])["answer"].startswith("From the library")
        with pytest.raises(urllib.error.HTTPError) as e:                  # no coding service: tool calls refused
            post(port, "/v1/chat/completions", dict(body, tools=[dict(type="function")]),
                 {"Authorization": "Bearer sekret"})
        assert e.value.code == 400
    finally:
        httpd.shutdown()


def test_limits_per_address_and_in_total():
    lim = A.Limiter(rate=2, queue=0)
    assert lim.enter("a", 0) is None and lim.enter("a", 1) is None
    assert lim.enter("a", 2)[0] == 429 and lim.enter("b", 2) is None      # another address is not limited
    assert lim.enter("a", 61.5) is None                                   # a minute later: allowed again
    busy = A.Limiter(rate=0, queue=1)
    assert busy.enter("x") is None and busy.enter("y")[0] == 503
    busy.leave()
    assert busy.enter("y") is None


def test_export_to_a_bf16_release_folder_that_loads(tmp_path):
    import _tiny
    from exealm.hub import load_ckpt
    import export as E
    tok = _tiny.tokenizer(tmp_path)
    model = _tiny.model(tok.get_vocab_size())
    run = tmp_path / "run"
    run.mkdir()
    torch.save(dict(model=model.state_dict(), opt=None, step=7, cfg=asdict(model.cfg), kind="tonn",
                    specs=getattr(model, "specs", None)), run / "model.pt")
    (run / "tokenizer.json").write_text(tok.to_str())
    cfg = E.export(str(run), str(tmp_path / "out"))
    assert cfg["kind"] == "tonn" and cfg["step"] == 7 and cfg["dtype"] == "bf16"
    assert (tmp_path / "out" / "tokenizer.json").exists()
    from safetensors.torch import load_file
    w = load_file(str(tmp_path / "out" / "model.safetensors"))
    params = {n for n, _ in model.named_parameters()}
    assert all(w[k].dtype == torch.bfloat16 for k in params if w[k].is_floating_point())
    loaded, tok_path, _ = load_ckpt(str(tmp_path / "out"))
    assert tok_path.endswith("tokenizer.json")
    x = torch.randint(0, tok.get_vocab_size(), (2, 16))
    with torch.no_grad():
        a, b = model(x)[0], loaded(x)[0]
    assert (a - b).abs().max() < 0.1 * a.abs().max() + 0.05                # bf16 weights: close, not equal


def test_cors_preflight_headers_and_sources_for_another_site(server):
    app, port = server
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", method="OPTIONS",
                                 headers={"Origin": "https://site.example", "Access-Control-Request-Method": "POST"})
    with urllib.request.urlopen(req) as r:
        assert r.status == 204 and r.headers["Access-Control-Allow-Origin"] == "*"
        assert r.headers["Access-Control-Allow-Methods"] == "GET, POST, OPTIONS"
        assert r.headers["Access-Control-Allow-Headers"] == "Content-Type, Authorization"
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", headers={
        "Content-Type": "application/json", "Origin": "https://site.example"},
        data=json.dumps(dict(messages=[dict(role="user", content="What is BM25?")])).encode())
    with urllib.request.urlopen(req) as r:
        assert r.headers["Access-Control-Allow-Origin"] == "*"
        body = json.loads(r.read())
    src = body["sources"][0]
    assert src["title"] == "BM25" and src["text"].startswith("BM25 ranks documents") and "choices" in body
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
        assert r.headers["Access-Control-Allow-Origin"] == "*"
    app.cors_origin = "https://site.example"
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
        assert r.headers["Access-Control-Allow-Origin"] == "https://site.example" and r.headers["Vary"] == "Origin"
    app.cors_origin = None
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
        assert r.headers.get("Access-Control-Allow-Origin") is None



class WordReranker:
    """A stand-in re-ranker: a passage scores the number of the question's words it holds."""

    def scores(self, question, passages):
        q = set(question.lower().replace("?", "").split())
        return [float(len(q & set(p.lower().split()))) for p in passages]


def test_paragraphs_split_long_entries_and_keep_the_title():
    e = dict(title="T", source="Wikipedia", url="u", text="Short.\n" + "A sentence here. " * 80 +
             "\nLast part is long enough to stand on its own as a paragraph of the entry, more than the minimum.")
    ps = A.paragraphs(e, max_chars=300)
    assert len(ps) >= 4 and all(len(p["text"]) <= 300 for p in ps[:-1])
    assert all(p["title"] == "T" and p["source"] == "Wikipedia" and p["url"] == "u" for p in ps)
    assert ps[0]["text"].startswith("Short. A sentence here.")                # a short paragraph joins the next


def test_the_reranker_picks_the_best_paragraphs_at_most_two_a_title():
    pad = " This sentence pads the paragraph past the length at which short paragraphs are joined to the next one."
    cands = [dict(title="Okapi BM25", source="Wikipedia", text="BM25 ranks documents by term frequency." + pad +
                  "\n\nIt was developed at City University." + pad + "\n\nBM25 ranks documents with inverse "
                  "document frequency." + pad),
             dict(title="Cats", source="library", text="Cats sleep a lot." + pad),
             dict(title="BM25 at scale", source="arXiv", text="We rank documents with BM25 at billion scale." + pad)]
    best = A.rerank("How does BM25 rank documents?", cands, WordReranker(), k=3)
    assert sorted(b["title"] for b in best) == ["BM25 at scale", "Okapi BM25", "Okapi BM25"]   # two a title at most
    assert not any(b["text"].startswith("It was developed") for b in best) and all("score" in b for b in best)
    assert [b["score"] for b in best] == sorted([b["score"] for b in best], reverse=True)
    s = A.MergedSearch(None, None, k=2, reranker=WordReranker())
    assert s.lib_k >= 8 and s.web_k >= 4                                       # more candidates for the re-ranker


def test_tidy_cuts_a_made_up_next_question_a_title_line_and_repeats():
    a = A.tidy("Ada Lovelace\nShe was a mathematician. She wrote the first program.\n\nShe was a mathematician.\n"
               "Q: What did she write?", titles=["Ada Lovelace"])
    assert a == "She was a mathematician. She wrote the first program."
    code = "```python\nx = 1\nx = 1\n```"
    assert A.tidy(code) == code                                            # code is left alone


def test_questions_about_the_model_search_for_exealm():
    assert A.search_query("Who built you?") == "Who built ExeaLM?"
    assert A.search_query("What is your architecture?") == "What is ExeaLM's architecture?"
    assert A.search_query("How do you compare to Qwen 9B?") == "How do ExeaLM compare to Qwen 9B?"
    assert A.search_query("Can you explain how BM25 works?") == "Can you explain how BM25 works?"   # left as it is


def test_tidy_keeps_unfenced_code_and_repairs_a_cut_code_block():
    code = "def f(s):\n    return s == s[::-1]\n\nIt checks a palindrome."
    assert A.tidy(code) == code
    cut = "Use read_csv:\n\n```python\nimport pandas as pd\n```\n\nThen pass encoding:\n\n```"
    assert A.tidy(cut).endswith("```\n\nThen pass encoding:")                 # the empty last block dropped
    assert A.tidy("Read it like this:\n\n```python\nimport pandas as pd\ndf = pd.read_csv(p)").endswith("\n```")


def test_a_weak_second_passage_is_left_out():
    pad = " This sentence pads the paragraph past the length at which short paragraphs are joined to the next one."
    cands = [dict(title="BM25", text="bm25 rank documents query" + pad), dict(title="Cats", text="cats" + pad)]
    class Far:
        def scores(self, q, ps):
            return [5.0 if "bm25" in p else -4.0 for p in ps]
    assert [b["title"] for b in A.rerank("bm25?", cands, Far(), k=2)] == ["BM25"]


def test_a_stall_is_not_an_answer():
    assert A.STALL.match("I'll use the search tool to find the answer to this question:")
    assert A.STALL.match("Let me search for that.") and A.STALL.match("I\u2019ll use the search tool:")
    assert not A.STALL.match("I'll use the search tool. BM25 ranks documents by term frequency and rarity.")
    assert not A.STALL.match("Retrieval-augmented generation combines a retriever with a generator.")


def test_code_keeps_its_lines():
    e = dict(title="is palindrome (Python)", kind="code", text="```python\ndef f(s):\n    return s == s[::-1]\n```")
    assert A.paragraphs(e)[0]["text"] == e["text"]


class Writer(Reader):
    """Reader that reports its answer word by word through on_text, as the streaming backend does."""

    on_text = None

    def reply(self, messages):
        msg, err = super().reply(messages)
        words = msg["content"].split(" ")
        for i in range(1, len(words) + 1):
            if self.on_text is not None:
                self.on_text(" ".join(words[:i]))
        return msg, err


def test_the_page_call_streams_sources_then_the_answer_as_it_is_written():
    chat = A.ChatDemo(Writer, TextLibrary(ENTRIES), k=2, model_id="exealm-test", max_tokens=8192, default_tokens=600)
    app = A.App(chat, None, dict(ckpt="test"), api_key=None, limiter=A.Limiter(0, 0))
    httpd = A.serve(app, port=0)
    try:
        ctype, out = post(httpd.server_address[1], "/api/chat",
                          dict(messages=[dict(role="user", content="How does BM25 rank documents?")], stream=True,
                               max_tokens=4000))
    finally:
        httpd.shutdown()
    assert ctype.startswith("text/event-stream")
    lines = [x[len("data: "):] for x in out.split("\n\n") if x.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    ev = [json.loads(x) for x in lines[:-1]]
    kinds = [e["type"] for e in ev]
    assert kinds[0] == "start" and kinds[1] == "sources" and kinds[-1] == "done" and kinds.count("delta") >= 3
    assert "".join(e["text"] for e in ev if e["type"] == "delta") == "From the library: BM25."
    assert ev[1]["sources"][0]["title"] == "BM25" and ev[-1]["answer"] == "From the library: BM25."


def test_a_looping_answer_is_noticed():
    assert A.looping(list(range(100)) + list(range(60)) * 2)
    assert not A.looping(list(range(300)))


def test_streamed_generation_is_the_same_as_plain_generation():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
    import _tiny
    from exealm.infer import StreamSession
    for seed in range(3):
        m = _tiny.model(64, seed=seed)
        prompt = [3, 9, 4, 7, 1, 5] * 5 + list(range(10, 20))              # repeats, so guesses get used
        a, b, c = StreamSession(m, 32), StreamSession(m, 32), StreamSession(m, 32)
        for x in (a, b, c):
            x.feed(prompt)
        plain = a.generate(60, temperature=0, stop=[])[0]
        seen = []
        fast = A.stream_generate(b, 60, 0, None, [], on_ids=lambda ids: seen.append(len(ids)))
        slow = A.stream_generate(c, 60, 0, None, [], draft=0)
        assert fast == plain[:len(fast)] and slow == plain[:len(slow)]
        assert b.ids[0] == a.ids[0][:len(b.ids[0])]
        assert seen == sorted(seen) and seen[-1] == len(fast)


def test_lookup_drafts_what_followed_the_last_earlier_occurrence():
    look = A.Lookup([1, 2, 3, 4, 5, 9, 2, 3])
    assert look.draft(3) == [4, 5, 9]
    look.extend([7])
    assert look.draft(3) == []


def test_drift_into_unrelated_text_is_cut():
    ctx = "cosine similarity between two vectors dot product magnitude embeddings"
    a = ("Cosine similarity compares two vectors by their dot product over their magnitudes.\n\n```python\n"
         "def cos(a, b):\n    return dot(a, b)\n```\n\nIt suits embeddings, where the magnitude of the vectors "
         "does not matter.\n\nSionnx: Automatic Unit Test Generator for ONNX Conformance\nListing~\\ref{lst:x} gives "
         "an example of DepthToSpace with Numpy, a typical way in ONNX to define the reference algorithm.")
    out = A.cut_drift(a, ctx)
    assert out.endswith("does not matter.") and "```python" in out
    assert A.cut_drift("Paris is the capital of France.", "capital France") == "Paris is the capital of France."


def test_a_drifting_answer_is_stopped_while_it_is_written():
    seen = []
    watch = A.ChatDemo._watch("cosine similarity of two vectors", None, lambda kind, text: seen.append(text),
                              every=10, after=10)
    good = "Cosine similarity compares two vectors by the angle between them, using their dot product."
    assert not watch(good)
    drift = good + ("\n\nSionnx generates unit tests for ONNX conformance, reshaping tensors with numpy operators "
                    "and transposes in DepthToSpace reference algorithms.\n\nMore")
    assert watch(drift) and seen[-1] == drift
    stops = []
    out = A.stream_generate(_Fixed([5, 6, 7, 8]), 10, on_ids=lambda ids: stops.append(len(ids)) or len(ids) >= 2,
                            draft=0)
    assert out == [5, 6] and stops == [1, 2]


class _Fixed:
    """A stand-in session that predicts the next of a fixed list of tokens."""

    def __init__(self, toks):
        import torch
        self.toks, self.n, self.torch = toks, 0, torch

    def logits(self):
        x = self.torch.zeros(1, 16)
        x[0, self.toks[min(self.n, len(self.toks) - 1)]] = 1.0
        return x

    def feed(self, ids):
        self.n += len(ids)


def test_questions_about_the_model_get_its_about_entries():
    for q in ("Who built you?", "Do you have a library of tools or functions?", "Are you better than GPT-4?",
              "are you open source", "What is ExeaLM?", "what are your limits?"):
        assert A.about_me(q), q
    for q in ("Can you explain BM25?", "Can you write a Python function that checks palindromes?",
              "How does BM25 rank documents?", "What is the capital of Australia?"):
        assert not A.about_me(q), q
    about = [dict(title=t, text=t + " text") for t in ("ExeaLM 3B (this model)", "ExeaLM 3B against Qwen3.5-9B",
                                                        "The ExeaLM library", "Exea Labs", "What ExeaLM can do",
                                                        "ExeaLM as a coding agent")]
    assert [e["title"] for e in A.about_pick("How do you compare to Qwen?", about)][0] == "ExeaLM 3B against Qwen3.5-9B"
    s = A.MergedSearch(None, None, k=2, about=about)
    out = s.run(dict(query="Who built you?"))
    assert "Exea Labs" in out and [e["title"] for e in s.seen] == ["Exea Labs", "ExeaLM 3B (this model)"]
