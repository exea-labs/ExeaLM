"""deploy/websearch.py and the demo's merged search, with every HTTP call mocked: Wikipedia's search and introductions,
arXiv's Atom feed, Brave and Tavily behind their keys (off without), failures and timeouts that give nothing, the cache,
the merge of library and web into the best 3 (ties to Wikipedia), the entries in the trained format, sources with their
URLs, and answers cut at a sentence end."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "deploy"))
sys.path.insert(0, os.path.dirname(__file__))
import app as A  # noqa: E402
import websearch as W  # noqa: E402
from exealm.agent.library import TextLibrary  # noqa: E402

ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry><id>http://arxiv.org/abs/2401.00001v1</id><title>Okapi BM25
    revisited</title><summary>We study how BM25 ranks documents by term frequency.</summary></entry>
</feed>"""


def fake_net(calls):
    def get(url, headers=None, timeout=3.0):
        calls.append(url)
        if "wikipedia.org" in url and "list=search" in url and "srsearch=BM25&" in url:      # the specific terms
            return json.dumps(dict(query=dict(search=[dict(title="Okapi BM25")]))).encode()
        if "wikipedia.org" in url and "list=search" in url:
            return json.dumps(dict(query=dict(search=[dict(title="Tf-idf"), dict(title="Okapi BM25")]))).encode()
        if "wikipedia.org" in url and "prop=extracts" in url:
            return json.dumps(dict(query=dict(pages={
                "1": dict(title="Okapi BM25", extract="Okapi BM25 is a ranking function used by search engines to "
                                                      "rank documents by relevance to a query."),
                "2": dict(title="Tf-idf", extract="Tf-idf weighs a word by its frequency in a document.")}))).encode()
        if "export.arxiv.org" in url:
            return ATOM.encode()
        if "api.search.brave.com" in url:
            assert headers["X-Subscription-Token"] == "brave-key"
            return json.dumps(dict(web=dict(results=[dict(title="BM25 explained", url="https://x.example/bm25",
                                                          description="BM25 <b>ranks</b> documents.")]))).encode()
        raise OSError("no network in tests")
    return get


def test_wikipedia_and_arxiv_with_urls_and_a_polite_agent(monkeypatch):
    calls = []
    monkeypatch.setattr(W, "http_get", fake_net(calls))
    got = W.WebSearch(env={}).search("How does BM25 rank documents?", k=2)
    assert [(e["source"], e["title"]) for e in got] == [("Wikipedia", "Okapi BM25"), ("Wikipedia", "Tf-idf"),
                                                        ("arXiv", "Okapi BM25 revisited")]      # one entry per title
    assert got[0]["url"] == "https://en.wikipedia.org/wiki/Okapi_BM25" and got[2]["url"].startswith("http://arxiv")
    assert any("srsearch=bm25+rank+documents" in c for c in calls)        # the question's content words
    assert any("srsearch=BM25&" in c for c in calls)                       # and its specific term alone
    assert W.key_terms('How does the "gated delta rule" work in Mamba and H100 CUDA kernels?') == \
        ["gated delta rule", "Mamba", "H100"]
    assert W.key_terms("what is a trie?") == []
    assert "all%3Abm25+AND+all%3Arank" in [c for c in calls if "arxiv" in c][0]
    assert "ExeaLM-demo" in W.USER_AGENT and "@" not in W.USER_AGENT


def test_failures_and_slow_sources_give_nothing_and_the_cache_holds(monkeypatch):
    def boom(url, headers=None, timeout=3.0):
        raise TimeoutError("timed out")
    monkeypatch.setattr(W, "http_get", boom)
    assert W.WebSearch(env={}).search("BM25 ranking") == []
    calls = []
    monkeypatch.setattr(W, "http_get", fake_net(calls))
    web = W.WebSearch(env={})
    first = web.search("BM25 ranking")
    n = len(calls)
    assert web.search("bm25 ranking ") == first and len(calls) == n          # cached: no new requests

    def slow(url, headers=None, timeout=3.0):
        time.sleep(1.0)
        return fake_net([])(url, headers, timeout)
    monkeypatch.setattr(W, "http_get", slow)
    t0 = time.time()
    assert W.WebSearch(env={}, timeout=0.2).search("BM25 ranking") == []    # waits about the timeout, then gives up
    assert time.time() - t0 < 1.5


def test_brave_and_tavily_only_with_their_keys(monkeypatch):
    calls = []
    monkeypatch.setattr(W, "http_get", fake_net(calls))
    assert W.WebSearch(env={}).names == ["wikipedia_terms", "wikipedia", "arxiv"]
    web = W.WebSearch(env={"BRAVE_API_KEY": "brave-key"})
    assert web.names == ["wikipedia_terms", "wikipedia", "arxiv", "brave"]
    got = web.search("BM25 ranking", k=1)
    assert got[-1] == dict(title="BM25 explained", text="BM25 ranks documents.", source="Web",
                           url="https://x.example/bm25")
    posts = []

    def post(url, body, headers=None, timeout=3.0):
        posts.append((url, body))
        return json.dumps(dict(results=[dict(title="T", content="BM25 text", url="https://t.example")])).encode()
    monkeypatch.setattr(W, "http_post", post)
    web = W.WebSearch(env={"TAVILY_API_KEY": "tv-key"})
    assert web.names == ["wikipedia_terms", "wikipedia", "arxiv", "tavily"]
    assert web.search("BM25", k=1)[-1]["source"] == "Web"
    assert posts[0][1]["api_key"] == "tv-key"


class FakeWeb:
    names = ["wikipedia"]

    def __init__(self, results):
        self.results = results

    def search(self, query, k=3):
        return list(self.results)


def test_the_merge_keeps_the_best_three_ties_to_wikipedia():
    q = W.content_words("How does BM25 rank documents?")
    assert q == ["bm25", "rank", "documents"]
    cands = [dict(title="Trie", text="A trie stores strings.", source="library"),
             dict(title="BM25", text="BM25 is used to rank documents.", source="library"),
             dict(title="Okapi BM25", text="BM25 ranks documents; rank documents by relevance.", source="Wikipedia"),
             dict(title="BM25 note", text="On BM25 to rank documents.", source="arXiv"),
             dict(title="Okapi BM25", text="duplicate title", source="Web")]
    got = A.merge("How does BM25 rank documents?", cands, k=3)
    assert [e["source"] for e in got] == ["Wikipedia", "library", "arXiv"] and len(got) == 3
    papers = [dict(title=f"BM25 paper {i}", text="BM25 to rank documents.", source="arXiv") for i in range(4)]
    wiki = [dict(title="Okapi BM25", text="Okapi BM25 is a ranking function.", source="Wikipedia")]   # scores lower
    got = A.merge("How does BM25 rank documents?", papers + wiki, k=3)
    assert [e["source"] for e in got].count("arXiv") == 2 and got[-1]["source"] == "Wikipedia"   # at most 2 a source
    assert len(A.merge("BM25?", papers, k=3)) == 3                         # one source only: still 3


def test_the_demo_answers_from_library_and_web_with_sources(monkeypatch):
    shown = []

    class Reader:
        def __init__(self):
            self.gen = dict(max_new_tokens=200, temperature=0, top_k=None)

        def reply(self, messages):
            shown.append(messages)
            return dict(role="assistant", content="BM25 ranks documents by term statistics. It also weighs leng"), None

    lib = TextLibrary([dict(title="BM25", text="BM25 ranks documents by term frequency and document length.")])
    web = FakeWeb([dict(title="Okapi BM25", text="Okapi BM25 is a ranking function that ranks documents.",
                        source="Wikipedia", url="https://en.wikipedia.org/wiki/Okapi_BM25"),
                   dict(title="Unrelated", text="Nothing here.", source="arXiv", url="http://arxiv.org/abs/1")])
    chat = A.ChatDemo(Reader, lib, k=2, web=web)
    out = chat.answer(dict(messages=[dict(role="user", content="How does BM25 rank documents?")]))
    assert out["answer"] == "BM25 ranks documents by term statistics."          # cut after the last full sentence
    assert [(s["source"], s["title"]) for s in out["sources"]] == [("Wikipedia", "Okapi BM25"), ("library", "BM25")]
    assert out["sources"][0]["url"] == "https://en.wikipedia.org/wiki/Okapi_BM25"
    msgs = shown[0]
    assert msgs[0]["role"] == "system" and A.ANSWER_STYLE in msgs[0]["content"]
    tool = next(m["content"] for m in msgs if m["role"] == "tool")
    assert tool.startswith("<|retrieved|>[1] Okapi BM25\n") and "<|retrieved|>[2] BM25\n" in tool   # the trained form
    web_only = A.ChatDemo(Reader, None, k=2, web=web).answer(dict(messages=[dict(role="user", content="BM25?")]))
    assert web_only["sources"][0]["source"] == "Wikipedia"


def test_answers_end_at_a_full_sentence():
    assert A.clean_end("One. Two is cut mid") == "One."
    assert A.clean_end("Done.") == "Done." and A.clean_end("no end at all") == "no end at all"
    assert A.clean_end("```python\nx = 1\n```\nand then") .startswith("```python")        # code is left whole
    assert A.clean_end("A. " + "b" * 50) == "A. " + "b" * 50                              # too little would be left
    assert A.overlap(["rank", "documents"], dict(title="X", text="It ranks documents.")) == 1.0   # endings, dots


def test_article_text_drops_headings_and_end_matter():
    from websearch import article_text
    t = "Intro line.\n\n== Early life ==\nHe studied at Oxford.\n\n== See also ==\nOther page\n== References ==\nx"
    assert article_text(t) == "Intro line.\nHe studied at Oxford."
