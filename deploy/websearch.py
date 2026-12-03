"""Live web search for the demo, beside the library: Wikipedia and arXiv need no key; Brave Search or Tavily join when
their key is in the environment (BRAVE_API_KEY, TAVILY_API_KEY), and are off otherwise.

    web = WebSearch()                      # Wikipedia and arXiv, plus Brave or Tavily if a key is set
    web.search("how does BM25 rank documents", k=3)
    -> [{"title", "text", "url", "source": "Wikipedia" | "arXiv" | "Web"}, ...]

Wikipedia: the MediaWiki API's full-text search (list=search) twice at once, for the question's content words and for
its specific terms alone (key_terms: BM25, CUDA, Verlet), then the top pages' introductions as plain text
(prop=extracts, exintro, explaintext). arXiv: the export API (export.arxiv.org/api/query),
each paper's title and abstract. Every request has a short timeout (3 s by default) and a User-Agent naming the demo,
not a person; answers are cached in memory for a few hours. A source that fails or times out gives nothing: the
answer goes on with the library and whatever else came back.
"""
import json
import os
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, wait

USER_AGENT = "ExeaLM-demo/0.1 (+https://github.com/exea-labs/ExeaLM)"
STOP = set("""a an the of to in on for and or but is are was were be been being do does did how what which who whom
whose why when where can could should would will shall may might must this that these those it its with as by from at
about into than then there their them they you your we our i me my not no yes if so such also any all some each more
most other own same very just explain describe tell give show please write find use using between vs versus""".split())


def http_get(url, headers=None, timeout=3.0):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def http_post(url, body, headers=None, timeout=3.0):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers={"User-Agent": USER_AGENT, "Content-Type": "application/json",
                                          **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def content_words(text, n=8):
    """The question's words without stop words, in order, at most n (a search engine's query)."""
    out = []
    for w in re.findall(r"[\w][\w\-+.#]*", text.lower()):
        w = w.strip(".")
        if w and w not in STOP and w not in out and (len(w) > 1 or w.isdigit()):
            out.append(w)
    return out[:n]


def key_terms(text, n=3):
    """The question's specific terms, as written: quoted phrases, words with a digit (BM25, H100), words in capitals
    (RAG, CUDA) and capitalized words after the first (Verlet, Kubernetes). A title search for them finds the article a
    general question is about, which the words of the whole question often miss."""
    out = [p.strip() for p in re.findall(r"\"([^\"]{2,60})\"", text)]
    for i, w in enumerate(re.findall(r"[A-Za-z0-9][\w\-+#]*", text)):
        if w.lower() in STOP or w in out:
            continue
        if any(c.isdigit() for c in w) or (len(w) > 1 and w.isupper()) or (i > 0 and w[0].isupper()):
            out.append(w)
    return out[:n]


END_SECTIONS = re.compile(r"\n==+ ?(See also|References|Notes|External links|Further reading|Bibliography|Sources|"
                          r"Works cited|Citations) ?==+", re.I)


def article_text(text, max_chars=15000):
    """A plain-text Wikipedia article without its end matter (See also, References ...), headings dropped, cut to
    max_chars: the introduction and the first sections, where most questions' answers are."""
    m = END_SECTIONS.search(text or "")
    body = (text or "")[:m.start()] if m else (text or "")
    lines = [ln for ln in body.split("\n") if ln.strip() and not re.match(r"^\s*==.*==\s*$", ln)]
    return "\n".join(lines)[:max_chars]


def wikipedia(query, k=3, timeout=3.0, lang="en", terms=False, full=False):
    """The top k articles for the question's words: their introductions, or with full=True most of each article
    (article_text; one request per article, as the API gives whole articles one at a time)."""
    words = key_terms(query) if terms else content_words(query)
    if not words:
        return []
    api = f"https://{lang}.wikipedia.org/w/api.php"
    q = urllib.parse.urlencode(dict(action="query", list="search", srsearch=" ".join(words), srlimit=k, format="json",
                                    utf8=1, srprop=""))
    hits = json.loads(http_get(f"{api}?{q}", timeout=timeout)).get("query", {}).get("search", [])
    titles = [h["title"] for h in hits[:k]]
    if not titles:
        return []
    by_title = {}
    if full:
        def one(t):
            q = urllib.parse.urlencode(dict(action="query", prop="extracts", explaintext=1, redirects=1, titles=t,
                                            format="json", utf8=1))
            pages = json.loads(http_get(f"{api}?{q}", timeout=timeout)).get("query", {}).get("pages", {})
            return t, article_text(next(iter(pages.values()), {}).get("extract", ""))
        with ThreadPoolExecutor(max_workers=len(titles)) as ex:
            by_title = dict(ex.map(one, titles))
    else:
        q = urllib.parse.urlencode(dict(action="query", prop="extracts", exintro=1, explaintext=1, redirects=1,
                                        titles="|".join(titles), format="json", utf8=1))
        pages = json.loads(http_get(f"{api}?{q}", timeout=timeout)).get("query", {}).get("pages", {})
        by_title = {p.get("title"): p.get("extract", "") for p in pages.values()}
    out = []
    for t in titles:
        text = (by_title.get(t) or "").strip()
        if text:
            out.append(dict(title=t, text=text, source="Wikipedia",
                            url=f"https://{lang}.wikipedia.org/wiki/" + urllib.parse.quote(t.replace(" ", "_"))))
    return out


def wikipedia_terms(query, k=3, timeout=3.0):
    """Wikipedia searched for the question's specific terms alone (key_terms); nothing if it has none."""
    return wikipedia(query, k, timeout, terms=True)


ATOM = "{http://www.w3.org/2005/Atom}"


def arxiv(query, k=3, timeout=3.0):
    words = content_words(query, n=4)
    if not words:
        return []
    q = urllib.parse.urlencode(dict(search_query=" AND ".join(f"all:{w}" for w in words), start=0, max_results=k,
                                    sortBy="relevance"))
    root = ET.fromstring(http_get(f"https://export.arxiv.org/api/query?{q}", timeout=timeout))
    out = []
    for e in root.findall(f"{ATOM}entry")[:k]:
        title = " ".join((e.findtext(f"{ATOM}title") or "").split())
        text = " ".join((e.findtext(f"{ATOM}summary") or "").split())
        url = (e.findtext(f"{ATOM}id") or "").strip()
        if title and text:
            out.append(dict(title=title, text=text, source="arXiv", url=url))
    return out


def brave(query, k=3, timeout=3.0, key=None):
    q = urllib.parse.urlencode(dict(q=query, count=k))
    data = json.loads(http_get(f"https://api.search.brave.com/res/v1/web/search?{q}", timeout=timeout,
                               headers={"Accept": "application/json", "X-Subscription-Token": key}))
    return [dict(title=r.get("title", ""), text=re.sub(r"<[^>]+>", "", r.get("description", "")), source="Web",
                 url=r.get("url")) for r in data.get("web", {}).get("results", [])[:k] if r.get("description")]


def tavily(query, k=3, timeout=3.0, key=None):
    data = json.loads(http_post("https://api.tavily.com/search", dict(api_key=key, query=query, max_results=k),
                                timeout=timeout))
    return [dict(title=r.get("title", ""), text=r.get("content", ""), source="Web", url=r.get("url"))
            for r in data.get("results", [])[:k] if r.get("content")]


class WebSearch:
    """Wikipedia and arXiv, and Brave or Tavily when its key is set, searched at once; each source's results cached
    for `ttl` seconds. search() never raises: a failed or slow source gives nothing."""

    def __init__(self, sources=("wikipedia_terms", "wikipedia", "arxiv"), timeout=3.0, ttl=6 * 3600, cache_size=2000,
                 env=None, full_articles=False):
        env = os.environ if env is None else env
        self.timeout, self.ttl, self.cache_size = timeout, ttl, cache_size
        self.wait = 2 * timeout + 0.5 if full_articles else timeout + 0.5     # a search, then the articles
        self.fns = {name: globals()[name] for name in sources}
        if full_articles:                                        # whole articles, for a re-ranker to pick paragraphs
            if "wikipedia" in self.fns:
                self.fns["wikipedia"] = lambda q, k, timeout: wikipedia(q, k, timeout, full=True)
            if "wikipedia_terms" in self.fns:
                self.fns["wikipedia_terms"] = lambda q, k, timeout: wikipedia(q, k, timeout, terms=True, full=True)
        if env.get("BRAVE_API_KEY"):
            self.fns["brave"] = lambda q, k, timeout: brave(q, k, timeout, key=env["BRAVE_API_KEY"])
        elif env.get("TAVILY_API_KEY"):
            self.fns["tavily"] = lambda q, k, timeout: tavily(q, k, timeout, key=env["TAVILY_API_KEY"])
        self.cache = {}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=max(2, len(self.fns)))
        self.failures = {}

    @property
    def names(self):
        return list(self.fns)

    def _one(self, name, query, k):
        key = (name, query.strip().lower(), k)
        now = time.time()
        with self.lock:
            hit = self.cache.get(key)
            if hit and now - hit[0] < self.ttl:
                return hit[1]
        try:
            got = self.fns[name](query, k, timeout=self.timeout)
        except Exception as e:                                   # network, HTTP, parse: the source sits this one out
            with self.lock:
                self.failures[name] = self.failures.get(name, 0) + 1
            print(f"web search: {name} failed ({type(e).__name__}: {str(e)[:120]})", file=sys.stderr, flush=True)
            return []
        with self.lock:
            if len(self.cache) >= self.cache_size:
                for old in sorted(self.cache, key=lambda x: self.cache[x][0])[:self.cache_size // 10 or 1]:
                    del self.cache[old]
            self.cache[key] = (now, got)
        return got

    def search(self, query, k=3):
        futures = {self.pool.submit(self._one, name, query, k): name for name in self.fns}
        done, _ = wait(futures, timeout=self.wait)
        out, seen = [], set()
        for name in self.fns:                                    # a fixed order: Wikipedia, arXiv, then the web
            f = next((f for f, n in futures.items() if n == name), None)
            if f in done and f.exception() is None:
                for e in f.result():
                    key = (e["source"], e["title"].lower())
                    if key not in seen:
                        seen.add(key)
                        out.append(e)
        return out
