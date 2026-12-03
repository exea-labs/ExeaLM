"""ExeaLM's public demo: one process that serves a chat page, a chat endpoint that answers with the library, and the
OpenAI-style chat call for coding harnesses (Heliod) that run their own tools.

    python deploy/app.py --ckpt /models/agentic2_exealm_3b --library /data/library.jsonl.gz --device cuda --port 8080

    GET  /                      the chat page (deploy/static/index.html): ask a question, read the answer and the
                                library entries the model read
    POST /api/chat              the page's call: {"messages": [...]} -> {"answer", "sources", "secs"}; no key needed,
                                limited per address (--rate requests a minute) and in total (--queue waiting at once)
    POST /v1/chat/completions   OpenAI-style. With a non-empty "tools" list, Heliod-style tool calls
                                (exealm/serve_heliod.py: the model calls read, bash, edit or write and the client runs
                                them); without, an answer with the library, the entries it read beside "choices" as
                                "sources": [{"title", "text" (a short snippet), "rank", "url"}]. "stream":
                                true sends the same turn as server-sent events. --api_key, if given, is required here
                                as "Authorization: Bearer <key>".
    GET  /health, /v1/models    what is loaded

Questions are answered as the library post-training taught the model: before it answers, one search step looks up
the question in the library and on the web (deploy/websearch.py: Wikipedia and arXiv, no key needed; Brave Search or
Tavily when BRAVE_API_KEY or TAVILY_API_KEY is set; --no_web for the library alone), keeps the best 3 of all of them
by how many of the question's words they hold (ties to Wikipedia, then the library; at most 2 from one source while
another has results), and puts them before the
question as retrieved entries (--retrieve always). The model may search again (at most --max_steps turns). It is told
to answer directly in a few sentences grounded in the entries, decodes greedily, writes at most --max_new_tokens
(200), and the answer is cut after its last full sentence. One model answers one request at a time.

Every response carries CORS headers (Access-Control-Allow-Origin from --cors_origin, "*" by default; methods GET, POST,
OPTIONS; headers Content-Type, Authorization) and OPTIONS preflights are answered, so a site on another origin can call
/v1/chat/completions from the browser.

It listens on 127.0.0.1 unless --host says otherwise: put a reverse proxy with HTTPS in front of it (deploy/README.md).
"""
import argparse
import collections
import json
import os
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from exealm.agent.loop import Agent  # noqa: E402
from exealm.agent.tools import SearchTool, system_prompt  # noqa: E402
from exealm.chat_format import format_entries  # noqa: E402
from exealm.serve_heliod import CodingService  # noqa: E402
from websearch import WebSearch, content_words  # noqa: E402

NOTE = "A 3B research model trained by Exea Labs on 12B tokens; answers may be wrong."
ANSWER_STYLE = ("Answer the question directly in a few sentences, grounded in the retrieved entries; if they do not "
                "hold the answer, say so briefly.")
STALL = re.compile(r"(i['\u2019]?ll|i will|let me|i need to|i should|i can)\s+(use|search|look|call|run|find|check)\b"
                   r"[^.!?]{0,80}([:.]|$)\s*$", re.I | re.S)
ANSWER_NOW = "Answer the question now from the retrieved entries above, in a few sentences, without a tool call."
PRIORITY = {"Wikipedia": 0, "library": 1, "arXiv": 2, "Web": 3}       # ties go to Wikipedia, then the library


def text_of(content):
    """An OpenAI message's content as text (a string, or a list of {"type": "text", "text"} parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def snippet(text, n=280):
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + " ..."


def clean_end(text):
    """The answer cut after its last full sentence when the generation stopped mid-sentence (code is left whole)."""
    t = (text or "").strip()
    if not t or "```" in t or t[-1] in ".!?\u3002\uff01\uff1f\"')]":
        return t
    last = None
    for last in re.finditer(r"[.!?\u3002\uff01\uff1f](?=\s|$)", t):
        pass
    if last is None:
        return t
    keep = last.end() >= 0.3 * len(t) or len(t) - last.end() <= 40     # never throw most of a long answer away
    return t[:last.end()] if keep else t


CODE = re.compile(r"```|^( {2,}|\t)\S|^(def|class|import|from|select|SELECT|for|while|if|return)\b.*[:;(]", re.M)
NEXT_TURN = re.compile(r"\n\s*(Q|Question|User|Human|Assistant)\s*:", re.I)


def tidy(answer, titles=()):
    """The answer without what greedy decoding sometimes adds: a made-up next question ("Q: ..."), a first line that
    only repeats a source's title, and sentences it already wrote (prose only; code is left alone). Then clean_end."""
    t = (answer or "").strip()
    m = NEXT_TURN.search(t)
    if m and m.start() > 0:
        t = t[:m.start()].strip()
    first, _, rest = t.partition("\n")
    if rest.strip() and first.strip() in {x.strip() for x in titles if x}:
        t = rest.strip()
    if not CODE.search(t):
        paras, seen = [], set()
        for p in re.split(r"\n\s*\n", t):
            keep = []
            for s in re.split(r"(?<=[.!?])\s+", p.strip()):
                key = " ".join(s.lower().split())
                if not key or key in seen:
                    continue
                seen.add(key)
                keep.append(s)
            if keep:
                paras.append(" ".join(keep))
        t = "\n\n".join(paras)
    if t.count("```") % 2:                                   # a code block cut off by the token limit
        head, _, tail = t.rpartition("```")
        t = head.rstrip() if len([x for x in tail.split("\n") if x.strip()]) < 2 else t.rstrip() + "\n```"
    return clean_end(t)


LATEX = re.compile(r"\\(ref|paragraph|cite|section|subsection|begin|end|label|textbf|emph)\{|Listing~|\$\$")


def cut_drift(answer, context):
    """The answer up to where it drifts into unrelated text, as a small model sometimes does after it has answered
    (a stretch of some paper or page it read in pretraining): from the first prose paragraph after the first that
    has LaTeX markup, or fewer than a fifth of its content words in the question, the sources or the answer so far.
    Code blocks are kept."""
    known = {stem(w) for w in re.findall(r"[a-z][a-z0-9]{3,}", (context or "").lower())}
    blocks, out, in_code = re.split(r"(\n\s*\n)", answer or ""), [], False
    for i, b in enumerate(blocks):
        if i % 2:                                                # a separator
            out.append(b)
            continue
        fences = b.count("```")
        prose = not in_code and fences == 0
        if fences % 2:
            in_code = not in_code
        if prose and i > 0:
            words = [stem(w) for w in re.findall(r"[a-z][a-z0-9]{3,}", b.lower())]
            if LATEX.search(b) or (len(words) >= 8 and sum(w in known for w in words) < 0.2 * len(words)):
                break
        out.append(b)
        known |= {stem(w) for w in re.findall(r"[a-z][a-z0-9]{3,}", b.lower())}
    return "".join(out).rstrip()


ABOUT_ME = re.compile(r"\b(who|what)\s+(are|r)\s+(you|u)\b|\b(built|made|created|trained|developed|designed|"
                      r"programmed)\s+(you|u)\b|\b(were|are)\s+you\s+(built|made|created|trained|developed|designed)\b"
                      r"|\byourself\b|\byour\s+(name|architecture|library|training|model|size|parameters|creators?|"
                      r"makers?|team|company|lab|benchmarks?|results?)\b|\bhow\s+do\s+you\s+(work|compare)\b|"
                      r"\bwhat\s+can\s+you\s+do\b", re.I)
YOU = re.compile(r"\b(you|u|yours|yourself|your)\b", re.I)


TASK_VERB = re.compile(r"\b(explain|write|implement|code up|show me|give me|describe|compute|solve|summari[sz]e|"
                       r"translate|define|derive|prove|list|compare \w+ (and|with|to) \w+)\b", re.I)
GENERIC = {"you", "your", "yours", "yourself", "are", "can", "could", "would", "will", "have", "has", "does", "did",
           "what", "who", "how", "why", "when", "where", "which", "the", "and", "for", "with", "that", "this", "any",
           "really", "actually", "tell", "about", "like", "much", "many", "some", "able", "there", "kind", "sort"}
ABOUT_PICK = [   # (words in a question about the model, the two About entries that answer it), the first match wins
    (r"qwen|llama|gpt|claude|compare|better|benchmark|score|beat|9b|bigger|vs\b|versus",
     ["ExeaLM 3B against Qwen3.5-9B", "ExeaLM 3B (this model)"]),
    (r"cod(e|ing)|program|agent|heliod|tool|python|debug", ["ExeaLM as a coding agent", "What ExeaLM can do"]),
    (r"librar|data|know|search|source|wikipedia|arxiv|remember|learn",
     ["The ExeaLM library", "ExeaLM 3B (this model)"]),
    (r"who|made|built|creat|company|lab|team|fund|open|exea labs|behind", ["Exea Labs", "ExeaLM 3B (this model)"]),
    (r"can you|able|help|do for|use you|good at|limit|wrong|weak", ["What ExeaLM can do", "ExeaLM 3B (this model)"]),
    (r"", ["ExeaLM 3B (this model)", "What ExeaLM can do"]),
]


def about_me(question):
    """Whether a question is about the model itself ("Who built you?", "Do you have a library?", "Are you better
    than GPT-4?") rather than a task put to it ("Can you explain BM25?")."""
    q = question or ""
    if ABOUT_ME.search(q) or re.search(r"\bexea", q, re.I):
        return True
    if not YOU.search(q) or TASK_VERB.search(q):
        return False
    words = [w for w in re.findall(r"[a-z][a-z0-9+#.\-]*", q.lower()) if len(w) > 2 and w not in GENERIC]
    return len(words) <= 4


def about_pick(question, about):
    """The two About entries that answer a question about the model, by its words (the re-ranker scores a question
    that says "you" low against entries that say "ExeaLM"); experiments/agentic/chat_data.py trains on the same pick."""
    by_title = {e["title"]: e for e in about or []}
    for pattern, titles in ABOUT_PICK:
        if re.search(pattern, (question or "").lower()):
            return [dict(title=t, text=by_title[t]["text"], source="library") for t in titles if t in by_title]
    return []


def search_query(question):
    """The question as searched: a question about the model itself ("Who built you?") is searched as one about
    ExeaLM, so its library entries about itself are found; any other question as it is."""
    if not ABOUT_ME.search(question or ""):
        return question
    return YOU.sub(lambda m: "ExeaLM's" if m.group(1).lower() in ("your", "yours") else "ExeaLM", question)


def stem(w):
    """A word without a plain English ending, so rank, ranks and ranking match."""
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:-len(suf)]
    return w


def word_set(text):
    return {stem(w.rstrip(".-")) for w in re.findall(r"[\w][\w\-+.#]*", (text or "").lower())}


def overlap(qwords, e):
    """How many of the question's content words an entry holds (title words count half again), per question word."""
    if not qwords:
        return 0.0
    q = [stem(w) for w in qwords]
    title, body = word_set(e.get("title")), word_set((e.get("text") or "")[:4000])
    return (sum(w in title or w in body for w in q) + 0.5 * sum(w in title for w in q)) / len(q)


def merge(question, cands, k=3, per_source=2):
    """The best k of library entries and web results for a question: most content words held, ties to Wikipedia,
    then the library; one entry per title, and at most per_source from one source while others have results left."""
    q = content_words(question, n=12)
    order = sorted(range(len(cands)), key=lambda i: (-round(overlap(q, cands[i]), 3),
                                                     PRIORITY.get(cands[i].get("source"), 9), i))
    out, titles, held, skipped = [], set(), collections.Counter(), []
    for i in order:
        t = (cands[i].get("title") or "").strip().lower()
        if t in titles:
            continue
        src = cands[i].get("source")
        if per_source and held[src] >= per_source:
            skipped.append(i)
            continue
        titles.add(t)
        held[src] += 1
        out.append(cands[i])
        if len(out) == k:
            return out
    for i in skipped:                                            # one source only: fill from it after all
        t = (cands[i].get("title") or "").strip().lower()
        if t not in titles and len(out) < k:
            titles.add(t)
            out.append(cands[i])
    return out


def paragraphs(e, max_chars=700, min_chars=120):
    """An entry split into passages of at most max_chars: its paragraphs, short ones joined to the next, long ones cut
    after a sentence. Each passage keeps the entry's title, source and url. Code (a code entry, or text with a code
    block or code lines) stays one passage with its lines as written, cut to twice max_chars at a line end."""
    text = e.get("text") or ""
    if e.get("kind") == "code" or CODE.search(text):
        t = text.strip()
        if len(t) > 2 * max_chars:
            t = t[:2 * max_chars].rsplit("\n", 1)[0]
        if t.count("```") % 2:
            t += "\n```"
        return [dict(e, text=t)] if t else []
    parts = [" ".join(p.split()) for p in re.split(r"\n+", e.get("text") or "") if p.strip()]
    out, cur = [], ""
    for p in parts:
        while len(p) > max_chars:
            cut = max((m.end() for m in re.finditer(r"[.!?](?=\s)", p[:max_chars])), default=0) or max_chars
            out.append((cur + " " + p[:cut]).strip() if cur and len(cur) < min_chars else p[:cut].strip())
            cur = "" if cur and len(cur) < min_chars else cur
            p = p[cut:].strip()
        cur = (cur + " " + p).strip() if cur else p
        if len(cur) >= min_chars:
            out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return [dict(e, text=t) for t in out if t]


class Reranker:
    """A cross-encoder scoring (question, passage) pairs: BAAI/bge-reranker-v2-m3, the re-ranker of the benchmark
    arms (ce_top3: the re-ranker's top 3 paragraphs). fp16 on a GPU."""

    def __init__(self, name, device="cuda", max_len=512, batch=32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.device, self.max_len, self.batch = torch, device, max_len, batch
        half = str(device).startswith("cuda")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name, torch_dtype=torch.float16 if half else torch.float32).to(device).eval()

    def scores(self, question, passages):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(passages), self.batch):
                part = passages[i:i + self.batch]
                enc = self.tok([question] * len(part), part, padding=True, truncation="only_second",
                               max_length=self.max_len, return_tensors="pt").to(self.device)
                out += self.model(**enc).logits.view(-1).float().tolist()
        return out


def rerank(question, cands, reranker, k=3, per_title=2, margin=3.0):
    """The best k passages of all the candidates' paragraphs by the re-ranker's score, at most per_title from one
    title and none scoring more than `margin` below the best (a weak second passage misleads a small model more than
    it helps), each with its score."""
    paras = [p for e in cands for p in paragraphs(e)]
    if not paras:
        return []
    s = reranker.scores(question, [f"{p.get('title') or ''}\n{p['text']}" for p in paras])
    out, held = [], collections.Counter()
    for i in sorted(range(len(paras)), key=lambda i: -s[i]):
        t = (paras[i].get("title") or "").strip().lower()
        if per_title and held[t] >= per_title:
            continue
        if out and margin is not None and s[i] < out[0]["score"] - margin:
            break
        held[t] += 1
        out.append(dict(paras[i], score=round(s[i], 3)))
        if len(out) == k:
            break
    return out


class MergedSearch(SearchTool):
    """The model's search tool: the library and the web searched for the same query, merged, the best k given in the
    retrieved-entry format the model was trained to read (exealm.chat_format.format_entries), each cut to per_entry
    characters. With a re-ranker, the best k paragraphs of all candidates by its score (more candidates are fetched);
    without one, the best k entries by the question's words held. Every entry given in this request is remembered for
    "sources"."""

    def __init__(self, library=None, web=None, k=3, max_chars=4000, per_entry=1300, lib_k=5, web_k=3, reranker=None,
                 about=None):
        super().__init__(library, k, max_chars)
        self.about = about or []
        self.web, self.per_entry, self.lib_k, self.web_k = web, per_entry, lib_k, web_k
        self.reranker = reranker
        if reranker is not None:
            self.lib_k, self.web_k = max(lib_k, 8), max(web_k, 4)
        self.seen = []
        self.on_found = None                                     # a function of the picked entries, or None

    def run(self, arguments):
        q = arguments.get("query")
        if not isinstance(q, str) or not q.strip():
            return "error: search needs a non-empty \"query\""
        if self.about and about_me(q):                          # about the model: its About entries, no search
            picked = [dict(e, text=e["text"][:self.per_entry]) for e in about_pick(q, self.about)][:self.k]
            print("search: about the model ->", "; ".join(e["title"] for e in picked), flush=True)
            self.last = picked
            self.seen.extend(picked)
            if self.on_found is not None:
                self.on_found(picked)
            return format_entries(picked, self.max_chars)
        q = search_query(q)
        t0 = time.time()
        cands = []
        if self.library is not None:
            cands += [dict(e, source="library", url=e.get("url")) for e in self.library.search(q, self.lib_k)]
        if self.web is not None:
            cands += self.web.search(q, self.web_k)
        t1 = time.time()
        best = rerank(q, cands, self.reranker, self.k) if self.reranker is not None else merge(q, cands, self.k)
        print(f"search: {t1 - t0:.1f}s, {len(cands)} found, ranked {time.time() - t1:.1f}s;", json.dumps(q)[:100],
              "->", "; ".join(f"{e.get('source')}:{e.get('title')}{' ' + str(e['score']) if 'score' in e else ''}"
                              for e in best), flush=True)
        picked = [dict(e, text=e.get("text", "")[:self.per_entry]) for e in best]
        self.last = picked
        self.seen.extend(picked)
        if self.on_found is not None:
            self.on_found(picked)
        return format_entries(picked, self.max_chars)


RecordingSearch = MergedSearch                                   # the library alone: MergedSearch with no web


def source_of(rank, e):
    """One entry the model read, as the page and the API show it."""
    short = snippet(e.get("text"))
    return dict(rank=rank, title=e.get("title") or "", text=short, snippet=short, url=e.get("url"),
                source=e.get("source", "library"))


def looping(ids, span=24, min_len=120):
    """True when the last `span` tokens already appeared, in order, earlier in the answer: greedy decoding has fallen
    into a loop and more tokens would only repeat it."""
    if len(ids) < min_len:
        return False
    tail, head = ids[-span:], ids[:-span]
    first = tail[0]
    for i in range(len(head) - span + 1):
        if head[i] == first and head[i:i + span] == tail:
            return True
    return False


class Lookup:
    """Draft tokens for prompt-lookup decoding: after the sequence's last n tokens, what followed their latest
    earlier occurrence (n = 3, else 2). The model copies a lot from the passages it reads, so these guesses are often
    right."""

    def __init__(self, seq=()):
        self.seq, self.last = [], {3: {}, 2: {}}
        self.extend(seq)

    def extend(self, toks):
        for t in toks:
            self.seq.append(int(t))
            j = len(self.seq) - 1                            # the n tokens before position j continue at j
            for n, index in self.last.items():
                if j >= n:
                    index[tuple(self.seq[j - n:j])] = j

    def draft(self, k):
        for n, index in self.last.items():
            if len(self.seq) >= n:
                i = index.get(tuple(self.seq[-n:]))
                if i is not None:
                    return self.seq[i:i + k]
        return []


def stream_generate(session, max_new_tokens, temperature=0.0, top_k=None, stop=(), generator=None, on_ids=None,
                    draft=24):
    """StreamSession.generate for one row, calling on_ids(ids so far) as tokens come (a true return stops it), and
    stopping early when the answer starts to loop (looping). The stop token is fed, not returned, as there.

    Greedy answers use prompt-lookup decoding: up to `draft` guessed tokens (Lookup) are read in the same pass as the
    open window, and every guess that matches the model's own choice is kept, plus the model's next token. A pass
    costs about the same however many tokens it reads (the model is bound by per-layer overhead, not by length), so
    each accepted guess is a token for free, and the tokens are those plain greedy decoding writes."""
    import torch
    stop, out = set(int(x) for x in stop), []
    if temperature != 0 or not draft:
        for n in range(max_new_tokens):
            logits = session.logits()
            if temperature == 0:
                t = int(logits.argmax(-1)[0])
            else:
                logits = logits / temperature
                if top_k:
                    v, _ = logits.topk(min(top_k, logits.shape[-1]))
                    logits = logits.masked_fill(logits < v[:, -1:], float("-inf"))
                t = int(torch.multinomial(logits.softmax(-1), 1, generator=generator)[0, 0])
            session.feed([t])
            if t in stop:
                break
            out.append(t)
            if on_ids is not None and on_ids(out):
                break
            if n % 16 == 15 and looping(out):
                break
        return out
    look = Lookup(session.ids[0])
    checked = 0
    while len(out) < max_new_tokens:
        n_open = session.open.shape[1]
        guess = look.draft(min(draft, session.window - n_open, max_new_tokens - len(out) - 1))
        x = session.open if not guess else torch.cat(
            [session.open, torch.tensor([guess], dtype=torch.long, device=session.open.device)], 1)
        pred = session._run(x, dict(session.state))[0, n_open - 1:].argmax(-1).tolist()
        new = []
        for i, t in enumerate(pred):                            # the model's choice after each kept token
            new.append(t)
            if t in stop or i >= len(guess) or guess[i] != t:
                break
        ended = False
        if new[-1] in stop:
            ended = True
        session.feed(new)
        look.extend(new)
        out += [t for t in new if t not in stop]
        if on_ids is not None and out and on_ids(out):
            break
        if ended:
            break
        if len(out) - checked >= 16:
            checked = len(out)
            if looping(out):
                break
    return out[:max_new_tokens]


def streaming(backend_cls):
    """backend_cls (exealm.agent.backends.ModelBackend) whose generation reports its text as it goes: set .on_text to
    a function of the text so far (a true return stops the answer there); None generates as before (with the loop
    check)."""
    class Streaming(backend_cls):
        on_text = None

        def reset(self):
            super().reset()
            session = self.session

            def generate(max_new_tokens, temperature=1.0, top_k=None, stop=(), pad=None, generator=None):
                cb = self.on_text
                on_ids = (lambda ids: cb(self.tok.decode(ids))) if cb is not None else None
                return [stream_generate(session, max_new_tokens, temperature, top_k, stop, generator, on_ids)]
            session.generate = generate
    return Streaming


class ChatDemo:
    """Questions answered with the library. backend_factory() makes a fresh backend (exealm.agent.backends.
    ModelBackend, or a stand-in with reply(messages) -> (message, error)) for each request."""

    def __init__(self, backend_factory, library=None, k=3, retrieve="always", max_steps=3, model_id="exealm-3b",
                 lock=None, max_history=6, max_question=4000, max_tokens=512, web=None, style=ANSWER_STYLE,
                 reranker=None, default_tokens=None, about=None):
        self.factory, self.library, self.k, self.web, self.style = backend_factory, library, k, web, style
        self.reranker, self.about = reranker, about
        self.default_tokens = min(default_tokens or max_tokens, max_tokens)
        self.retrieve, self.max_steps, self.model_id = retrieve, max_steps, model_id
        self.lock = lock or threading.Lock()
        self.max_history, self.max_question, self.max_tokens = max_history, max_question, max_tokens

    def answer(self, body, on_event=None):
        """{"answer", "sources", "steps", "secs"} for an OpenAI-style {"messages": [...]}: the last user message is
        the question, earlier user and assistant turns are kept as history (the last few)."""
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise ValueError("\"messages\" must be a non-empty list")
        turns = [dict(role=m["role"], content=text_of(m.get("content")).strip()) for m in msgs
                 if isinstance(m, dict) and m.get("role") in ("user", "assistant")
                 and text_of(m.get("content")).strip()]
        if not turns or turns[-1]["role"] != "user":
            raise ValueError("the last message must be the user's question")
        question = turns[-1]["content"][:self.max_question]
        history = [dict(t, content=t["content"][:self.max_question]) for t in turns[:-1][-self.max_history:]]
        search = (MergedSearch(self.library, self.web, self.k, reranker=self.reranker, about=self.about)
                  if (self.library is not None or self.web) else None)
        tools = [search] if search is not None else []
        if search is not None and on_event is not None:
            search.on_found = lambda picked: on_event("sources", [source_of(i + 1, e) for i, e in enumerate(picked)])
        system = system_prompt(tools) + (" " + self.style if self.style else "") if tools else (self.style or None)
        t0 = time.time()
        with self.lock:
            backend = self.factory()
            if hasattr(backend, "gen"):
                limit = body.get("max_completion_tokens") or body.get("max_tokens")
                backend.gen["max_new_tokens"] = min(int(limit), self.max_tokens) if limit else self.default_tokens
            if hasattr(backend, "on_text"):
                backend.on_text = self._watch(question, search, on_event)
            agent = Agent(backend, tools, system=system, max_steps=self.max_steps if tools else 1,
                          retrieve=self.retrieve if tools and self.retrieve == "always" else None)
            out = agent.run(question, messages=agent.start(question, history=history))
            answer = out["answer"]
            if answer is not None and STALL.match(answer.strip()):   # "I'll use the search tool ..." with no call
                answer = None
            if answer is None:                               # out of turns (it asked to search again): one more turn,
                msg, _ = backend.reply(out["messages"] + [dict(role="user", content=ANSWER_NOW)])   # told to answer
                answer = msg.get("content") if not msg.get("tool_call") else None
                if not answer and hasattr(backend, "gen"):   # a call again: once more, sampled, from the entries
                    keep = dict(backend.gen)
                    backend.gen.update(temperature=0.7, top_k=40)
                    try:
                        msg, _ = backend.reply(out["messages"] + [dict(role="user", content=ANSWER_NOW)])
                    finally:
                        backend.gen.clear()
                        backend.gen.update(keep)
                    answer = msg.get("content") if not msg.get("tool_call") else None
            if not answer:                                   # still none: its last words
                answer = next((m["content"] for m in reversed(out["messages"]) if m["role"] == "assistant"), "")
        sources, keys = [], set()
        for e in (search.seen if search is not None else []):
            key = (e.get("title"), (e.get("text") or "")[:80])
            if key in keys:
                continue
            keys.add(key)
            sources.append(source_of(len(sources) + 1, e))
        context = question + "\n" + "\n".join(e.get("text") or "" for e in (search.seen if search is not None else []))
        answer = cut_drift(answer, context)
        secs = round(time.time() - t0, 3)
        print(f"answer: {secs:.1f}s in all, {out['steps']} steps, {len(answer.split())} words", flush=True)
        return dict(answer=tidy(answer, [s["title"] for s in sources]), sources=sources, steps=out["steps"], secs=secs)

    @staticmethod
    def _watch(question, search, on_event, every=100, after=400):
        """The answer as it is written: sent on (on_event "text"), and stopped as soon as a paragraph, finished or
        being written (once it has 12 words), drifts into unrelated text (cut_drift), checked every `every`
        characters after the first `after`."""
        state = dict(checked=0)

        def on_text(text):
            if on_event is not None:
                on_event("text", text)
            if len(text) < after or len(text) - state["checked"] < every:
                return False
            state["checked"] = len(text)
            done, _, last = text.rpartition("\n\n")
            if len(last.split()) >= 12:                          # the paragraph being written counts once it has 12
                done = text                                      # words
            if not done:
                return False
            context = question + "\n" + "\n".join(e.get("text") or "" for e in (search.seen if search else []))
            return len(cut_drift(done, context)) < len(done.rstrip())
        return on_text

    def complete(self, body):
        """The same answer as an OpenAI chat.completion, with "sources" beside "choices"."""
        a = self.answer(body)
        return dict(id="chatcmpl-" + uuid.uuid4().hex[:12], object="chat.completion", created=int(time.time()),
                    model=self.model_id, choices=[dict(index=0, message=dict(role="assistant", content=a["answer"]),
                                                       finish_reason="stop")],
                    usage=dict(prompt_tokens=0, completion_tokens=len(a["answer"].split()),
                               total_tokens=len(a["answer"].split())),
                    sources=a["sources"], secs=a["secs"])


def chunks(full):
    """A chat.completion as chat.completion.chunk objects: the text, any tool calls, the finish, the usage."""
    msg = full["choices"][0]["message"]
    base = dict(id=full["id"], object="chat.completion.chunk", created=full["created"], model=full["model"])
    yield dict(base, choices=[dict(index=0, delta=dict(role="assistant", content=msg.get("content") or ""),
                                   finish_reason=None)])
    for i, tc in enumerate(msg.get("tool_calls") or []):
        yield dict(base, choices=[dict(index=0, delta=dict(tool_calls=[dict(index=i, **tc)]), finish_reason=None)])
    yield dict(base, choices=[dict(index=0, delta={}, finish_reason=full["choices"][0]["finish_reason"])])
    yield dict(base, choices=[], usage=full.get("usage", {}))


class Limiter:
    """At most `rate` requests a minute from one address, and at most `queue` requests waiting or running at once."""

    def __init__(self, rate=12, queue=8):
        self.rate, self.queue = rate, queue
        self.seen = collections.defaultdict(collections.deque)
        self.busy = 0
        self.lock = threading.Lock()

    def enter(self, addr, now=None):
        """None if the request may go on (call leave() after it), else the HTTP status and message to refuse with."""
        now = time.time() if now is None else now
        with self.lock:
            q = self.seen[addr]
            while q and now - q[0] > 60:
                q.popleft()
            if self.rate and len(q) >= self.rate:
                return 429, f"at most {self.rate} questions a minute; try again shortly"
            if self.queue and self.busy >= self.queue:
                return 503, "busy: too many questions at once; try again shortly"
            q.append(now)
            self.busy += 1
        return None

    def leave(self):
        with self.lock:
            self.busy = max(0, self.busy - 1)


class App:
    """cors_origin: the Access-Control-Allow-Origin of every response ("*": any site may call the API from a
    browser; a site's origin to allow only that one; None or "" for no CORS headers)."""

    def __init__(self, chat, coding=None, info=None, api_key=None, limiter=None, page=None, cors_origin="*"):
        self.chat, self.coding, self.info, self.api_key = chat, coding, info or {}, api_key
        self.cors_origin = cors_origin
        self.limiter = limiter or Limiter()
        self.page = page if page is not None else open(os.path.join(HERE, "static", "index.html"), "rb").read()


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "ExeaLM"

        def _send(self, code, obj=None, raw=None, ctype="application/json; charset=utf-8"):
            data = raw if raw is not None else json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self._cors()
            self.end_headers()
            self.wfile.write(data)

        def _cors(self):
            if app.cors_origin:
                self.send_header("Access-Control-Allow-Origin", app.cors_origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
                if app.cors_origin != "*":
                    self.send_header("Vary", "Origin")

        def do_OPTIONS(self):                                  # a browser's preflight before a cross-site POST
            self.send_response(204)
            self._cors()
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _error(self, code, message):
            self._send(code, dict(error=dict(message=message, code=code)))

        def _addr(self):
            fwd = self.headers.get("X-Forwarded-For")             # behind a reverse proxy, the client's address
            return fwd.split(",")[0].strip() if fwd else self.client_address[0]

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path in ("/", "/index.html"):
                return self._send(200, raw=app.page, ctype="text/html; charset=utf-8")
            if path == "/health":
                return self._send(200, dict(ok=True, note=NOTE, **app.info))
            if path in ("/v1/models", "/models"):
                return self._send(200, dict(object="list", data=[dict(id=app.chat.model_id, object="model",
                                                                      owned_by="exea-labs")]))
            self._error(404, "not found")

        def _body(self):
            n = int(self.headers.get("Content-Length", "0"))
            if n > 4 << 20:
                raise OverflowError
            return json.loads(self.rfile.read(n) or b"{}")

        def do_POST(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path not in ("/api/chat", "/v1/chat/completions", "/chat/completions"):
                return self._error(404, "not found")
            if path != "/api/chat" and app.api_key and \
                    self.headers.get("Authorization", "") != f"Bearer {app.api_key}":
                return self._error(401, "a valid API key is needed: Authorization: Bearer <key>")
            refused = app.limiter.enter(self._addr())
            if refused:
                return self._error(*refused)
            try:
                body = self._body()
                if path == "/api/chat":
                    if body.get("stream"):
                        return self._stream_chat(body)
                    return self._send(200, app.chat.answer(body))
                if body.get("tools"):
                    if app.coding is None:
                        return self._error(400, "tool calls are not enabled on this server")
                    full = app.coding.complete(body)
                else:
                    full = app.chat.complete(body)
                if not body.get("stream"):
                    return self._send(200, full)
                events = full and list(chunks(full))
                data = b"".join(b"data: " + json.dumps(e, ensure_ascii=False).encode("utf-8") + b"\n\n"
                                for e in events) + b"data: [DONE]\n\n"
                self._send(200, raw=data, ctype="text/event-stream")
            except OverflowError:
                self._error(413, "request too large")
            except (ValueError, KeyError, TypeError) as e:
                self._error(400, str(e))
            finally:
                app.limiter.leave()

        def _stream_chat(self, body):
            """/api/chat with "stream": true, as server-sent events: {"type": "start"}, {"type": "sources", "sources"}
            when the search is done, {"type": "delta", "text"} per piece of the answer as it is written (or
            {"type": "text", "text"}: the whole text so far, when it changed other than at its end), then
            {"type": "done", "answer", "sources", "secs"} with the final, tidied answer, or {"type": "error",
            "message"}; then [DONE]."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self._cors()
            self.end_headers()
            sent = [""]

            def emit(obj):
                self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n")
                self.wfile.flush()

            def on_event(kind, value):
                if kind == "sources":
                    emit(dict(type="sources", sources=value))
                elif kind == "text":
                    if value.startswith(sent[0]):
                        if len(value) > len(sent[0]):
                            emit(dict(type="delta", text=value[len(sent[0]):]))
                    else:
                        emit(dict(type="text", text=value))
                    sent[0] = value

            try:
                emit(dict(type="start"))
                try:
                    emit(dict(type="done", **app.chat.answer(body, on_event=on_event)))
                except (ValueError, KeyError, TypeError) as e:
                    emit(dict(type="error", message=str(e)))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):       # the visitor left: the answer stops with them
                pass

        def log_message(self, fmt, *args):
            sys.stderr.write("%s %s\n" % (self._addr(), fmt % args))

    return Handler


def serve(app, host="127.0.0.1", port=8080):
    """Start the server in a background thread; returns it (server.server_address has the port)."""
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="a chat fine-tune folder (model.pt, or model.safetensors and "
                    "config.json, with tokenizer.json beside), or any exealm.hub.load_ckpt name")
    ap.add_argument("--tokenizer", default="auto")
    ap.add_argument("--library", default=None, help="entries .jsonl(.gz) (deploy/build_library.py) or an index folder")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--retrieve", default="always", choices=["always", "tool"])
    ap.add_argument("--max_steps", type=int, default=2, help="the model's turns: it may search once more")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"],
                    help="the weights' type in memory: bf16 halves it (12 GB to 6 GB at 3B)")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--max_new_tokens", type=int, default=8192,
                    help="a chat answer's tokens at most, whatever the request asks (its max_tokens)")
    ap.add_argument("--default_tokens", type=int, default=600, help="a chat answer's tokens when the request sets none")
    ap.add_argument("--temperature", type=float, default=0.0, help="chat answers (0: greedy); tool calls are greedy")
    ap.add_argument("--no_web", action="store_true", help="the library alone: no Wikipedia, arXiv or web search")
    ap.add_argument("--web_timeout", type=float, default=3.0, help="seconds each web source may take")
    ap.add_argument("--about", default=os.path.join(HERE, "about_entries.jsonl"),
                    help="facts about the model (title, text per line), read for questions about it; '' for none")
    ap.add_argument("--reranker", default=os.environ.get("EXEALM_RERANKER"),
                    help="a cross-encoder (BAAI/bge-reranker-v2-m3, as in the benchmarks) to pick the best paragraphs "
                    "of the library and web results; needs transformers. Without it, the question's words decide")
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--no_tools", action="store_true", help="refuse Heliod-style tool calls")
    ap.add_argument("--api_key", default=os.environ.get("EXEALM_API_KEY"), help="required on /v1 (not on the page)")
    ap.add_argument("--cors_origin", default=os.environ.get("EXEALM_CORS_ORIGIN", "*"),
                    help="Access-Control-Allow-Origin: * (any site), a site such as https://exealabs.org, or '' (none)")
    ap.add_argument("--rate", type=int, default=12, help="questions a minute from one address")
    ap.add_argument("--queue", type=int, default=8, help="requests waiting or running at once")
    ap.add_argument("--model_id", default="exealm-3b")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args(argv)
    import torch
    from exealm.agent.backends import ModelBackend
    from exealm.agent.library import open_library
    from exealm.chat import load_chat_model
    from exealm.train.pretrain import pick_device
    t0 = time.time()
    dev = pick_device(a.device)
    model, tok = load_chat_model(a.ckpt, a.tokenizer, dev)
    if a.dtype != "fp32":
        model = model.to({"bf16": torch.bfloat16, "fp16": torch.float16}[a.dtype])
        if str(dev).startswith("cuda"):
            torch.cuda.empty_cache()                         # the 32-bit copy's memory, back to the GPU
    print(f"model loaded on {dev} ({a.dtype}, {time.time() - t0:.0f}s)", flush=True)
    library = open_library(a.library, tok) if a.library else None
    if library is not None:
        print(f"library: {len(library):,} entries ({time.time() - t0:.0f}s)", flush=True)
    web = None if a.no_web else WebSearch(timeout=a.web_timeout, full_articles=bool(a.reranker))
    if web is not None:
        print(f"web search: {', '.join(web.names)}", flush=True)
    reranker = Reranker(a.reranker, dev) if a.reranker else None
    if reranker is not None:
        print(f"re-ranker: {a.reranker} ({time.time() - t0:.0f}s)", flush=True)
    lock = threading.Lock()
    Backend = streaming(ModelBackend)
    chat = ChatDemo(lambda: Backend(model, tok, a.window, a.max_new_tokens, a.temperature,
                                    a.top_k if a.temperature > 0 else None), library,
                    a.topk, a.retrieve, a.max_steps, a.model_id, lock, max_tokens=a.max_new_tokens, web=web,
                    reranker=reranker, default_tokens=a.default_tokens,
                    about=[json.loads(x) for x in open(a.about, encoding="utf-8") if x.strip()] if a.about else None)
    coding = None
    if not a.no_tools:
        coding = CodingService(lambda: ModelBackend(model, tok, a.window, 1024, 0, None), a.model_id,
                               max_new_tokens=1024)
        coding.lock = lock                                   # one model, one request at a time
    info = dict(ckpt=os.path.basename(os.path.normpath(a.ckpt)), device=str(dev), dtype=a.dtype,
                library=os.path.basename(a.library) if a.library else None,
                entries=len(library) if library is not None else 0, tools=coding is not None,
                web=web.names if web is not None else [], reranker=a.reranker)
    app = App(chat, coding, info, a.api_key, Limiter(a.rate, a.queue), cors_origin=a.cors_origin or None)
    httpd = serve(app, a.host, a.port)
    print(f"ExeaLM demo on http://{a.host}:{httpd.server_address[1]}/ ({time.time() - t0:.0f}s)", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        httpd.shutdown()


if __name__ == "__main__":
    main()
