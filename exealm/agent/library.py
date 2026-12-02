"""The library search as a tool: one call, search(query, k), whatever the library's size.

    TextLibrary      word-level BM25 over entries held in memory (a .jsonl or .jsonl.gz of {"title", "text", ...}).
                     For tests, laptops and small libraries (v1's 18,545 entries; a slice of v2's written tier).
    TokenLibrary     the study's search (experiments/library/index.py): BM25 over token ids, an inverted index in
                     parts, memory-mapped, so it opens the 36.8M-passage human tier as fast as v1. The query is
                     encoded with the model's tokenizer and the passages decoded with it.

Both return [{"rank", "score", "id", "title", "text", ...}] best first, with whatever else an entry carries (source,
license, url). `open_library(path, tok)` picks the kind from the path. docs/library.md describes the library itself.
"""
import gzip
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

_WORD = re.compile(r"\w+", re.UNICODE)
_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿]")


def words(text):
    """Lowercased words; a run with Japanese or Chinese characters becomes its character bigrams (no spaces there)."""
    out = []
    for w in _WORD.findall(text.lower()):
        if _CJK.search(w):
            out += [w[i:i + 2] for i in range(max(1, len(w) - 1))]
        else:
            out.append(w)
    return out


def read_entries(path):
    """Entries from a .jsonl or .jsonl.gz: "title" (or "topic") and "text" (or "entry", "content", "passage")."""
    out = []
    with (gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            rec = json.loads(line)
            text = next((rec[k] for k in ("text", "entry", "content", "passage") if isinstance(rec.get(k), str)), None)
            if text is None:
                continue
            e = {k: v for k, v in rec.items() if k not in ("text", "entry", "content", "passage")}
            e.update(id=rec.get("id", i), title=rec.get("title") or rec.get("topic") or "", text=text)
            out.append(e)
    return out


class TextLibrary:
    def __init__(self, entries, k1=1.2, b=0.75):
        self.entries = list(entries)
        self.k1, self.b = k1, b
        self.post = defaultdict(list)                       # word -> [(entry, term frequency)]
        self.lens = []
        for i, e in enumerate(self.entries):
            tf = Counter(words((e.get("title") or "") + "\n" + e["text"]))
            self.lens.append(sum(tf.values()))
            for w, c in tf.items():
                self.post[w].append((i, c))
        self.avg = sum(self.lens) / max(1, len(self.lens))

    @classmethod
    def from_jsonl(cls, path):
        return cls(read_entries(path))

    def __len__(self):
        return len(self.entries)

    def search(self, query, k=3):
        n = len(self.entries)
        score = defaultdict(float)
        for w in set(words(query)):
            plist = self.post.get(w)
            if not plist:
                continue
            idf = math.log1p((n - len(plist) + 0.5) / (len(plist) + 0.5))
            for i, tf in plist:
                score[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
        best = sorted(score, key=lambda i: (-score[i], i))[:k]
        return [dict(self.entries[i], rank=r + 1, score=round(score[i], 4)) for r, i in enumerate(best)]


class TokenLibrary:
    """experiments/library/index.py's Index, searched with text. `index`: one index folder or several (tiers searched
    as one ranking; search two tiers with two TokenLibrary objects, as docs/library.md does). The passages are read
    from the packs the index was built from (each part's meta.json names its pack)."""

    def __init__(self, index, tok, max_df=0.1, skip=()):
        here = os.path.dirname(os.path.abspath(__file__))
        sys.path.insert(0, os.path.join(here, "..", "..", "experiments", "library"))
        import index as ix                                  # experiments/library/index.py
        self.idx = ix.Index(index)
        self.tok, self.max_df = tok, max_df
        eot = tok.token_to_id("<|endoftext|>")
        self.skip = tuple(s for s in (eot, *skip) if s is not None)

    def __len__(self):
        return self.idx.n

    def search(self, query, k=3):
        d, s = self.idx.search(self.tok.encode(query).ids, k=k, max_df=self.max_df, skip=self.skip)
        out = []
        for r, (i, sc) in enumerate(zip(d.tolist(), s.tolist())):
            text = self.tok.decode(self.idx.passage(int(i)))
            title, _, body = text.partition("\n")
            out.append(dict(rank=r + 1, score=round(float(sc), 4), id=int(i), title=title.strip()[:200],
                            text=body if body.strip() else text))
        return out


def open_library(path, tok=None, **kw):
    """A TextLibrary for a .jsonl(.gz) file, a TokenLibrary for an index folder (ptr.npy or part_* inside)."""
    if path.endswith((".jsonl", ".jsonl.gz")):
        return TextLibrary.from_jsonl(path)
    parts = path.split("+")                                 # several index folders searched as one ranking
    if all(os.path.isdir(p) for p in parts):
        if tok is None:
            raise ValueError("a token index needs the tokenizer it was built with")
        return TokenLibrary(parts, tok, **kw)
    raise ValueError(f"{path}: expected a .jsonl(.gz) of entries or an index folder (experiments/library/index.py)")
