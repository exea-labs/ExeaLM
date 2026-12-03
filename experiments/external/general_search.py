"""One library search for every question, with its settings fixed before any score is seen: the same pipeline for
research questions, code and anything else, so that nothing in it is fitted to one benchmark.

    1. Candidates. The top CAND passages of each library tier for the question, by the keyword search the harness
       uses (written tier: the entries written for the library, which explain concepts; human tier: papers, code,
       questions and answers people wrote). If the question names a document on a "Paper: <title>" line, that
       document is also opened by its exact title (qasper_lib2.py's title table), as a person opens the paper they
       are asking about.
    2. Paragraphs. Every candidate is split at blank lines into paragraphs (at most PARA_CHARS characters, longer ones
       split at line breaks). A paragraph that shares a 13-token window with the reference answer is dropped, and so
       are the written entries that overlap a benchmark (indep_build.py's rules).
    3. Ranking. E5-large-v2 ranks all the paragraphs of both tiers together for the whole question. The top K, at
       most CHARS characters, go before the question, best last.

Because both tiers are ranked together, an explanation from the written tier competes with the paper's own text: a
question gets whichever the ranking judges closest, a definition or a method's description as readily as the passage
that holds the answer. That is the library's second job, beyond looking up a fact: giving the model the concepts
around a question.

The settings below were set before this search was scored: K and CHARS are qasper_paper.py's (section 30), CAND is
indep_build.py's search depth halved for time, and E5-large-v2 is checked on QASPER's validation split
(qasper_select.py --split validation), not on its test questions.

Two stages, because the library index and the embedding model live in different environments on Expanse:

    python experiments/external/general_search.py cands --library "written=...;human=..." \\
        --exclude written=data/library_v2/written_bench_hits.json --title_table .../human_titles.pkl \\
        --out .../general_cands.jsonl                                   # exealm environment, one GPU
    python experiments/external/general_search.py rank --cands .../general_cands.jsonl \\
        --out .../indep_general.jsonl                                   # any environment with transformers
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))

CAND = 10            # passages from each tier's keyword search
PARA_CHARS = 1500    # longest paragraph
K = 3                # paragraphs given
CHARS = 2500         # characters given, at most
MODEL = "intfloat/e5-large-v2"


def paragraphs(text, cap=PARA_CHARS):
    out = []
    for block in text.split("\n\n"):
        block = block.strip()
        while len(block) > cap:
            cut = block.rfind("\n", 0, cap)
            if cut < cap // 3:
                cut = block.rfind(" ", 0, cap)
            if cut <= 0:
                cut = cap
            out.append(block[:cut].strip())
            block = block[cut:].strip()
        if block:
            out.append(block)
    return out


def cands(a):
    import torch  # noqa: F401
    from indep_build import NGRAM, SETS, shares_window
    from qasper_lib2 import norm, title_table
    from exealm.data.decontam import window_hashes
    from exealm.data.tokenizer import load as load_tokenizer
    from exealm.eval.harness import library_index_module
    from exealm.train.pretrain import pick_device
    t0 = time.time()
    dev = pick_device("auto")
    tok = load_tokenizer(a.tokenizer)
    tok.no_truncation()
    tok.no_padding()
    ix = library_index_module()
    tiers = {}
    for part in a.library.split(";"):
        name, paths = part.split("=", 1)
        tiers[name] = ix.Index(paths.split("+"))
        if dev.type == "cuda":
            tiers[name].to(dev)
    exclude = {}
    for part in filter(None, a.exclude.split(";")):
        name, path = part.split("=", 1)
        exclude[name] = {int(k) for k in json.load(open(path))["drop"]}
    human = tiers.get("human")
    table = title_table(human, tok, a.title_table) if (a.title_table and human is not None) else {}
    skip = (0, *tok.encode("\n\n").ids)

    def first_line(d):
        return tok.decode(list(human.passage(d)[:48]), skip_special_tokens=True).split("\n")[0].strip()

    items = []
    if a.items:                       # questions built elsewhere (experiments/synth/scicode.py), one JSON object a line
        items = [json.loads(line) for line in open(a.items, encoding="utf-8")]
        items = items[:a.limit] if a.limit else items
    else:
        for s in a.sets.split(","):
            got = SETS[s](a.split) if s == "qasper" else SETS[s]()
            items += got[:a.limit] if a.limit else got
    print(f"{len(items)} items ({time.time() - t0:.0f}s)", flush=True)
    n_par = []
    with open(a.out, "w", encoding="utf-8") as f:
        for it in items:
            q = tok.encode(it.get("query") or it["prefix"]).ids          # an item may name its own search text
            tgt_h = np.unique(window_hashes(np.asarray(tok.encode(it["target"]).ids, dtype=np.int64), NGRAM))
            src_h = (np.unique(window_hashes(np.asarray(tok.encode(it["source"]).ids, dtype=np.int64), NGRAM))
                     if it.get("source") else None)
            docs = []                                             # (tier, passage id)
            for name, idx in tiers.items():
                find = idx.search_gpu if dev.type == "cuda" else idx.search
                got = [int(d) for d in find(q, k=a.cand * 3, max_df=0.1, skip=skip)[0]]   # room for exclusions
                docs += [(name, d) for d in got if d not in exclude.get(name, ())][:a.cand]
            title_doc = None
            line0 = it["prefix"].split("\n")[0]
            if table and line0.startswith("Paper: "):
                hit = table.get(norm(line0[len("Paper: "):])[:300])
                if hit is not None:
                    title_doc = int(hit)
                    t0_ = first_line(title_doc)
                    run, d = [title_doc], title_doc + 1
                    while d < human.n and d - title_doc <= 300 and first_line(d) == t0_:
                        run.append(d)
                        d += 1
                    docs += [("human", d) for d in run if ("human", d) not in docs]
            paras, tier, from_src, dropped = [], [], [], 0
            for name, d in docs:
                ids = list(tiers[name].passage(d))
                for para in paragraphs(tok.decode(ids, skip_special_tokens=True)):
                    p_ids = tok.encode(para).ids
                    if len(tgt_h) and shares_window(p_ids, tgt_h):
                        dropped += 1
                        continue
                    paras.append(para)
                    tier.append(name)
                    from_src.append(bool(src_h is not None and shares_window(p_ids, src_h)))
            n_par.append(len(paras))
            item = {k: it[k] for k in ("set", "id", "prefix", "target", "pasted", "query", "refs", "pop") if k in it}
            f.write(json.dumps(dict(item=item, paras=paras, tier=tier, from_source=from_src, title_doc=title_doc,
                                    dropped_answer=dropped), ensure_ascii=False) + "\n")
    print(f"wrote {a.out}: median {int(np.median(n_par))} paragraphs an item ({time.time() - t0:.0f}s)")


def rank(a):
    import torch
    from dense import Dense
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    dense = Dense(a.model, dev)
    stats = {}
    with open(a.out, "w", encoding="utf-8") as f:
        for line in open(a.cands, encoding="utf-8"):
            c = json.loads(line)
            it = c["item"]
            query = it["prefix"].rsplit("Answer:", 1)[0].strip() if it["prefix"].rstrip().endswith("Answer:") \
                else it["prefix"]
            kept, used, chosen = [], 0, []
            if c["paras"]:
                order = [int(x) for x in dense.rank(query, c["paras"])]
                for x in order[:a.k]:
                    para = c["paras"][x][:max(0, a.chars - used)]
                    if not para:
                        break
                    kept.append(para)
                    chosen.append(x)
                    used += len(para) + 2
            s = stats.setdefault(it["set"], dict(items=0, written_first=0, source_first=0))
            s["items"] += 1
            if chosen:
                s["written_first"] += c["tier"][chosen[0]] == "written"
                s["source_first"] += bool(c["from_source"][chosen[0]])
            name = f"{it['set']}_gs"
            it.update(set=name, type=name, bm25="".join(p + "\n\n" for p in reversed(kept)), kind="item", sep="",
                      target_bytes=len(it["target"].encode("utf-8")), bits={},
                      meta=dict(paras=len(c["paras"]), given=len(kept), tiers=[c["tier"][x] for x in chosen],
                                source_found=bool(chosen) and bool(c["from_source"][chosen[0]]),
                                title_doc=c["title_doc"], dropped_answer=c["dropped_answer"]))
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    out = {k: dict(items=v["items"], written_first=round(v["written_first"] / v["items"], 4),
                   source_first=round(v["source_first"] / v["items"], 4)) for k, v in stats.items()}
    out["settings"] = dict(cand=getattr(a, "cand", CAND), para_chars=PARA_CHARS, k=a.k, chars=a.chars, model=a.model)
    print(json.dumps(out, indent=1))
    if a.summary:
        json.dump(out, open(a.summary, "w"), indent=1)
    print("wrote", a.out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["cands", "rank"])
    ap.add_argument("--sets", default="qasper,pubmedqa,bigcodebench,ds1000")
    ap.add_argument("--items", default=None, help="cands: a JSONL of items (set, id, prefix, target, pasted and an "
                    "optional query, the text searched for) instead of --sets")
    ap.add_argument("--split", default="test", help="QASPER's split (validation: the development split)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cand", type=int, default=CAND, help="passages from each tier's keyword search")
    ap.add_argument("--library", default=None)
    ap.add_argument("--exclude", default="")
    ap.add_argument("--title_table", default=None)
    ap.add_argument("--tokenizer", default="data/exealm-pretrain/slice-30b-r2/tokenizer")
    ap.add_argument("--cands", default=None)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--chars", type=int, default=CHARS)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cands(a) if a.stage == "cands" else rank(a)


if __name__ == "__main__":
    main()
