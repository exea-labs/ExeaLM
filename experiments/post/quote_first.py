"""Quote first, then answer: a training-free check of the evidence-first idea before post-training for it.

The post-training planned next (docs/post_training.md, experiments/post/evidence_pack.py) teaches the model to write
the facts it needs from the given text, as quotes, before it answers. This asks what the frozen model does with that
layout untrained, with the paper in hand (QASPER test, E5's top 3 paragraphs, as in experiments/trm/):

    plain          the paragraphs, the question, "Answer:", the reference answer (scored): what we use now
    quote_free     the paragraphs, the question, "Facts:", whatever the model writes there (greedy, until it writes
                   "Answer:" or --facts_tokens), then "Answer:" and the reference answer
    quote_verbatim the same, keeping only the lines that appear word for word in the paragraphs (none: " none")
    e5_sentences   the Facts block filled with the two sentences of the paragraphs E5 ranks highest for the question,
                   with no model: does the model's own choice beat a plain search over sentences
    gold_facts     the Facts block filled with the annotators' evidence (two lines, at most 400 characters each)

Also reported: quotes a question, the share of quotes found word for word in the paragraphs, and the share of
questions with at least one. Intervals resample papers.

Rule, fixed before any score is seen (bits per byte on the reference answer):
    1. quoting first helps the untrained model if quote_verbatim or quote_free is at least 1% lower than plain, with
       its interval below 1
    2. the model's own choice of facts matters if quote_verbatim is lower than e5_sentences, interval below 1
Neither passing says the post-training has to teach the layout from scratch, not that it cannot work.

    python experiments/post/quote_first.py --items qasper_test_items.jsonl --ckpts hf:ragpost_exealm_3b_v2 \\
        --limit 600 --out results/studio/quote_first_3b.json
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "trm"))
sys.path.insert(0, os.path.join(HERE, "..", "external"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from evidence_loop import bits_ours, drafts, head_of, load_ckpt, paired, pick  # noqa: E402


def norm(s):
    return " ".join(s.lower().split())


def quotes_of(text):
    """The facts in a generated Facts block: one a line, list marks and quote marks stripped, at least 20 characters."""
    out = []
    for line in text.split("\n"):
        q = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip("\"'“”").strip()
        if len(q) >= 20:
            out.append(q)
    return out


def verbatim(quotes, head):
    h = norm(head)
    return [q for q in quotes if norm(q) in h]


def facts_block(quotes):
    return "".join(f'\n- "{q}"' for q in quotes) if quotes else " none"


def sentences(paras, lo=30, hi=400):
    return [s.strip() for p in paras for s in re.split(r"(?<=[.!?])\s+", p) if lo <= len(s.strip()) <= hi]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--items", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--facts_tokens", type=int, default=96)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--dense", default="intfloat/e5-large-v2")
    ap.add_argument("--tokenizer", default="data/exealm-pretrain/slice-30b-r2/tokenizer")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows_out", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    from dense import Dense
    from exealm.data.tokenizer import load as load_tokenizer
    from exealm.train.pretrain import pick_device
    dev = pick_device("auto")
    rows = []
    for line in open(a.items, encoding="utf-8"):
        it = json.loads(line)
        paras = [p for p in it["source"].split("\n")[1:] if len(p) > 40]
        if paras:
            rows.append(dict(id=it["id"], paper=it["id"].split("/")[0], paras=paras, prefix=it["prefix"],
                             target=it["target"], gold=it.get("pasted"),
                             q=it["prefix"].split("\n")[1][len("Question: "):]))
    rows = rows[:a.limit] if a.limit else rows
    e5 = Dense(a.dense, dev)
    pv, last = None, None
    for r in rows:
        if r["paper"] != last:
            pv, last = e5.embed(r["paras"], bs=128), r["paper"]
        qv = e5.embed([r["q"]], query=True)[0]
        order = [int(i) for i in torch.argsort(pv @ qv, descending=True, stable=True)]
        kept = pick(r["paras"], order)
        r["head"] = head_of(r["paras"], kept)
        sents = sentences([r["paras"][i] for i in kept])
        if sents:
            top = torch.argsort(e5.embed(sents, bs=128) @ qv, descending=True)[:2].tolist()
            r["e5_sents"] = [sents[i] for i in reversed(top)]          # the best last
        else:
            r["e5_sents"] = []
        r["pre"] = r["prefix"].rsplit("Answer:", 1)[0]
        r["bytes"] = len(r["target"].encode("utf-8"))
    del e5
    print(f"{len(rows)} questions on {len({r['paper'] for r in rows})} papers ({time.time() - t0:.0f}s)", flush=True)

    tok = load_tokenizer(a.tokenizer)
    tok.no_truncation()
    tok.no_padding()
    eot = tok.token_to_id("<|endoftext|>")
    decode = lambda ids: tok.decode(ids, skip_special_tokens=True)   # noqa: E731
    rng = np.random.default_rng(0)
    res = dict(questions=len(rows), papers=len({r["paper"] for r in rows}), facts_tokens=a.facts_tokens, ckpts={})
    out_rows = {r["id"]: dict(id=r["id"], target_bytes=r["bytes"], runs={}) for r in rows}
    for ck in a.ckpts:
        model, name = load_ckpt(ck, dev)
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
        with amp:
            gen = drafts(model, [[eot] + tok.encode(r["head"] + r["pre"] + "Facts:").ids for r in rows], eot,
                         a.facts_tokens, a.batch, decode=decode, stop="Answer:")
            print(f"{name}: facts written ({time.time() - t0:.0f}s)", flush=True)
            bits, stats = {}, {}
            for r, g in zip(rows, gen):
                facts = decode(g).split("Answer:")[0]
                qs = quotes_of(facts)
                vq = verbatim(qs, r["head"])
                texts = dict(plain=r["head"] + r["prefix"],
                             quote_free=r["head"] + r["pre"] + "Facts:" + facts.rstrip() + "\nAnswer:",
                             quote_verbatim=r["head"] + r["pre"] + "Facts:" + facts_block(vq) + "\nAnswer:",
                             e5_sentences=r["head"] + r["pre"] + "Facts:" + facts_block(r["e5_sents"]) + "\nAnswer:")
                if r["gold"]:
                    g_lines = [x[:400] for x in r["gold"].split("\n") if x.strip()][:2]
                    texts["gold_facts"] = r["head"] + r["pre"] + "Facts:" + facts_block(g_lines) + "\nAnswer:"
                bits[r["id"]] = {k: bits_ours(model, tok, eot, v + r["target"], len(v), dev) for k, v in texts.items()}
                stats[r["id"]] = dict(quotes=len(qs), verbatim=len(vq), facts_chars=len(facts))
                out_rows[r["id"]]["runs"][name] = dict(bits={k: round(v, 3) for k, v in bits[r["id"]].items()},
                                                       facts=facts[:600], **stats[r["id"]])   # rows stay off the repo
        print(f"{name}: scored ({time.time() - t0:.0f}s)", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        groups = np.array([r["paper"] for r in rows])
        col = lambda arm: np.array([bits[r["id"]].get(arm, np.nan) for r in rows])   # noqa: E731
        nb = np.array([r["bytes"] for r in rows], dtype=float)
        arms = ["plain", "quote_free", "quote_verbatim", "e5_sentences", "gold_facts"]
        rec = dict(bpb={k: round(float(np.nansum(col(k)) / nb[~np.isnan(col(k))].sum()), 4) for k in arms},
                   quotes_per_question=round(float(np.mean([s["quotes"] for s in stats.values()])), 3),
                   verbatim_share=round(float(sum(s["verbatim"] for s in stats.values()) /
                                              max(1, sum(s["quotes"] for s in stats.values()))), 4),
                   questions_with_a_verbatim_quote=round(float(np.mean([s["verbatim"] > 0 for s in stats.values()])),
                                                         4),
                   compare={})
        for x, y in (("quote_free", "plain"), ("quote_verbatim", "plain"), ("e5_sentences", "plain"),
                     ("quote_verbatim", "e5_sentences"), ("gold_facts", "plain")):
            A, B = col(x), col(y)
            ok = ~np.isnan(A) & ~np.isnan(B)
            rec["compare"][f"{x}/{y}"] = paired(A[ok], B[ok], groups[ok], rng)
        win = lambda c: c["ratio"] <= 0.99 and c["ci95"][1] < 1      # noqa: E731
        c = rec["compare"]
        rec["verdict"] = dict(quoting_helps_untrained=win(c["quote_verbatim/plain"]) or win(c["quote_free/plain"]),
                              own_choice_matters=c["quote_verbatim/e5_sentences"]["ci95"][1] < 1)
        res["ckpts"][name] = rec
        print(f"== {name}: " + "  ".join(f"{k} {v}" for k, v in rec["bpb"].items()), flush=True)
        print(f"   quotes a question {rec['quotes_per_question']}, word for word {rec['verbatim_share']}, "
              f"questions with one {rec['questions_with_a_verbatim_quote']}", flush=True)
        for k, v in c.items():
            print(f"   {k:30s} {v['ratio']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]", flush=True)
        print(f"   verdict: {rec['verdict']}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    if a.rows_out:
        with open(a.rows_out, "w") as f:
            for row in out_rows.values():
                f.write(json.dumps(row) + "\n")
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
