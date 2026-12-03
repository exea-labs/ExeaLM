"""A larger released model on the text-search baseline's questions, with nothing and with the evidence our 3B got:
answer F1 and exact match by the same rules (results/expanse/README.md, section 39).

The question this answers: does the 3B ExeaLM with library search answer better than Qwen3.5-9B-Base, three times its
size, answering from its own weights? And, beside it: what is the same evidence worth to the 9B?

    none0     the 9B gets the question alone (text_rag.py's arm "none": the prefix, nothing before it), zero-shot
    none      the same after three worked examples of the set's format from its training split (short answers), the
              way a base model is scored: the main comparison, chosen before the 9B's answers were read
    same      the three examples, then exactly the paragraphs our 3B was given in --arm (each question's indices from
              the 3B's rows, packed with our tokenizer into the same budget and cut the same way, the best last), then
              the question
    ours      the 3B's own answers and scores in --arm, read from its rows (text_rag.py --rows_out); not rerun

Our 3B answers zero-shot: its library post-training taught it this question-and-answer format, which the base 9B never
saw. The first version of this script scored the 9B's first line, which was empty for 95% of HotpotQA questions (the
9B starts its answer on a new line); every 9B answer is now its first non-empty line. Our 3B's first line is empty
for 1 or 2 questions a set, so the rule is the same in effect. Qwen3.5-9B-Base also opens many answers with
"<think>" (it was trained to reason before answering) and cannot finish in 48 tokens; the second run scored those as
empty (HotpotQA, three examples: 3.9 F1), so the think tags are now forbidden and it answers directly.

The arm is fixed before the 9B is run, one for every set: ce_top2, the re-ranker's top 2 (sections 39 and 40). Every
answer is the first line of a greedy continuation of at most 48 tokens, scored with text_rag.f1_em against the same
references. A base model continuing text, with no chat template, as our models are. The 9B reads the whole prompt at
once; our model reads it in 512-token windows.

On HotpotQA and MuSiQue the paragraphs come from each question's own candidate pool (the benchmark's distractor
setting), not from our library; QASPER through the library is the set where they come from the library. Intervals
resample questions (papers for QASPER).

    python experiments/baseline/big_closed_book.py --pools paper=$E/qasper_test_items.jsonl \\
        hotpotqa=$E/hotpotqa_dev_items.jsonl musique=$E/musique_dev_items.jsonl library=$E/general_cands.jsonl \\
        --per_set 400 --rows $E/text_rag_3b_topk.jsonl --ckpt_name ragpost_exealm_3b_v2 \\
        --model $P/hf/Qwen3.5-9B-Base --out results/expanse/big_closed_book_9b.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "trm"))
sys.path.insert(0, os.path.join(HERE, "..", "external"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from text_rag import f1_em, head, load_pool, pack, paired_diff  # noqa: E402

SETS = ("qasper_paper", "hotpotqa", "musique", "qasper", "nq", "triviaqa", "popqa", "hotpot_open", "musique_open")


def build(rows, ours, arm, ntok, window, answer_room, shots=None):
    """Each row's prompts: the question alone (none0), after the set's worked examples (none), and the examples, the
    3B's evidence in `arm`, then the question (same)."""
    shots = shots or {}
    for r in rows:
        budget = 2 * window - 1 - ntok(r["prefix"]) - answer_room
        idx = ours[(r["set"], r["id"])]["given"][arm]
        kept = pack(r["paras"], idx, ntok, budget, k=len(idx))
        ex = shots.get(r["set"], "")
        r["prompt_none0"] = r["prefix"]
        r["prompt_none"] = ex + r["prefix"]
        r["prompt_same"] = ex + head(kept) + r["prefix"]
        r["given"] = [i for i, _ in kept]
    return rows


def examples(rows, k=3, seed=0, max_words=8):
    """k training questions with short answers as worked examples: "prefix target" blocks, a blank line after each."""
    import random
    short = [r for r in rows if len(r["target"].split()) <= max_words and r["target"].strip()]
    pick = random.Random(seed).sample(short, min(k, len(short)))
    return "".join(r["prefix"] + r["target"].rstrip() + "\n\n" for r in pick)


def first_line(text):
    return next((x.strip() for x in text.split("\n") if x.strip()), "")


def summarize(rows, ours, arm, rng):
    out = {}
    for s in SETS:
        rs = [r for r in rows if r["set"] == s]
        if not rs:
            continue
        g = np.array([r["group"] for r in rs])
        col = dict(big_none0=[r["score_none0"]["f1"] for r in rs], big_none=[r["score_none"]["f1"] for r in rs],
                   big_same=[r["score_same"]["f1"] for r in rs],
                   ours=[ours[(s, r["id"])]["score"][arm]["f1"] for r in rs],
                   ours_none=[ours[(s, r["id"])]["score"]["none"]["f1"] for r in rs])
        em = dict(big_none0=[r["score_none0"]["em"] for r in rs], big_none=[r["score_none"]["em"] for r in rs],
                  big_same=[r["score_same"]["em"] for r in rs],
                  ours=[ours[(s, r["id"])]["score"][arm]["em"] for r in rs],
                  ours_none=[ours[(s, r["id"])]["score"]["none"]["em"] for r in rs])
        A = {k: np.array(v, dtype=float) for k, v in col.items()}
        out[s] = dict(n=len(rs), f1={k: round(100 * float(v.mean()), 2) for k, v in A.items()},
                      em={k: round(100 * float(np.mean(v)), 2) for k, v in em.items()},
                      ours_minus_big_none=paired_diff(A["ours"], A["big_none"], g, rng),
                      ours_minus_big_none0=paired_diff(A["ours"], A["big_none0"], g, rng),
                      big_same_minus_ours=paired_diff(A["big_same"], A["ours"], g, rng),
                      big_same_minus_big_none=paired_diff(A["big_same"], A["big_none"], g, rng))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pools", nargs="+", required=True)
    ap.add_argument("--per_set", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rows", required=True, help="the 3B's text_rag.py --rows_out")
    ap.add_argument("--ckpt_name", default="ragpost_exealm_3b_v2")
    ap.add_argument("--arm", default="ce_top2")
    ap.add_argument("--model", required=True, help="a local Hugging Face model folder")
    ap.add_argument("--tokenizer", default="data/exealm-pretrain/slice-30b-r2/tokenizer", help="ours, for packing")
    ap.add_argument("--shot_pools", nargs="*", default=[], help="name=path of training items for the worked examples; "
                    "the paper pool's examples serve both QASPER sets")
    ap.add_argument("--shots", type=int, default=3)
    ap.add_argument("--shot_items", default=None, help="a JSONL of worked examples with their set (odqa_items.py)")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--answer_room", type=int, default=64)
    ap.add_argument("--answer_tokens", type=int, default=48)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows_out", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    ours = {}
    for line in open(a.rows, encoding="utf-8"):
        o = json.loads(line)
        run = o["runs"].get(a.ckpt_name)
        if run and a.arm in run.get("given", {}) and a.arm in run.get("score", {}) and "none" in run["score"]:
            ours[(o["set"], o["id"])] = run
    rows = []
    for spec in a.pools:
        name, path = spec.split("=", 1)
        rows += load_pool(name, path, a.per_set, a.limit)
    rows = [r for r in rows if r["set"] in SETS and r["kind"] == "qa" and (r["set"], r["id"]) in ours]
    print(f"{len(rows)} questions with the 3B's rows: " +
          ", ".join(f"{s} {sum(r['set'] == s for r in rows)}" for s in SETS), flush=True)
    from exealm.data.tokenizer import load as load_tokenizer
    tok = load_tokenizer(a.tokenizer)
    tok.no_truncation()
    tok.no_padding()
    counts = {}

    def ntok(text):
        if text not in counts:
            counts[text] = len(tok.encode(text).ids)
        return counts[text]

    shots = {}
    if a.shot_items:                                   # worked examples written per set (odqa_items.py --shots_out)
        for line in open(a.shot_items, encoding="utf-8"):
            r = json.loads(line)
            shots[r["set"]] = shots.get(r["set"], "") + r["prefix"] + r["target"].rstrip() + "\n\n"
    for spec in a.shot_pools:
        name, path = spec.split("=", 1)
        ex = examples(load_pool(name, path), a.shots)
        for s in (("qasper_paper", "qasper") if name == "paper" else (name,)):
            shots[s] = ex
    print("worked examples for: " + ", ".join(sorted(shots)), flush=True)
    build(rows, ours, a.arm, ntok, a.window, a.answer_room, shots)
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=a.gpu_mem)
    sp = SamplingParams(temperature=0, max_tokens=a.answer_tokens, bad_words=["<think>", "</think>"])
    arms = ("none0", "none", "same")
    outs = llm.generate([r[f"prompt_{x}"] for x in arms for r in rows], sp)
    texts = [first_line(o.outputs[0].text) for o in outs]
    for k, x in enumerate(arms):
        for r, t in zip(rows, texts[k * len(rows):(k + 1) * len(rows)]):
            f, e = f1_em(t, r["refs"])
            r[f"answer_{x}"], r[f"score_{x}"] = t, dict(f1=f, em=e)
    res = dict(model=a.model, ours=a.ckpt_name, arm=a.arm, answer_tokens=a.answer_tokens, window=a.window,
               answer_room=a.answer_room, sets=summarize(rows, ours, a.arm, np.random.default_rng(0)),
               secs=round(time.time() - t0))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    for s, v in res["sets"].items():
        d = v["ours_minus_big_none"]
        print(f"{s} ({v['n']}): F1 9B 0-shot {v['f1']['big_none0']}, 9B 3-shot {v['f1']['big_none']}, "
              f"9B 3-shot with the same evidence {v['f1']['big_same']}, "
              f"3B {a.arm} {v['f1']['ours']}, 3B none {v['f1']['ours_none']}; 3B - 9B none {d['points']:+.2f} "
              f"[{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]", flush=True)
    if a.rows_out:
        with open(a.rows_out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(dict(set=r["set"], id=r["id"], given=r["given"],
                                        **{f"{k}_{x}": r[f"{k}_{x}"] for k in ("answer", "score")
                                           for x in ("none0", "none", "same")}), ensure_ascii=False) + "\n")
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
