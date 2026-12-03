"""A larger released model on the text-search baseline's questions, with nothing and with the evidence our 3B got:
answer F1 and exact match by the same rules (results/expanse/README.md, section 39).

The question this answers: does the 3B ExeaLM with library search answer better than Qwen3.5-9B-Base, three times its
size, answering from its own weights? And, beside it: what is the same evidence worth to the 9B?

    none      the 9B gets the question alone (text_rag.py's arm "none": the prefix, nothing before it)
    same      the 9B gets exactly the paragraphs our 3B was given in --arm (each question's indices from the 3B's rows,
              packed with our tokenizer into the same budget and cut the same way, the best last), then the question
    ours      the 3B's own answers and scores in --arm, read from its rows (text_rag.py --rows_out); not rerun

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

SETS = ("qasper_paper", "hotpotqa", "musique", "qasper")


def build(rows, ours, arm, ntok, window, answer_room):
    """Each row's two prompts: the question alone, and the 3B's evidence in `arm` then the question."""
    for r in rows:
        budget = 2 * window - 1 - ntok(r["prefix"]) - answer_room
        idx = ours[(r["set"], r["id"])]["given"][arm]
        kept = pack(r["paras"], idx, ntok, budget, k=len(idx))
        r["prompt_none"] = r["prefix"]
        r["prompt_same"] = head(kept) + r["prefix"]
        r["given"] = [i for i, _ in kept]
    return rows


def summarize(rows, ours, arm, rng):
    out = {}
    for s in SETS:
        rs = [r for r in rows if r["set"] == s]
        if not rs:
            continue
        g = np.array([r["group"] for r in rs])
        col = dict(big_none=[r["score_none"]["f1"] for r in rs], big_same=[r["score_same"]["f1"] for r in rs],
                   ours=[ours[(s, r["id"])]["score"][arm]["f1"] for r in rs],
                   ours_none=[ours[(s, r["id"])]["score"]["none"]["f1"] for r in rs])
        em = dict(big_none=[r["score_none"]["em"] for r in rs], big_same=[r["score_same"]["em"] for r in rs],
                  ours=[ours[(s, r["id"])]["score"][arm]["em"] for r in rs],
                  ours_none=[ours[(s, r["id"])]["score"]["none"]["em"] for r in rs])
        A = {k: np.array(v, dtype=float) for k, v in col.items()}
        out[s] = dict(n=len(rs), f1={k: round(100 * float(v.mean()), 2) for k, v in A.items()},
                      em={k: round(100 * float(np.mean(v)), 2) for k, v in em.items()},
                      ours_minus_big_none=paired_diff(A["ours"], A["big_none"], g, rng),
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

    build(rows, ours, a.arm, ntok, a.window, a.answer_room)
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=a.gpu_mem)
    sp = SamplingParams(temperature=0, max_tokens=a.answer_tokens, stop=["\n"])
    outs = llm.generate([r["prompt_none"] for r in rows] + [r["prompt_same"] for r in rows], sp)
    texts = [o.outputs[0].text.split("\n")[0].strip() for o in outs]
    for r, x, y in zip(rows, texts[:len(rows)], texts[len(rows):]):
        r["answer_none"], r["answer_same"] = x, y
        f, e = f1_em(x, r["refs"])
        r["score_none"] = dict(f1=f, em=e)
        f, e = f1_em(y, r["refs"])
        r["score_same"] = dict(f1=f, em=e)
    res = dict(model=a.model, ours=a.ckpt_name, arm=a.arm, answer_tokens=a.answer_tokens, window=a.window,
               answer_room=a.answer_room, sets=summarize(rows, ours, a.arm, np.random.default_rng(0)),
               secs=round(time.time() - t0))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    for s, v in res["sets"].items():
        d = v["ours_minus_big_none"]
        print(f"{s} ({v['n']}): F1 9B none {v['f1']['big_none']}, 9B same evidence {v['f1']['big_same']}, "
              f"3B {a.arm} {v['f1']['ours']}, 3B none {v['f1']['ours_none']}; 3B - 9B none {d['points']:+.2f} "
              f"[{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]", flush=True)
    if a.rows_out:
        with open(a.rows_out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(dict(set=r["set"], id=r["id"], given=r["given"], answer_none=r["answer_none"],
                                        answer_same=r["answer_same"], score_none=r["score_none"],
                                        score_same=r["score_same"]), ensure_ascii=False) + "\n")
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
