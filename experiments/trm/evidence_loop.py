"""A quick test of TRM-style refinement for the library, with every weight of the model left as it is, so that it drops
into any finished checkpoint (the 3B after training) with no retraining.

TRM (Jolicoeur-Martineau, 2025) refines an answer y and a latent z by applying one small network again and again. Here
the frozen model plays that network: y is a short draft answer the model writes from its current evidence, and z is the
evidence itself, three paragraphs of the paper. Each round the draft probes the model's state and steers the search:

    round 0   E5-large-v2 ranks the paper's paragraphs for the question; the top 3 are the evidence (what we use now)
    round t   the model reads the evidence and the question and writes a draft answer (greedy, one line);
              E5 ranks the paragraphs again for the question plus that draft; the top 3 are the new evidence
    stop      when the evidence no longer changes, or after --rounds drafts

Then the reference answer is scored (bits per byte, after the evidence, as indep_build.py does) for every way of
picking the evidence:
    none        no evidence
    e5          round 0, the current search
    hyde        one draft written with no evidence, then one E5 search (Gao et al., 2022): the model's knowledge alone
    refine1     one round: the draft reads round 0's evidence
    refine3     the rounds above until the evidence stops changing (at most --rounds): the recursive loop
    refine3+e5  refine3's ranking fused with round 0's (reciprocal rank), so a wrong draft cannot steer far
    round2..N   the evidence after each round (a question that has settled keeps its own), for the curve over rounds
    gold        the annotators' evidence paragraphs (an upper bound)
and hit@3: how often an evidence paragraph is among the three given.

QASPER test, 1,372 questions on 416 papers, the paper's paragraphs in hand (qasper_select.py's setting). Intervals are
95% bootstraps over papers, not questions, since one paper has several questions.

Decision rule, fixed before any score was seen. Against e5, on answer bits per byte:
    refine3 at least 1% lower with its interval below 1, and lower than refine1 with its interval below 1:
        recursion helps: build the TRM-style loop
    refine1 or refine3 at least 1% lower with its interval below 1, refine3 not clearly better than refine1:
        drafting and searching again helps; more rounds do not measurably beat one (no TRM-style loop)
    otherwise: no gain worth its cost; do not use it

    python experiments/trm/evidence_loop.py --ckpts runs/ragpost_exealm_500m_v2 runs/ragpost_exealm_3b_v2 \\
        --items $E/qasper_test_items.jsonl --out results/expanse/trm_evidence.json --rows_out $E/trm_evidence.jsonl
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "external"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from exealm import MemoryContext  # noqa: E402

ARMS = ("none", "e5", "hyde", "refine1", "refine3", "refine3+e5", "gold")


def load_ckpt(spec, dev):
    """(model in eval mode on dev, its name) for a run folder or model.pt, or hf:<run> from exea-labs/exealm-nairr
    (config.json and model.safetensors, as qasper_select.Upr reads them), so a machine without the run folders (the
    Mac Studio) can use the released checkpoints."""
    if spec.startswith("hf:"):
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from exealm import ExeaLM, Llama, ModelConfig
        run = spec[3:]
        d = os.path.join(snapshot_download("exea-labs/exealm-nairr", allow_patterns=[f"{run}/config.json",
                                                                                     f"{run}/model.safetensors"]), run)
        c = json.load(open(os.path.join(d, "config.json")))
        cfg = ModelConfig.from_dict(c["cfg"])
        model = ExeaLM(cfg, c["specs"]) if c["kind"] == "tonn" else Llama(cfg)
        model.load_state_dict(load_file(os.path.join(d, "model.safetensors")))
        return model.to(dev).eval(), run
    from exealm.train.pretrain import load_model
    model, ck = load_model(os.path.join(spec, "model.pt") if os.path.isdir(spec) else spec, "cpu")
    del ck
    return model.to(dev).eval(), os.path.basename(spec.rstrip("/"))


@torch.no_grad()
def bits_ours(model, tok, eot, text, cut, dev, window=512, max_tokens=4096):
    """indep_build.bits_ours, copied: that module imports the harness, which needs lm_eval, and this runs in the
    environment that has transformers for E5 instead. Bits on the tokens that end after character `cut`."""
    enc = tok.encode(text)
    ids, offs = [eot] + enc.ids, [(0, 0)] + list(enc.offsets)
    pos = [i for i, (s, e) in enumerate(offs) if e > cut and i > 0]
    if len(ids) > max_tokens:
        drop = len(ids) - max_tokens
        ids, pos = ids[drop:], [p - drop for p in pos if p - drop > 0]
    x = torch.tensor([ids], device=dev)
    state, logits = {}, []
    for s in range(0, len(ids), window):
        logits.append(model(x[:, s:s + window], MemoryContext(stream=state))[0])
    lp = torch.cat(logits, 1)[0].float().log_softmax(-1)
    p = torch.tensor(pos, device=dev)
    return float(-lp[p - 1].gather(1, x[0, p][:, None]).sum() / math.log(2))


@torch.no_grad()
def drafts(model, prompts, eot, max_new, batch=32, window=512, decode=None, stop="\n", conf=False):
    """Greedy continuations of token lists, in batches, read as a stream of windows as the model is scored
    (indep_build.bits_ours): full windows go into the stream state once; each step reads the window still open with a
    copy of that state. Shorter prompts are padded on the left with <|endoftext|>. A row stops at <|endoftext|> or once
    its decoded text holds `stop`. Returns the new token lists, in the order of `prompts`; with conf, (tokens, the mean
    log-probability the model gave its own tokens) pairs, -inf for an empty draft."""
    dev = next(model.parameters()).device
    out = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for b0 in range(0, len(order), batch):
        idx = order[b0:b0 + batch]
        L = max(len(prompts[i]) for i in idx)
        x = torch.full((len(idx), L), eot, dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, L - len(prompts[i]):] = torch.tensor(prompts[i])
        x = x.to(dev)
        state = {}
        n_full = (L - 1) // window                         # keep at least one token in the open window
        for w in range(n_full):
            model(x[:, w * window:(w + 1) * window], MemoryContext(stream=state))
        part = x[:, n_full * window:]
        gen = [[] for _ in idx]
        lps = [[] for _ in idx]
        done = [False] * len(idx)
        for _ in range(max_new):
            logits = model(part, MemoryContext(stream=dict(state)))[0][:, -1].float()
            nxt = logits.argmax(-1)
            lp = torch.log_softmax(logits, -1).gather(1, nxt[:, None])[:, 0].tolist() if conf else None
            for r, t in enumerate(nxt.tolist()):
                if done[r]:
                    continue
                if t == eot:
                    done[r] = True
                    continue
                gen[r].append(t)
                if conf:
                    lps[r].append(lp[r])
                if decode is not None and stop in decode(gen[r]):
                    done[r] = True
            if all(done):
                break
            part = torch.cat([part, nxt[:, None]], 1)
            if part.shape[1] > window:                      # a window has filled: into the state for good
                model(part[:, :window], MemoryContext(stream=state))
                part = part[:, window:]
        for r, i in enumerate(idx):
            out[i] = (gen[r], float(np.mean(lps[r])) if lps[r] else float("-inf")) if conf else gen[r]
    return out


def pick(paras, order, k=3, chars=2500):
    kept, used = [], 0
    for i in order[:k]:
        p = paras[i][:max(0, chars - used)]
        if not p:
            break
        kept.append(int(i))
        used += len(p) + 2
    return kept


def head_of(paras, kept, chars=2500):
    text, used = [], 0
    for i in kept:
        p = paras[i][:max(0, chars - used)]
        text.append(p)
        used += len(p) + 2
    return "".join(p + "\n\n" for p in reversed(text))   # the best paragraph last, next to the question


def rrf(*ranks, k=60):
    score = {}
    for r in ranks:
        for pos, i in enumerate(r):
            score[int(i)] = score.get(int(i), 0.0) + 1.0 / (k + pos + 1)
    return sorted(score, key=lambda i: -score[i])


def paired(A, B, groups, rng, draws=2000):
    """A's total over B's, with a 95% interval from resampling groups (papers), and the share of items A wins."""
    ug, inv = np.unique(groups, return_inverse=True)
    a, b = np.bincount(inv, A), np.bincount(inv, B)
    take = rng.integers(0, len(ug), size=(draws, len(ug)))
    rs = a[take].sum(1) / b[take].sum(1)
    lo, hi = np.percentile(rs, [2.5, 97.5])
    return dict(ratio=round(float(A.sum() / B.sum()), 4), ci95=[round(float(lo), 4), round(float(hi), 4)],
                a_better=round(float((A < B - 1e-9).mean()), 4), b_better=round(float((B < A - 1e-9).mean()), 4))


def verdict(c):
    win = lambda r: r["ratio"] <= 0.99 and r["ci95"][1] < 1      # noqa: E731
    if win(c["refine3/e5"]) and c["refine3/refine1"]["ci95"][1] < 1:
        return "recursion helps: build the TRM-style loop"
    if win(c["refine1/e5"]) or win(c["refine3/e5"]):
        return "drafting and searching again helps; more rounds do not measurably beat one"
    return "no gain worth its cost: do not use it"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--items", required=True, help="QASPER items (indep_build.qasper_items), built and saved here if "
                    "missing; they hold QASPER's text, so keep them outside the repository")
    ap.add_argument("--split", default="test")
    ap.add_argument("--dense", default="intfloat/e5-large-v2")
    ap.add_argument("--tokenizer", default="data/exealm-pretrain/slice-30b-r2/tokenizer")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--draft_tokens", type=int, default=32)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows_out", default=None, help="every item's bits, picks and rounds, without any text")
    a = ap.parse_args(argv)
    t0 = time.time()
    from dense import Dense
    from exealm.data.tokenizer import load as load_tokenizer
    from exealm.train.pretrain import load_model, pick_device
    dev = pick_device(a.device)
    if not os.path.exists(a.items):
        from indep_build import qasper_items                # needs the exealm environment (lm_eval)
        os.makedirs(os.path.dirname(os.path.abspath(a.items)), exist_ok=True)
        with open(a.items, "w", encoding="utf-8") as f:
            for it in qasper_items(a.split):
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    items = [json.loads(line) for line in open(a.items, encoding="utf-8")]
    if a.limit:
        items = items[:a.limit]
    rows = []
    for it in items:
        paras = [p for p in it["source"].split("\n")[1:] if len(p) > 40]   # qasper_select.py's paragraphs
        ev = [e for e in (it.get("pasted") or "").split("\n") if e]
        rows.append(dict(id=it["id"], paper=it["id"].split("/")[0], prefix=it["prefix"], target=it["target"],
                         q=it["prefix"].split("\n")[1][len("Question: "):], paras=paras, pasted=it.get("pasted"),
                         gold={i for i, p in enumerate(paras) if any(e[:200] in p for e in ev)},
                         bytes=len(it["target"].encode("utf-8"))))
    rows = [r for r in rows if r["paras"]]
    print(f"{len(rows)} questions on {len({r['paper'] for r in rows})} papers ({time.time() - t0:.0f}s)", flush=True)

    e5 = Dense(a.dense, dev)
    pv = {}
    for r in rows:
        if r["paper"] not in pv:
            pv[r["paper"]] = e5.embed(r["paras"])
    rank = lambda r, query: [int(i) for i in torch.argsort(pv[r["paper"]] @ e5.embed([query], query=True)[0],  # noqa
                                                            descending=True, stable=True)]
    for r in rows:
        r["order_e5"] = rank(r, r["q"])
    print(f"E5 ranked ({time.time() - t0:.0f}s)", flush=True)

    tok = load_tokenizer(a.tokenizer)
    tok.no_truncation()
    tok.no_padding()
    eot = tok.token_to_id("<|endoftext|>")
    decode = lambda ids: tok.decode(ids, skip_special_tokens=True)   # noqa: E731
    first = lambda ids: decode(ids).split("\n")[0].strip()            # noqa: E731
    rng = np.random.default_rng(0)
    res = dict(items=len(rows), papers=len({r["paper"] for r in rows}), with_evidence_paragraph=sum(bool(r["gold"])
               for r in rows), rounds=a.rounds, draft_tokens=a.draft_tokens, dense=a.dense, ckpts={})
    out_rows = {r["id"]: dict(id=r["id"], paper=r["paper"], target_bytes=r["bytes"], gold=sorted(r["gold"]), runs={})
                for r in rows}
    for ck in a.ckpts:
        name = os.path.basename(ck.rstrip("/"))
        model, ck_ = load_model(os.path.join(ck, "model.pt") if os.path.isdir(ck) else ck, "cpu")
        del ck_
        model = model.to(dev).eval()
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
        gen = lambda heads: [first(g) for g in drafts(  # noqa: E731
            model, [[eot] + tok.encode(h + r["prefix"]).ids for h, r in heads], eot, a.draft_tokens, a.batch,
            decode=decode)]
        with amp:
            picks = {r["id"]: dict(e5=pick(r["paras"], r["order_e5"])) for r in rows}
            hyde = gen([("", r) for r in rows])
            for r, d in zip(rows, hyde):
                picks[r["id"]]["hyde"] = pick(r["paras"], rank(r, r["q"] + " " + d))
            print(f"{name}: closed-book drafts ({time.time() - t0:.0f}s)", flush=True)
            cur = {r["id"]: picks[r["id"]]["e5"] for r in rows}
            order = {r["id"]: r["order_e5"] for r in rows}
            used = {r["id"]: 0 for r in rows}
            live = list(rows)
            for t in range(1, a.rounds + 1):
                ds = gen([(head_of(r["paras"], cur[r["id"]]), r) for r in live])
                nxt = []
                for r, d in zip(live, ds):
                    o = rank(r, r["q"] + " " + d)
                    p = pick(r["paras"], o)
                    used[r["id"]] = t
                    if t == 1:
                        picks[r["id"]]["refine1"] = p
                    if set(p) != set(cur[r["id"]]):
                        nxt.append(r)
                    cur[r["id"]], order[r["id"]] = p, o
                print(f"{name}: round {t}, {len(live)} drafted, {len(nxt)} changed their evidence "
                      f"({time.time() - t0:.0f}s)", flush=True)
                for r in rows:                                # every question's evidence after round t
                    picks[r["id"]][f"round{t}"] = list(cur[r["id"]])
                live = nxt
                if not live:
                    break
            for r in rows:
                for t in range(2, a.rounds + 1):              # a question that settled keeps its evidence
                    picks[r["id"]].setdefault(f"round{t}", list(cur[r["id"]]))
                picks[r["id"]]["refine3"] = cur[r["id"]]
                picks[r["id"]]["refine3+e5"] = pick(r["paras"], rrf(r["order_e5"], order[r["id"]]))
            arms = list(ARMS) + [f"round{t}" for t in range(2, a.rounds + 1)]   # round1 is refine1
            bits = {}
            for r in rows:
                seen, row = {}, {}
                for arm in arms:
                    if arm == "gold" and not r["pasted"]:
                        continue
                    h = "" if arm == "none" else (r["pasted"] + "\n\n" if arm == "gold" else
                                                  head_of(r["paras"], picks[r["id"]][arm]))
                    if h not in seen:
                        seen[h] = bits_ours(model, tok, eot, h + r["prefix"] + r["target"], len(h) + len(r["prefix"]),
                                            dev)
                    row[arm] = seen[h]
                bits[r["id"]] = row
        print(f"{name}: scored ({time.time() - t0:.0f}s)", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        g = [r for r in rows if r["gold"]]
        rec = dict(arms={}, compare={})
        for arm in arms:
            have = [r for r in rows if arm in bits[r["id"]]]
            m = dict(n=len(have), bpb=round(sum(bits[r["id"]][arm] for r in have) / sum(r["bytes"] for r in have), 4))
            if arm not in ("none", "gold"):
                m["hit3"] = round(float(np.mean([bool(set(picks[r["id"]][arm]) & r["gold"]) for r in g])), 4)
            rec["arms"][arm] = m
        groups = np.array([r["paper"] for r in rows])
        steps = [(f"round{t}", "e5") for t in range(2, a.rounds + 1)] + \
                [(f"round{t}", "refine1" if t == 2 else f"round{t - 1}") for t in range(2, a.rounds + 1)]
        for x, y in [("refine1", "e5"), ("refine3", "e5"), ("refine3", "refine1"), ("refine3+e5", "e5"),
                     ("hyde", "e5"), ("e5", "none")] + steps:
            A = np.array([bits[r["id"]][x] for r in rows])
            B = np.array([bits[r["id"]][y] for r in rows])
            rec["compare"][f"{x}/{y}"] = paired(A, B, groups, rng)
        rec["mean_drafts"] = round(float(np.mean(list(used.values()))), 3)
        rec["verdict"] = verdict(rec["compare"])
        res["ckpts"][name] = rec
        print(f"== {name}", flush=True)
        for arm, m in rec["arms"].items():
            print(f"   {arm:11s} bpb {m['bpb']:.4f}" + (f"  hit@3 {m['hit3']:.3f}" if "hit3" in m else ""), flush=True)
        for k, c in rec["compare"].items():
            print(f"   {k:20s} {c['ratio']:.4f} [{c['ci95'][0]:.4f}, {c['ci95'][1]:.4f}]  first better on "
                  f"{c['a_better']:.3f}, second on {c['b_better']:.3f}", flush=True)
        print(f"   drafts per question {rec['mean_drafts']}; verdict: {rec['verdict']}", flush=True)
        for r in rows:
            out_rows[r["id"]]["runs"][name] = dict(bits={k: round(v, 3) for k, v in bits[r["id"]].items()},
                                                   picks=picks[r["id"]], drafts=used[r["id"]])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    if a.rows_out:
        with open(a.rows_out, "w", encoding="utf-8") as f:
            for row in out_rows.values():
                f.write(json.dumps(row) + "\n")
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
