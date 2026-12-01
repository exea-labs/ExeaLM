"""The derivations tier: one short card per formula that research code evaluates, found by what a SciCode step asks
and what the model's own draft of it computes, and given only when a re-ranker judges it relevant.

What helps a 9B write SciCode's steps is the scientists' background for the step: the equation, its symbols, units and
conditions (results/expanse/README.md, sections 39, 42, 44). Entries about whole methods (the science tier, section 42)
and the libraries' documentation (section 44) do not. This tier is one level finer than the science tier: for each of
its 3,769 methods (sci_tier.py topics, written without looking at SciCode), the writer lists the formulas code
implementing the method evaluates, and writes a card for each: WHAT it computes, the EQUATION in plain text, each
SYMBOL with its meaning and units, the CONDITIONS (assumptions, boundary conditions, conventions), and CODE whose check
must pass. The card the model reads leaves the code out: the code is how the card is checked.

Stages (each skips what is done):
    formulas  the formulas of each method, --per_method at most
    write     a card per formula
    verify    run each card's code with its check (sci_tier.run_code); keep the cards that pass
    decon     drop cards sharing a 13-word window with any SciCode text (sci_tier.scicode_texts)
    evidence  each SciCode step's cards, for experiments/synth/scicode.py gen --evidence. E5-large-v2 shortlists 30
              cards, bge-reranker-v2-m3 scores them, at most 2 cards within --chars characters:
                  deriv   the re-ranker's top 2 for the step (its description and function header)
                  derivd  the re-ranker's top 2 for the step and the model's own draft of it (the none arm's code)
                  derivg  derivd, keeping only cards the re-ranker scores above 0 (probability 0.5): nothing when no
                          card clears it. Chosen as the main arm before the run.

    python experiments/library/deriv_tier.py formulas --topics $E/sci_tier/topics.jsonl --model $WRITER --out $D/formulas.jsonl
    python experiments/library/deriv_tier.py write --formulas $D/formulas.jsonl --model $WRITER --out $D/cards.jsonl
    python experiments/library/deriv_tier.py verify --cards $D/cards.jsonl --python ~/scicode_env/bin/python --out $D/verified.jsonl
    python experiments/library/deriv_tier.py decon --cards $D/verified.jsonl --scicode $E/scicode --out $D/tier.jsonl
    python experiments/library/deriv_tier.py evidence --tier $D/tier.jsonl --problems $E/scicode/problems_test.jsonl \\
        --drafts $E/scicode/gen/qwen35_9b_base/none --reranker $P/models/bge-reranker-v2-m3 --out $D/scicode_test_evidence.jsonl
"""
import argparse
import ast
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "external"))
sys.path.insert(0, os.path.join(HERE, "..", "baseline"))
sys.path.insert(0, os.path.join(HERE, "..", "synth"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import sci_tier as S  # noqa: E402

PROMPT_VERSION = "deriv-v1"
SYSTEM = ("You write short reference cards for a library that a language model searches while it writes research "
          "code. Be exact: state each equation correctly, define every symbol with its units, and write code that "
          "runs as given.")
FORMULAS_PROMPT = "\n".join([
    "Method: {topic}{gloss}",
    "Field: {field}, {sub}.",
    "",
    "List up to {n} distinct formulas that code implementing this method evaluates: each one equation, relation or "
    "small sub-computation that a single function would compute. For velocity Verlet integration these would be "
    "\"position update from velocity and acceleration\", \"velocity update with the average of the old and new "
    "accelerations\" and \"total energy of the particles\".",
    "One per line, as: <name of the formula> -- <the formula in plain text>. No numbering, nothing else.",
])
CARD_PROMPT = "\n".join([
    "Formula: {name}",
    "Part of: {parent} ({field}, {sub}).",
    "Hint: {hint}",
    "",
    "Write a short reference card for this formula in five parts.",
    "- WHAT: one or two sentences on what it computes and where it is used, beginning with the formula's name.",
    "- EQUATION: the equation or equations in plain text, for example E = sum_i m_i*|v_i|^2/2 + U(x).",
    "- SYMBOLS: one line per symbol: the symbol, its meaning, its units or array shape, and its sign convention.",
    "- CONDITIONS: short sentences on the assumptions, boundary or initial conditions, limits, edge cases, and "
    "conventions that differ between textbooks (factors of 2 and pi, units, signs).",
    "- CODE: one Python function in a ```python block, at most 25 lines, using only numpy, scipy and the standard "
    "library, with a one-line docstring giving the units. Then an `if __name__ == \"__main__\":` block that calls it "
    "on a small input and asserts a property known without the code (an analytic value, a conservation law, a "
    "symmetry, a limit) with a tolerance. It must run in a second and print nothing.",
    "No headings or markdown outside the code block.",
    "",
    "Use exactly this format, with the markers in English:",
    "WHAT:",
    "<what it computes>",
    "EQUATION:",
    "<the equations>",
    "SYMBOLS:",
    "<one line per symbol>",
    "CONDITIONS:",
    "<the conditions>",
    "CODE:",
    "```python",
    "<the code>",
    "```",
    "",
    "If you do not know this formula well enough to state it correctly, write only: UNKNOWN",
])
PARTS = ("WHAT", "EQUATION", "SYMBOLS", "CONDITIONS", "CODE")


# ---------------------------------------------------------------------------------------------------------- parsing
def parse_card(text):
    """({part: text}, None) or (None, why the reply is rejected). CODE is the code without its fence; it must parse
    and hold a function and a __main__ check."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if text.upper().startswith("UNKNOWN"):
        return None, "unknown"
    marks = list(re.finditer(r"^(WHAT|EQUATION|SYMBOLS|CONDITIONS|CODE):\s*", text, re.M))
    found = {}
    for k, m in enumerate(marks):
        end = marks[k + 1].start() if k + 1 < len(marks) else len(text)
        found.setdefault(m.group(1), text[m.end():end].strip())
    if set(found) != set(PARTS):
        return None, "missing parts: " + ",".join(p for p in PARTS if p not in found)
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", found["CODE"], re.S)
    if not m:
        return None, "no code block"
    code = m.group(1).strip("\n")
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return None, f"syntax error: {e.msg}"
    if not any(isinstance(n, ast.FunctionDef) for n in tree.body):
        return None, "no function"
    if "__main__" not in code:
        return None, "no check"
    if len(found["WHAT"].split()) < 6 or not found["EQUATION"].strip():
        return None, "too short"
    found["CODE"] = code
    return found, None


def card_text(c):
    """The card as the model reads it: the name, what it computes, the equation, the symbols and the conditions. The
    code is left out; it is how the card was checked."""
    p = c["parts"]
    return (f"{c['name']} ({c['parent']})\n{p['WHAT']}\nEquation: {p['EQUATION']}\nSymbols:\n{p['SYMBOLS']}\n"
            f"Conditions: {p['CONDITIONS']}")


def key(name, parent):
    return S.topic_key(parent) + " / " + S.topic_key(name)


# ---------------------------------------------------------------------------------------------------------- writing
def cmd_formulas(a):
    topics = [t for t in (json.loads(line) for line in open(a.topics, encoding="utf-8")) if t.get("topic")]
    done = S.done_keys(a.out, lambda r: S.topic_key(r["parent"]))
    todo = [t for t in topics if S.topic_key(t["topic"]) not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(topics)} methods, {len(todo)} to list", flush=True)
    if not todo:
        return
    be, model = S.backend(a)
    t0, n = time.time(), 0
    seen = S.done_keys(a.out, lambda r: key(r["name"], r["parent"]))
    for i in range(0, len(todo), a.batch):
        part = todo[i:i + a.batch]
        replies = be.generate([[dict(role="system", content=SYSTEM), dict(role="user", content=FORMULAS_PROMPT.format(
            topic=t["topic"], gloss=f" ({t['gloss']})" if t.get("gloss") else "", field=t["field"], sub=t["sub"],
            n=a.per_method))] for t in part])
        recs = []
        for t, reply in zip(part, replies):
            got = [f for f in S.parse_topics(reply, t["field"], t["sub"])][:a.per_method]
            for f in got:
                k = key(f["topic"], t["topic"])
                if k not in seen:
                    seen.add(k)
                    recs.append(dict(name=f["topic"], hint=f["gloss"], parent=t["topic"], field=t["field"],
                                     sub=t["sub"], model=model, prompt_version=PROMPT_VERSION))
            if not got:
                recs.append(dict(name="", parent=t["topic"], field=t["field"], sub=t["sub"], empty=True))
        S.append(a.out, recs)
        n += sum(1 for r in recs if r.get("name"))
        print(f"{i + len(part)}/{len(todo)} methods: {n} formulas ({time.time() - t0:.0f}s)", flush=True)


def cmd_write(a):
    forms = [f for f in (json.loads(line) for line in open(a.formulas, encoding="utf-8")) if f.get("name")]
    done = S.done_keys(a.out, lambda r: key(r["name"], r["parent"])) | S.done_keys(
        a.out + ".rejects", lambda r: key(r["name"], r["parent"]))
    todo = [f for f in forms if key(f["name"], f["parent"]) not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(forms)} formulas, {len(todo)} to write", flush=True)
    if not todo:
        return
    be, model = S.backend(a)
    t0, ok, bad = time.time(), 0, 0
    for i in range(0, len(todo), a.batch):
        part = todo[i:i + a.batch]
        replies = be.generate([[dict(role="system", content=SYSTEM), dict(role="user", content=CARD_PROMPT.format(
            name=f["name"], parent=f["parent"], field=f["field"], sub=f["sub"], hint=f.get("hint") or "none"))]
            for f in part])
        good, rej = [], []
        for f, reply in zip(part, replies):
            parts, why = parse_card(reply)
            base = dict(name=f["name"], parent=f["parent"], field=f["field"], sub=f["sub"], model=model,
                        prompt_version=PROMPT_VERSION)
            (rej.append(dict(base, reason=why, reply=reply)) if why else good.append(dict(base, parts=parts)))
        S.append(a.out, good)
        S.append(a.out + ".rejects", rej)
        ok, bad = ok + len(good), bad + len(rej)
        print(f"{i + len(part)}/{len(todo)}: {ok} written, {bad} rejected ({time.time() - t0:.0f}s)", flush=True)


def cmd_verify(a):
    cards = [json.loads(line) for line in open(a.cards, encoding="utf-8")]
    with ThreadPoolExecutor(a.workers) as pool:
        got = list(pool.map(lambda c: S.run_code(c["parts"]["CODE"], a.python, a.timeout), cards))
    kept = [dict(c, check="pass") for c, g in zip(cards, got) if g == "pass"]
    with open(a.out, "w", encoding="utf-8") as f:
        for c in kept:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    reasons = {}
    for g in got:
        k = "pass" if g == "pass" else "timeout" if g == "timeout" else g.split(":")[1].strip() if ":" in g else g
        reasons[k.split("(")[0][:60]] = reasons.get(k.split("(")[0][:60], 0) + 1
    summary = dict(cards=len(cards), kept=len(kept), outcomes=dict(sorted(reasons.items(), key=lambda kv: -kv[1])))
    json.dump(summary, open(a.out + ".summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1)[:1500])


def cmd_decon(a):
    bad = set()
    for t in S.scicode_texts(a.scicode):
        bad |= S.windows(t, a.n)
    cards = [json.loads(line) for line in open(a.cards, encoding="utf-8")]
    kept = [c for c in cards if not (S.windows(card_text(c) + "\n" + c["parts"]["CODE"], a.n) & bad)]
    with open(a.out, "w", encoding="utf-8") as f:
        for c in kept:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    by = {}
    for c in kept:
        by[c["field"]] = by.get(c["field"], 0) + 1
    json.dump(dict(cards=len(cards), kept=len(kept), by_field=by), open(a.out + ".summary.json", "w"), indent=1)
    print(f"{len(cards)} cards: {len(kept)} kept, {len(cards) - len(kept)} share a {a.n}-word window with SciCode; {by}")


# -------------------------------------------------------------------------------------------------------- evidence
def draft_body(path, chars=1500):
    """The code the model wrote for a step with no evidence, after its def line: what it set out to compute."""
    if not os.path.exists(path):
        return ""
    code = open(path, encoding="utf-8").read()
    return code.split("\n", 1)[1][:chars] if "\n" in code else ""


def pick(order, scores, gate=None, k=2):
    """The top k of an order, keeping only scores above `gate` when it is given."""
    return [i for i in order[:k] if gate is None or scores[i] > gate]


def cmd_evidence(a):
    import numpy as np
    import torch
    from dense import Dense
    from text_rag import Reranker
    from exealm.train.pretrain import pick_device
    from scicode import SPECIAL
    from api_tier import pack
    tier = [json.loads(line) for line in open(a.tier, encoding="utf-8")]
    texts = [card_text(c) for c in tier]
    problems = [json.loads(line) for line in open(a.problems, encoding="utf-8")]
    steps = [(p, s) for p in problems for s in p["sub_steps"] if s["step_number"] not in SPECIAL]
    q_step = [s["step_description_prompt"].strip() + "\n" + s["function_header"].strip() for p, s in steps]
    q_draft = [q + "\n" + draft_body(os.path.join(a.drafts, f"{s['step_number']}.py")) if a.drafts else q
               for q, (p, s) in zip(q_step, steps)]
    dev = pick_device(a.device)
    e5 = Dense(a.dense, dev)
    P = e5.embed(texts, bs=128)
    tops = {}
    for name, qs in (("step", q_step), ("draft", q_draft)):
        Q = e5.embed(qs, query=True, bs=64)
        tops[name] = torch.topk(Q @ P.T, a.top, dim=1).indices.tolist()
    del e5
    ce = Reranker(a.reranker, dev)
    scored = {}
    for name, qs in (("step", q_step), ("draft", q_draft)):
        pairs = [(q, texts[j]) for q, idx in zip(qs, tops[name]) for j in idx]
        sc = ce(pairs).reshape(len(qs), a.top)
        scored[name] = []
        for idx, row in zip(tops[name], sc):
            order = list(np.argsort(-row, kind="stable"))
            scored[name].append(([idx[o] for o in order], {idx[o]: float(row[o]) for o in order}))
    n = dict(deriv=0, derivd=0, derivg=0)
    with open(a.out, "w", encoding="utf-8") as f:
        for i, (p, s) in enumerate(steps):
            o_s, sc_s = scored["step"][i]
            o_d, sc_d = scored["draft"][i]
            arms = dict(deriv=pack([texts[j] for j in pick(o_s, sc_s)], a.chars),
                        derivd=pack([texts[j] for j in pick(o_d, sc_d)], a.chars),
                        derivg=pack([texts[j] for j in pick(o_d, sc_d, gate=a.gate)], a.chars))
            for x, t in arms.items():
                n[x] += bool(t)
            f.write(json.dumps(dict(id=s["step_number"], arms=arms,
                                    step=[(tier[j]["name"], round(sc_s[j], 2)) for j in o_s[:3]],
                                    draft=[(tier[j]["name"], round(sc_d[j], 2)) for j in o_d[:3]]),
                               ensure_ascii=False) + "\n")
    print(f"{len(steps)} steps; steps with cards: {n} (gate {a.gate}) -> {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def gen(p, max_new):
        p.add_argument("--model", default=None)
        p.add_argument("--backend", default="auto", choices=["auto", "vllm", "transformers", "mock"])
        p.add_argument("--max_new_tokens", type=int, default=max_new)
        p.add_argument("--temperature", type=float, default=0.3)
        p.add_argument("--top_p", type=float, default=0.9)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--tensor_parallel", type=int, default=1)
        p.add_argument("--max_model_len", type=int, default=4096)
        p.add_argument("--batch", type=int, default=256)
        p.add_argument("--limit", type=int, default=0)

    fo = sub.add_parser("formulas")
    gen(fo, 400)
    fo.add_argument("--topics", required=True, help="sci_tier.py topics output")
    fo.add_argument("--per_method", type=int, default=3)
    fo.add_argument("--out", required=True)
    wr = sub.add_parser("write")
    gen(wr, 1024)
    wr.add_argument("--formulas", required=True)
    wr.add_argument("--out", required=True)
    vf = sub.add_parser("verify")
    vf.add_argument("--cards", required=True)
    vf.add_argument("--python", default=sys.executable)
    vf.add_argument("--timeout", type=int, default=20)
    vf.add_argument("--workers", type=int, default=16)
    vf.add_argument("--out", required=True)
    dc = sub.add_parser("decon")
    dc.add_argument("--cards", required=True)
    dc.add_argument("--scicode", required=True)
    dc.add_argument("--n", type=int, default=13)
    dc.add_argument("--out", required=True)
    ev = sub.add_parser("evidence")
    ev.add_argument("--tier", required=True)
    ev.add_argument("--problems", required=True)
    ev.add_argument("--drafts", default=None, help="the none arm's code, <step>.py (scicode.py gen)")
    ev.add_argument("--dense", default="intfloat/e5-large-v2")
    ev.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    ev.add_argument("--device", default="auto")
    ev.add_argument("--top", type=int, default=30)
    ev.add_argument("--gate", type=float, default=0.0, help="the re-ranker's logit a card must exceed in derivg")
    ev.add_argument("--chars", type=int, default=3000)
    ev.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dict(formulas=cmd_formulas, write=cmd_write, verify=cmd_verify, decon=cmd_decon, evidence=cmd_evidence)[a.cmd](a)


if __name__ == "__main__":
    main()
