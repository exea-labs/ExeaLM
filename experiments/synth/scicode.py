"""Does evidence help a model write research code that it cannot look up anywhere? SciCode (Tian et al., 2024).

SciCode is 80 research problems written by scientists in physics, chemistry, biology, mathematics and materials
science, split into 338 steps. Each step asks for one function. A problem's later steps call the functions its earlier
steps wrote, so solving a problem means assembling its parts. The reference solutions of the test split (65 problems,
288 scored steps) are not published, only their tests' expected outputs (test_data.h5), so no library holds them:
whatever passes was composed by the model from what it knows and what it was given.

Arms, the evidence placed before the code:
    none        nothing: SciCode's standard setting, without background
    e5          the library's top 5 paragraphs for the step by E5-large-v2, from the general search's candidates
                (experiments/external/general_search.py cands --items, from this script's items)
    ce          the same candidates re-ranked by the cross-encoder: experiments/baseline/text_rag.py's baseline
    background  the scientists' background for the step: SciCode's "with background" setting, the ceiling

Generation follows SciCode's protocol (eval/scripts/gencode.py): problem by problem and step by step, each step's
prompt holding the model's own code for the earlier steps; steps 13.6, 62.1 and 76.3 use the code SciCode supplies and
are not scored, as in its scripts. The prompt is a Python file for a base model to continue, not SciCode's chat
prompt: the evidence as a module docstring, the dependencies, the problem as a comment, each earlier step's
description as a comment above its code, then this step's description and its function header. The model writes the
body; it ends at the first line back at column 0. Greedy decoding.

Scoring is SciCode's (eval/scripts/test_generated_code.py): each step's file (the dependencies, the earlier steps'
code, this step's code) runs with that step's tests against test_data.h5, for at most 30 minutes; the step passes
when the script exits cleanly. A problem is solved when all its scored steps pass. Our numbers use a base model and a
completion prompt, so they are not comparable with SciCode's leaderboard of chat models; they compare arms.

Development split (15 problems, 50 steps, with reference code): `items --split validation` also writes each step's
reference body as the target, with a short prefix (the dependencies, the problem, the earlier steps' function headers,
this step's description and header) that fits our models' two windows, for text_rag.py's bits per byte
(--pools library=<its candidates>).

    python experiments/synth/scicode.py items --problems $E/scicode/problems_test.jsonl --out $E/scicode/test_items.jsonl
    python experiments/external/general_search.py cands --items $E/scicode/test_items.jsonl --library ... \\
        --out $E/scicode/test_cands.jsonl                                    # exealm environment, one GPU
    python experiments/synth/scicode.py gen --problems $E/scicode/problems_test.jsonl \\
        --cands $E/scicode/test_cands.jsonl --special $E/scicode/special --model $P/hf/Qwen3.5-9B-Base \\
        --out $E/scicode/gen/qwen35_9b_base                                  # vllm environment, one GPU
    python experiments/synth/scicode.py test --problems ... --gen $E/scicode/gen/qwen35_9b_base \\
        --h5 $E/scicode/test_data.h5 --python ~/scicode_env/bin/python --out results/expanse/scicode_qwen35_9b.json
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "baseline"))
sys.path.insert(0, os.path.join(HERE, "..", "trm"))
sys.path.insert(0, os.path.join(HERE, "..", "external"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

ARMS = ("none", "e5", "ce", "background")
SPECIAL = ("13.6", "62.1", "76.3")      # SciCode supplies these steps' code (eval/data/<step>.txt); not scored
STOP = ["\ndef ", "\nclass ", "\nif __name__", "\n# ", "\n```", "\nprint(", '\n"""', "\n@"]


# ---------------------------------------------------------------------------------------------------------- prompts
def comment(text):
    return "\n".join("# " + line if line.strip() else "#" for line in text.strip().split("\n"))


def body_of(text):
    """The function body a model wrote after a header: its lines up to the first non-blank one at column 0."""
    out = []
    for line in text.split("\n"):
        if line.strip() and not line[0].isspace():
            break
        out.append(line)
    return "\n".join(out).rstrip()


def header_only(header):
    """A function header without its docstring: the def (or class) line or lines, up to the colon that opens the
    body. Tells a reader which function exists, in few tokens."""
    lines, out = header.split("\n"), []
    for line in lines:
        out.append(line)
        if line.rstrip().endswith(":") and not line.strip().startswith(("'''", '"""')):
            if line.lstrip().startswith(("def ", "class ")) or len(out) > 1:
                break
    return "\n".join(out)


def prompt(problem, k, prev_code, evidence):
    """The Python file a base model continues for step k (1-based): the evidence as a module docstring, the
    dependencies, the problem, each earlier step's description above its code, then step k's description and
    function header. prev_code[j] is the code for step j + 1."""
    parts = []
    if evidence:
        parts.append('"""Notes for the next step:\n\n' + evidence.replace('"""', "'''").strip() + '\n"""')
    parts.append(problem["required_dependencies"].strip())
    parts.append(comment("Problem: " + problem["problem_description_main"]))
    for j in range(k - 1):
        s = problem["sub_steps"][j]
        parts.append(comment(s["step_description_prompt"]) + "\n" + prev_code[j].strip())
    s = problem["sub_steps"][k - 1]
    parts.append(comment(s["step_description_prompt"]) + "\n" + s["function_header"].rstrip())
    return "\n\n".join(parts) + "\n"


def short_prefix(problem, k):
    """For our models' bits per byte: the dependencies, the problem, the earlier steps' function headers (what exists
    to call), step k's description and its full header (docstring included)."""
    parts = [problem["required_dependencies"].strip(), comment("Problem: " + problem["problem_description_main"])]
    for j in range(k - 1):
        parts.append(header_only(problem["sub_steps"][j]["function_header"]) + "\n    ...")
    s = problem["sub_steps"][k - 1]
    parts.append(comment(s["step_description_prompt"]) + "\n" + s["function_header"].rstrip())
    return "\n\n".join(parts) + "\n"


def reference_body(step):
    """A development step's reference code after its function's docstring, through the function's end: the target our
    models are scored on, written after the header (which carries SciCode's docstring). The reference repeats the def
    line with a docstring of its own, so it is parsed, not matched as text. "" when the step's header is not a plain
    function or the reference does not parse."""
    import ast
    import re
    code = step.get("ground_truth_code") or ""
    m = re.match(r"\s*def\s+(\w+)", step["function_header"])
    if not code or not m:
        return ""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == m.group(1)), None)
    if fn is None:
        return ""
    body = fn.body[1:] if (isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], "value", None),
                                                                            ast.Constant)
                           and isinstance(fn.body[0].value.value, str)) else fn.body
    if not body:
        return ""
    lines = code.split("\n")
    return "\n" + "\n".join(lines[body[0].lineno - 1:fn.end_lineno]).rstrip() + "\n"


def query_text(problem, step):
    return step["step_description_prompt"].strip() + "\n" + problem["problem_description_main"].strip()


# ------------------------------------------------------------------------------------------------------------ items
def items(a):
    problems = [json.loads(line) for line in open(a.problems, encoding="utf-8")]
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for p in problems:
            for k, s in enumerate(p["sub_steps"], 1):
                if s["step_number"] in SPECIAL:
                    continue
                dev = bool(s.get("ground_truth_code"))
                f.write(json.dumps(dict(set="scicode", id=s["step_number"], problem=p["problem_id"], step=k,
                                        query=query_text(p, s), prefix=short_prefix(p, k),
                                        target=reference_body(s) if dev else "",
                                        pasted=(s.get("step_background") or "").strip() or None),
                                   ensure_ascii=False) + "\n")
                n += 1
    print(f"wrote {n} steps of {len(problems)} problems to {a.out}")


# -------------------------------------------------------------------------------------------------------- evidence
def evidence(a, problems):
    """{arm: {step id: text}} for e5, ce and background, the library arms from the general search's candidates."""
    import torch
    from dense import Dense
    from evidence_loop import head_of, pick
    from text_rag import Reranker, ce_orders
    from exealm.train.pretrain import pick_device
    dev = pick_device("auto")
    ev = {x: {} for x in ARMS}
    for p in problems:
        for s in p["sub_steps"]:
            if (s.get("step_background") or "").strip():
                ev["background"][s["step_number"]] = s["step_background"].strip()
    for line in open(a.evidence, encoding="utf-8") if getattr(a, "evidence", None) else []:
        r = json.loads(line)                    # experiments/library/api_tier.py evidence: {id, arms: {arm: text}}
        for x, text in r["arms"].items():
            if text.strip():
                ev.setdefault(x, {})[r["id"]] = text.strip()
    if not a.cands:
        return ev
    rows = []
    for line in open(a.cands, encoding="utf-8"):
        c = json.loads(line)
        if c["paras"]:
            rows.append(dict(id=c["item"]["id"], query=c["item"]["query"], paras=c["paras"]))
    e5 = Dense(a.dense, dev)
    orders = []
    for r in rows:
        P = e5.embed(r["paras"], bs=128)
        q = e5.embed([r["query"]], query=True)[0]
        orders.append([int(i) for i in torch.argsort(P @ q, descending=True, stable=True)])
    del e5
    ce = Reranker(a.reranker, dev)
    ce_ord = ce_orders(ce, [r["query"] for r in rows], rows, orders, a.top)
    del ce
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    for r, oe, oc in zip(rows, orders, ce_ord):
        for x, o in (("e5", oe), ("ce", oc)):
            ev[x][r["id"]] = head_of(r["paras"], pick(r["paras"], o, k=a.k, chars=a.chars), chars=a.chars).strip()
    return ev


# --------------------------------------------------------------------------------------------------------- generate
def gen(a):
    t0 = time.time()
    problems = [json.loads(line) for line in open(a.problems, encoding="utf-8")]
    special = {sid: open(os.path.join(a.special, f"{sid}.txt"), encoding="utf-8").read() for sid in SPECIAL
               if os.path.exists(os.path.join(a.special, f"{sid}.txt"))}
    ev = evidence(a, problems)
    print("evidence: " + ", ".join(f"{x} {len(v)}" for x, v in ev.items()) + f" ({time.time() - t0:.0f}s)", flush=True)
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_len, gpu_memory_utilization=a.gpu_mem)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_new, stop=STOP)
    arms = a.arms.split(",")
    code = {x: {p["problem_id"]: [None] * len(p["sub_steps"]) for p in problems} for x in arms}
    prompts_out = {}
    for k in range(1, max(len(p["sub_steps"]) for p in problems) + 1):
        jobs = []
        for x in arms:
            for p in problems:
                if k > len(p["sub_steps"]):
                    continue
                s = p["sub_steps"][k - 1]
                if s["step_number"] in SPECIAL:
                    code[x][p["problem_id"]][k - 1] = special[s["step_number"]]
                    continue
                text = prompt(p, k, code[x][p["problem_id"]],
                              ev.get(x, {}).get(s["step_number"]) if x != "none" else None)
                ids = tok(text, add_special_tokens=False)["input_ids"]
                if len(ids) > a.max_len - a.max_new:          # keep the end, where the step is
                    ids = ids[-(a.max_len - a.max_new):]
                jobs.append((x, p, s, ids, len(text)))
        if not jobs:
            continue
        outs = llm.generate([{"prompt_token_ids": j[3]} for j in jobs], sp, use_tqdm=False)
        for (x, p, s, ids, nchar), o in zip(jobs, outs):
            body = body_of(o.outputs[0].text)
            code[x][p["problem_id"]][k - 1] = s["function_header"].rstrip() + "\n" + body
            prompts_out[(x, s["step_number"])] = dict(prompt_tokens=len(ids), prompt_chars=nchar,
                                                      new_tokens=len(o.outputs[0].token_ids))
        print(f"step {k}: {len(jobs)} generated ({time.time() - t0:.0f}s)", flush=True)
    for x in arms:
        d = os.path.join(a.out, x)
        os.makedirs(d, exist_ok=True)
        for p in problems:
            for k, s in enumerate(p["sub_steps"], 1):
                if s["step_number"] not in SPECIAL:
                    with open(os.path.join(d, f"{s['step_number']}.py"), "w", encoding="utf-8") as f:
                        f.write(code[x][p["problem_id"]][k - 1] + "\n")
    meta = dict(model=a.model, arms=arms, max_new=a.max_new, max_len=a.max_len, dense=a.dense, reranker=a.reranker,
                k=a.k, chars=a.chars, evidence={x: len(v) for x, v in ev.items()},
                steps={f"{x}/{sid}": v for (x, sid), v in prompts_out.items()})
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------------------------------------------------- test
def script(problem, k, gen_dir):
    """SciCode's test file for step k: the dependencies, the code for steps 1..k (this model's own, SciCode's for
    its supplied steps), then the step's tests reading their expected outputs from test_data.h5."""
    parts = [problem["required_dependencies"]]
    for j in range(1, k + 1):
        sid = problem["sub_steps"][j - 1]["step_number"]
        path = os.path.join(gen_dir, f"{sid}.py")
        parts.append(open(path, encoding="utf-8").read() if os.path.exists(path) else "")
    s = problem["sub_steps"][k - 1]
    tests = s["test_cases"]
    out = "\n".join(parts) + "\n\nfrom scicode.parse.parse import process_hdf5_to_tuple\n\n"
    out += f"targets = process_hdf5_to_tuple('{s['step_number']}', {len(tests)})\n"
    for i, t in enumerate(tests):
        out += f"target = targets[{i}]\n\n" + t + "\n"
    return out


def run_one(py, path, cwd, timeout):
    try:
        r = subprocess.run([py, path], cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return "pass" if r.returncode == 0 else "fail"
    except subprocess.TimeoutExpired:
        return "timeout"


def test(a):
    t0 = time.time()
    problems = [json.loads(line) for line in open(a.problems, encoding="utf-8")]
    special_dir = a.special
    arms = [x for x in ARMS if os.path.isdir(os.path.join(a.gen, x))]
    arms += sorted(x for x in os.listdir(a.gen) if x not in arms and os.path.isdir(os.path.join(a.gen, x))
                   and any(f.endswith(".py") for f in os.listdir(os.path.join(a.gen, x))))
    work = tempfile.mkdtemp(prefix="scicode_")
    os.makedirs(os.path.join(work, "eval", "data"))
    os.symlink(os.path.abspath(a.h5), os.path.join(work, "eval", "data", "test_data.h5"))   # SciCode's fixed path
    jobs = []
    for x in arms:
        gdir = os.path.join(work, "gen", x)
        os.makedirs(gdir)
        for f in os.listdir(os.path.join(a.gen, x)):
            os.symlink(os.path.abspath(os.path.join(a.gen, x, f)), os.path.join(gdir, f))
        for sid in SPECIAL:
            src = os.path.join(special_dir, f"{sid}.txt")
            if os.path.exists(src):
                os.symlink(os.path.abspath(src), os.path.join(gdir, f"{sid}.py"))
        for p in problems:
            for k, s in enumerate(p["sub_steps"], 1):
                if s["step_number"] in SPECIAL:
                    continue
                path = os.path.join(work, f"{x}__{s['step_number']}.py")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(script(p, k, gdir))
                jobs.append((x, p["problem_id"], s["step_number"], path))
    print(f"{len(jobs)} test files for {arms} ({time.time() - t0:.0f}s)", flush=True)
    with ThreadPoolExecutor(a.workers) as pool:
        got = list(pool.map(lambda j: run_one(a.python, j[3], work, a.timeout), jobs))
    res = {x: {} for x in arms}
    for (x, pid, sid, _), g in zip(jobs, got):
        res[x][sid] = (pid, g)
    print(f"ran ({time.time() - t0:.0f}s)", flush=True)
    rec = report(res, problems, a.out, dict(model_dir=a.gen, timeout=a.timeout))
    if a.require:                                  # the reference check: SciCode's own code must pass
        low = {x: m["step_pct"] for x, m in rec["arms"].items() if m["step_pct"] < 100 * a.require}
        if low:
            raise SystemExit(f"below {100 * a.require:.0f}% of steps passed: {low}; failed: "
                             f"{ {x: [k for k, v in rec['per_step'][x].items() if v != 'pass'] for x in low} }")


def gold(a):
    """The development split's reference code as a generation folder (<out>/none/<step>.py), so `test` can check the
    runner, the test outputs and the environment on code that must pass."""
    os.makedirs(os.path.join(a.out, "none"), exist_ok=True)
    n = 0
    for line in open(a.problems, encoding="utf-8"):
        p = json.loads(line)
        for s in p["sub_steps"]:
            if s.get("ground_truth_code"):
                with open(os.path.join(a.out, "none", f"{s['step_number']}.py"), "w", encoding="utf-8") as f:
                    f.write(s["ground_truth_code"] + "\n")
                n += 1
    print(f"wrote {n} reference steps to {a.out}/none")


def paired_diff(A, B, groups, rng, draws=2000):
    """text_rag.paired_diff, copied so the report runs without torch: 100 x (mean of A - mean of B), with a 95%
    interval from resampling groups (problems)."""
    ug, inv = np.unique(groups, return_inverse=True)
    a, b, n = np.bincount(inv, A), np.bincount(inv, B), np.bincount(inv)
    take = rng.integers(0, len(ug), size=(draws, len(ug)))
    d = 100 * (a[take].sum(1) - b[take].sum(1)) / n[take].sum(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(points=round(float(100 * (A.mean() - B.mean())), 2), ci95=[round(float(lo), 2), round(float(hi), 2)])


def report(res, problems, out, meta):
    rng = np.random.default_rng(0)
    arms = list(res)
    sids = sorted(set.intersection(*[set(v) for v in res.values()]), key=lambda s: [int(t) for t in s.split(".")])
    groups = np.array([res[arms[0]][s][0] for s in sids])
    passed = {x: np.array([float(res[x][s][1] == "pass") for s in sids]) for x in arms}
    rec = dict(meta, steps=len(sids), problems=len(set(groups)), arms={}, compare={})
    for x in arms:
        solved = sum(all(res[x][s][1] == "pass" for s in sids if res[x][s][0] == g) for g in set(groups))
        rec["arms"][x] = dict(steps_passed=int(passed[x].sum()), step_pct=round(100 * float(passed[x].mean()), 2),
                              problems_solved=int(solved),
                              timeouts=int(sum(res[x][s][1] == "timeout" for s in sids)))
    for x, y in [(x, "none") for x in arms if x != "none"] + [("ce", "e5"), ("background", "ce")]:
        if x in arms and y in arms:
            rec["compare"][f"{x}/{y}"] = paired_diff(passed[x], passed[y], groups, rng)
    rec["per_step"] = {x: {s: res[x][s][1] for s in sids} for x in arms}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(rec, open(out, "w"), indent=1)
    for x, m in rec["arms"].items():
        print(f"   {x:10s} steps {m['steps_passed']}/{len(sids)} ({m['step_pct']}%)  problems "
              f"{m['problems_solved']}/{rec['problems']}  timeouts {m['timeouts']}")
    for k, c in rec["compare"].items():
        print(f"   {k:16s} {c['points']:+.2f} points [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]")
    print("wrote", out)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    it = sub.add_parser("items")
    it.add_argument("--problems", required=True)
    it.add_argument("--out", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--problems", required=True)
    g.add_argument("--cands", default=None, help="general_search.py cands output for this script's items")
    g.add_argument("--evidence", default=None, help="api_tier.py evidence output: more arms, each step's text given")
    g.add_argument("--special", required=True, help="a folder with SciCode's eval/data/13.6.txt, 62.1.txt, 76.3.txt")
    g.add_argument("--model", required=True)
    g.add_argument("--arms", default=",".join(ARMS))
    g.add_argument("--dense", default="intfloat/e5-large-v2")
    g.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    g.add_argument("--top", type=int, default=50)
    g.add_argument("--k", type=int, default=5)
    g.add_argument("--chars", type=int, default=5000)
    g.add_argument("--max_len", type=int, default=16384)
    g.add_argument("--max_new", type=int, default=1024)
    g.add_argument("--gpu_mem", type=float, default=0.85)
    g.add_argument("--out", required=True)
    t = sub.add_parser("test")
    t.add_argument("--problems", required=True)
    t.add_argument("--gen", required=True)
    t.add_argument("--special", required=True)
    t.add_argument("--h5", required=True)
    t.add_argument("--python", default=sys.executable, help="a Python with h5py, scipy<1.14, sympy and scicode")
    t.add_argument("--workers", type=int, default=16)
    t.add_argument("--timeout", type=int, default=1800)
    t.add_argument("--require", type=float, default=0, help="exit with an error if any arm passes fewer steps")
    t.add_argument("--out", required=True)
    gd = sub.add_parser("gold", help="the development split's reference code, for checking the test runner")
    gd.add_argument("--problems", required=True)
    gd.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dict(items=items, gen=gen, test=test, gold=gold)[a.cmd](a)


if __name__ == "__main__":
    main()
