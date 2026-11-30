"""The library's science-and-code tier: entries that teach how a scientific method is computed, each with code that
runs.

The general library makes a strong model worse at research code (results/expanse/README.md, section 39): with its
top paragraphs above each SciCode step, Qwen3.5-9B-Base passes 15 steps of 288 instead of 28, while the scientists'
own background for the step raises it to 38. The general library explains what things are; a research step needs the
method: the governing equations with every symbol defined, the algorithm, an implementation in numpy and scipy, and
the conventions that trip people up. This tier holds exactly that, one entry per method.

Stages (each skips what is done, so a stopped run is simply run again):
    topics   ask the writer for the methods researchers implement, field by field (FIELDS below: physics, chemistry,
             biology, materials science, mathematics and numerical methods). The fields and the prompt were written
             without looking at SciCode's problems; SciCode is used only to remove overlap afterwards (decon)
    write    one entry per topic: SCIENCE, ALGORITHM, CODE (one function with a docstring, then a check under
             `if __name__ == "__main__":` that asserts a property known without the code: an analytic solution, a
             conservation law, a symmetry), PITFALLS
    verify   run every entry's code with its check, in its own process, at most --timeout seconds; keep the entries
             that exit cleanly. Model-written code: run it on a compute node in a scratch folder, never on a laptop
    decon    drop every entry that shares a 13-word window with any SciCode text (both splits: problems, step
             descriptions, headers, backgrounds, tests, and the development split's reference code), so the tier
             cannot hand a step its answer or its description back
    cands    each SciCode step's candidates from the tier, for experiments/synth/scicode.py --cands: the tier's
             units ranked by E5-large-v2 for the step, the top --top kept. A unit is a whole entry (--unit entry, for
             long-context readers) or one part of it (--unit part, for our models' two windows)

    python experiments/library/sci_tier.py topics --model $P/hf/Qwen3-30B-A3B-Instruct-2507 --out $T/topics.jsonl
    python experiments/library/sci_tier.py write --topics $T/topics.jsonl --model ... --out $T/entries.jsonl
    python experiments/library/sci_tier.py verify --entries $T/entries.jsonl --python ~/scicode_env/bin/python \\
        --out $T/verified.jsonl
    python experiments/library/sci_tier.py decon --entries $T/verified.jsonl --scicode $E/scicode --out $T/tier.jsonl
    python experiments/library/sci_tier.py cands --tier $T/tier.jsonl --items $E/scicode/test_items.jsonl \\
        --out $T/scicode_test_cands.jsonl
"""
import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "external"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

PROMPT_VERSION = "sci-v1"
FIELDS = {
    "physics": ["classical mechanics and molecular dynamics", "electromagnetism", "optics and wave propagation",
                "quantum mechanics", "statistical mechanics and thermodynamics", "condensed matter physics",
                "fluid dynamics", "astrophysics and gravitation", "plasma physics", "acoustics and vibrations",
                "nuclear and particle physics"],
    "chemistry": ["quantum chemistry and electronic structure", "chemical kinetics and reaction networks",
                  "chemical thermodynamics and equilibria", "spectroscopy", "molecular modelling and force fields",
                  "electrochemistry"],
    "biology": ["population dynamics and ecology", "epidemiology", "population genetics and evolution",
                "bioinformatics and sequence analysis", "systems biology and biochemical networks",
                "neuroscience models", "biophysics"],
    "materials science": ["crystallography and lattices", "elasticity and mechanics of materials",
                          "electronic structure of solids", "diffusion and phase transformations",
                          "magnetism and spin models", "semiconductors and devices"],
    "mathematics and numerical methods": ["numerical linear algebra", "ordinary differential equations",
                                          "partial differential equations", "optimization", "root finding and "
                                          "nonlinear equations", "numerical integration and special functions",
                                          "Fourier analysis and signal processing", "probability and Monte Carlo "
                                          "methods", "interpolation and approximation", "graphs and networks",
                                          "number theory and combinatorics", "geometry and computational geometry"],
}
SYSTEM = ("You write reference entries for a library that a language model searches while it writes research code. "
          "Be exact: define every symbol, state units and conventions, and write code that runs as given.")
TOPICS_PROMPT = "\n".join([
    "Field: {field}, {sub}.",
    "",
    "List {n} distinct computational methods, models, equations or numerical procedures that researchers in this "
    "area implement themselves in Python with numpy and scipy. Prefer specific ones (\"velocity Verlet integration "
    "of Newton's equations\", \"Crank-Nicolson scheme for the 1D heat equation\") over broad ones (\"simulation\").",
    "One per line, as: <name> -- <what it computes, in at most ten words>. No numbering, nothing else.",
])
ENTRY_PROMPT = "\n".join([
    "Method: {topic}",
    "Field: {field}, {sub}.",
    "",
    "Write a reference entry for this method in four parts.",
    "- SCIENCE: what the method computes and when it is used; the governing equations in plain text (for example "
    "x(t+dt) = x(t) + v(t)*dt + a(t)*dt^2/2), every symbol defined, with units and sign conventions; its "
    "assumptions. Four to eight sentences.",
    "- ALGORITHM: the steps of the computation, numbered, one line each.",
    "- CODE: one self-contained Python function in a ```python block, using only numpy, scipy and the standard "
    "library, with a docstring that gives each parameter's meaning, shape and units and the return value. After the "
    "function, an `if __name__ == \"__main__\":` block that calls it on a small input and asserts a property known "
    "without the code (an analytic solution, a conservation law, a symmetry, a known limit), with a tolerance. The "
    "block must run as written in a few seconds and print nothing on success.",
    "- PITFALLS: short sentences on numerical stability, step sizes, boundary conditions, units and conventions that "
    "differ between textbooks.",
    "Begin SCIENCE, ALGORITHM and PITFALLS with the method's name, so each part makes sense on its own. No headings "
    "or markdown outside the code block.",
    "",
    "Use exactly this format, with the markers in English:",
    "SCIENCE:",
    "<the science>",
    "ALGORITHM:",
    "<the steps>",
    "CODE:",
    "```python",
    "<the code>",
    "```",
    "PITFALLS:",
    "<the pitfalls>",
    "",
    "If you do not know this method well enough to write correct equations and code, write only: UNKNOWN",
])
PARTS = ("SCIENCE", "ALGORITHM", "CODE", "PITFALLS")


# ---------------------------------------------------------------------------------------------------------- parsing
def parse_topics(text, field, sub):
    """[(name, gloss)] from the writer's list; lines without the separator keep an empty gloss."""
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if not line or len(line) > 160 or line.upper().startswith(("FIELD", "HERE", "SURE")):
            continue
        name, _, gloss = line.partition(" -- ")
        name = name.strip().strip('"').rstrip(".")
        if 3 <= len(name) <= 100:
            out.append(dict(topic=name, gloss=gloss.strip(), field=field, sub=sub))
    return out


def topic_key(name):
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def parse_entry(text):
    """({part: text}, None) or (None, why the reply is rejected). CODE is the code alone, without its fence; it must
    parse and hold a function and a __main__ check."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if text.strip().upper().startswith("UNKNOWN"):
        return None, "unknown"
    found = {}
    pat = re.compile(r"^(SCIENCE|ALGORITHM|CODE|PITFALLS):\s*$", re.M)
    marks = list(pat.finditer(text))
    for k, m in enumerate(marks):
        end = marks[k + 1].start() if k + 1 < len(marks) else len(text)
        found[m.group(1)] = text[m.end():end].strip()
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
    found["CODE"] = code
    if len(found["SCIENCE"].split()) < 30:
        return None, "science too short"
    return found, None


def entry_text(e):
    """The entry as the library stores it: the topic on its own line, then the four parts."""
    return (f"{e['topic']}\n\n{e['parts']['SCIENCE']}\n\n{e['parts']['ALGORITHM']}\n\n```python\n{e['parts']['CODE']}\n"
            f"```\n\n{e['parts']['PITFALLS']}")


def units_of(e, unit):
    """The tier's search units for one entry: the whole entry, or each part with the topic in front of it."""
    if unit == "entry":
        return [entry_text(e)]
    p = e["parts"]
    return [f"{e['topic']}\n\n{p['SCIENCE']}", f"{e['topic']}\n\n{p['ALGORITHM']}",
            f"{e['topic']}\n\n```python\n{p['CODE']}\n```", f"{e['topic']}\n\n{p['PITFALLS']}"]


# ---------------------------------------------------------------------------------------------------------- writing
def backend(a):
    import build
    kw = dict(backend=a.backend, model=a.model, max_new_tokens=a.max_new_tokens, temperature=a.temperature,
              top_p=a.top_p, seed=a.seed, tensor_parallel=a.tensor_parallel, max_model_len=a.max_model_len)
    return build.make_backend(SimpleNamespace(**kw))


def done_keys(path, key):
    if not os.path.exists(path):
        return set()
    return {key(json.loads(line)) for line in open(path, encoding="utf-8") if line.strip()}


def append(path, recs):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def cmd_topics(a):
    jobs = [(f, s) for f, subs in FIELDS.items() for s in subs]
    done = done_keys(a.out, lambda r: (r["field"], r["sub"]))
    jobs = [j for j in jobs if j not in done]
    if not jobs:
        print("every field is done")
        return
    be, model = backend(a)
    replies = be.generate([[dict(role="system", content=SYSTEM),
                            dict(role="user", content=TOPICS_PROMPT.format(field=f, sub=s, n=a.per_field))]
                           for f, s in jobs])
    seen = {topic_key(json.loads(line)["topic"]) for line in open(a.out, encoding="utf-8")} \
        if os.path.exists(a.out) else set()
    n = 0
    for (f, s), reply in zip(jobs, replies):
        recs = []
        for t in parse_topics(reply, f, s):
            if topic_key(t["topic"]) not in seen:
                seen.add(topic_key(t["topic"]))
                recs.append(dict(t, model=model, prompt_version=PROMPT_VERSION))
        append(a.out, recs or [dict(topic="", field=f, sub=s, model=model, empty=True)])
        n += len(recs)
    print(f"wrote {n} new topics from {len(jobs)} fields to {a.out}")


def cmd_write(a):
    topics = [json.loads(line) for line in open(a.topics, encoding="utf-8")]
    topics = [t for t in topics if t.get("topic")]
    done = done_keys(a.out, lambda r: topic_key(r["topic"])) | done_keys(a.out + ".rejects", lambda r: topic_key(
        r["topic"]))
    todo = [t for t in topics if topic_key(t["topic"]) not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(topics)} topics, {len(todo)} to write", flush=True)
    if not todo:
        return
    be, model = backend(a)
    t0, ok, bad = time.time(), 0, 0
    for i in range(0, len(todo), a.batch):
        part = todo[i:i + a.batch]
        replies = be.generate([[dict(role="system", content=SYSTEM),
                                dict(role="user", content=ENTRY_PROMPT.format(topic=t["topic"], field=t["field"],
                                                                              sub=t["sub"]))] for t in part])
        good, rej = [], []
        for t, reply in zip(part, replies):
            parts, why = parse_entry(reply)
            base = dict(topic=t["topic"], gloss=t.get("gloss", ""), field=t["field"], sub=t["sub"], model=model,
                        prompt_version=PROMPT_VERSION)
            if why:
                rej.append(dict(base, reason=why, reply=reply))
            else:
                good.append(dict(base, parts=parts))
        append(a.out, good)
        append(a.out + ".rejects", rej)
        ok, bad = ok + len(good), bad + len(rej)
        print(f"{i + len(part)}/{len(todo)}: {ok} written, {bad} rejected ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------------------------ verify
def run_code(code, python, timeout):
    """'pass', 'fail: <last line of stderr>' or 'timeout' for one entry's code run as a script in a scratch folder."""
    with tempfile.TemporaryDirectory(prefix="sci_") as d:
        path = os.path.join(d, "entry.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code + "\n")
        env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        try:
            r = subprocess.run([python, path], cwd=d, capture_output=True, text=True, timeout=timeout, env=env)
        except subprocess.TimeoutExpired:
            return "timeout"
        if r.returncode == 0:
            return "pass"
        tail = [x for x in r.stderr.strip().splitlines() if x.strip()]
        return "fail: " + (tail[-1][:200] if tail else f"exit {r.returncode}")


def cmd_verify(a):
    entries = [json.loads(line) for line in open(a.entries, encoding="utf-8")]
    with ThreadPoolExecutor(a.workers) as pool:
        got = list(pool.map(lambda e: run_code(e["parts"]["CODE"], a.python, a.timeout), entries))
    kept = [dict(e, check="pass") for e, g in zip(entries, got) if g == "pass"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for e in kept:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    reasons = {}
    for g in got:
        k = "pass" if g == "pass" else "timeout" if g == "timeout" else g.split(":")[1].strip() if ":" in g else g
        k = k.split("(")[0][:60]
        reasons[k] = reasons.get(k, 0) + 1
    summary = dict(entries=len(entries), kept=len(kept), outcomes=dict(sorted(reasons.items(), key=lambda kv: -kv[1])))
    json.dump(summary, open(a.out + ".summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1)[:2000])


# ------------------------------------------------------------------------------------------------------------- decon
def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def windows(text, n=13):
    w = words(text)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def scicode_texts(folder):
    """Every text SciCode holds, both splits: problems, steps, headers, backgrounds, tests, reference code."""
    out = []
    for name in ("problems_test.jsonl", "problems_dev.jsonl"):
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            continue
        for line in open(path, encoding="utf-8"):
            p = json.loads(line)
            out += [p.get("problem_description_main") or "", p.get("problem_background_main") or "",
                    p.get("problem_io") or "", p.get("general_solution") or "", *(p.get("general_tests") or [])]
            for s in p["sub_steps"]:
                out += [s.get("step_description_prompt") or "", s.get("function_header") or "",
                        s.get("step_background") or "", s.get("ground_truth_code") or "", s.get("return_line") or "",
                        *(s.get("test_cases") or [])]
    return [t for t in out if t]


def cmd_decon(a):
    bad = set()
    for t in scicode_texts(a.scicode):
        bad |= windows(t, a.n)
    entries = [json.loads(line) for line in open(a.entries, encoding="utf-8")]
    kept, dropped = [], []
    for e in entries:
        hit = windows(entry_text(e), a.n) & bad
        (dropped if hit else kept).append(e)
    with open(a.out, "w", encoding="utf-8") as f:
        for e in kept:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(a.out + ".dropped.jsonl", "w", encoding="utf-8") as f:
        for e in dropped:
            f.write(json.dumps(dict(topic=e["topic"], field=e["field"]), ensure_ascii=False) + "\n")
    print(f"{len(entries)} entries: {len(kept)} kept, {len(dropped)} share a {a.n}-word window with SciCode "
          f"({len(bad)} SciCode windows)")


# ------------------------------------------------------------------------------------------------------------- cands
def cmd_cands(a):
    import torch
    from dense import Dense
    from exealm.train.pretrain import pick_device
    dev = pick_device(a.device)
    tier = [json.loads(line) for line in open(a.tier, encoding="utf-8")]
    units = [u for e in tier for u in units_of(e, a.unit)]
    items = [json.loads(line) for line in open(a.items, encoding="utf-8")]
    e5 = Dense(a.dense, dev)
    P = e5.embed(units, bs=64)
    Q = e5.embed([it["query"] for it in items], query=True, bs=64)
    top = torch.topk(Q @ P.T, min(a.top, len(units)), dim=1).indices.tolist()
    with open(a.out, "w", encoding="utf-8") as f:
        for it, idx in zip(items, top):
            item = {k: it[k] for k in ("set", "id", "prefix", "target", "pasted", "query") if k in it}
            f.write(json.dumps(dict(item=item, paras=[units[i] for i in idx], tier=["sci"] * len(idx),
                                    from_source=[False] * len(idx), title_doc=None, dropped_answer=0),
                               ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} items' candidates ({a.unit}s, top {a.top} of {len(units)}) to {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def gen(p):
        p.add_argument("--model", default=None)
        p.add_argument("--backend", default="auto", choices=["auto", "vllm", "transformers", "mock"])
        p.add_argument("--max_new_tokens", type=int, default=2048)
        p.add_argument("--temperature", type=float, default=0.3)
        p.add_argument("--top_p", type=float, default=0.9)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--tensor_parallel", type=int, default=1)
        p.add_argument("--max_model_len", type=int, default=6144)

    tp = sub.add_parser("topics")
    gen(tp)
    tp.add_argument("--per_field", type=int, default=60)
    tp.add_argument("--out", required=True)
    wr = sub.add_parser("write")
    gen(wr)
    wr.add_argument("--topics", required=True)
    wr.add_argument("--batch", type=int, default=512)
    wr.add_argument("--limit", type=int, default=0)
    wr.add_argument("--out", required=True)
    vf = sub.add_parser("verify")
    vf.add_argument("--entries", required=True)
    vf.add_argument("--python", default=sys.executable)
    vf.add_argument("--timeout", type=int, default=60)
    vf.add_argument("--workers", type=int, default=16)
    vf.add_argument("--out", required=True)
    dc = sub.add_parser("decon")
    dc.add_argument("--entries", required=True)
    dc.add_argument("--scicode", required=True, help="the folder with SciCode's problems_test.jsonl, problems_dev.jsonl")
    dc.add_argument("--n", type=int, default=13)
    dc.add_argument("--out", required=True)
    cd = sub.add_parser("cands")
    cd.add_argument("--tier", required=True)
    cd.add_argument("--items", required=True, help="experiments/synth/scicode.py items output")
    cd.add_argument("--unit", default="entry", choices=["entry", "part"])
    cd.add_argument("--top", type=int, default=50)
    cd.add_argument("--dense", default="intfloat/e5-large-v2")
    cd.add_argument("--device", default="auto")
    cd.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dict(topics=cmd_topics, write=cmd_write, verify=cmd_verify, decon=cmd_decon, cands=cmd_cands)[a.cmd](a)


if __name__ == "__main__":
    main()
