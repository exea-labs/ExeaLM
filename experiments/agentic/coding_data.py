"""Coding-agent data and evaluation for the 3B: tasks written and checked by a teacher, the teacher's own runs as an
agent with Heliod's four tools, those runs as training conversations, and the student's runs on held-out tasks.

    tasks    The teacher (Qwen3-30B-A3B-Instruct-2507, Apache-2.0, through vLLM) writes small Python projects, each a
             task as a developer would ask it, the starting files with tests, hidden tests added only for grading, and
             a reference solution. A task is kept only if its tests fail on the starting files and pass with the
             reference, both run here. A hash of the title puts 1 task in 20 in the held-out set.
    rollout  The teacher works each task as an agent: the system prompt and tools of exealm/agent/coding.py (the
             tools as OpenAI-style schemas, which its chat template renders), one tool call per turn, every call run
             in a Workspace on this node's local disk, every result cut as the student will read it (cut_result).
             When it stops, the starting test files are restored, the hidden tests added, and the tests run: the
             run passes if they all pass.
    sft      Passing runs on training tasks become conversations in ExeaLM's chat format (to_model_messages: the
             short system prompt, the task, the steps, a reminder of the task after each tool result), mixed with
             chat rows from the SFT mix (sft_v1 mix_v1) so the model keeps answering questions.
    eval     A checkpoint works the held-out tasks the same way, greedy, through exealm.agent's ModelBackend, and is
             graded by the same tests. Reported: tasks passed, tool calls that parse and name a tool, steps.

Fixed before any score is seen: 14 steps at most per run; greedy decoding for the student; the held-out tasks are the
1 in 10 by hash, all of them; the teacher's pass rate on them is the reference.

Data written by the teacher is Qwen3-30B-A3B-Instruct-2507 output (Apache-2.0). The tasks are new, written for this,
not taken from a benchmark.
"""
import argparse
import gzip
import json
import os
import random
import re
import shutil
import sys
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from exealm.agent.coding import SYSTEM, Workspace, cut_result, openai_tools, to_model_messages  # noqa: E402

THEMES = [
    # everyday code
    "string parsing", "CSV reports", "validating a JSON config", "date arithmetic", "an LRU cache", "a rate limiter",
    "an inventory system", "a bank account ledger", "text statistics", "unit conversion", "URL query strings",
    "interval merging", "a priority task scheduler", "shortest paths in a graph", "topological sort",
    "an arithmetic expression evaluator", "Roman numerals", "run-length encoding", "binary search helpers",
    "sliding-window statistics", "a retry helper with backoff", "an event dispatcher", "a finite state machine",
    "string templates", "command-line arguments with argparse", "log file analysis", "word frequencies",
    "comparing version strings", "rounding money", "pagination", "deduplicating records", "flattening nested dicts",
    "a trie for autocomplete", "sparse vectors", "polynomial arithmetic", "fractions", "calendar conflicts",
    "a tic-tac-toe judge", "a sudoku validator", "solving a maze with BFS", "a caching decorator",
    "normalizing phone numbers", "a shopping cart with discounts", "a grade book", "a prime sieve",
    "number base conversion", "bit manipulation", "a bowling score", "edit distance", "grouping anagrams",
    "wrapping text", "rendering a Markdown table", "merging configs", "resolving dependencies", "semantic versions",
    "a to-do list manager", "matrix helpers in pure Python", "a queue simulation", "parsing key=value files",
    "a simple tokenizer", "an undo/redo stack", "a circular buffer", "a hash map with chaining",
    # research and scientific code
    "numerical integration (trapezoid and Simpson)", "root finding (bisection and Newton)", "ODE steps (Euler, RK4)",
    "least-squares line fitting", "sample and population statistics", "normalizing data", "1-D convolution",
    "filtering a signal with the FFT", "a seeded random walk", "Monte Carlo estimates", "power iteration",
    "gradient descent on a quadratic", "pairwise distance matrices", "one step of k-means", "histograms and bins",
    "empirical CDFs", "projectile motion", "a harmonic oscillator's energy", "the ideal gas law",
    "radioactive decay", "logistic population growth", "molar mass from a chemical formula", "pH and concentrations",
    "first-order reaction kinetics", "GC content of DNA", "reverse complements", "translating codons",
    "compound interest", "loan amortization", "moving averages of a time series", "unit-aware quantities",
    "confusion matrices and F1", "bootstrap confidence intervals", "cosine similarity", "softmax and log-sum-exp",
    "matrix exponentials of small matrices", "finite differences", "Newton's law of cooling", "Ohm's law circuits",
]
KINDS = {
    "implement": "The starting files define the functions or class with bodies that raise NotImplementedError, and a "
                 "test file describes the behavior. The task asks for the implementation.",
    "fix": "The starting code is complete but has one or two real bugs (an off-by-one, a wrong formula, a missed edge "
           "case, a wrong default) that make some tests in the test file fail. The task reads like a bug report: it "
           "describes the symptom, not the fix.",
    "feature": "The starting code works and its test file passes. The task asks for a new function, option or "
               "behavior, described precisely (names, arguments, return values, edge cases). The tests for the new "
               "part go in hidden_tests, which the agent does not see.",
}

TASK_PROMPT = """Write a small Python coding task for a coding agent, as JSON in one ```json block.

Theme: {theme}
Kind: {kind}. {kind_text}
Variation {var}: pick something specific and a little unusual within the theme, not the most obvious example.

The JSON has these keys:
- "title": a short title.
- "task": what a developer types to the agent, 1 to 4 sentences, naming the files and functions involved. It must
  not contain the solution.
- "files": the starting project as {{"path": "content"}}: 1 to 3 source files (each under 80 lines) and one test file
  under tests/ (pytest, under 60 lines). Keep the code realistic, with docstrings.
- "hidden_tests": {{"path": "content"}} with extra tests added only for grading (under tests/, may be {{}} except for
  the feature kind).
- "solution": {{"path": "content"}} with the full new content of every source file the fix changes or adds. Never a
  test file.

Rules: Python 3 standard library and numpy only. Deterministic (seed any randomness). No network, no reading or
writing files outside the project folder, no input(). Imports in tests work when pytest runs from the project folder
(put an empty conftest.py at the root). The tests must fail on the starting files and pass with the solution."""


REPAIR_PROMPT = """I ran your task. {what}

The test output was:
{tail}

Fix the task so that the tests fail on the starting files and pass with the solution: correct the solution, the tests
or the starting files, whichever is wrong. Keep the same theme and kind. Reply with the whole task again as JSON in
one ```json block, with the same keys."""


# --------------------------------------------------------------------------------------------------------- teacher
class Teacher:
    """vLLM's offline engine with the chat template; chat(conversations, tools) -> texts."""

    def __init__(self, model, max_len=24576, mem=0.85, seed=0, tp=1):
        from vllm import LLM
        self.llm = LLM(model=model, max_model_len=max_len, gpu_memory_utilization=mem, enable_prefix_caching=True,
                       seed=seed, tensor_parallel_size=tp)

    def chat(self, convs, temperature=0.7, max_tokens=2048, tools=None):
        from vllm import SamplingParams
        sp = SamplingParams(temperature=temperature, top_p=0.95, max_tokens=max_tokens)
        outs = self.llm.chat(convs, sp, tools=tools, use_tqdm=False)
        return [o.outputs[0].text for o in outs]


CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def parse_teacher(text):
    """(content, tool call or None, error) from a Qwen3 reply: the first <tool_call>{...}</tool_call> is the call."""
    m = CALL.search(text)
    if not m:
        return text.strip(), None, None
    content = text[:m.start()].strip()
    try:
        call = json.loads(m.group(1))
    except ValueError:
        return content, None, "the tool call is not JSON"
    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
        return content, None, "a tool call is {\"name\": ..., \"arguments\": {...}}"
    args = call.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return content, None, "the arguments are not JSON"
    return content, dict(name=call["name"], arguments=args if isinstance(args, dict) else {}), None


def parse_task(text):
    m = re.search(r"```json\s*(.*?)```", text, re.S) or re.search(r"(\{.*\})", text, re.S)
    if not m:
        return None
    try:
        t = json.loads(m.group(1))
    except ValueError:
        return None
    need = dict(title=str, task=str, files=dict, solution=dict)
    if not all(isinstance(t.get(k), v) for k, v in need.items()):
        return None
    t.setdefault("hidden_tests", {})
    if not isinstance(t["hidden_tests"], dict):
        return None
    for d in ("files", "hidden_tests", "solution"):
        for p, c in t[d].items():
            if not isinstance(p, str) or not isinstance(c, str) or p.startswith("/") or ".." in p.split("/"):
                return None
    if not t["solution"] or any(is_test(p) for p in t["solution"]):
        return None
    if not any(is_test(p) for p in t["files"]) and not t["hidden_tests"]:
        return None
    return normalize_task(t)


def normalize_task(t):
    """Hidden tests as the teacher often writes them: a snippet meant to follow the visible test file (same path), or
    a file that uses the names the visible tests import. The first is appended to the visible file; the second gets
    the visible tests' import lines."""
    imports = []
    for p, c in t["files"].items():
        if is_test(p):
            for line in c.split("\n"):
                if re.match(r"(import|from)\s+\S+", line) and line not in imports:
                    imports.append(line)
    hidden = {}
    for p, c in t["hidden_tests"].items():
        if p in t["files"]:
            hidden[p] = t["files"][p].rstrip("\n") + "\n\n\n" + c
        else:
            missing = [line for line in imports if line not in c]
            hidden[p] = ("\n".join(missing) + "\n\n" if missing else "") + c
    t["hidden_tests"] = hidden
    return t


def is_test(path):
    base = os.path.basename(path)
    return path.startswith("tests/") or base.startswith("test_") or base.endswith("_test.py") or base == "conftest.py"


# ---------------------------------------------------------------------------------------------------------- grading
def write_files(root, files):
    for p, c in files.items():
        full = os.path.join(root, p)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(c)


def run_tests(root, python_bin, timeout=90):
    """(passed, output tail) of `python -m pytest -q` in root."""
    ws = Workspace(root, python_bin, timeout=timeout, strict=False)
    out = ws.run(dict(name="bash", arguments=dict(
        command="python -m pytest -q -p no:cacheprovider --import-mode=importlib")))   # test files may share names
    return ("Command exited with code" not in out and "timed out" not in out), out[-600:]


def grade(root, task, python_bin):
    """Restore the starting test files, add the hidden tests, run the tests."""
    write_files(root, {p: c for p, c in task["files"].items() if is_test(p)})
    write_files(root, task["hidden_tests"])
    return run_tests(root, python_bin)


def check_task(task, python_bin, scratch):
    """(usable, why not, the tests' output): usable when the tests fail on the starting files and pass with the
    reference solution."""
    with tempfile.TemporaryDirectory(dir=scratch) as a, tempfile.TemporaryDirectory(dir=scratch) as b:
        write_files(a, task["files"])
        write_files(a, task["hidden_tests"])
        ok_start, tail_start = run_tests(a, python_bin)
        write_files(b, task["files"])
        write_files(b, task["hidden_tests"])
        write_files(b, task["solution"])
        ok_ref, tail = run_tests(b, python_bin)
    if ok_start:
        return False, "the tests pass on the starting files", tail_start
    if not ok_ref:
        return False, "the reference fails", tail
    return True, None, tail


def heldout(task):
    return zlib.crc32(task["title"].strip().lower().encode()) % 10 == 0


# ----------------------------------------------------------------------------------------------------------- stages
def tasks_stage(a):
    rng = random.Random(a.seed)
    seeds = [(th, k, v) for th in THEMES for k in KINDS for v in range(a.var_offset, a.var_offset + a.variants)]
    rng.shuffle(seeds)
    seeds = seeds[:a.n] if a.n else seeds
    t0 = time.time()
    teacher = Teacher(a.teacher, mem=a.mem, tp=a.tp, seed=a.seed)
    known = {t["title"].strip().lower() for path in a.exclude for t in read_jsonl(path)}
    prompts = [[dict(role="user", content=TASK_PROMPT.format(theme=th, kind=k, kind_text=KINDS[k], var=v))]
               for th, k, v in seeds]
    texts = teacher.chat(prompts, temperature=0.9, max_tokens=6144)
    print(f"{len(texts)} tasks written ({time.time() - t0:.0f}s)", flush=True)
    kept, why, titles, cand, repaired = [], {}, set(), [], 0
    for j, ((th, k, v), text) in enumerate(zip(seeds, texts)):
        t = parse_task(text)
        if t is None:
            why["parse"] = why.get("parse", 0) + 1
            continue
        if t["title"].strip().lower() in titles or t["title"].strip().lower() in known:
            why["duplicate"] = why.get("duplicate", 0) + 1
            continue
        titles.add(t["title"].strip().lower())
        cand.append(((th, k, v), t, j))
    with ThreadPoolExecutor(a.workers) as pool:
        checks = list(pool.map(lambda c: check_task(c[1], a.python_bin, a.scratch), cand))
    print(f"{len(cand)} parsed, {sum(c[0] for c in checks)} pass their check ({time.time() - t0:.0f}s)", flush=True)
    if a.repair:                                       # one round: show the teacher the failing tests
        bad = [i for i, c in enumerate(checks) if not c[0]]
        convs = [prompts[cand[i][2]] + [dict(role="assistant", content=texts[cand[i][2]]), dict(
            role="user", content=REPAIR_PROMPT.format(
                what="The tests passed on the starting files, so they do not test the change."
                if checks[i][1].startswith("the tests pass") else "With your solution, the tests failed.",
                tail=checks[i][2][-1500:]))] for i in bad]
        fixed = teacher.chat(convs, temperature=0.3, max_tokens=6144) if convs else []
        redo = []
        for i, text in zip(bad, fixed):
            t = parse_task(text)
            if t is not None:
                redo.append((i, t))
        with ThreadPoolExecutor(a.workers) as pool:
            again = list(pool.map(lambda r: check_task(r[1], a.python_bin, a.scratch), redo))
        n_fixed = 0
        for (i, t), c in zip(redo, again):
            if c[0]:
                t["title"] = cand[i][1]["title"]              # the same task: its held-out side does not move
                cand[i] = (cand[i][0], t, cand[i][2])
                checks[i] = c
                n_fixed += 1
        repaired = n_fixed
        print(f"repair: {len(bad)} sent back, {len(redo)} parsed, {n_fixed} now pass ({time.time() - t0:.0f}s)",
              flush=True)
    rejects = []
    for ((th, k, v), t, _), (ok, reason, tail) in zip(cand, checks):
        if not ok:
            why[reason] = why.get(reason, 0) + 1
            rejects.append(dict(title=t["title"], theme=th, kind=k, reason=reason, tests=tail))
            continue
        t.update(theme=th, kind=k, variation=v, heldout=heldout(t), teacher=os.path.basename(a.teacher.rstrip("/")))
        t["id"] = f"{zlib.crc32(t['title'].encode()):08x}"
        kept.append(t)
    write_jsonl(a.out, kept)
    write_jsonl(a.out + ".rejects.jsonl", rejects)
    rep = dict(written=len(texts), kept=len(kept), repaired=repaired, heldout=sum(t["heldout"] for t in kept),
               dropped=why,
               by_kind={k: sum(t["kind"] == k for t in kept) for k in KINDS}, secs=round(time.time() - t0))
    json.dump(rep, open(a.out + ".report.json", "w"), indent=1)
    print(json.dumps(rep), flush=True)


def rollout_stage(a):
    tasks = read_jsonl(a.tasks)
    if a.split != "all":
        tasks = [t for t in tasks if t["heldout"] == (a.split == "heldout")]
    eps = [dict(task=t, k=k) for t in tasks for k in range(a.samples)]
    t0 = time.time()
    teacher = Teacher(a.teacher, mem=a.mem, seed=a.seed, tp=a.tp)
    tools = openai_tools()
    for i, e in enumerate(eps):
        e["root"] = os.path.join(a.scratch, f"ep{i:06d}")
        shutil.rmtree(e["root"], ignore_errors=True)
        os.makedirs(e["root"])
        write_files(e["root"], e["task"]["files"])
        e["ws"] = Workspace(e["root"], a.python_bin, timeout=a.timeout)
        e["conv"] = [dict(role="system", content=SYSTEM), dict(role="user", content=e["task"]["task"])]
        e["steps"], e["final"], e["errors"] = [], None, 0
    for turn in range(a.max_steps):
        live = [e for e in eps if e["final"] is None]
        if not live:
            break
        texts = teacher.chat([e["conv"] for e in live], temperature=a.temperature, max_tokens=a.max_tokens,
                             tools=tools)
        parsed = [parse_teacher(text) for text in texts]
        todo = [(e, call) for e, (_, call, _) in zip(live, parsed) if call is not None]
        with ThreadPoolExecutor(a.workers) as pool:
            results = dict(zip([id(e) for e, _ in todo], pool.map(lambda ec: ec[0]["ws"].run(ec[1]), todo)))
        for e, (content, call, err) in zip(live, parsed):
            if call is None and err is None:
                e["final"] = content
                e["conv"].append(dict(role="assistant", content=content))
                continue
            if call is None:
                e["errors"] += 1
                result = f"error: {err}"
                call = dict(name="none", arguments={})
            else:
                result = results[id(e)]
            shown = cut_result(call["name"], result)
            e["steps"].append(dict(content=content, tool_call=call, result=result))
            cid = f"call_{turn}"
            e["conv"].append(dict(role="assistant", content=content, tool_calls=[dict(
                id=cid, type="function", function=dict(name=call["name"], arguments=json.dumps(call["arguments"])))]))
            e["conv"].append(dict(role="tool", tool_call_id=cid, content=shown))
        print(f"turn {turn + 1}: {len(live)} running ({time.time() - t0:.0f}s)", flush=True)
    out = []
    with ThreadPoolExecutor(a.workers) as pool:
        grades = list(pool.map(lambda e: grade(e["root"], e["task"], a.python_bin), eps))
    for e, (passed, tail) in zip(eps, grades):
        out.append(dict(id=e["task"]["id"], k=e["k"], heldout=e["task"]["heldout"], kind=e["task"]["kind"],
                        task=e["task"]["task"], steps=e["steps"], final=e["final"], passed=passed,
                        finished=e["final"] is not None, errors=e["errors"], tests=tail,
                        model=os.path.basename(a.teacher.rstrip("/"))))
        shutil.rmtree(e["root"], ignore_errors=True)
    write_jsonl(a.out, out)
    report(out, a.out + ".report.json", time.time() - t0)


def report(out, path, secs):
    n = max(1, len(out))
    calls = [s for r in out for s in r["steps"]]
    rep = dict(runs=len(out), passed=round(sum(r["passed"] for r in out) / n, 4),
               finished=round(sum(r["finished"] for r in out) / n, 4),
               steps_mean=round(sum(len(r["steps"]) for r in out) / n, 2),
               valid_calls=round(sum(s["tool_call"].get("name") in ("read", "bash", "edit", "write")
                                     for s in calls) / max(1, len(calls)), 4),
               by_kind={k: dict(runs=sum(r["kind"] == k for r in out),
                                passed=sum(r["passed"] for r in out if r["kind"] == k)) for k in KINDS},
               secs=round(secs))
    json.dump(rep, open(path, "w"), indent=1)
    print(json.dumps(rep), flush=True)


TEST_LINES = ("Let me run the tests.", "Now I'll run the tests to check.", "Let me check that the tests pass.")


def ran_tests(steps):
    return any(st["tool_call"].get("name") == "bash" and "pytest" in json.dumps(st["tool_call"].get("arguments", {}))
               for st in steps)


def with_test_step(run, task, python_bin, scratch, rng):
    """The run with a real test step before its final answer, if it never ran the tests: its writes and edits are
    replayed on the starting files, `python -m pytest -q` runs there, and that call and its actual output become the
    last step. None if the replayed files do not pass the visible tests (the run then stays as it was)."""
    if ran_tests(run["steps"]):
        return run
    with tempfile.TemporaryDirectory(dir=scratch) as d:
        write_files(d, task["files"])
        ws = Workspace(d, python_bin, timeout=60)
        for st in run["steps"]:
            if st["tool_call"].get("name") in ("write", "edit"):
                ws.run(st["tool_call"])
        call = dict(name="bash", arguments=dict(command="python -m pytest -q"))
        out = ws.run(call)
    if "Command exited with code" in out or "timed out" in out:
        return None
    return dict(run, steps=run["steps"] + [dict(content=rng.choice(TEST_LINES), tool_call=call, result=out)],
                test_step="added")


def sft_stage(a):
    rng = random.Random(a.seed)
    every = [r for path in a.runs.split(",") for r in read_jsonl(path)]
    os.makedirs(a.out, exist_ok=True)
    for split, rows_ in (("train", [r for r in every if not r["heldout"]]), ("heldout", [r for r in every if r["heldout"]])):
        if rows_:
            report(rows_, os.path.join(a.out, f"teacher_{split}.report.json"), 0)
    runs = [r for r in every if r["passed"] and r["finished"] and not r["heldout"]
            and not r["errors"] and len(r["steps"]) <= a.max_steps]
    added = 0
    if a.tasks:                                        # teach checking: a real test run before the final answer
        tasks = {t["id"]: t for path in a.tasks.split(",") for t in read_jsonl(path)}
        with ThreadPoolExecutor(a.workers) as pool:
            new = list(pool.map(lambda r: with_test_step(r, tasks[r["id"]], a.python_bin, a.scratch,
                                                         random.Random(f"{r['id']}/{r['k']}")), runs))
        added = sum(1 for n in new if n is not None and n.get("test_step") == "added")
        runs = [n if n is not None else r for r, n in zip(runs, new)]
    rows = [dict(messages=to_model_messages(r["task"], r["steps"], r["final"]), source="agentic-coding",
                 teacher=r["model"], license="Apache-2.0 (teacher output)", id=f"{r['id']}/{r['k']}") for r in runs]
    rng.shuffle(rows)
    n_val = max(1, len(rows) // 50)
    val, train = rows[:n_val], rows[n_val:]
    chat = []
    if a.chat:
        with gzip.open(a.chat, "rt", encoding="utf-8") as f:
            for line in f:
                chat.append(json.loads(line))
        rng.shuffle(chat)
        chat = chat[:int(a.chat_ratio * len(train))]
    mixed = train * a.repeat + chat
    rng.shuffle(mixed)
    os.makedirs(a.out, exist_ok=True)
    write_jsonl(os.path.join(a.out, "train.jsonl.gz"), mixed)
    write_jsonl(os.path.join(a.out, "val.jsonl.gz"), val)
    rep = dict(passing_runs=len(runs), test_steps_added=added,
               ran_tests=sum(ran_tests(r["steps"]) for r in runs), train_conversations=len(train), repeat=a.repeat,
               chat_rows=len(chat),
               val=len(val), steps_mean=round(sum(len(r["steps"]) for r in runs) / max(1, len(runs)), 2))
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print(json.dumps(rep), flush=True)


def merge_stage(a):
    """One file and one report from the evaluation's shards."""
    out = [r for path in a.shards for r in read_jsonl(path)]
    write_jsonl(a.out, out)
    report(out, a.out + ".report.json", 0)


def eval_stage(a):
    import torch
    from exealm.agent.backends import ModelBackend
    from exealm.chat import load_chat_model
    tasks = [t for t in read_jsonl(a.tasks) if t["heldout"] or a.all_tasks]
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        tasks = tasks[i::n]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_chat_model(a.ckpt, "auto", dev)
    t0 = time.time()
    out = []
    for j, t in enumerate(tasks):
        root = os.path.join(a.scratch, f"eval{j:04d}")
        shutil.rmtree(root, ignore_errors=True)
        os.makedirs(root)
        write_files(root, t["files"])
        ws = Workspace(root, a.python_bin, timeout=a.timeout)
        backend = ModelBackend(model, tok, window=512, max_new_tokens=a.max_tokens, temperature=0, top_k=None)
        steps, final, errors = [], None, 0
        for _ in range(a.max_steps):
            msg, err = backend.reply(to_model_messages(t["task"], steps))
            if msg.get("tool_call") is None and err is None:
                final = msg["content"]
                break
            if msg.get("tool_call") is None:
                errors += 1
                steps.append(dict(content=msg["content"], tool_call=dict(name="none", arguments={}),
                                  result=f"error: {err}"))
                continue
            steps.append(dict(content=msg["content"], tool_call=msg["tool_call"], result=ws.run(msg["tool_call"])))
        passed, tail = grade(root, t, a.python_bin)
        out.append(dict(id=t["id"], k=0, heldout=True, kind=t["kind"], task=t["task"], steps=steps, final=final,
                        passed=passed, finished=final is not None, errors=errors, tests=tail,
                        model=os.path.basename(a.ckpt.rstrip("/"))))
        shutil.rmtree(root, ignore_errors=True)
        print(f"{j + 1}/{len(tasks)} {t['id']} {t['kind']}: {'pass' if passed else 'fail'}, {len(steps)} steps "
              f"({time.time() - t0:.0f}s)", flush=True)
    write_jsonl(a.out, out)
    report(out, a.out + ".report.json", time.time() - t0)


# ------------------------------------------------------------------------------------------------------------ files
def read_jsonl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    op = gzip.open if path.endswith(".gz") else open
    with op(path + ".tmp", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)
    print(f"wrote {len(rows)} rows to {path}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--python_bin", default=os.path.dirname(sys.executable),
                       help="the folder whose python (with pytest and numpy) runs the tests")
        p.add_argument("--scratch", default=tempfile.gettempdir(), help="where the work folders go (local disk)")
        p.add_argument("--timeout", type=float, default=30)
        p.add_argument("--max_steps", type=int, default=14)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--workers", type=int, default=16, help="tool and test runs at once")
        p.add_argument("--out", required=True)

    t = sub.add_parser("tasks")
    common(t)
    t.add_argument("--teacher", required=True)
    t.add_argument("--variants", type=int, default=12)
    t.add_argument("--n", type=int, default=0, help="at most this many prompts")
    t.add_argument("--repair", type=int, default=1, help="1: send a failing task back once with its test output")
    t.add_argument("--var_offset", type=int, default=0, help="number the variations from here (a second batch)")
    t.add_argument("--exclude", nargs="*", default=[], help="task files whose titles are not written again")
    t.add_argument("--mem", type=float, default=0.85)
    t.add_argument("--tp", type=int, default=1, help="GPUs the teacher is split over")
    r = sub.add_parser("rollout")
    common(r)
    r.add_argument("--teacher", required=True)
    r.add_argument("--tasks", required=True)
    r.add_argument("--split", choices=["train", "heldout", "all"], default="train")
    r.add_argument("--samples", type=int, default=1)
    r.add_argument("--temperature", type=float, default=0.7)
    r.add_argument("--max_tokens", type=int, default=2048)
    r.add_argument("--mem", type=float, default=0.85)
    r.add_argument("--tp", type=int, default=1)
    s = sub.add_parser("sft")
    common(s)
    s.add_argument("--runs", required=True, help="teacher runs, .jsonl; several comma-separated")
    s.add_argument("--chat", default=None, help="chat rows (.jsonl.gz) to mix in")
    s.add_argument("--chat_ratio", type=float, default=1.0, help="chat rows per coding conversation")
    s.add_argument("--repeat", type=int, default=2, help="copies of each coding conversation")
    s.add_argument("--tasks", default=None, help="task files (comma-separated): add a real test step to runs that "
                   "never ran the tests")
    e = sub.add_parser("eval")
    common(e)
    e.add_argument("--ckpt", required=True)
    e.add_argument("--tasks", required=True)
    e.add_argument("--shard", default=None, help="i/n: every n-th held-out task from the i-th")
    e.add_argument("--max_tokens", type=int, default=1024)
    e.add_argument("--all_tasks", action="store_true", help="every task, not only the held-out ones (smoke runs)")
    m = sub.add_parser("merge")
    m.add_argument("--shards", nargs="+", required=True)
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dict(tasks=tasks_stage, rollout=rollout_stage, sft=sft_stage, eval=eval_stage, merge=merge_stage)[a.cmd](a)


if __name__ == "__main__":
    main()
