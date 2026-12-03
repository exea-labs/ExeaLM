"""Grounded chat data for the public demo (deploy/app.py): the questions visitors type, the two passages the demo's
search would give the model, and a teacher's answer from them, rendered exactly as the demo shows a conversation to
the model (a system prompt with the search tool and the answer style, the entries as a tool turn, the question).

Stages (Expanse; experiments/agentic/chat.sh runs them in order):

    questions  the teacher (Qwen3-30B-A3B-Instruct-2507) writes visitor-style questions about library topics in
               twelve styles (short topic phrases, yes/no, comparisons, explain-then-code, opinions, typos ...), and
               questions about the model itself; English library tasks are added       (vllm environment, 2 GPUs)
    search     each question's library candidates: the top passages of the written tier and the human tier
               (Wikipedia, arXiv, code, Q&A) by the harness's keyword search            (exealm environment, 1 GPU)
    rank       the demo's own pick: every candidate split into paragraphs and the re-ranker's best 2
               (deploy/app.py paragraphs and rerank, BAAI/bge-reranker-v2-m3)             (vllm environment, 1 GPU)
    answer     the teacher answers each question from its two passages, by the demo's answer rules   (2 GPUs)
    sft        demo-format conversations, plus a share of the coding-agent rows so Heliod keeps working; train,
               val, and held-out questions for the comparison                             (no GPU)
    generate   a checkpoint answers the held-out questions as the demo would (greedy, prompt-lookup decoding,
               the demo's tidying)                                                        (exealm environment, 1 GPU)
    judge      the teacher compares two checkpoints' answers to the same held-out questions, in random order (2 GPUs)
"""
import argparse
import gzip
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "deploy"))
sys.path.insert(0, HERE)
from coding_data import Teacher, read_jsonl, write_jsonl  # noqa: E402

STYLES = [
    "a short topic phrase ending in a question mark, with no verb (like 'hyperbolic transformers for LLMs?')",
    "'explain X simply' or 'explain X like I am new to it'",
    "a comparison: 'X vs Y' or 'what is the difference between X and Y'",
    "a request to write a Python function or class for something about the topic",
    "'explain X, then write Python code that does it'",
    "a yes/no question that needs a reason ('is X better than Y for Z?', 'does X still matter?')",
    "an open or opinion question ('what is the hardest part of X?', 'what is the most important idea in X?')",
    "a how-to: 'how do I ... in Python / numpy / pandas / PyTorch?'",
    "a why question ('why does X happen?', 'why is X used instead of Y?')",
    "a casual lowercase question with a small typo and no question mark",
    "a request for an example or a real use case of X",
    "a question about a person, place, event or organization connected to the topic",
]
QUESTION_PROMPT = """You are writing realistic test questions for a small AI assistant that answers research and \
coding questions. Visitors to a demo type many kinds of questions. Here are some topics from its library:

{topics}

Write {n} questions a curious visitor (a developer, a researcher, a student or an investor) might type, each about one \
of these topics or something close to it, one in each of these styles, in this order:
{styles}

Keep each question natural and short (at most 25 words). Do not number them by style or mention the style.
Return only a JSON list of {n} strings."""

ABOUT_PROMPT = """Write {n} different ways a visitor might ask an AI assistant demo about itself: who made it, what \
it is, how big it is, how it compares to Qwen, Llama or GPT, what it can do, what its library is, how it was trained, \
whether it can write code, what its limits are, whether it is open, what makes it different. Vary the wording, length \
and tone (some casual, some skeptical, some short like "who are you"). Return only a JSON list of {n} strings."""

ANSWER_PROMPT = """You are writing the ideal answer for ExeaLM, a small research and coding assistant made by Exea \
Labs. Before answering, its search found the two passages below. They may be relevant, partly relevant, or off topic.

{passages}

Question: {question}

Write the answer ExeaLM should give. Rules:
- Answer the question itself, directly, in the first sentence. For a yes/no question, start with yes, no, or it depends, \
then give the reason. For a short topic phrase, explain what it is and why it matters.
- Use the passages when they help, and state facts from them accurately. Ignore a passage that is off topic, and never \
bring its unrelated content into the answer.
- If the passages do not cover the question, say so in one short clause, then answer from well-established \
knowledge, briefly; if you are not sure of a fact, leave it out rather than guess. Never invent numbers, dates, names \
or citations.
- Do not mention the passages, the search, entries or sources ("the passage says", "according to the entry"): just \
answer.
- Length: 2 to 6 sentences for a question that asks to explain, compare or decide. For a request for code: one or two \
sentences, then one complete, correct, runnable code block in ```python ... ```, then one to three sentences on how it \
works, its complexity or a pitfall. Never more than about 250 words.
- Plain, clear English. No headings, no bullet lists unless the question asks for steps or a list, no emojis, no \
questions back to the user, no closing summary.
- If the question is about you (the assistant), you are ExeaLM 3B by Exea Labs: answer only with what the passages \
say about ExeaLM, and never claim anything they do not state.

Write only the answer."""

JUDGE_PROMPT = """Two assistants answered the same question. Judge which answer a demanding user would rather get: \
correct (no false statements), answers the question asked, clear and well organized, the right length, working code \
when code was asked for, and no rambling, repetition or unrelated text.

Question: {question}

Answer A:
{a}

Answer B:
{b}

Reply with exactly one word: A, B, or TIE."""

META = re.compile(r"\b(the|this|these|both|second|first) (passages?|entr(y|ies)|retrieved|search results?)\b|"
                  r"according to the (passage|entry|search)", re.I)


def json_list(text):
    m = re.search(r"\[.*\]", text or "", re.S)
    if not m:
        return []
    try:
        out = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [" ".join(str(x).split()) for x in out if isinstance(x, str) and 3 <= len(str(x).strip()) <= 300]


def good_question(r):
    """A library task kept as a visitor's question only when it reads as one: many tasks' text is a persona's context
    ("I want to see the numbers.") whose question was elsewhere."""
    q = r["question"]
    if not r["kind"].startswith("task"):
        return True
    if re.match(r"(I|My|We|Our)\b", q) and "?" not in q:
        return False
    return ("?" in q and len(q) >= 25) or bool(re.match(r"(Explain|Describe|Tell me|Write|Compare|Summarize|Show|Give|"
                                                       r"How|Why|What)\b", q))


def english(text):
    return bool(text) and sum(c.isascii() for c in text) / len(text) > 0.97


def questions_stage(a):
    rng = random.Random(a.seed)
    topics = [r["topic"] for r in read_jsonl(a.topics) if english(r.get("topic", ""))]
    topics += [r["topic"] for r in read_jsonl(a.code_topics) if english(r.get("topic", ""))]
    rng.shuffle(topics)
    prompts, n = [], len(STYLES)
    for i in range(a.n_prompts):
        pick = topics[(i * 6) % len(topics):(i * 6) % len(topics) + 6]
        styles = rng.sample(STYLES, n)
        prompts.append([dict(role="user", content=QUESTION_PROMPT.format(
            topics="\n".join(f"- {t}" for t in pick), n=n, styles="\n".join(f"{j + 1}. {s}" for j, s in
                                                                            enumerate(styles))))])
    about = [[dict(role="user", content=ABOUT_PROMPT.format(n=30))] for _ in range(a.n_about)]
    teacher = Teacher(a.teacher, max_len=8192, tp=a.tp, seed=a.seed)
    t0 = time.time()
    rows, seen = [], set()
    for kind, convs in (("visitor", prompts), ("about", about)):
        for text in teacher.chat(convs, temperature=0.9, max_tokens=2048):
            for q in json_list(text):
                key = q.lower()
                if key not in seen:
                    seen.add(key)
                    rows.append(dict(kind=kind, question=q))
    print(f"{len(rows)} teacher questions ({time.time() - t0:.0f}s)", flush=True)
    tasks = [r for r in read_jsonl(a.tasks) if r.get("lang") == "en" and english(r.get("context", ""))]
    rng.shuffle(tasks)
    for r in tasks[:a.n_tasks]:
        q = " ".join(r["context"].split())
        row = dict(kind="task_" + r.get("kind", "text"), question=q)
        if q.lower() not in seen and 10 <= len(q) <= 400 and good_question(row):
            seen.add(q.lower())
            rows.append(row)
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        r["id"] = f"q{i:05d}"
    write_jsonl(a.out, rows)
    print({k: sum(r["kind"] == k for r in rows) for k in sorted({r["kind"] for r in rows})})


def search_stage(a):
    """Each question's candidates from both library tiers, as {title, text} entries (the passage's first line is its
    title), and the About ExeaLM entries for questions about the model."""
    from app import search_query
    from exealm.data.tokenizer import load as load_tokenizer
    from exealm.eval.harness import library_index_module
    import torch
    tok = load_tokenizer(a.tokenizer)
    tok.no_truncation()
    tok.no_padding()
    ix = library_index_module()
    tiers = {}
    for part in a.library.split(";"):
        name, paths = part.split("=", 1)
        tiers[name] = ix.Index(paths.split("+"))
        if torch.cuda.is_available():
            tiers[name].to(torch.device("cuda"))
    about = read_jsonl(a.about)
    skip = (0, *tok.encode("\n\n").ids)
    rows, t0 = read_jsonl(a.questions), time.time()
    out = []
    for j, r in enumerate(rows):
        q = search_query(r["question"])
        ids = tok.encode(q).ids
        cands = []
        for name, idx in tiers.items():
            find = idx.search_gpu if torch.cuda.is_available() else idx.search
            for d in [int(x) for x in find(ids, k=a.cand, max_df=0.1, skip=skip)[0]]:
                text = tok.decode(list(idx.passage(d)), skip_special_tokens=True).strip()
                head, _, body = text.partition("\n")
                if body.strip() and len(head) <= 160:
                    cands.append(dict(title=head.strip(), text=body.strip()[:6000], tier=name))
                elif text:
                    cands.append(dict(title="", text=text[:6000], tier=name))
        if q != r["question"] or r["kind"] == "about" or "exealm" in q.lower() or "exea" in q.lower():
            cands += [dict(title=e["title"], text=e["text"], tier="about") for e in about]
        out.append(dict(r, cands=cands))
        if j % 1000 == 0:
            print(f"{j}/{len(rows)} searched ({time.time() - t0:.0f}s)", flush=True)
    write_jsonl(a.out, out)


def rank_stage(a):
    """The demo's pick: paragraphs of every candidate, the re-ranker's best 2 (at most 2 from one title, none 3 below
    the best), each cut as the demo cuts them. A share of questions gets another question's pick instead, so the
    model also learns to answer when the passages are off topic."""
    import torch
    from app import Reranker, rerank, search_query
    reranker = Reranker(a.reranker, "cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(a.seed)
    rows, t0 = read_jsonl(a.cands), time.time()
    out = []
    for j, r in enumerate(rows):
        best = rerank(search_query(r["question"]), r["cands"], reranker, k=2)
        out.append(dict({k: v for k, v in r.items() if k != "cands"},
                        picked=[dict(title=e.get("title") or "", text=(e.get("text") or "")[:1300],
                                     score=e.get("score")) for e in best]))
        if j % 1000 == 0:
            print(f"{j}/{len(rows)} ranked ({time.time() - t0:.0f}s)", flush=True)
    others = [r["picked"] for r in out]
    for r in out:
        if r["kind"] != "about" and rng.random() < a.wrong_frac:
            r["picked"], r["wrong"] = rng.choice(others), True
    write_jsonl(a.out, out)


ABOUT_PICK = [   # (words in a question about the model, the two About entries that answer it), the first match wins
    (r"qwen|llama|gpt|claude|compare|better|benchmark|score|beat|9b|bigger|vs\b|versus", ["ExeaLM 3B against Qwen3.5-9B",
                                                                                         "ExeaLM 3B (this model)"]),
    (r"cod(e|ing)|program|agent|heliod|tool|python|debug", ["ExeaLM as a coding agent", "What ExeaLM can do"]),
    (r"librar|data|know|search|source|wikipedia|arxiv|remember|learn", ["The ExeaLM library", "ExeaLM 3B (this model)"]),
    (r"who|made|built|creat|company|lab|team|fund|open|exea labs|behind", ["Exea Labs", "ExeaLM 3B (this model)"]),
    (r"can you|able|help|do for|use you|good at|limit|wrong|weak", ["What ExeaLM can do", "ExeaLM 3B (this model)"]),
    (r"", ["ExeaLM 3B (this model)", "What ExeaLM can do"]),
]


def about_pick(question, about):
    """The two About ExeaLM entries for a question about the model (the re-ranker scores a question that says "you"
    low against entries that say "ExeaLM", so these are picked by its words)."""
    by_title = {e["title"]: e for e in about}
    for pattern, titles in ABOUT_PICK:
        if re.search(pattern, question.lower()):
            return [dict(title=t, text=by_title[t]["text"][:1300]) for t in titles if t in by_title]
    return []


def passages_text(picked):
    return "\n\n".join(f"Passage {i + 1}: {e['title']}\n{e['text']}" for i, e in enumerate(picked)) or "(none)"


def answer_stage(a):
    rows = [r for r in read_jsonl(a.ranked) if good_question(r)]
    about = read_jsonl(a.about)
    for r in rows:
        if r["kind"] == "about":
            r["picked"] = about_pick(r["question"], about)
            r.pop("wrong", None)
    teacher = Teacher(a.teacher, max_len=8192, tp=a.tp, seed=a.seed)
    t0 = time.time()
    texts = teacher.chat([[dict(role="user", content=ANSWER_PROMPT.format(passages=passages_text(r["picked"]),
                                                                          question=r["question"]))] for r in rows],
                         temperature=0.3, max_tokens=900)
    out, why = [], {}
    for r, text in zip(rows, texts):
        t = (text or "").strip()
        reason = ("empty" if not t else "meta" if META.search(t) else "long" if len(t.split()) > 330 else
                  "open code" if t.count("```") % 2 else None)
        if reason:
            why[reason] = why.get(reason, 0) + 1
            continue
        out.append(dict(r, answer=t))
    print(f"{len(out)} of {len(rows)} answers kept ({time.time() - t0:.0f}s); dropped {why}", flush=True)
    write_jsonl(a.out, out)


def demo_messages(question, picked):
    """The conversation exactly as the demo shows it to the model before it answers (deploy/app.py ChatDemo)."""
    from app import ANSWER_STYLE
    from exealm.agent.tools import SearchTool, system_prompt
    from exealm.chat_format import format_entries
    return [dict(role="system", content=system_prompt([SearchTool(None)]) + " " + ANSWER_STYLE),
            dict(role="tool", content=format_entries(picked, 4000)),
            dict(role="user", content=question)]


def sft_stage(a):
    rng = random.Random(a.seed)
    rows = read_jsonl(a.answers)
    held = set(r["id"] for r in rng.sample([r for r in rows if r["kind"] == "visitor" and not r.get("wrong")],
                                           a.n_heldout))
    train = [dict(messages=demo_messages(r["question"], r["picked"]) + [dict(role="assistant", content=r["answer"])])
             for r in rows if r["id"] not in held]
    coding = [r for r in read_jsonl(a.coding) if any(m.get("tool_call") for m in r["messages"])
              or any("tool_calls" in m for m in r["messages"])]
    rng.shuffle(coding)
    coding = coding[:int(a.coding_ratio * len(train))]
    mixed = train + coding
    rng.shuffle(mixed)
    n_val = max(50, len(mixed) // 40)
    write_jsonl(os.path.join(a.out, "val.jsonl.gz"), mixed[:n_val])
    write_jsonl(os.path.join(a.out, "train.jsonl.gz"), mixed[n_val:])
    write_jsonl(os.path.join(a.out, "heldout.jsonl"), [r for r in rows if r["id"] in held])
    json.dump(dict(chat=len(train), coding=len(coding), val=n_val, heldout=len(held)),
              open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print(open(os.path.join(a.out, "report.json")).read())


def generate_stage(a):
    import torch
    from app import cut_drift, streaming, tidy
    from exealm.agent.backends import ModelBackend
    from exealm.chat import load_chat_model
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_chat_model(a.ckpt, "auto", dev)
    model = model.to(torch.bfloat16)
    Backend = streaming(ModelBackend)
    out, t0 = [], time.time()
    for r in read_jsonl(a.heldout):
        b = Backend(model, tok, 512, a.max_tokens, 0, None)
        msg, _ = b.reply(demo_messages(r["question"], r["picked"]))
        text = msg.get("content") or ""
        context = r["question"] + "\n" + "\n".join(e["text"] for e in r["picked"])
        out.append(dict(id=r["id"], question=r["question"], answer=cut_drift(tidy(text, [e["title"] for e in
                                                                                       r["picked"]]), context)))
    print(f"{len(out)} answers ({time.time() - t0:.0f}s)", flush=True)
    write_jsonl(a.out, out)


def judge_stage(a):
    rng = random.Random(a.seed)
    old = {r["id"]: r for r in read_jsonl(a.old)}
    new = {r["id"]: r for r in read_jsonl(a.new)}
    ids = sorted(set(old) & set(new))
    order = [rng.random() < 0.5 for _ in ids]                     # True: the new answer is A
    convs = []
    for i, flip in zip(ids, order):
        x, y = (new[i]["answer"], old[i]["answer"]) if flip else (old[i]["answer"], new[i]["answer"])
        convs.append([dict(role="user", content=JUDGE_PROMPT.format(question=new[i]["question"], a=x or "(empty)",
                                                                    b=y or "(empty)"))])
    teacher = Teacher(a.teacher, max_len=8192, tp=a.tp, seed=a.seed)
    verdicts = teacher.chat(convs, temperature=0.0, max_tokens=5)
    tally, rows = dict(new=0, old=0, tie=0), []
    for i, flip, v in zip(ids, order, verdicts):
        w = (v or "").strip().upper()[:3]
        win = "tie" if w.startswith("TIE") else ("new" if (w.startswith("A") == flip) else "old") \
            if w[:1] in "AB" else "tie"
        tally[win] += 1
        rows.append(dict(id=i, question=new[i]["question"], winner=win, old=old[i]["answer"], new=new[i]["answer"]))
    n = len(ids)
    report = dict(n=n, **tally, new_win_rate=round((tally["new"] + 0.5 * tally["tie"]) / max(n, 1), 3))
    print(report, flush=True)
    write_jsonl(a.out, rows)
    json.dump(report, open(a.out + ".report.json", "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["questions", "search", "rank", "answer", "sft", "generate", "judge"])
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--topics", default="data/library_v2/topics.jsonl")
    ap.add_argument("--code_topics", default="data/library_v2/code_entries.jsonl")
    ap.add_argument("--tasks", default="data/library_v2/tasks.jsonl")
    ap.add_argument("--n_prompts", type=int, default=500, help="question prompts (12 questions each)")
    ap.add_argument("--n_about", type=int, default=8, help="prompts for questions about the model (30 each)")
    ap.add_argument("--n_tasks", type=int, default=2500, help="English library tasks added as questions")
    ap.add_argument("--questions", default=None)
    ap.add_argument("--library", default=None, help="tiers, as general_search.py's --library")
    ap.add_argument("--tokenizer", default="data/exealm-pretrain/slice-30b-r2/tokenizer")
    ap.add_argument("--about", default=os.path.join(REPO, "deploy", "about_entries.jsonl"))
    ap.add_argument("--cand", type=int, default=5, help="passages from each tier")
    ap.add_argument("--cands", default=None)
    ap.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--wrong_frac", type=float, default=0.06)
    ap.add_argument("--ranked", default=None)
    ap.add_argument("--answers", default=None)
    ap.add_argument("--coding", default=None, help="the coding-agent SFT rows (agentic sft_v2 train.jsonl.gz)")
    ap.add_argument("--coding_ratio", type=float, default=0.25)
    ap.add_argument("--n_heldout", type=int, default=200)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--heldout", default=None)
    ap.add_argument("--max_tokens", type=int, default=500)
    ap.add_argument("--old", default=None)
    ap.add_argument("--new", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dict(questions=questions_stage, search=search_stage, rank=rank_stage, answer=answer_stage, sft=sft_stage,
         generate=generate_stage, judge=judge_stage)[a.stage](a)


if __name__ == "__main__":
    main()
