"""Build SFT data in the chat format (exealm/chat_format.py) from open conversation, code and research sets, the
library and our own generated tasks, with each source's license and URL on every row.

    python -m exealm.data.sft_build list                                       # the sources, licenses, status
    python -m exealm.data.sft_build build oasst2 --max_rows 20000 --out data/sft          # streams; no full download
    python -m exealm.data.sft_build build library-v2 --max_rows 50000 --out data/sft --library entries.jsonl
    python -m exealm.data.sft_build conventions --n 4000 --out data/sft
    python -m exealm.data.sft_build mix data/sft/oasst2.jsonl.gz:1 data/sft/conventions.jsonl.gz:0.5 \\
        --out data/sft/mix_v1                                                  # train.jsonl.gz, heldout.jsonl.gz

Run `build` on the Mac Studio or Expanse, not a laptop: it streams the set with `datasets` (pip install -e
".[data]") and holds only the kept rows.

A row:
    {"messages": [...], "source": "OpenAssistant/oasst2", "license": "apache-2.0",
     "url": "https://huggingface.co/datasets/OpenAssistant/oasst2", "revision": "179dd21fc5", "kind": "chat",
     "id": "...", "row_source": "<the mixture's own subset name, if any>", "split": "train", "entries": [...]}

Rules every source passes through (docs/chat_and_agents.md lists the candidates and why each is in or out):
  - the project's rule against data written or scored by Llama models or by closed APIs: a source is "excluded" if
    its answers come from one; a mixture is "filter" and its subsets from them are dropped by name (row_source);
  - benchmarks are for evaluation only and never a source here; decontaminate the result with exealm.data.decontam
    against the benchmark exports before training (docs/post_training.md, section 3.4);
  - a share-alike license (CC-BY-SA) stays on its rows, so a mix that holds them says so in its report.

Library entries before the question (--library, --retrieve_frac): a share of the rows gets the library's top --topk
entries for its first user message in a tool turn before that message, the layout of RAG post-training
(experiments/post/rag_post.sh). A share of those (--wrong_frac) gets the entries of another row's question instead:
on-topic-looking but wrong references, which the answer does not use. Together with the convention-conflict tasks
(exealm/data/conventions.py) this is how the SFT data teaches the model to follow the task over a retrieved entry.
"""
import argparse
import gzip
import hashlib
import json
import os
import random
import re
import sys

from .post import Drop, clean_messages

HF = "https://huggingface.co/datasets/"

# name: repo, config, split, kind, license (the card's metadata on 2026-12-01), revision (the commit checked that day),
# adapter, status ("use", "filter": drop the subsets in `drop`, "decide": a rule question for Avneh, "excluded"), note
SOURCES = {
    "oasst2": dict(repo="OpenAssistant/oasst2", config="default", split="train", kind="chat", license="apache-2.0",
                   revision="179dd21fc5", adapter="oasst", status="use",
                   note="human-written conversation trees; the best-ranked reply at each turn; English and other "
                        "languages (lang kept)"),
    "dolly": dict(repo="databricks/databricks-dolly-15k", config="default", split="train", kind="chat",
                  license="cc-by-sa-3.0", revision="bdd27f4d94", adapter="pair", status="use",
                  note="human-written by Databricks staff; share-alike"),
    "dolly-ja": dict(repo="llm-jp/databricks-dolly-15k-ja", config="default", split="train", kind="ja",
                     license="cc-by-sa-3.0", revision="f8ae87df31", adapter="pair", status="decide",
                     note="Japanese translation of Dolly; check how it was translated before use; share-alike"),
    "aya": dict(repo="CohereLabs/aya_dataset", config="default", split="train", kind="chat", license="apache-2.0",
                revision="f9ea04583f", adapter="pair", status="use", fields=dict(user="inputs", assistant="targets"),
                note="human-written prompts and answers in 65 languages (language kept); filter to English and "
                     "Japanese if wanted"),
    "tulu3-sft": dict(repo="allenai/tulu-3-sft-mixture", config="default", split="train", kind="chat",
                      license="odc-by", revision="b14afda60f", adapter="messages", status="filter",
                      drop=[r"gpt", r"wildchat", r"persona", r"tablegpt", r"no_robots_converted"],
                      note="a mixture; subsets answered by GPT-4/GPT-4o (WildChat, personas) are dropped by their "
                           "row source; check the remaining subsets' cards before a release"),
    "dolci-sft": dict(repo="allenai/Dolci-Instruct-SFT", config="default", split="train", kind="chat",
                      license="odc-by", revision="bd3c8f3a9b", adapter="messages", status="filter",
                      drop=[r"wildchat", r"gpt"], note="OLMo 3's SFT mixture; WildChat rows were re-answered by GPT-4.1 "
                                                       "and are dropped; rows with function calls are dropped"),
    "smoltalk": dict(repo="HuggingFaceTB/smoltalk", config="all", split="train", kind="chat",
                     license="not stated in the card metadata", revision="5feaf2fd3f", adapter="messages",
                     status="decide", drop=[r"magpie"],
                     note="no license in the card metadata; its Magpie-Ultra part is Llama-3.1-405B output (dropped); "
                          "out until the license is clear"),
    "self-oss-instruct": dict(repo="bigcode/self-oss-instruct-sc2-exec-filter-50k", config="default", split="train",
                              kind="code", license="odc-by", revision="356bb069ee", adapter="pair", status="use",
                              fields=dict(user="instruction", assistant="response"),
                              note="Python instructions and answers written by StarCoder2-15B from permissive seed "
                                   "functions, kept only if their own tests ran"),
    "opencodeinstruct": dict(repo="nvidia/OpenCodeInstruct", config="default", split="train", kind="code",
                             license="cc-by-4.0", revision="8f3ba5bafe", adapter="pair", status="decide",
                             fields=dict(user="input", assistant="output"),
                             note="5M code problems with unit tests (also RL tasks); the card does not name the "
                                  "writing model: check it is neither Llama nor a closed API"),
    "opc-sft-stage2": dict(repo="OpenCoder-LLM/opc-sft-stage2", config="educational_instruct", split="train",
                           kind="code", license="mit", revision="7d28f40d57", adapter="pair", status="decide",
                           fields=dict(user="instruction", assistant="output"),
                           note="educational_instruct has test cases; its evol_instruct part is Magicoder-Evol "
                                "(GPT-written, excluded); check which model wrote educational_instruct"),
    "commitpackft": dict(repo="bigcode/commitpackft", config="python", split="train", kind="code", license="mit",
                         revision="fc56fe33c0", adapter="commit", status="use", parquet=True,
                         note="real commits: the message as the instruction, the old file and its new version; "
                              "permissively licensed repositories only (the dataset's license field per row)"),
    "sciriff": dict(repo="allenai/SciRIFF", config="4096", split="train", kind="research", license="odc-by",
                    revision="eddf83df1a", adapter="pair", status="use", fields=dict(user="input", assistant="output"),
                    note="science reading tasks built from existing annotated datasets (extraction, QA, "
                         "summaries); check no task overlaps an evaluation set"),
    "qasper-train": dict(repo="allenai/qasper", config="qasper", split="train", kind="research", license="cc-by-4.0",
                         revision="fdc9d8214f", adapter="qasper", status="use", parquet=True,
                         note="questions on NLP papers with annotators' answers and evidence; TRAIN split only (the "
                              "study scores QASPER test); the evidence paragraphs go in a tool turn"),
    "openr1-math": dict(repo="open-r1/OpenR1-Math-220k", config="default", split="train", kind="math",
                        license="apache-2.0", revision="e4e141ec9d", adapter="pair", status="decide",
                        fields=dict(user="problem", assistant="solution"),
                        note="DeepSeek-R1 solutions (MIT model); part of it was checked by a Llama-3.3-70B judge "
                             "(correctness_llama): use only rows verified by math_verify, if the rule allows it"),
    "codeforces-cots": dict(repo="open-r1/codeforces-cots", config="solutions_py", split="train", kind="code",
                            license="cc-by-4.0", revision="39ac85c150", adapter="messages", status="use",
                            note="DeepSeek-R1 solutions to Codeforces problems; long reasoning; decontaminate "
                                 "against LiveCodeBench and CodeContests"),
    "openthoughts": dict(repo="open-thoughts/OpenThoughts-114k", config="default", split="train", kind="math",
                         license="apache-2.0", revision="bd093c3994", adapter="sharegpt", status="decide",
                         note="DeepSeek-R1 reasoning traces; the card also names GPT-4o-mini (used for some "
                              "questions or checks): check before use"),
    "openscience": dict(repo="nvidia/OpenScience", config="OS-Q3-235B-4", split="train", kind="research",
                        license="cc-by-4.0", revision="7bd0437e47", adapter="pair", status="use",
                        fields=dict(user="input", assistant="output"),
                        note="science multiple-choice questions with reasoning, written by Qwen2.5 and Qwen3 and "
                             "answered by DeepSeek-R1 (the card's models)"),
    "library-v2": dict(repo="exea-labs/exealm-library", config="v2/written", split="train", kind="research",
                       license="MIT (DeepSeek-V4-Flash output); see the library card", revision="",
                       adapter="library", status="use",
                       note="our written tier: each entry's question/answer pairs; the entry in a tool turn before "
                            "the question (always-retrieve) or after a search call (tool form); train-split topics "
                            "only"),
    # Out, kept here so the reason stays written down.
    "openmathinstruct-2": dict(repo="nvidia/OpenMathInstruct-2", config="default", split="train", kind="math",
                               license="cc-by-4.0", revision="469216e3f4", adapter="pair", status="excluded",
                               note="written by Llama-3.1-405B"),
    "nemotron-post-v1": dict(repo="nvidia/Nemotron-Post-Training-Dataset-v1", config="default", split="code",
                             kind="code", license="cc-by-4.0", revision="74e23eb6f8", adapter="messages",
                             status="excluded", note="parts written by Llama-3.3-Nemotron models"),
    "magicoder-oss": dict(repo="ise-uiuc/Magicoder-OSS-Instruct-75K", config="default", split="train", kind="code",
                          license="mit", revision="5f839b1f36", adapter="pair", status="excluded",
                          note="written by gpt-3.5-turbo (closed API)"),
    "codefeedback": dict(repo="m-a-p/CodeFeedback-Filtered-Instruction", config="default", split="train",
                         kind="code", license="apache-2.0", revision="a08c213a97", adapter="pair", status="excluded",
                         note="answers from GPT-4 (closed API)"),
    "am-r1-distilled": dict(repo="a-m-team/AM-DeepSeek-R1-Distilled-1.4M", config="default", split="train",
                            kind="math", license="cc-by-nc-4.0", revision="53531c0663", adapter="messages",
                            status="excluded", note="non-commercial license"),
    "oasst2-ja": dict(repo="llm-jp/oasst2-33k-ja", config="default", split="train", kind="ja", license="apache-2.0",
                      revision="df6f564cea", adapter="messages", status="decide",
                      note="oasst2 translated to Japanese with DeepL (a closed API): a rule question"),
}

USER_KEYS = ("instruction", "prompt", "input", "question", "problem", "inputs", "query")
ANSWER_KEYS = ("response", "output", "answer", "solution", "completion", "targets", "generation")


class Builder:
    """Turns rows of one source into chat rows. Usage: Builder(name).convert(rows, max_rows) -> (rows, report)."""

    def __init__(self, name, spec=None):
        self.name = name
        self.spec = dict(spec or SOURCES[name])
        self.drop = [re.compile(p, re.I) for p in self.spec.get("drop", [])]

    def meta(self, row_source=None, **extra):
        s = self.spec
        out = dict(source=s["repo"], license=s["license"], url=HF + s["repo"], revision=s.get("revision", ""),
                   kind=s["kind"])
        if row_source:
            out["row_source"] = row_source
        out.update(extra)
        return out

    # ---- adapters: a row (or the whole stream) to conversations -------------------------------------------------
    def pair(self, row):
        f = self.spec.get("fields", {})
        q = row.get(f["user"]) if "user" in f else next((row[k] for k in USER_KEYS if isinstance(row.get(k), str)), None)
        a = row.get(f["assistant"]) if "assistant" in f else \
            next((row[k] for k in ANSWER_KEYS if isinstance(row.get(k), str)), None)
        extra = row.get("context") if isinstance(row.get("context"), str) else ""
        if not isinstance(q, str) or not q.strip() or not isinstance(a, str) or not a.strip():
            raise Drop("empty question or answer")
        user = q if not extra.strip() else f"{q}\n\n{extra}"
        return [dict(role="user", content=user), dict(role="assistant", content=a)]

    def messages(self, row):
        msgs = clean_messages(row.get("messages") or row.get("conversations"))
        if msgs[-1]["role"] != "assistant":
            raise Drop("does not end with an answer")
        return msgs

    sharegpt = messages

    def commit(self, row):
        old, new, msg = row.get("old_contents"), row.get("new_contents"), row.get("message") or row.get("subject")
        if not all(isinstance(x, str) for x in (old, new, msg)) or not msg.strip() or old == new:
            raise Drop("empty commit")
        if len(old) + len(new) > 12000:
            raise Drop("too long")
        lic = (row.get("license") or "").lower()
        if lic and not any(k in lic for k in ("mit", "apache", "bsd", "isc", "unlicense", "cc0")):
            raise Drop("not a permissive license")
        path = row.get("new_file") or row.get("old_file") or "file"
        return [dict(role="user", content=f"Change this file ({path}): {msg.strip()}\n\n```\n{old}\n```"),
                dict(role="assistant", content=f"```\n{new}\n```")]

    def library(self, row):
        """One entry of the written tier -> one conversation per question/answer pair. Yields lists."""
        if row.get("split", "train") != "train":
            raise Drop("held-out topic")
        entry, topic = row.get("entry"), row.get("topic") or ""
        out = []
        for i, p in enumerate(row.get("qa") or []):
            q, a = p.get("q"), p.get("a")
            if not (isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip() and isinstance(entry, str)):
                continue
            card = f"<|retrieved|>[1] {topic}\n{entry}\n"
            if i % 2 == 0:                                   # always-retrieve: the entry before the question
                msgs = [dict(role="tool", content=card), dict(role="user", content=q),
                        dict(role="assistant", content=a)]
            else:                                            # the tool form: search, read, answer
                msgs = [dict(role="user", content=q),
                        dict(role="assistant", content="", tool_call=dict(name="search", arguments=dict(query=q))),
                        dict(role="tool", name="search", content=card), dict(role="assistant", content=a)]
            out.append((msgs, dict(topic=topic)))
        if not out:
            raise Drop("no question/answer pairs")
        return out

    def qasper(self, row):
        """A paper -> one conversation per answered question: the evidence paragraphs in a tool turn before the
        question, the first annotator's answer (free form, extractive spans, or yes/no)."""
        qas = row.get("qas") or {}
        out = []
        for q, ans in zip(qas.get("question", []), qas.get("answers", [])):
            first = (ans.get("answer") or [None])[0]
            if not first or first.get("unanswerable"):
                continue
            a = (first.get("free_form_answer") or "").strip() or "; ".join(first.get("extractive_spans") or []) or \
                ({True: "Yes.", False: "No."}.get(first.get("yes_no")) or "")
            ev = [e for e in (first.get("evidence") or []) if isinstance(e, str) and e.strip()][:4]
            if not a or not ev:
                continue
            card = "".join(f"<|retrieved|>[{k + 1}] {row.get('title', '')}\n{e}\n" for k, e in enumerate(ev))
            out.append(([dict(role="tool", content=card), dict(role="user", content=q),
                         dict(role="assistant", content=a)], dict(paper=row.get("id"))))
        if not out:
            raise Drop("no answered question with evidence")
        return out

    @staticmethod
    def oasst_threads(rows):
        """OASST message rows -> conversations: from each root prompt, the best-ranked reply at every turn."""
        by_id, kids = {}, {}
        for r in rows:
            by_id[r["message_id"]] = r
            kids.setdefault(r.get("parent_id"), []).append(r["message_id"])
        for root in kids.get(None, []):
            msgs, node = [], by_id[root]
            while node is not None:
                if node.get("deleted") or not (node.get("text") or "").strip():
                    break
                msgs.append(dict(role="user" if node["role"] == "prompter" else "assistant", content=node["text"]))
                children = [by_id[c] for c in kids.get(node["message_id"], []) if not by_id[c].get("deleted")]
                ranked = sorted((c for c in children if c.get("rank") is not None), key=lambda c: c["rank"])
                node = ranked[0] if ranked else (children[0] if children else None)
            while msgs and msgs[-1]["role"] != "assistant":
                msgs.pop()
            if len(msgs) >= 2:
                yield msgs, dict(lang=by_id[root].get("lang"), tree=by_id[root].get("message_tree_id"))

    # ---- the whole conversion --------------------------------------------------------------------------------
    def convert(self, rows, max_rows=None, system=None, max_chars=24000):
        """(chat rows, report). Stops after max_rows kept rows. Drops: the adapter's reasons, excluded subsets,
        conversations over max_chars, exact duplicates."""
        status = self.spec.get("status")
        if status == "excluded":
            raise ValueError(f"{self.name} is excluded: {self.spec.get('note')}")
        adapter = self.spec["adapter"]
        report = dict(read=0, kept=0, dropped={})
        seen, out = set(), []

        def dropped(why):
            report["dropped"][why] = report["dropped"].get(why, 0) + 1

        def items():
            if adapter == "oasst":
                rows_ = list(rows)
                report["read"] = len(rows_)
                yield from ((m, e, None) for m, e in self.oasst_threads(rows_))
                return
            for row in rows:
                report["read"] += 1
                rs = row.get("source") or row.get("dataset") or row.get("source_dataset")
                if rs and any(p.search(str(rs)) for p in self.drop):
                    dropped("excluded subset")
                    continue
                try:
                    got = getattr(self, adapter)(row)
                except Drop as e:
                    dropped(str(e))
                    continue
                if got and isinstance(got[0], tuple):
                    for m, e in got:
                        yield m, e, rs
                else:
                    yield got, {}, rs

        for msgs, extra, rs in items():
            if max_rows is not None and report["kept"] >= max_rows:
                break
            if sum(len(m["content"]) for m in msgs) > max_chars:
                dropped("too long")
                continue
            key = hashlib.sha1(json.dumps(msgs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if key in seen:
                dropped("duplicate")
                continue
            seen.add(key)
            if system:
                msgs = [dict(role="system", content=system)] + [m for m in msgs if m["role"] != "system"]
            out.append(dict(messages=msgs, id=f"{self.name}-{key[:16]}", **self.meta(rs, **extra)))
            report["kept"] += 1
        report.update(name=self.name, **{k: self.spec[k] for k in ("repo", "config", "split", "kind", "license",
                                                                    "status")}, url=HF + self.spec["repo"])
        return out, report


def first_user(msgs):
    return next((m["content"] for m in msgs if m["role"] == "user"), "")


def has_entries(msgs):
    return any(m["role"] == "tool" for m in msgs)


def attach_entries(rows, library, k=3, frac=0.5, wrong_frac=0.25, place="before", seed=0, max_chars=4000):
    """Give a share `frac` of the rows without entries the library's top k for their first user message, in a tool
    turn before it (place "before", as RAG post-training) or after it ("after"). Of those, a share `wrong_frac` gets
    another row's entries instead (marked "entries_kind": "wrong"). Rows are changed in place; returns them."""
    from ..chat_format import format_entries
    rng = random.Random(seed)
    pool = [r for r in rows if not has_entries(r["messages"]) and first_user(r["messages"])]
    chosen = [r for r in pool if rng.random() < frac]
    for r in chosen:
        wrong = rng.random() < wrong_frac and len(pool) > 1
        query = first_user(rng.choice([p for p in pool if p is not r])["messages"]) if wrong else \
            first_user(r["messages"])
        hits = library.search(query[:2000], k)
        if not hits:
            continue
        tool = dict(role="tool", content=format_entries(hits, max_chars))
        msgs = r["messages"]
        u = next(i for i, m in enumerate(msgs) if m["role"] == "user")
        msgs.insert(u if place == "before" else u + 1, tool)
        r["entries"] = [h.get("id") for h in hits]
        r["entries_kind"] = "wrong" if wrong else "searched"
    return rows


def is_heldout(key, frac=0.02, salt="exealm-sft"):
    """A stable split by key (a topic, a paper, a conversation id)."""
    h = int(hashlib.sha1(f"{salt}:{key}".encode()).hexdigest()[:8], 16)
    return h < frac * 0x100000000


def read_jsonl(path):
    with (gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with (gzip.open(path, "wt", encoding="utf-8") if path.endswith(".gz") else open(path, "w", encoding="utf-8")) as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def mix(inputs, out, heldout_frac=0.02, seed=0):
    """inputs: [(path, weight)]; weight 1 keeps every row, 0.5 a random half, 2 every row twice. Writes
    out/train.jsonl.gz, out/heldout.jsonl.gz and out/report.json (counts and licenses by source). The split is by the
    row's topic, paper or id, so everything from one topic falls on one side."""
    rng = random.Random(seed)
    train, held, report = [], [], {}
    for path, w in inputs:
        rows = read_jsonl(path)
        for r in rows:
            key = r.get("topic") or r.get("paper") or r.get("id") or json.dumps(r["messages"])[:200]
            side = held if is_heldout(key, heldout_frac) else train
            copies = int(w) + (1 if rng.random() < w - int(w) else 0)
            if side is held:
                copies = min(copies, 1)
            side.extend([r] * copies)
            s = report.setdefault(r.get("source", "?"), dict(license=r.get("license"), url=r.get("url"), train=0,
                                                              heldout=0))
            s["heldout" if side is held else "train"] += copies
    rng.shuffle(train)
    write_jsonl(os.path.join(out, "train.jsonl.gz"), train)
    write_jsonl(os.path.join(out, "heldout.jsonl.gz"), held)
    share_alike = sorted(k for k, v in report.items() if "sa" in str(v["license"]).lower().split("-"))
    summary = dict(train=len(train), heldout=len(held), sources=report, share_alike_sources=share_alike)
    json.dump(summary, open(os.path.join(out, "report.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return summary


def stream(spec):
    from datasets import load_dataset                    # pip install -e ".[data]"
    if spec["adapter"] == "library":
        files = {"entries": "v2/written/entries.jsonl", "code": "v2/written/code_entries.jsonl"}
        return load_dataset(spec["repo"], data_files=files, split="entries", streaming=True)
    if spec.get("parquet"):              # a loading-script dataset: the Hub's own Parquet conversion of it
        return load_dataset(spec["repo"], revision="refs/convert/parquet", data_dir=spec["config"],
                            split=spec["split"], streaming=True)
    return load_dataset(spec["repo"], spec["config"], split=spec["split"], streaming=True,
                        revision=spec.get("revision") or None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    b = sub.add_parser("build")
    b.add_argument("name", choices=sorted(SOURCES))
    b.add_argument("--max_rows", type=int, default=20000)
    b.add_argument("--out", default="data/sft")
    b.add_argument("--system", default="default", help="'default' (the tools' system prompt), 'none', or text")
    b.add_argument("--library", default=None, help="attach entries from this library (exealm/agent/library.py)")
    b.add_argument("--tokenizer", default=None, help="for a token index library")
    b.add_argument("--topk", type=int, default=3)
    b.add_argument("--retrieve_frac", type=float, default=0.5)
    b.add_argument("--wrong_frac", type=float, default=0.25)
    b.add_argument("--entries", default="before", choices=["before", "after"])
    b.add_argument("--force", action="store_true", help="build a source whose status is 'decide'")
    c = sub.add_parser("conventions")
    c.add_argument("--n", type=int, default=4000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", default="data/sft")
    m = sub.add_parser("mix")
    m.add_argument("inputs", nargs="+", help="path:weight")
    m.add_argument("--heldout_frac", type=float, default=0.02)
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for name, s in SOURCES.items():
            print(f"{name:20s} {s['status']:8s} {s['kind']:8s} {s['repo']} license: {s['license']}  -- {s['note']}")
        return None
    if a.cmd == "conventions":
        from .conventions import rows
        sft, rl = rows(a.n, a.seed)
        write_jsonl(os.path.join(a.out, "conventions.jsonl.gz"), sft)
        write_jsonl(os.path.join(a.out, "conventions_rl.jsonl.gz"), rl)
        print(json.dumps(dict(sft=len(sft), rl=len(rl), out=a.out)))
        return sft
    if a.cmd == "mix":
        inputs = [(p.rsplit(":", 1)[0], float(p.rsplit(":", 1)[1]) if ":" in p else 1.0) for p in a.inputs]
        s = mix(inputs, a.out, a.heldout_frac)
        print(json.dumps(dict(train=s["train"], heldout=s["heldout"], share_alike=s["share_alike_sources"])))
        return s
    spec = SOURCES[a.name]
    if spec["status"] == "decide" and not a.force:
        raise SystemExit(f"{a.name} waits on a decision ({spec['note']}): pass --force to build it anyway")
    from ..agent.tools import system_prompt
    system = None if a.system == "none" else system_prompt([]) if a.system == "default" else a.system
    rows, report = Builder(a.name).convert(stream(spec), a.max_rows, system)
    if a.library:
        from ..agent.library import open_library
        tok = None
        if a.tokenizer:
            from .tokenizer import load
            tok = load(a.tokenizer)
        attach_entries(rows, open_library(a.library, tok), a.topk, a.retrieve_frac, a.wrong_frac, a.entries)
        report["with_entries"] = sum(1 for r in rows if r.get("entries_kind") == "searched")
        report["with_wrong_entries"] = sum(1 for r in rows if r.get("entries_kind") == "wrong")
    path = os.path.join(a.out, f"{a.name}.jsonl.gz")
    write_jsonl(path, rows)
    report["file"] = path
    json.dump(report, open(os.path.join(a.out, f"{a.name}.report.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(report))
    return report


if __name__ == "__main__":
    main()
    # A `datasets` stream left open part-way (--max_rows reached) can keep a background thread alive at exit,
    # and the process then never ends (seen with SciRIFF on the Studio, 2 December). Everything is written by now.
    sys.stdout.flush()
    os._exit(0)
