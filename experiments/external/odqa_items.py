"""Open-domain question sets for the library: questions alone, no paragraphs given, so that whatever the model reads
comes from its own search of the library (experiments/external/general_search.py cands --items).

    nq          Natural Questions, open (Lee et al., 2019): its validation split, the standard test set, 3,610 questions
                people asked Google, short answers with every accepted variant (CC-BY-SA-3.0)
    triviaqa    TriviaQA, rc.nocontext validation (Joshi et al., 2017): trivia questions, the answer and its aliases
                (Apache-2.0)
    popqa       PopQA (Mallen et al., 2023): questions about entities across Wikipedia's popularity range, most of them
                rare, where models that answer from memory fail (MIT)
    hotpot_open HotpotQA validation questions (the same 1,000 as section 39), asked without their paragraphs
    musique_open MuSiQue validation questions (the same 1,000), asked without their paragraphs

Each set is sampled to --n questions with seed 0. Every item: set, id, prefix ("Question: ...\\nAnswer:"), target
(the first answer), refs (every accepted answer; F1 and exact match take the best), query (the question). A second
file holds three worked examples a set from its training split (PopQA has none: three of its questions outside the
sample), for scoring a base model with examples (big_closed_book.py).

    python experiments/external/odqa_items.py --hotpot $E/hotpotqa_dev_items.jsonl \\
        --musique $E/musique_dev_items.jsonl --hotpot_train $G/hotpotqa_train_items.jsonl \\
        --musique_train $G/musique_train_items.jsonl --out $E/odqa/items.jsonl \\
        --shots_out $E/odqa/shots.jsonl                  # login node, the exealm environment: downloads from the Hub
"""
import argparse
import json
import os
import random


def hf_rows(repo, path_part, split):
    """Rows of a dataset's Parquet conversion (refs/convert/parquet), files whose path holds <path_part>/<split>/."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    rev = "refs/convert/parquet"
    files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=rev)
             if f"{path_part}/{split}/" in f and f.endswith(".parquet")]
    if not files:
        raise SystemExit(f"no {path_part}/{split} parquet in {repo}")
    rows = []
    for f in sorted(files):
        rows += pq.read_table(hf_hub_download(repo, f, repo_type="dataset", revision=rev)).to_pylist()
    return rows


def item(set_, id_, question, answers):
    answers = [a.strip() for a in answers if isinstance(a, str) and a.strip()]
    q = " ".join(question.split())
    if not q.endswith("?"):
        q += "?"
    return dict(set=set_, id=str(id_), prefix=f"Question: {q}\nAnswer:", target=" " + answers[0], refs=answers,
                query=q, pasted=None)


def nq(split):
    rows = hf_rows("google-research-datasets/nq_open", "nq_open", split)
    return [item("nq", i, r["question"], list(r["answer"])) for i, r in enumerate(rows)]


def triviaqa(split):
    out = []
    for r in hf_rows("mandarjoshi/trivia_qa", "rc.nocontext", split):
        a = r["answer"]
        out.append(item("triviaqa", r["question_id"], r["question"], [a["value"]] + list(a.get("aliases") or [])))
    return out


def popqa():
    out = []
    for r in hf_rows("akariasai/PopQA", "default", "test"):
        ans = r["possible_answers"]
        ans = json.loads(ans) if isinstance(ans, str) else list(ans)
        it = item("popqa", r["id"], r["question"], ans)
        it["pop"] = r.get("s_pop")
        out.append(it)
    return out


def local(path, set_):
    out = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        out.append(item(set_, r["id"], r["question"], list(r["answers"])))
    return out


def sample(rows, n, seed=0):
    if not n or n >= len(rows):
        return rows
    keep = sorted(random.Random(seed).sample(range(len(rows)), n))
    return [rows[i] for i in keep]


def shots(rows, k=3, seed=0, max_words=5):
    short = [r for r in rows if len(r["target"].split()) <= max_words]
    return random.Random(seed).sample(short, min(k, len(short)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--hotpot", required=True)
    ap.add_argument("--musique", required=True)
    ap.add_argument("--hotpot_train", required=True)
    ap.add_argument("--musique_train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shots_out", required=True)
    a = ap.parse_args(argv)
    items, ex = [], []
    for name, test, train in (("nq", lambda: nq("validation"), lambda: nq("train")),
                              ("triviaqa", lambda: triviaqa("validation"), lambda: triviaqa("train")),
                              ("hotpot_open", lambda: local(a.hotpot, "hotpot_open"),
                               lambda: local(a.hotpot_train, "hotpot_open")),
                              ("musique_open", lambda: local(a.musique, "musique_open"),
                               lambda: local(a.musique_train, "musique_open"))):
        got = sample(test(), a.n)
        items += got
        ex += shots(train())
        print(f"{name}: {len(got)} questions", flush=True)
    pop = popqa()
    got = sample(pop, a.n)
    chosen = {r["id"] for r in got}
    items += got
    ex += shots([r for r in pop if r["id"] not in chosen])
    print(f"popqa: {len(got)} questions", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for path, rows in ((a.out, items), (a.shots_out, ex)):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} questions to {a.out} and {len(ex)} worked examples to {a.shots_out}")


if __name__ == "__main__":
    main()
