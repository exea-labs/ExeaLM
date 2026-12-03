"""The demo's library: the written tier of exea-labs/exealm-library on Hugging Face (v2/written: 144,042 research
entries and 48,931 code entries, written by DeepSeek-V4-Flash; v1: 18,545 entries by Qwen3-30B-A3B-Instruct-2507)
as one .jsonl.gz of {"title", "text", "kind", "origin", "lang"} that deploy/app.py --library opens.

    python deploy/build_library.py --out /data/exealm_library.jsonl.gz

Run it on the server: it downloads the written tier (a few hundred MB) into the Hugging Face cache. The held-out side
is kept: a demo is not an evaluation. Each entry's text is cut to --chars characters (2,500: the model reads about 3
entries in 4,000 characters in all). --max_entries makes a smaller library that loads faster; app.py keeps the whole
library and its word index in memory (a few GB for the full 200,000 entries, built in a few minutes at start).
The entries' license: DeepSeek-V4-Flash and Qwen3 outputs (MIT and Apache-2.0 models); see the dataset card.
"""
import argparse
import gzip
import json
import os

REPO = "exea-labs/exealm-library"
FILES = [("v2/written/entries.jsonl", "research"), ("v2/written/code_entries.jsonl", "code"),
         ("v1/entries.jsonl", "research"), ("v1/code_entries.jsonl", "code")]


def rows(path, kind):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            text = r.get("entry") or r.get("text") or ""
            title = r.get("topic") or r.get("title") or ""
            if text and title:
                yield dict(title=title, text=text, kind=kind, origin=r.get("origin"), lang=r.get("lang"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--chars", type=int, default=2500)
    ap.add_argument("--max_entries", type=int, default=0)
    ap.add_argument("--local", default=None, help="a folder holding the files above instead of downloading them")
    a = ap.parse_args(argv)
    paths = []
    for name, kind in FILES:
        if a.local:
            p = os.path.join(a.local, name)
            if not os.path.exists(p):
                print(f"{name}: not in {a.local}, skipped")
                continue
        else:
            from huggingface_hub import hf_hub_download
            try:
                p = hf_hub_download(REPO, name, repo_type="dataset")
            except Exception as e:                           # a file the repo does not have
                print(f"{name}: {type(e).__name__}, skipped")
                continue
        paths.append((p, kind))
    seen, n = set(), 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with gzip.open(a.out, "wt", encoding="utf-8") as f:
        for p, kind in paths:
            for r in rows(p, kind):
                key = r["title"].strip().lower()
                if key in seen:
                    continue
                seen.add(key)
                r["text"] = r["text"][:a.chars]
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
                if a.max_entries and n >= a.max_entries:
                    break
            if a.max_entries and n >= a.max_entries:
                break
    print(f"wrote {n:,} entries to {a.out} ({os.path.getsize(a.out) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
