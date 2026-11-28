"""The second step of qasper_lib2.py with another search: among the passages of the document found by its title, give
the one a released embedding model (E5-large-v2 by default, qasper_select.py's Dense) ranks first for the question.

Reads qasper_lib2.py --candidates. Writes items in indep_build.py's format (set "qasper_lib2e5", the passage in
"bm25", at most the same 700 tokens), for indep_build.py --texts and score_hf.py --texts. Prints, and writes to
--summary, how often the given passage is from the paper for this search and for the keyword search on the same
documents. The title lookup is the keyword search's in both.

    python experiments/external/qasper_lib2_rank.py --candidates /expanse/.../external/qasper_lib2_cands.jsonl \\
        --out /expanse/.../external/indep_qasper_lib2e5.jsonl --summary results/expanse/qasper_lib2e5_search.json
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qasper_select import Dense  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--model", default="intfloat/e5-large-v2")
    ap.add_argument("--set", default="qasper_lib2e5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", default=None)
    a = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    dense = Dense(a.model, dev)
    n = from_new = from_bm25 = same = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for line in open(a.candidates, encoding="utf-8"):
            c = json.loads(line)
            it = c["item"]
            q = it["prefix"].split("\n")[1][len("Question: "):]
            i = int(dense.rank(q, c["texts"])[0])
            j = c["run"].index(c["bm25_pick"])
            ok = bool(c["from_paper"][i])
            n += 1
            from_new += ok
            from_bm25 += bool(c["from_paper"][j])
            same += i == j
            it.update(set=a.set, type=a.set, bm25=c["given"][i] + "\n\n", kind="item", sep="",
                      target_bytes=len(it["target"].encode("utf-8")), bits={},
                      meta=dict(title_pick=c["title_pick"], passages_in_document=len(c["run"]), pick=c["run"][i],
                                source_found=ok, ranker=a.model))
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    out = dict(items=n, ranker=a.model, from_paper={a.model: round(from_new / n, 4), "bm25": round(from_bm25 / n, 4)},
               same_pick=round(same / n, 4))
    print(json.dumps(out))
    if a.summary:
        json.dump(out, open(a.summary, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
