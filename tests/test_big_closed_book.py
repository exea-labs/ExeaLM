"""experiments/baseline/big_closed_book.py: the larger model gets exactly the evidence text our 3B got (same paragraphs,
cut and order) or none, and the summary pairs its F1 with the 3B's on the same questions."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "baseline"))
import big_closed_book as B  # noqa: E402
from text_rag import head, pack  # noqa: E402


def test_the_evidence_is_the_3bs_and_the_summary_pairs_questions():
    ntok = lambda t: len(t.split())                                               # noqa: E731
    paras = [f"para {i} " + "word " * 30 for i in range(5)]
    rows = [dict(set="hotpotqa", id=f"q{i}", group=f"q{i}", prefix=f"Question: q{i}?\nAnswer:", paras=paras,
                 refs=["Ann"]) for i in range(4)]
    ours = {("hotpotqa", f"q{i}"): dict(given=dict(ce_top2=[3, 1], none=[]), score=dict(
        ce_top2=dict(f1=1.0 if i < 3 else 0.0, em=1.0 if i < 3 else 0.0), none=dict(f1=0.0, em=0.0)))
        for i in range(4)}
    B.build(rows, ours, "ce_top2", ntok, window=40, answer_room=8)
    budget = 2 * 40 - 1 - ntok(rows[0]["prefix"]) - 8
    assert rows[0]["prompt_same"] == head(pack(paras, [3, 1], ntok, budget, k=2)) + rows[0]["prefix"]
    assert rows[0]["prompt_none"] == rows[0]["prefix"] and rows[0]["given"] == [3, 1]
    assert rows[0]["prompt_same"].index("para 1") < rows[0]["prompt_same"].index("para 3")    # the best last
    for i, r in enumerate(rows):
        r["score_none"] = dict(f1=0.5 if i == 0 else 0.0, em=0.0)
        r["score_none0"] = dict(f1=0.0, em=0.0)
        r["score_same"] = dict(f1=1.0, em=1.0)
    s = B.summarize(rows, ours, "ce_top2", np.random.default_rng(0))["hotpotqa"]
    assert s["n"] == 4 and s["f1"] == dict(big_none0=0.0, big_none=12.5, big_same=100.0, ours=75.0, ours_none=0.0)
    assert s["ours_minus_big_none"]["points"] == 62.5 and s["big_same_minus_ours"]["points"] == 25.0


def test_worked_examples_and_the_first_nonempty_line():
    rows = [dict(prefix=f"Question: q{i}?\nAnswer:", target=t) for i, t in
            enumerate([" Paris", " a very long answer that goes on and on for many words", " 1912", " Ann Lee"])]
    ex = B.examples(rows, k=3)
    assert ex.count("Question:") == 3 and "very long" not in ex and ex.endswith("\n\n")
    assert B.first_line("\n\n  Paris\nmore") == "Paris" and B.first_line("\n \n") == ""
    r = dict(set="hotpotqa", id="q", prefix="Question: x?\nAnswer:", paras=["p0 a", "p1 b"])
    B.build([r], {("hotpotqa", "q"): dict(given=dict(ce_top2=[1]))}, "ce_top2", lambda t: len(t.split()), 40, 8,
            dict(hotpotqa=ex))
    assert r["prompt_none0"] == r["prefix"] and r["prompt_none"] == ex + r["prefix"]
    assert r["prompt_same"] == ex + "p1 b\n\n" + r["prefix"]

