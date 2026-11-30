"""experiments/baseline/text_rag.py: the cheap text-search baseline. Its answer metrics, its packing of evidence into
two windows, the cross-encoder's merge with E5's order, its scoring (the same bits as evidence_loop.bits_ours, plus
the choice log-probabilities), the multi-hop items and the choice of the baseline arm."""
import os
import sys

import numpy as np
import torch

from exealm import ExeaLM, get_config
from test_streaming import CORE, every_type

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "baseline"))
from text_rag import (baseline_of, ce_orders, coverage, cut_tokens, f1_em, head, hotpot_item, musique_item,  # noqa
                      norm, pack, paired_diff, score_text)


class Enc:
    def __init__(self, ids, offsets):
        self.ids, self.offsets = ids, offsets


class CharTok:
    """One token per character, ids below 255; 255 is <|endoftext|>."""

    def encode(self, text):
        return Enc([ord(c) % 255 for c in text], [(i, i + 1) for i in range(len(text))])


def words(text):
    return len(text.split())


def test_answer_metrics():
    assert norm("The  Answer, is: an apple!") == "answer is apple"
    assert f1_em("the Eiffel Tower", ["Eiffel tower"]) == (1.0, 1.0)
    f, e = f1_em("Paris France", ["Paris"])
    assert abs(f - 2 / 3) < 1e-9 and e == 0.0
    assert f1_em("Lyon", ["Paris", "lyon"]) == (1.0, 1.0)            # the best reference counts
    assert f1_em("", ["Paris"]) == (0.0, 0.0)
    assert f1_em("Yes, they do.", ["Yes."])[0] == 0.5


def test_pack_respects_the_budget_and_puts_the_best_last():
    paras = ["alpha beta gamma delta", "one two three", "x y", "long " * 50]
    kept = pack(paras, [1, 0, 2, 3], words, budget=12, k=5, floor=1)
    assert [i for i, _ in kept] == [1, 0, 2]                        # 4 + 5 + 3 words with the blank lines: 12
    assert sum(words(t) + 1 for _, t in kept) <= 12
    h = head(kept)
    assert h.endswith("one two three\n\n") and h.startswith("x y")  # best paragraph last, next to the question
    kept = pack(paras, [3, 0], words, budget=40, k=5)
    assert kept[0][0] == 3 and words(kept[0][1]) <= 39 and len(kept) == 1   # cut to fit; nothing left for the next
    assert pack(paras, [0], words, budget=10, k=5) == []            # under 32 tokens left: nothing given
    assert pack(paras, [1, 0], words, budget=7, k=5, floor=1) == [(1, "one two three"), (0, "alpha beta")]
    assert pack(paras, [3, 0, 1, 2], words, budget=10_000, k=2) == [(3, paras[3]), (0, paras[0])]


def test_cut_tokens_stops_at_a_space():
    t = "aaa bbb ccc ddd"
    c = cut_tokens(t, 2, words)
    assert c == "aaa bbb" and words(c) <= 2


def test_cross_encoder_order_keeps_e5_tail_and_ties():
    rows = [dict(paras=["p0", "p1", "p2", "p3"]), dict(paras=["q0", "q1", "q2"])]
    e5 = [[3, 2, 1, 0], [0, 1, 2]]
    good = {"p1": 5.0, "p2": 1.0, "p3": 1.0, "q2": 9.0, "q0": 0.0, "q1": 0.0}

    def score(pairs):
        assert all(q in ("question a", "question b") for q, _ in pairs)
        return np.array([good[p] for _, p in pairs])

    got = ce_orders(score, ["question a", "question b"], rows, e5, top=3)
    assert got[0] == [1, 3, 2, 0]           # p1 first; p3 and p2 tie and keep E5's order; p0 was beyond the top 3
    assert got[1] == [2, 0, 1]


def test_coverage_any_and_all():
    c = coverage([4, 1, 7, 2, 9, 3], {1, 3}, ks=(3, 5, 6))
    assert c[3] == (True, False) and c[5] == (True, False) and c[6] == (True, True)


def test_score_text_matches_bits_ours_and_reads_choices():
    from evidence_loop import bits_ours
    torch.manual_seed(0)
    cfg = get_config("tiny", n_layers=3, attn_layers=(1,), attn_gate=True, qk_norm=True, value_residual=True, xsa=True,
                     **CORE)
    model = ExeaLM(cfg, specs=every_type(cfg)).eval()
    tok = CharTok()
    text, cut = "some evidence here\n\nQuestion: is it?\nAnswer:" + " Yes. It is.", 44
    want = bits_ours(model, tok, 255, text, cut, torch.device("cpu"), window=16)
    got, lp = score_text(model, tok, 255, text, cut, torch.device("cpu"), [ord("Y"), ord("N"), ord(" ")], window=16)
    assert abs(got - want) < 1e-5 and lp is not None and len(lp) == 3
    # the first scored token is " " here (one character a token): its log-probability is the third choice's
    first = tok.encode(text).ids[cut]
    assert first == ord(" ")
    bits_first = score_text(model, tok, 255, text[:cut + 1], cut, torch.device("cpu"), window=16)[0]
    assert abs(-lp[2] / np.log(2) - bits_first) < 1e-4


def test_paired_difference_in_points():
    rng = np.random.default_rng(0)
    A, B = np.array([1.0, 1.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0, 0.0])
    d = paired_diff(A, B, np.array(["a", "b", "c", "d"]), rng)
    assert d["points"] == 50.0 and d["ci95"][0] <= 50.0 <= d["ci95"][1]


def test_multi_hop_items():
    h = hotpot_item(dict(id="h1", question="Q?", answer="A", type="bridge", level="hard",
                         context=dict(title=["T1", "T2", "T3"], sentences=[[" s1.", " s2."], ["u1."], ["v1."]]),
                         supporting_facts=dict(title=["T3", "T1", "T1"], sent_id=[0, 0, 1])))
    assert h["paras"][0] == "T1: s1. s2." and h["gold"] == [0, 2] and h["answers"] == ["A"]
    m = musique_item(dict(id="2hop__1_2", question="Q?", answer="A", answer_aliases=["a1"], answerable=True,
                          paragraphs=[dict(idx=0, title="X", paragraph_text="x ", is_supporting=False),
                                      dict(idx=1, title="Y", paragraph_text="y", is_supporting=True)]))
    assert m["paras"] == ["X: x", "Y: y"] and m["gold"] == [1] and m["answers"] == ["A", "a1"] and m["hops"] == "2hop"


def test_the_baseline_is_the_strongest_searched_arm():
    arms = dict(none=dict(acc=1, bpb=2.0), e5_top3=dict(acc=30, bpb=1.0), ce_top5=dict(acc=35, bpb=0.95),
                ce_draft1=dict(acc=34, bpb=0.90), gold=dict(acc=60, bpb=0.5))
    assert baseline_of(arms, code=False) == "ce_top5"
    assert baseline_of(arms, code=True) == "ce_draft1"


def test_run_end_to_end_on_a_tiny_model(tmp_path, monkeypatch):
    """The whole run on three small pools, with stand-ins for E5, the cross-encoder and the tokenizer: every arm is
    answered and scored, the record has the baseline and its time, and the rows file has every question."""
    import json
    import re
    import types
    import zlib

    import text_rag

    class Tok:                     # a space joins the next character: " Yes", " No" and " Maybe" start differently
        def encode(self, text):
            ms = list(re.finditer(r"\s?[^\s]|\s", text))
            ids = [(ord(m.group()[0]) * 31 + ord(m.group()[-1])) % 254 if len(m.group()) == 2 else ord(m.group()) % 254
                   for m in ms]
            return Enc(ids, [m.span() for m in ms])

        def decode(self, ids, skip_special_tokens=True):
            return "".join(chr(97 + i % 26) for i in ids if i != 255)

        def token_to_id(self, t):
            return 255

        def no_truncation(self):
            pass

        def no_padding(self):
            pass

    def vec(t, n=8):
        g = torch.Generator().manual_seed(zlib.crc32(t.encode()))
        return torch.nn.functional.normalize(torch.randn(n, generator=g), dim=0)

    class Dense:
        def __init__(self, name, dev):
            pass

        def embed(self, texts, query=False, bs=64):
            return torch.stack([vec(("q:" if query else "p:") + t) for t in texts])

    torch.manual_seed(0)
    cfg = get_config("tiny", n_layers=3, attn_layers=(1,), attn_gate=True, qk_norm=True, value_residual=True, xsa=True,
                     **CORE)
    model = ExeaLM(cfg, specs=every_type(cfg)).eval()
    monkeypatch.setitem(sys.modules, "dense", types.SimpleNamespace(Dense=Dense))
    monkeypatch.setattr(text_rag, "Reranker", lambda name, dev: lambda pairs: np.array(
        [zlib.crc32((q + p).encode()) % 1000 / 1000 for q, p in pairs]))
    monkeypatch.setattr(text_rag, "load_ckpt", lambda spec, dev: (model, "tiny"))
    import exealm.data.tokenizer as T
    monkeypatch.setattr(T, "load", lambda path: Tok())

    paras = [f"Paragraph {i} about topic {i % 3} with some words in it to fill space." for i in range(12)]
    paper = tmp_path / "paper.jsonl"
    with open(paper, "w") as f:
        for q in range(3):
            f.write(json.dumps(dict(id=f"P1/{q}", prefix=f"Paper: T\nQuestion: what is {q}?\nAnswer:", target=" Two.",
                                    pasted=paras[q], source="T\n" + "\n".join(paras))) + "\n")
    hot = tmp_path / "hot.jsonl"
    with open(hot, "w") as f:
        for q in range(3):
            f.write(json.dumps(dict(set="hotpotqa", id=f"h{q}", question=f"who {q}?", answers=["Ann", "Anne"],
                                    paras=paras[:10], gold=[q, q + 4])) + "\n")
    lib = tmp_path / "lib.jsonl"
    with open(lib, "w") as f:
        for k, (s, tgt) in enumerate((("pubmedqa", " Maybe. Because."), ("pubmedqa", " No. Not so."),
                                      ("bigcodebench", "    return 1\n"), ("ds1000", "x = 1\n"))):
            for q in range(2):
                f.write(json.dumps(dict(item=dict(id=f"{q + 10 * (k == 1)}", set=s, prefix="Question: is it?\nAnswer:" if s ==
                                                  "pubmedqa" else "def f():\n", target=tgt,
                                                  pasted="abstract" if s == "pubmedqa" else None),
                                        paras=paras[q:q + 8])) + "\n")
    out, rows_out = tmp_path / "out.json", tmp_path / "rows.jsonl"
    text_rag.main(["run", "--pools", f"paper={paper}", f"hotpotqa={hot}", f"library={lib}", "--ckpts", "x",
                   "--device", "cpu", "--window", "64", "--answer_room", "8", "--answer_tokens", "4", "--batch", "2",
                   "--top", "6", "--out", str(out), "--rows_out", str(rows_out)])
    res = json.load(open(out))["ckpts"]["tiny"]
    assert set(res) == {"qasper_paper", "hotpotqa", "pubmedqa", "bigcodebench", "ds1000"}
    for s, r in res.items():
        assert set(text_rag.SEARCHED) <= set(r["arms"]) and "none" in r["arms"]
        assert r["baseline"]["arm"] in text_rag.SEARCHED and r["baseline"]["seconds"] >= 0
        assert ("acc" in r["arms"]["none"]) == (s not in text_rag.CODE)
    assert "gold" in res["hotpotqa"]["arms"] and "given_all" in res["hotpotqa"]["arms"]["ce_top5"]
    assert res["hotpotqa"]["coverage"]["ce"]["10"]["all"] == 1.0          # all 10 paragraphs are in the top 10
    assert "gold" in res["pubmedqa"]["arms"] and "gold" not in res["ds1000"]["arms"]
    assert res["qasper_paper"]["arms"]["ce_draft2"]["seconds"] >= res["qasper_paper"]["arms"]["ce_top5"]["seconds"]
    rows = [json.loads(line) for line in open(rows_out)]
    assert len(rows) == 3 + 3 + 4 + 2 + 2 and all("tiny" in r["runs"] for r in rows)
    assert {r["set"] for r in rows if r["id"] == "0"} == {"pubmedqa", "bigcodebench", "ds1000"}   # ids kept apart

    # a second run of two arms only, the rest reused from the first run's rows: the same numbers for the reused arms
    out2 = tmp_path / "out2.json"
    text_rag.main(["run", "--pools", f"paper={paper}", f"hotpotqa={hot}", f"library={lib}", "--ckpts", "x",
                   "--device", "cpu", "--window", "64", "--answer_room", "8", "--answer_tokens", "4", "--batch", "2",
                   "--top", "6", "--arms", "ce_top2,ce_top3", "--reuse", str(rows_out), "--reuse_json", str(out),
                   "--out", str(out2)])
    res2 = json.load(open(out2))
    assert res2["arms_run"] == ["ce_top2", "ce_top3"]
    for s, r in res2["ckpts"]["tiny"].items():
        for x in ("none", "e5_top3", "ce_top5", "ce_draft2"):
            assert abs(r["arms"][x]["bpb"] - res[s]["arms"][x]["bpb"]) < 2e-4, (s, x)
            assert r["arms"][x]["seconds"] == res[s]["arms"][x]["seconds"]
        assert "ce_top2" in r["arms"] and "ce_top3" in r["arms"]
        assert r["coverage"] == res[s]["coverage"] or s not in ("qasper_paper", "hotpotqa")
