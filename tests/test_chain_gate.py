"""experiments/gate/chain_gate.py: batched two-window bits that equal text_rag.py's scorer, the selector's beam
(width 1 is the greedy chain), candidate sets with exploration and the empty set, the document halves, labels in the
reader's own evidence format, and cands, training and orders end to end with stand-in models."""
import json
import os
import sys
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "gate"))
import chain as C  # noqa: E402
import chain_gate as CG  # noqa: E402
from test_chain import FILM, TinyCE, TinyTok, bridge_items, fake_rank, overlap, words  # noqa: E402
from test_gate import tiny  # noqa: E402
from test_text_rag import CharTok  # noqa: E402

Q = "Where was the director of Film Xenon born?"


class Tok(CharTok):
    def token_to_id(self, t):
        return 255

    def no_truncation(self):
        pass

    def no_padding(self):
        pass


def test_stream_bits_equal_the_windowed_scorer():
    from text_rag import score_text
    model, tok = tiny(), Tok()
    cases = [("", "Q: a?\nA:", " yes."), ("evidence " * 8 + "\n\n", "Q: b?\nA:", " no"),
             ("longer evidence here, " * 7 + "\n\n", "Q: c?\nA:", " forty two, the answer")]
    jobs = [CG.stream_job(tok, 255, h, p, t) for h, p, t in cases]
    assert max(len(j[0]) for j in jobs) > 128                                      # three windows of 64
    got = CG.batch_bits_stream(model, jobs, 255, torch.device("cpu"), window=64, bs=3)
    for (h, p, t), g in zip(cases, got):
        want = score_text(model, tok, 255, h + p + t, len(h) + len(p), torch.device("cpu"), window=64)[0]
        assert abs(g - want) < 1e-3, (g, want)


def test_beam_of_one_is_the_greedy_chain_and_wider_beams_are_distinct_sets():
    greedy, _ = C.decode_chains(overlap, [Q], [FILM])
    one, first = CG.beam_chains(overlap, [Q], [FILM], beam=1)
    assert [ch for ch, _ in one[0]] == greedy == [[0, 1]]
    assert first[0][0] == 2.0 and first[0][None] == 1.5
    three, _ = CG.beam_chains(overlap, [Q], [FILM], beam=3)
    sets = [frozenset(ch) for ch, _ in three[0]]
    lps = [lp for _, lp in three[0]]
    assert 1 <= len(sets) <= 3 and len(set(sets)) == len(sets)
    assert lps == sorted(lps, reverse=True) and all(lp <= 0 for lp in lps)
    assert frozenset([0, 1]) in sets


def test_candidate_sets_explore_outside_the_beam_and_end_with_nothing():
    got = CG.candidate_sets(overlap, [Q], [FILM], beam=1, explore=2)[0]
    assert [s["chain"] for s in got] == [[0, 1], [3, 0, 1], [2, 0, 1], []]       # starts outside {0, 1}
    assert [s["kind"] for s in got] == ["greedy", "explore", "explore", "none"]  # the beam of 1 is the greedy chain
    assert got[0]["logp"] is None and got[1]["logp"] is None
    wide = CG.candidate_sets(overlap, [Q], [FILM], beam=3, explore=2)[0]
    assert [x["chain"] for x in wide] == [[0, 1], [], [0], [3, 0, 1], [2, 0, 1]]
    assert [x["kind"] for x in wide] == ["greedy", "none", "beam", "explore", "explore"]
    assert abs(wide[1]["logp"] - (1.5 - np.log(np.exp([2, 0, 0, 1, 1.5]).sum()))) < 1e-3   # the beam ranks abstaining
    assert wide[2]["logp"] < wide[1]["logp"] < 0                                 # above the greedy chain
    quark = CG.candidate_sets(overlap, ["What is a quark?"], [FILM], beam=1, explore=2)[0]
    assert [s["chain"] for s in quark] == [[], [0, 1]]           # the beam abstains; [1, 0] is the same set as [0, 1]
    assert quark[0]["kind"] == "none" and CG.empty_index(dict(sets=quark)) == 0
    assert CG.set_text(FILM, [1, 0], cut=12) == "Ann Lee: a\n\nFilm Xenon:"


def test_document_halves_split_the_questions(tmp_path):
    hot = tmp_path / "hot.jsonl"
    bridge_items(hot, 40, 0)
    a = types.SimpleNamespace(pools=[f"hotpotqa={hot}"], per_set=0, limit=0, docs="all")
    every = {r["id"] for r in C.read_pools(a)}
    even = {r["id"] for r in C.read_pools(types.SimpleNamespace(**dict(vars(a), docs="even")))}
    odd = {r["id"] for r in C.read_pools(types.SimpleNamespace(**dict(vars(a), docs="odd")))}
    assert even and odd and not even & odd and even | odd == every
    few = C.read_pools(types.SimpleNamespace(**dict(vars(a), docs="odd", limit=3)))
    odd_rows = C.read_pools(types.SimpleNamespace(**dict(vars(a), docs="odd")))
    assert [r["id"] for r in few] == [r["id"] for r in odd_rows][:3]              # the limit counts within the half


def cand_rows():
    texts = ["Ann Lee: born in Oslo.", "Film Xenon: directed by Ann Lee.", "Bergen: a city."]
    return [dict(set="hotpotqa", id=f"h{q}", group=f"h{q}", query=f"Where was the director of Film Xenon born {q}?",
                 prefix=f"Question: where {q}?\nAnswer:", target=" Oslo", bytes=5, cands=[4, 7, 9], texts=texts,
                 gold=[4, 7], order_ce=[4, 7, 9, 1, 2],
                 sets=[dict(chain=[1, 0], kind="beam", logp=-0.5), dict(chain=[2], kind="explore", logp=None),
                       dict(chain=[], kind="none", logp=None)], secs=0.25) for q in range(3)]


def test_labels_read_each_set_as_the_reader_is_scored(tmp_path, monkeypatch):
    import evidence_loop
    import exealm.data.tokenizer as T
    from text_rag import head, pack, score_text
    model = tiny()
    monkeypatch.setattr(evidence_loop, "load_ckpt", lambda spec, dev: (model, "tiny"))
    monkeypatch.setattr(T, "load", lambda path: Tok())
    cands = tmp_path / "cands.jsonl"
    cands.write_text("".join(json.dumps(r) + "\n" for r in cand_rows()))
    out = tmp_path / "labels.jsonl"
    CG.main(["label", "--cands", str(cands), "--ckpt", "x", "--window", "64", "--answer_room", "8", "--batch", "4",
             "--device", "cpu", "--out", str(out)])
    rows = [json.loads(x) for x in open(out)]
    assert len(rows) == 3 and all(len(r["bits"]) == 3 and r["reader"] == "tiny" for r in rows)
    tok = Tok()
    ntok = lambda t: len(tok.encode(t).ids)                                         # noqa: E731
    for r in rows:
        budget = 2 * 64 - 1 - ntok(r["prefix"]) - 8
        for st, b in zip(r["sets"], r["bits"]):
            h = head(pack(r["texts"], st["chain"], ntok, budget, k=len(st["chain"]))) if st["chain"] else ""
            want = score_text(model, tok, 255, h + r["prefix"] + r["target"], len(h) + len(r["prefix"]),
                              torch.device("cpu"), window=64)[0]
            assert abs(b - want) < 2e-3
        assert len(set(r["bits"])) == 3                                          # the evidence changes the bits


def test_train_then_order_by_gate_selector_and_labels(tmp_path, monkeypatch):
    rows = []
    for q in range(60):
        r = cand_rows()[0]
        key = f"key{q}"
        r.update(id=f"h{q}", group=f"h{q}", query=f"Which paragraph mentions {key}?",
                 texts=[f"{key} is here.", "nothing relevant.", "other words."])
        r["sets"] = [dict(chain=[1], kind="greedy", logp=None), dict(chain=[0], kind="explore", logp=None),
                     dict(chain=[], kind="none", logp=None)]
        r["bits"] = [9.0, 2.0, 8.0]                                                 # the set holding the key is best
        rows.append(r)
    labels = tmp_path / "labels.jsonl"
    labels.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(C, "load_cross_encoder", lambda init, dev: (TinyTok(), TinyCE()))
    out, log = tmp_path / "gate", tmp_path / "log.json"
    CG.main(["train", "--labels", str(labels), "--init", "x", "--lr", "0.05", "--epochs", "4", "--questions", "8",
             "--val", "0.2", "--every", "5", "--out", str(out), "--log", str(log)])
    got = json.load(open(log))
    assert (out / "model.pt").exists() and got["held_out"] == 12 and got["questions"] == 48
    assert got["before"]["selector"]["best"] == 0.0 and got["before"]["nothing"]["regret_bpb"] == round(6 * 12 / 60, 4)
    assert got["after"]["gate"]["best"] >= got["before"]["gate"]["best"] and got["after"]["gate"]["best"] > 0.5

    def stand_in(path, dev):
        return lambda pairs: np.array([float(len(words(q) & words(t))) - (0.5 if not t else 0.0) for q, t in pairs])

    monkeypatch.setattr(CG, "Reranker", stand_in)
    for pick, want in (("gate", [0]), ("selector", [1]), ("labels", [0])):
        o = tmp_path / f"orders_{pick}.jsonl"
        CG.main(["order", "--rows", str(labels), "--pick", pick, "--gate", str(out), "--device", "cpu",
                 "--out", str(o)])
        lines = [json.loads(x) for x in open(o)]
        assert len(lines) == 60
        for line in lines:
            ch = [[4, 7, 9][j] for j in want]
            assert line["order"][:len(ch)] == ch and line["k"] == 1 and not line["abstain"]
            assert sorted(line["order"]) == [1, 2, 4, 7, 9]                       # the rest in the re-ranker's order
            assert line["secs"] >= 0.25 if pick == "gate" else line["secs"] == 0.25


def test_cands_end_to_end(tmp_path, monkeypatch):
    hot = tmp_path / "hot.jsonl"
    bridge_items(hot, 6, 2)
    monkeypatch.setattr(C, "rank", fake_rank)
    monkeypatch.setattr(CG, "Reranker", lambda path, dev: lambda pairs: np.array(
        [0.5 if not t else float(len(words(q) & words(t))) for q, t in pairs]))
    out = tmp_path / "cands.jsonl"
    CG.main(["cands", "--pools", f"hotpotqa={hot}", "--k", "6", "--chain", "x", "--device", "cpu", "--out", str(out)])
    rows = [json.loads(x) for x in open(out)]
    items = [json.loads(x) for x in open(hot)]
    assert len(rows) == 6
    for r, it in zip(rows, items):
        assert r["sets"][0]["kind"] == "greedy" and sum(not x["chain"] for x in r["sets"]) == 1 and r["secs"] >= 0
        assert {r["cands"][j] for j in r["sets"][0]["chain"]} == set(it["gold"])   # the selector finds both hops
        assert len({frozenset(s["chain"]) for s in r["sets"]}) == len(r["sets"]) <= 6
        assert any(s["kind"] == "explore" for s in r["sets"])
        assert r["texts"] == [it["paras"][c] for c in r["cands"]] and r["target"] == " " + it["answers"][0]
