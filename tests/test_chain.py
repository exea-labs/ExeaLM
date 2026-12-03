"""experiments/gate/chain.py: the query with the picks so far, the training groups (supporting paragraphs swapped in,
right picks in any order, the stop, a wrong pick kept in, foreign shortlists), the loss, greedy chains that find a
bridge a question-only scorer cannot, the metrics, training and orders end to end with stand-in models, and
text_rag.py giving each question as many paragraphs as its order line says."""
import json
import os
import random
import sys
import types
import zlib

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "gate"))
import chain as C  # noqa: E402


def words(t):
    return {w.strip(".,:?").lower() for w in t.split()} - {"", "the", "of", "was", "in", "by", "where", "who", "a"}


def overlap(pairs):
    """A stand-in scorer: shared words between query and paragraph; the empty paragraph scores 1.5."""
    return np.array([1.5 if not t else float(len(words(q) & words(t))) for q, t in pairs])


FILM = ["Film Xenon: a 1999 drama directed by Ann Lee.", "Ann Lee: a painter from Oslo, Norway.",
        "Bergen: a city on the west coast.", "Film Yarrow: a comedy."]


def test_hop_query_reads_the_picks_cut_at_a_space():
    assert C.hop_query("Who?", []) == "Who?"
    q = C.hop_query("Who?", ["alpha beta gamma delta", "x" * 10], cut=12)
    assert q == "Who?\n\nalpha beta\n\nxxxxxxxxxx"


def test_supporting_paragraphs_are_swapped_in_for_the_lowest_ranked():
    assert C.with_gold([5, 1, 7, 2], {1, 9}) == [5, 1, 7, 9]
    assert C.with_gold([5, 1, 7, 2], {7, 2, 8}) == [5, 8, 7, 2]     # the last non-supporting goes, not a supporting one
    assert C.with_gold([3, 4], set()) == [3, 4]


def test_groups_have_every_hop_the_stop_and_a_wrong_pick():
    row = dict(set="hotpotqa", id="q", group="q", query="Where was the director of Film Xenon born?", paras=FILM,
               cands=[0, 2, 3], gold=[0, 1])
    g = C.chain_groups([row], random.Random(0), noise=0.0)
    assert [x["hop"] for x in g] == [0, 1, 2]
    assert g[0]["query"] == row["query"] and g[0]["texts"][-1] == C.STOP
    assert {g[0]["texts"][i] for i in g[0]["targets"]} == {FILM[0], FILM[1]}     # either hop may come first
    assert len(g[1]["targets"]) == 1
    picked_first = FILM[0] if FILM[0] in g[1]["query"] else FILM[1]
    assert {g[1]["texts"][i] for i in g[1]["targets"]} == {FILM[0], FILM[1]} - {picked_first}
    assert g[2]["targets"] == [len(g[2]["texts"]) - 1]                           # all picked: stop
    assert FILM[1] in g[0]["texts"] and FILM[3] not in g[0]["texts"]            # swapped in for the lowest-ranked
    noisy = C.chain_groups([row], random.Random(0), noise=1.0)
    assert all(FILM[2] in x["query"] for x in noisy[1:])                       # the best-ranked wrong one kept in
    assert noisy[2]["targets"] == [len(noisy[2]["texts"]) - 1] and FILM[2] not in noisy[2]["texts"]
    assert C.chain_groups([dict(row, gold=[])], random.Random(0)) == []
    deep = C.chain_groups([dict(row, cands=[0, 1, 2, 3], gold=[0, 1, 2, 3])], random.Random(0), noise=0.0,
                          max_hops=4)
    assert [x["hop"] for x in deep] == [0, 1, 2, 3] and all(x["targets"][-1] < len(x["texts"]) - 1 for x in deep)


def test_foreign_shortlists_only_stop_and_never_share_a_document():
    rows = [dict(set="qasper_paper", id=f"p{d}/{q}", group=f"p{d}", query=f"question {d} {q}",
                 paras=[f"paper {d} para {i}" for i in range(6)], cands=list(range(6))) for d in range(3)
            for q in range(2)]
    g = C.foreign_groups(rows, random.Random(0), share=1.0)
    assert len(g) == 6
    for x in g:
        d = x["query"].split()[1]
        assert x["foreign"] and x["targets"] == [5] and x["texts"][-1] == C.STOP and len(x["texts"]) == 6
        assert not any(t.startswith(f"paper {d} ") for t in x["texts"][:-1])
    assert C.foreign_groups(rows[:2], random.Random(0), share=1.0) == []        # one paper: nothing foreign to give


def test_loss_rewards_any_right_pick():
    s = torch.tensor([0.0, 0.0, 5.0, 0.0], requires_grad=True)
    loss = C.chain_loss(s, [0, 1])
    loss.backward()
    assert float(loss) > 0 and s.grad[2] > 0 and s.grad[0] < 0 and s.grad[1] < 0
    assert float(C.chain_loss(torch.tensor([9.0, -9.0, -9.0]), [0, 1])) < 1e-3
    assert abs(float(C.chain_loss(torch.tensor([9.0, 9.0, -20.0]), [0, 1]))) < 1e-6   # split between two right picks


def test_chains_find_the_bridge_and_stop():
    q = "Where was the director of Film Xenon born?"
    chains, first = C.decode_chains(overlap, [q], [FILM])
    assert chains == [[0, 1]]                    # Ann Lee shares no word with the question; she is found through hop 1
    assert first[0][1] < first[0][None] < first[0][0]
    assert C.chain_order(chains[0], first[0], 4) == [0, 1, 3, 2]      # the rest by the first hop's scores
    chains, _ = C.decode_chains(overlap, ["What is a quark?"], [FILM])
    assert chains == [[]]                        # nothing scores above the stop: abstain
    chains, _ = C.decode_chains(overlap, [q], [FILM], max_hops=1)
    assert chains == [[0]]
    chains, _ = C.decode_chains(overlap, [q, "nothing here"], [FILM, []])
    assert chains == [[0, 1], []]


def test_metrics_count_only_complete_candidate_lists():
    rows = [dict(set="hotpotqa", gold=[4, 7], cands=[7, 1, 4]), dict(set="hotpotqa", gold=[4, 7], cands=[4, 7, 1]),
            dict(set="hotpotqa", gold=[4, 9], cands=[4, 7, 1]), dict(set="musique", gold=[1], cands=[1, 2])]
    m = C.chain_metrics(rows, [[0, 2], [0], [0, 1], [0, 1]])
    assert m["hotpotqa"] == dict(n=2, exact=0.5, recall=0.75, precision=1.0, length=1.5, reranker_exact=0.5)
    assert m["musique"] == dict(n=1, exact=0.0, recall=1.0, precision=0.5, length=2.0, reranker_exact=1.0)


# ------------------------------------------------------------------------------------------------- end to end
class Enc(dict):
    def to(self, dev):
        return Enc({k: v.to(dev) for k, v in self.items()})


class TinyTok:
    """Hashed words; the query's and the paragraph's words kept apart, the empty paragraph flagged."""

    def __call__(self, qs, ts, padding=True, truncation=True, max_length=512, return_tensors="pt"):
        def ids(t):
            return [zlib.crc32(w.encode()) % 997 + 1 for w in sorted(words(t))] or [0]
        q, t = [ids(x) for x in qs], [ids(x) for x in ts]
        L = max(len(x) for x in q + t)
        pad = lambda rows: torch.tensor([r + [0] * (L - len(r)) for r in rows])       # noqa: E731
        return Enc(q=pad(q), t=pad(t), empty=torch.tensor([float(not x) for x in ts]))

    def save_pretrained(self, path):
        open(os.path.join(path, "tok.json"), "w").write("{}")


class TinyCE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(998, 16, padding_idx=0)
        self.stop = torch.nn.Parameter(torch.zeros(()))
        self.scale = torch.nn.Parameter(torch.ones(()))

    def forward(self, q, t, empty):
        def mean(x):
            m = (x > 0).float()[..., None]
            return (self.emb(x) * m).sum(1) / m.sum(1).clamp(min=1)
        s = self.scale * (mean(q) * mean(t)).sum(-1) + self.stop * empty
        return types.SimpleNamespace(logits=s[:, None])

    def save_pretrained(self, path):
        torch.save(self.state_dict(), os.path.join(path, "model.pt"))


def bridge_items(path, n, seed):
    """Two-hop questions: the bridge paragraph names the person, the answer paragraph is about that person."""
    rng = random.Random(seed)
    with open(path, "w") as f:
        for i in range(n):
            film, person, city = f"film{seed}x{i}", f"person{seed}x{i}", f"city{rng.randrange(50)}"
            paras = [f"{film}: a drama directed by {person}.", f"{person}: born in {city}."]
            paras += [f"film{seed}y{i}{j}: a comedy by person{seed}z{i}{j}." for j in range(4)]
            order = list(range(6))
            rng.shuffle(order)
            f.write(json.dumps(dict(id=f"h{seed}-{i}", question=f"Where was the director of {film} born?",
                                    answers=[city], paras=[paras[k] for k in order],
                                    gold=[order.index(0), order.index(1)])) + "\n")


def fake_rank(rows, dev, a):
    for r in rows:
        o = sorted(range(len(r["paras"])), key=lambda i: -len(words(r["query"]) & words(r["paras"][i])))
        r["order_ce"], r["cands"] = o, o[:a.k]
    return rows


def test_train_and_order_end_to_end(tmp_path, monkeypatch):
    hot = tmp_path / "hot.jsonl"
    bridge_items(hot, 80, 0)
    monkeypatch.setattr(C, "rank", fake_rank)
    monkeypatch.setattr(C, "load_cross_encoder", lambda init, dev: (TinyTok(), TinyCE()))
    out, log = tmp_path / "chain", tmp_path / "log.json"
    C.main(["train", "--pools", f"hotpotqa={hot}", "--k", "6", "--groups", "8", "--lr", "0.05", "--epochs", "3",
            "--val", "0.2", "--every", "10", "--out", str(out), "--log", str(log)])
    got = json.load(open(log))
    assert (out / "model.pt").exists() and (out / "train_log.json").exists()
    assert got["groups"] > 0 and got["foreign"] > 0 and got["held_out_questions"] == 16
    assert got["steps"] and all(np.isfinite(s["loss"]) for s in got["steps"])
    assert set(got["after"]["held_out"]) == {"hotpotqa"} and "abstains_foreign" in got["after"]
    assert got["after"]["held_out"]["hotpotqa"]["recall"] >= got["before"]["held_out"]["hotpotqa"]["recall"]

    dev_items = tmp_path / "dev.jsonl"
    bridge_items(dev_items, 5, 1)
    monkeypatch.setattr(C, "Reranker", lambda path, dev: lambda pairs: np.array(
        [0.5 if not t else float(len(words(q) & words(t))) for q, t in pairs]))
    orders = tmp_path / "orders.jsonl"
    C.main(["order", "--pools", f"hotpotqa={dev_items}", "--k", "6", "--chain", str(out), "--device", "cpu",
            "--out", str(orders)])
    lines = [json.loads(x) for x in open(orders)]
    assert len(lines) == 5
    items = [json.loads(x) for x in open(dev_items)]
    for o, it in zip(lines, items):
        assert o["k"] == 2 and not o["abstain"] and set(o["order"][:2]) == set(it["gold"])
        assert sorted(o["order"]) == list(range(6)) and o["secs"] >= 0


def test_text_rag_gives_each_question_its_order_count(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.dirname(__file__))
    from test_gate import tiny
    from test_text_rag import CharTok
    import text_rag

    class Dense:
        def __init__(self, name, dev):
            pass

        def embed(self, texts, query=False, bs=64):
            out = []
            for t in texts:
                g = torch.Generator().manual_seed(zlib.crc32((("q:" if query else "p:") + t).encode()))
                out.append(torch.nn.functional.normalize(torch.randn(8, generator=g), dim=0))
            return torch.stack(out)

    class Tok(CharTok):
        def decode(self, ids, skip_special_tokens=True):
            return "".join(chr(97 + i % 26) for i in ids if i != 255)

        def token_to_id(self, t):
            return 255

        def no_truncation(self):
            pass

        def no_padding(self):
            pass

    model = tiny()
    monkeypatch.setitem(sys.modules, "dense", types.SimpleNamespace(Dense=Dense))
    monkeypatch.setattr(text_rag, "Reranker", lambda name, dev: lambda pairs: np.array(
        [zlib.crc32((q + p).encode()) % 1000 / 1000 for q, p in pairs]))
    monkeypatch.setattr(text_rag, "load_ckpt", lambda spec, dev: (model, "tiny"))
    import exealm.data.tokenizer as T
    monkeypatch.setattr(T, "load", lambda path: Tok())
    paras = [f"Paragraph {i} with words." for i in range(8)]
    hot = tmp_path / "hot.jsonl"
    hot.write_text("".join(json.dumps(dict(set="hotpotqa", id=f"h{q}", question=f"who {q}?", answers=["Ann"],
                                           paras=paras, gold=[q, q + 4])) + "\n" for q in range(3)))
    orders = tmp_path / "orders.jsonl"
    orders.write_text("".join(json.dumps(dict(set="hotpotqa", id=f"h{q}", order=[q + 4, q, 7, 3], k=[2, 0, 3][q],
                                              abstain=q == 1, secs=0.5)) + "\n" for q in range(3)))
    out, rows_out = tmp_path / "out.json", tmp_path / "rows.jsonl"
    text_rag.main(["run", "--pools", f"hotpotqa={hot}", "--ckpts", "x", "--device", "cpu", "--window", "64",
                   "--answer_room", "8", "--answer_tokens", "4", "--batch", "2", "--top", "6",
                   "--arms", "none,ce_top2,ce_top5,chain_auto,chain_top2,gold", "--orders", f"chain={orders}",
                   "--compare", "chain_auto/chain_top2", "--out", str(out), "--rows_out", str(rows_out)])
    res = json.load(open(out))["ckpts"]["tiny"]["hotpotqa"]
    rows = [json.loads(line)["runs"]["tiny"]["given"] for line in open(rows_out)]
    assert [r["chain_auto"] for r in rows] == [[4, 0], [], [6, 2, 7]]           # k paragraphs; k = 0 gives none
    assert rows[1]["chain_top2"] == [5, 1]                                       # abstain flags not kept: given
    assert res["arms"]["chain_auto"]["given_n"] == round(5 / 3, 3) and res["arms"]["chain_auto"]["given_all"] == 0.6667
    assert res["arms"]["chain_auto"]["seconds"] >= 0.5 and res["arms"]["ce_top2"]["seconds"] < 0.5
    assert "chain_auto/ce_top2" in res["compare"] and "chain_auto/chain_top2" in res["compare"] and res["baseline"]["arm"] not in ("chain_auto", "chain_top2")


def test_chunked_backward_equals_the_whole_batch():
    groups = [dict(query=f"q{i} alpha", texts=[f"alpha {i}", "beta", C.STOP], targets=[i % 3]) for i in range(5)]
    tok = TinyTok()

    def run(micro):
        model = TinyCE()
        def logits(pairs):
            return model(**tok([q for q, _ in pairs], [t for _, t in pairs])).logits.view(-1)
        loss = C.backward_in_chunks(groups, logits, lambda sc, g: C.chain_loss(sc, g["targets"]), micro)
        return loss, [p.grad.clone() for p in model.parameters()]

    whole, chunked = run(5), run(2)
    assert abs(whole[0] - chunked[0]) < 1e-6
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(whole[1], chunked[1]))

