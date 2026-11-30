"""experiments/gate/gate.py: one-window evidence, batched bits that equal the windowed scorer's, hindsight labels and
their order, the listwise loss, and text_rag.py scoring an order file as arms."""
import json
import os
import sys

import numpy as np
import torch

from exealm import ExeaLM, get_config
from test_streaming import CORE, every_type
from test_text_rag import CharTok

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "gate"))
import gate as G  # noqa: E402


def tiny():
    torch.manual_seed(0)
    cfg = get_config("tiny", n_layers=3, attn_layers=(1,), attn_gate=True, qk_norm=True, value_residual=True, xsa=True,
                     **CORE)
    return ExeaLM(cfg, specs=every_type(cfg)).eval()


def test_window_ids_fit_one_window_and_point_at_the_target():
    tok = CharTok()
    ids, first = G.window_ids(tok, 255, ["a" * 100, "b " * 30], "Q: x?\nA:", " yes", window=64)
    assert len(ids) <= 64 and ids[0] == 255
    assert ids[first:] == tok.encode(" yes").ids                      # the target is the last tokens, all scored
    ids2, first2 = G.window_ids(tok, 255, [], "Q: x?\nA:", " yes", window=64)
    assert ids2 == [255] + tok.encode("Q: x?\nA: yes").ids and first2 == len(ids2) - 4


def test_batch_bits_equal_the_windowed_scorer():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "baseline"))
    from text_rag import score_text
    model, tok = tiny(), CharTok()
    texts = [("evidence one\n\nQ: a?\nA:", " yes."), ("Q: b?\nA:", " no"), ("longer evidence here\n\nQ: c?\nA:", " 42")]
    jobs = [G.window_ids(tok, 255, [], p, t, window=64) for p, t in texts]
    got = G.batch_bits(model, jobs, 255, torch.device("cpu"), bs=2)
    for (p, t), g in zip(texts, got):
        want = score_text(model, tok, 255, p + t, len(p), torch.device("cpu"), window=64)[0]
        assert abs(g - want) < 1e-4


def test_hindsight_labels_order_and_loss(tmp_path):
    row = dict(set="hotpotqa", id="q1", cands=[7, 3, 5], alone=[9.0, 2.0, 8.0], paired=[1.5, 2.0, 8.5])
    assert G.hindsight(row) == [1.5, 2.0, 8.0]          # the bridge (7) helps only beside the best alone (3)
    lab = tmp_path / "labels.jsonl"
    lab.write_text(json.dumps(row) + "\n")
    out = tmp_path / "orders.jsonl"
    G.main(["order", "--oracle", str(lab), "--out", str(out)])
    assert json.loads(out.read_text())["order"] == [7, 3, 5]
    s = torch.tensor([0.0, 0.0, 5.0], requires_grad=True)   # the worst candidate scored highest
    loss = G.listwise_loss(s, G.hindsight(row), 1.0)
    loss.backward()
    assert float(loss) > 0 and s.grad[2] > 0 and s.grad[0] < 0   # pushed down; the best pushed up
    assert float(G.listwise_loss(torch.tensor([10.0, 9.5, -20.0]), [1.0, 1.5, 9.0], 1.0)) < 0.05


def test_text_rag_scores_an_order_file_as_arms(tmp_path, monkeypatch):
    import types
    import zlib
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
    paras = [f"Paragraph {i} with words to fill some of the space here." for i in range(10)]
    hot = tmp_path / "hot.jsonl"
    hot.write_text("".join(json.dumps(dict(set="hotpotqa", id=f"h{q}", question=f"who {q}?", answers=["Ann"],
                                           paras=paras, gold=[q, q + 4])) + "\n" for q in range(3)))
    orders = tmp_path / "orders.jsonl"
    orders.write_text("".join(json.dumps(dict(set="hotpotqa", id=f"h{q}", order=[q + 4, q] + [i for i in range(10)
                                                                                          if i not in (q, q + 4)]))
                              + "\n" for q in range(3)))
    out, rows_out = tmp_path / "out.json", tmp_path / "rows.jsonl"
    text_rag.main(["run", "--pools", f"hotpotqa={hot}", "--ckpts", "x", "--device", "cpu", "--window", "64",
                   "--answer_room", "8", "--answer_tokens", "4", "--batch", "2", "--top", "6",
                   "--arms", "none,e5_top3,ce_top2,ce_top5,hind_top1,hind_top2,gold", "--orders", f"hind={orders}",
                   "--out", str(out), "--rows_out", str(rows_out)])
    res = json.load(open(out))["ckpts"]["tiny"]["hotpotqa"]
    assert "hind_top2" in res["arms"] and res["baseline"]["arm"] not in ("hind_top1", "hind_top2")
    assert res["arms"]["hind_top2"]["given_all"] == 1.0 and res["arms"]["hind_top1"]["given_all"] == 0.0
    assert "hind_top2/ce_top2" in res["compare"]
    rows = [json.loads(line) for line in open(rows_out)]
    assert rows[0]["runs"]["tiny"]["given"]["hind_top2"] == [4, 0]
