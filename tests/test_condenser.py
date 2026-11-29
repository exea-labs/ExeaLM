"""experiments/condense/condenser.py: vectors take positions 1..m and nothing else changes, the frozen model's states feed
the condenser, its outputs sit at the embeddings' scale, gradients reach only the condenser, and sequences fit."""
import os
import sys

import torch

from exealm import ExeaLM, MemoryContext, get_config
from test_streaming import CORE, every_type

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "condense"))
from condenser import Condenser, Injector, Prompt, assemble, bits, context, states  # noqa: E402


def tiny():
    torch.manual_seed(0)
    cfg = get_config("tiny", n_layers=3, attn_layers=(1,), **CORE)
    m = ExeaLM(cfg, specs=every_type(cfg)).eval()
    m.requires_grad_(False)
    return m


def item(seed, n_par=3):
    g = torch.Generator().manual_seed(seed)
    r = lambda n: torch.randint(1, 200, (n,), generator=g).tolist()   # noqa: E731
    return dict(par_ids=[r(10 + i) for i in range(n_par)], pre_ids=r(6), tgt_ids=r(5), raw_ids=r(40), bytes=5)


def test_assemble_fits_and_cuts_the_raw_text_from_the_front():
    it = item(0)
    s = assemble(it, it["raw_ids"], 4, 0, 30)
    assert len(s["ids"]) <= 30 and s["ids"][:5] == [0] * 5
    assert s["ids"][s["t0"]:] == it["tgt_ids"] and s["ids"][s["t0"] - 6:s["t0"]] == it["pre_ids"]
    kept = s["ids"][5:s["t0"] - 6]
    assert kept == it["raw_ids"][-len(kept):]                        # the end of the raw text, next to the question
    assert assemble(it, it["raw_ids"], 0, 0, 200)["ids"][1:41] == it["raw_ids"]


def test_injected_vectors_change_the_answer_bits_and_carry_gradients():
    model = tiny()
    d = model.cfg.d
    its = [item(1), item(2)]
    inj = Injector(model)
    seqs = [assemble(it, it["raw_ids"], 4, 0, 64) for it in its]
    base = bits(model, seqs, 0, "cpu")
    soft = torch.randn(2, 4, d, requires_grad=True)
    inj.soft = soft
    b = bits(model, seqs, 0, "cpu")
    assert not torch.allclose(b, base)
    b.sum().backward()
    assert soft.grad is not None and soft.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())
    inj.soft = None
    torch.testing.assert_close(bits(model, seqs, 0, "cpu"), base)


def test_condenser_reads_the_models_states_and_outputs_at_embedding_scale():
    model = tiny()
    d = model.cfg.d
    its = [item(3, 3), item(4, 2)]
    H, V = states(model, [[0] + its[0]["par_ids"][0], [0] + its[1]["pre_ids"]], 0, "cpu")
    assert H.shape[:2] == V.shape and V[1].sum() == 7
    ctx, kind, valid = context(model, its, 0, "cpu", n_par=3)
    assert ctx.shape[0] == 2 and kind.max() == 3 and valid[1].sum() < valid[0].sum()
    cond = Condenser(d, dc=32, heads=4, n1=8, n2=4, n_par=3, loops=2)
    out = cond(ctx, kind, valid, 0.7)
    assert out.shape == (2, 4, d)
    torch.testing.assert_close(out.pow(2).mean(-1).sqrt(), torch.full((2, 4), 0.7), atol=1e-3, rtol=1e-3)
    inj = Injector(model)
    inj.soft = out
    seqs = [assemble(it, it["raw_ids"], 4, 0, 64) for it in its]
    bits(model, seqs, 0, "cpu").sum().backward()
    assert cond.z1.grad is not None and cond.inp.weight.grad is not None
    assert all(p.grad is None for p in model.parameters())
    p = Prompt(d, 4)
    assert p(3, 0.7).shape == (3, 4, d)


def test_states_match_a_plain_forward():
    model = tiny()
    got = {}
    h = model.norm.register_forward_hook(lambda m, i, o: got.__setitem__("h", i[0]))
    x = torch.randint(1, 200, (1, 12))
    with torch.no_grad():
        model(x, MemoryContext())
    h.remove()
    H, _ = states(model, [x[0].tolist()], 0, "cpu")
    torch.testing.assert_close(H, got["h"])
