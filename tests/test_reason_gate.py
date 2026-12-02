"""experiments/reason/gate.py: the Specializer leaves a frozen model unchanged until it learns, changes it only through
the MLP outputs of its layers, reads its vector r only through the scales, and trains nothing of the model."""
import os
import sys

import numpy as np
import torch

from exealm import ExeaLM, MemoryContext, get_config
from test_streaming import CORE, every_type

REASON = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "experiments", "reason"))
sys.path.insert(0, REASON)
# tests/test_gate.py imports experiments/gate/gate.py under the same name, gate; in one pytest run the cached
# module would shadow this folder's gate.py, which gate2.py imports too
if os.path.dirname(os.path.abspath(getattr(sys.modules.get("gate"), "__file__", "") or "")) != REASON:
    sys.modules.pop("gate", None)
from gate import Specializer, batch_of, bits, chain_vectors, draw  # noqa: E402


def tiny():
    torch.manual_seed(0)
    cfg = get_config("tiny", n_layers=4, attn_layers=(1,), **CORE)
    m = ExeaLM(cfg, specs=every_type(cfg)).eval()
    m.requires_grad_(False)
    return m


def seqs(n=3, seed=0):
    g = np.random.default_rng(seed)
    out = []
    for i in range(n):
        ids = g.integers(1, 200, 20 + 3 * i).tolist()
        out.append(dict(ids=ids, t0=12, type=i % 2, topic=f"t{i}", bytes=10))
    return out


def test_labels_are_the_target_shifted_by_one():
    s = seqs(1)[0]
    x, y = batch_of([s], 0, "cpu")
    assert (y[0, :s["t0"] - 1] == -100).all()
    assert y[0, s["t0"] - 1:len(s["ids"]) - 1].tolist() == s["ids"][s["t0"]:]


def test_specializer_starts_as_no_change_and_trains_only_itself():
    model = tiny()
    d = model.cfg.d
    ss = seqs()
    base = bits(model, ss, 0, "cpu")
    spec = Specializer(d, [2, 3], n_types=2, rank=4)
    hooks = spec.attach(model)
    spec.set(torch.randn(len(ss), d))
    torch.testing.assert_close(bits(model, ss, 0, "cpu"), base)            # B = 0: nothing changes
    with torch.no_grad():
        spec.B.normal_(0, 0.5)
    spec.set(torch.randn(len(ss), d))
    b = bits(model, ss, 0, "cpu")
    assert not torch.allclose(b, base)
    b.sum().backward()
    assert spec.B.grad is not None and spec.A.grad is not None and spec.to_s.weight.grad is not None
    assert all(p.grad is None for p in model.parameters())
    for h in hooks:
        h.remove()
    torch.testing.assert_close(bits(model, ss, 0, "cpu"), base)            # removed: the model as it was


def test_r_acts_only_through_the_scales():
    model = tiny()
    d = model.cfg.d
    ss = seqs()
    spec = Specializer(d, [2], n_types=2, rank=4)
    spec.attach(model)
    with torch.no_grad():
        spec.B.normal_(0, 0.5)
    spec.set(torch.randn(len(ss), d))
    a = bits(model, ss, 0, "cpu")
    spec.set(torch.randn(len(ss), d))
    torch.testing.assert_close(bits(model, ss, 0, "cpu"), a)               # to_s = 0: r has no say yet
    with torch.no_grad():
        spec.to_s.weight.normal_(0, 0.5)
    spec.set(torch.randn(len(ss), d))
    assert not torch.allclose(bits(model, ss, 0, "cpu"), a)


def test_chain_vectors_and_draws():
    model = tiny()
    cs = seqs(6)
    v = chain_vectors(model, cs, 2, 0, "cpu", batch=4)
    assert v.shape == (6, model.cfg.d) and torch.isfinite(v).all()
    pool = {0: (v[:3], ["a", "b", "c"]), 1: (v[3:], ["d", "e", "f"])}
    items = [dict(type=0, topic="a"), dict(type=1, topic="e")]
    r = draw(pool, items, "same", 8, np.random.default_rng(0))
    assert r.shape == (2, model.cfg.d)
    one = draw({0: (v[:2], ["a", "b"]), 1: (v[3:4], ["d"])}, [dict(type=0, topic="a")], "same", 3,
               np.random.default_rng(0))
    torch.testing.assert_close(one[0], v[1])                              # never its own topic
