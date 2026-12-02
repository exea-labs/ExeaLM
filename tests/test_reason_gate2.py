"""experiments/reason/gate2.py: the stronger Specializer starts as no change but its vector has a say from the first
step, the model's states are pooled over prompt and answer, and retrieval never returns a question's own topic."""
import os
import sys

import numpy as np
import torch

from exealm import ExeaLM, get_config
from test_streaming import CORE, every_type

REASON = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "experiments", "reason"))
sys.path.insert(0, REASON)
# tests/test_gate.py imports experiments/gate/gate.py under the same name, gate; in one pytest run the cached
# module would shadow this folder's gate.py, which gate2.py imports too
if os.path.dirname(os.path.abspath(getattr(sys.modules.get("gate"), "__file__", "") or "")) != REASON:
    sys.modules.pop("gate", None)
from gate import bits  # noqa: E402
from gate2 import Specializer2, neighbours, pooled  # noqa: E402


def tiny():
    torch.manual_seed(0)
    cfg = get_config("tiny", n_layers=4, attn_layers=(1,), **CORE)
    m = ExeaLM(cfg, specs=every_type(cfg)).eval()
    m.requires_grad_(False)
    return m


def seqs(n=3, seed=0):
    g = np.random.default_rng(seed)
    return [dict(ids=g.integers(1, 200, 20 + 3 * i).tolist(), t0=12, type=i % 2, topic=f"t{i}", bytes=10)
            for i in range(n)]


def test_starts_unchanged_and_the_vector_has_a_say_at_once():
    model = tiny()
    d = model.cfg.d
    ss = seqs()
    base = bits(model, ss, 0, "cpu")
    spec = Specializer2(d, [2, 3], n_types=2, rank=4)
    spec.attach(model)
    spec.set(torch.randn(len(ss), d))
    b = bits(model, ss, 0, "cpu")
    torch.testing.assert_close(b, base)                                   # B = 0 and shift = 0
    b.sum().backward()
    assert spec.to_shift.weight.grad is not None and spec.to_shift.weight.grad.abs().sum() > 0
    with torch.no_grad():
        spec.to_shift.weight.normal_(0, 0.1)
    spec.set(torch.randn(len(ss), d))
    a1 = bits(model, ss, 0, "cpu")
    spec.set(torch.randn(len(ss), d))
    assert not torch.allclose(bits(model, ss, 0, "cpu"), a1)              # another r, another model


def test_pooled_and_neighbours():
    model = tiny()
    ss = seqs(5)
    P, T = pooled(model, ss, 2, 0, "cpu", batch=2)
    assert P.shape == T.shape == (5, model.cfg.d) and not torch.allclose(P, T)
    keys = torch.randn(3, 8)
    pool = torch.cat([keys, torch.randn(5, 8)])                            # each key's twin is in the pool
    topics = ["a", "b", "c", "x", "y", "z", "w", "v"]
    nb = neighbours(keys, pool, ["a", "b", "q"], topics, 2, "cpu")
    assert 0 not in nb[0] and 1 not in nb[1] and nb[2][0] == 2             # never its own topic
    assert all(len(n) == 2 for n in nb)
