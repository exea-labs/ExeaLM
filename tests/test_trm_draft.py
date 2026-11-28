"""experiments/trm/evidence_loop.py drafts answers in batches, keeping full windows in the stream state and reading the
open window with a copy of it. Its greedy tokens must be the ones a plain loop gets by scoring the whole text window by
window (as indep_build.bits_ours reads it) and taking the argmax, across a window boundary."""
import os
import sys

import torch

from exealm import ExeaLM, MemoryContext, get_config
from test_streaming import CORE, every_type

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "trm"))
from evidence_loop import drafts, head_of, pick, rrf  # noqa: E402


def tiny():
    torch.manual_seed(0)
    cfg = get_config("tiny", n_layers=3, attn_layers=(1,), attn_gate=True, qk_norm=True, value_residual=True, xsa=True,
                     **CORE)
    return ExeaLM(cfg, specs=every_type(cfg)).eval()


@torch.no_grad()
def plain(model, prompt, eot, n, window):
    seq = list(prompt)
    out = []
    for _ in range(n):
        x = torch.tensor([seq])
        state, logits = {}, []
        for s in range(0, len(seq), window):
            logits.append(model(x[:, s:s + window], MemoryContext(stream=state))[0])
        t = int(torch.cat(logits, 1)[0, -1].argmax())
        if t == eot:
            break
        out.append(t)
        seq.append(t)
    return out


def test_batched_drafts_match_plain_greedy_across_window_boundaries():
    model = tiny()
    g = torch.Generator().manual_seed(3)
    prompts = [torch.randint(0, 256, (21,), generator=g).tolist() for _ in range(2)]   # equal lengths: no padding
    eot = 255
    got = drafts(model, prompts, eot, max_new=20, batch=2, window=16)                  # crosses 16 and 32
    for p, d in zip(prompts, got):
        assert d == plain(model, p, eot, 20, 16)


def test_padded_rows_come_back_in_order():
    model = tiny()
    g = torch.Generator().manual_seed(4)
    prompts = [torch.randint(0, 256, (n,), generator=g).tolist() for n in (5, 30, 12)]
    got = drafts(model, prompts, 255, max_new=6, batch=3, window=16)
    assert len(got) == 3 and all(len(d) <= 6 for d in got)
    assert drafts(model, [prompts[1]], 255, max_new=6, batch=1, window=16)[0] == got[1]   # the longest has no pad


def test_evidence_helpers():
    paras = ["a" * 1000, "b" * 1000, "c" * 1000, "d" * 10]
    assert pick(paras, [2, 0, 1, 3]) == [2, 0, 1]                  # the third is cut to fit 2,500 characters
    h = head_of(paras, [2, 0, 1])
    assert h.startswith("b") and h.endswith("c" * 1000 + "\n\n")   # the best paragraph last
    assert len(h) <= 2500 + 6
    assert rrf([0, 1, 2], [0, 2, 1])[0] == 0 and sorted(rrf([0, 1, 2], [2, 1, 0])) == [0, 1, 2]
