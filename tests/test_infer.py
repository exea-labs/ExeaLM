"""Reading a conversation as a stream of windows: the same logits as reading it window by window from the start,
whatever pieces the tokens come in, the state kept across turns, and forks."""
import pytest
import torch

import _tiny
from exealm import MemoryContext
from exealm.infer import StreamSession, window_logprobs, window_loss


def reference(model, ids, W, t):
    """Logits after the first t tokens: full windows into a state, the rest read with a copy of it."""
    state = {}
    n = (t - 1) // W
    with torch.no_grad():
        for w in range(n):
            model(ids[:, w * W:(w + 1) * W], MemoryContext(stream=state))
        return model(ids[:, n * W:t], MemoryContext(stream=dict(state)))[0][:, -1].float()


@pytest.mark.parametrize("kind", ["tonn", "llama"])
def test_session_matches_reading_window_by_window(kind):
    m = _tiny.model(64, kind)
    W = 8
    ids = torch.randint(0, 64, (1, 30))
    s = StreamSession(m, W)
    k = 0
    for piece in (3, 5, 1, 9, 4, 8):
        s.feed(ids[0, k:k + piece].tolist())
        k += piece
        assert torch.equal(s.logits(), reference(m, ids, W, k))
    assert len(s) == 30 and s.ids[0] == ids[0].tolist()


@pytest.mark.parametrize("kind", ["tonn", "llama"])
def test_short_input_is_one_plain_pass_and_fork_copies_the_state(kind):
    m = _tiny.model(64, kind)
    ids = torch.randint(0, 64, (1, 13))
    with torch.no_grad():
        plain = m(ids[:, :6])[0][:, -1].float()
    assert torch.allclose(StreamSession(m, 8).feed(ids[0, :6].tolist()).logits(), plain, atol=1e-5)
    f = StreamSession(m, 8).feed(ids[0].tolist()).fork(3)
    f.feed([[1], [2], [3]])
    direct = StreamSession(m, 8)
    direct.ids = [[], [], []]
    direct.feed(torch.cat([ids.expand(3, -1), torch.tensor([[1], [2], [3]])], 1))
    assert torch.equal(f.logits(), direct.logits())


def test_state_is_kept_across_turns_and_stop_is_fed():
    m = _tiny.model(64)
    s = StreamSession(m, 8)
    s.feed(list(range(1, 40)))
    s.logits()
    read = s.read
    s.feed([5, 6, 7])                                    # a new turn: only its tokens (and the open window) are read
    s.logits()
    assert s.read - read <= 8 + 8
    new = s.generate(5, temperature=0, stop=[])
    assert len(new[0]) == 5 and s.ids[0][-5:] == new[0]
    stop = int(s.logits().argmax())
    out = s.generate(5, temperature=0, stop=[stop])
    assert out == [[]] and s.ids[0][-1] == stop          # the stop token is in the conversation, not in the reply


def test_window_loss_and_logprobs_match_the_windowed_reference():
    m = _tiny.model(64, "llama")
    ids = torch.randint(0, 64, (2, 21))
    mask = torch.ones_like(ids)
    mask[:, :5] = 0
    with torch.no_grad():
        whole, n = window_loss(m, ids, mask, 0)
        same, _ = window_loss(m, ids, mask, 64)
        assert n == 2 * 16 and torch.allclose(whole, same)
        lp = window_logprobs(m, ids, 8)
        state, parts = {}, []
        for s in range(0, 20, 8):
            parts.append(m(ids[:, s:min(s + 8, 20)], MemoryContext(stream=state))[0].float().log_softmax(-1))
        ref = torch.cat(parts, 1).gather(-1, ids[:, 1:, None])[..., 0]
        assert torch.allclose(lp, ref, atol=1e-5)
        tot, _ = window_loss(m, ids, mask, 8)
        assert torch.allclose(tot, -(ref * mask[:, 1:]).sum(), atol=1e-4)
