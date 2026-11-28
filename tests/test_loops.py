"""Looped layers (ModelConfig.loops): a looped model with its gates at 0 is the same model without loops, and when the
gates open each pass keeps its own state when a text is read window by window."""
import torch

from exealm import ExeaLM, MemoryContext, get_config


def models():
    torch.manual_seed(0)
    plain = ExeaLM(get_config("small", swarm_size=1)).eval()
    looped = ExeaLM(get_config("small", swarm_size=1, loops=3, loop_start=2, loop_end=4), plain.specs).eval()
    missing, unexpected = looped.load_state_dict(plain.state_dict(), strict=False)
    assert missing == ["loop_gates"] and not unexpected
    return plain, looped


def test_closed_gates_change_nothing():
    plain, looped = models()
    x = torch.randint(0, plain.cfg.vocab_size, (2, 24))
    with torch.no_grad():
        assert torch.allclose(plain(x)[0], looped(x)[0], atol=1e-5)


def test_open_gates_change_the_output_and_train():
    plain, looped = models()
    x = torch.randint(0, plain.cfg.vocab_size, (2, 24))
    with torch.no_grad():
        looped.loop_gates.fill_(0.5)
        assert not torch.allclose(plain(x)[0], looped(x)[0], atol=1e-4)
    looped.train()
    looped.loop_gates.data.zero_()
    _, loss = looped(x, targets=x)
    loss.backward()
    assert looped.loop_gates.grad is not None and looped.loop_gates.grad.abs().sum() > 0


def test_each_pass_keeps_its_own_stream_state():
    _, looped = models()
    with torch.no_grad():
        looped.loop_gates.fill_(0.5)
        x = torch.randint(0, looped.cfg.vocab_size, (1, 32))
        state = {}
        a = looped(x[:, :16], MemoryContext(stream=state))[0]
        b = looped(x[:, 16:], MemoryContext(stream=state))[0]
        passes = {k[-1] for k in state if isinstance(k, tuple) and len(k) == 3}
        assert passes == {1, 2}                              # passes 1 and 2 of layers 2 and 3 have their own keys
        assert a.shape == b.shape == (1, 16, looped.cfg.vocab_size)
