"""Tiny tokenizers and models for the chat, agent, SFT and RL tests: trained in a second, no download."""
import gzip
import json

import torch

from exealm import ExeaLM, Llama, get_config

WORDS = ["red", "blue", "green", "black", "white", "pink"]
REPLY = dict(zip(WORDS, ["apple", "sky", "leaf", "night", "snow", "rose"]))


def tokenizer(tmp_path, vocab=400):
    """A small BPE tokenizer with the project's special tokens (exealm.data.tokenizer), base vocabulary only."""
    from exealm.data.tokenizer import train
    path = tmp_path / "corpus.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for i in range(300):
            f.write(json.dumps(dict(text=" ".join(WORDS + list(REPLY.values())) +
                                    f" search query {i} def f(x): return x + 1. こんにちは")) + "\n")
    return train([str(path)], vocab, str(tmp_path / "tokenizer"))


def model(vocab, kind="tonn", seed=0, **over):
    torch.manual_seed(seed)
    cfg = get_config("tiny", vocab_size=vocab, swarm_size=1, **over)
    m = ExeaLM(cfg) if kind == "tonn" else Llama(cfg)
    m.train()
    m(torch.randint(0, vocab, (4, 32)))            # measure TONN's circuit scales once
    return m.eval()


def word_conversations(n, rng):
    """n one-turn conversations: a colour word, and the word it maps to."""
    out = []
    for _ in range(n):
        w = WORDS[int(rng.integers(len(WORDS)))]
        out.append(dict(messages=[dict(role="user", content=w), dict(role="assistant", content=REPLY[w])]))
    return out
