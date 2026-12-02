"""Talk to a checkpoint in the terminal: one assistant with the library as a tool, or a swarm of agents.

    python -m exealm.chat --ckpt runs/sft_exealm_3b                          # a chat model from exealm.train.sft
    python -m exealm.chat --ckpt hf:ragpost_exealm_3b_final --raw            # a released NAIRR model continues text
    python -m exealm.chat --ckpt runs/sft_exealm_3b --library entries.jsonl --retrieve tool
    python -m exealm.chat --ckpt runs/pretrain/model.pt --tokenizer tokenizer --swarm 4
    python -m exealm.chat --ckpt runs/pretrain/model.pt --tokenizer none --raw   # a `tiny` byte-level checkpoint

The format is exealm/chat_format.py's (the one exealm/train/sft.py trains on):

    <|im_start|><|system|>...<|im_end|><|im_start|><|user|>...<|im_end|><|im_start|><|assistant|>...<|im_end|>

One assistant (the default): the conversation is read as a stream of --window tokens (exealm/infer.py), and the state
is kept across turns, so each turn reads only its own tokens. With --library the model can search it:
    --retrieve tool     the model decides: it writes a tool call, the search runs, its entries come back in a tool
                        turn, and the model goes on (at most --max_steps turns per message)
    --retrieve always   every message is searched first and the entries go in a tool turn before it, as in RAG
                        post-training (experiments/post/rag_post.sh)
With --swarm N, N agents get the same conversation and write their answers in lockstep in one batch, sharing a board
(exealm/generate.py). --raw skips the template and continues your text.

The released NAIRR models are base models with library post-training: they continue text and have never seen the
chat format. Use --raw with them; the chat path needs a checkpoint after exealm.train.sft. A small HTTP server for the
same loop: python -m exealm.serve.
"""
import argparse
import sys

import torch

from .chat_format import CHAT_TEMPLATE, generation_prompt, render, tokenizer_for  # noqa: F401  (re-exported)
from .generate import generate


def chat_prompt(messages, tok, add_generation_prompt=True):
    """Token ids of a conversation, ending (by default) with the header that asks the assistant to answer."""
    ids, _ = render(messages, tok)
    return ids + generation_prompt(tok) if add_generation_prompt else ids


class Bytes:
    """Stand-in tokenizer for byte-level checkpoints (the `tiny` preset on synthetic data): --raw only."""

    def encode(self, text):
        return argparse.Namespace(ids=list(text.encode("utf-8")))

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")

    def token_to_id(self, token):
        return None


def answer(model, tok, history, agents=1, raw=False, **gen):
    """One turn, re-reading each history whole. history: one message list per agent (raw: one text per agent).
    Returns each agent's new text."""
    if raw:
        prompts = [tok.encode(h).ids or [0] for h in history]
        stop = [t for t in [tok.token_to_id("<|endoftext|>")] if t is not None]
    else:
        prompts = [chat_prompt(h, tok) for h in history]
        stop = [tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")]
    new = generate(model, prompts, stop=stop, swarm=agents > 1, **gen)
    return [tok.decode(n) for n in new]


def load_chat_model(ckpt, tokenizer="auto", device="cpu"):
    """(model in eval mode, tokenizer that fits it) for any exealm.hub.load_ckpt name. tokenizer: "auto" (the one
    that came with the checkpoint), "hub" (the published 32k tokenizer), a path, or "none" (None: bytes). A checkpoint
    whose vocabulary has the chat tokens gets the tokenizer with them added (exealm/chat_format.py)."""
    from .data.tokenizer import load
    from .hub import TOKENIZER, _download, load_ckpt
    model, found, _ = load_ckpt(ckpt, device)
    if tokenizer == "none":
        return model, None
    path = found if tokenizer == "auto" else _download(TOKENIZER) if tokenizer == "hub" else tokenizer
    if path is None:
        raise ValueError(f"no tokenizer came with {ckpt}: pass --tokenizer")
    return model, tokenizer_for(load(path), model.cfg.vocab_size)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="hf:<run>, a run folder, a .pt file, or a name under checkpoints/ "
                                                  "in exea-labs/ExeaLM (exealm.hub.load_ckpt)")
    ap.add_argument("--tokenizer", default="auto",
                    help="'auto' (the checkpoint's own), 'hub' (the published 32k tokenizer), a path, or 'none' (bytes)")
    ap.add_argument("--swarm", type=int, default=1, help="number of agents answering together")
    ap.add_argument("--raw", action="store_true", help="no chat template: continue the text you type")
    ap.add_argument("--system", default=None, help="a system message (default with --library: the tools' prompt)")
    ap.add_argument("--library", default=None, help="entries .jsonl(.gz) or an index folder to search")
    ap.add_argument("--retrieve", default="tool", choices=["tool", "always"])
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--max_steps", type=int, default=4, help="assistant turns per message, tool calls included")
    ap.add_argument("--window", type=int, default=512, help="tokens per window of the stream")
    ap.add_argument("--transcript", default=None, help="a JSON-lines log of every turn and tool call")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--max_context", type=int, default=1024, help="--swarm and --raw: tokens of context kept")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", default=None, help="answer this once and exit (default: an interactive session)")
    a = ap.parse_args(argv)
    for stream in (sys.stdin, sys.stdout):
        if hasattr(stream, "reconfigure"):    # Windows consoles default to a legacy code page
            stream.reconfigure(encoding="utf-8", errors="replace")
    if a.swarm < 1:
        ap.error("--swarm must be at least 1")
    from .train.pretrain import pick_device
    dev = pick_device(a.device)
    model, tok = load_chat_model(a.ckpt, a.tokenizer, dev)
    if tok is None:
        if not a.raw:
            ap.error("a byte-level checkpoint has no chat tokens: add --raw")
        tok = Bytes()
    torch.manual_seed(a.seed)
    if a.raw or a.swarm > 1:
        return _lockstep(model, tok, a)
    from .agent import Agent, ModelBackend, Transcript, open_library, system_prompt
    from .agent.tools import SearchTool
    library = open_library(a.library, tok) if a.library else None
    tools = [SearchTool(library, a.topk)] if library is not None else []
    system = a.system if a.system is not None else (system_prompt(tools) if tools else None)
    backend = ModelBackend(model, tok, a.window, a.max_new_tokens, a.temperature, a.top_k, a.seed)
    agent = Agent(backend, tools, system=system, max_steps=a.max_steps, transcript=Transcript(a.transcript),
                  retrieve="always" if (library is not None and a.retrieve == "always") else None)
    history = [dict(role="system", content=system)] if system else []
    replies = []
    while True:
        try:
            text = a.prompt if a.prompt is not None else input("you> ")
        except (EOFError, KeyboardInterrupt):
            break
        if not text.strip():
            continue
        if agent.retrieve == "always":
            history.append(dict(role="tool", content=tools[0].run(dict(query=text))))
        out = agent.run(text, messages=history + [dict(role="user", content=text)])
        for m in out["messages"][len(history) + 1:]:
            if m["role"] == "tool":
                print(f"[tool] {m['content'][:300]}", flush=True)
            elif m.get("tool_call"):
                print(f"[call] {m['tool_call']}", flush=True)
        reply = out["answer"] if out["answer"] is not None else "(no answer within --max_steps turns)"
        print(f"model> {reply}", flush=True)
        replies = [reply]
        history = out["messages"]
        if a.prompt is not None:
            break
    agent.transcript.close()
    return replies


def _lockstep(model, tok, a):
    """--raw and --swarm: every turn re-reads the whole history, all agents in one batch (exealm/generate.py)."""
    gen = dict(max_new_tokens=a.max_new_tokens, temperature=a.temperature, top_k=a.top_k, max_context=a.max_context)
    start = [dict(role="system", content=a.system)] if a.system else []
    history = ["" for _ in range(a.swarm)] if a.raw else [list(start) for _ in range(a.swarm)]
    replies = []
    while True:
        try:
            text = a.prompt if a.prompt is not None else input("you> ")
        except (EOFError, KeyboardInterrupt):
            break
        if not text.strip():
            continue
        history = [h + text for h in history] if a.raw else [h + [dict(role="user", content=text)] for h in history]
        replies = answer(model, tok, history, a.swarm, a.raw, **gen)
        for i, r in enumerate(replies):
            print(f"agent {i}> {r}" if a.swarm > 1 else f"model> {r}", flush=True)
        history = [h + r for h, r in zip(history, replies)] if a.raw else \
            [h + [dict(role="assistant", content=r)] for h, r in zip(history, replies)]
        if a.prompt is not None:
            break
    return replies


if __name__ == "__main__":
    main()
